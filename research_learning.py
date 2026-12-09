"""Training, fixed-cohort evaluation and paired comparisons for the curriculum."""
from math import comb, sqrt
from statistics import NormalDist
from time import monotonic

import numpy as np
import torch

from env import HIDDEN, STAGES, MinesweeperEnv
from model import QEnsemble, QNet, Replay, choose_action, optimize, outcome_risk_network


def make_env(stage):
    height, width, mines = STAGES[stage]
    return MinesweeperEnv(height=height, width=width, mines=mines)


class Trainer:
    def __init__(self, stage, settings, seed, previous=None, transfer=False, reset_optimizer=False, source_settings=None):
        self.env = make_env(stage)
        self.settings = settings
        torch.manual_seed(seed)
        self.net = QNet(settings['contextual'])
        frozen = settings.get('frozen_conv_blocks', 0)
        if frozen:
            self.net.net[:2 * frozen].requires_grad_(False)
        self.risk_spec = None
        policy_member = self.net
        if settings.get('outcome_risk_policy'):
            if previous is None or 'outcome_risk_policy' not in previous:
                raise ValueError('Risk-aware training requires the learned risk policy weights.')
            self.risk_spec = dict(previous['outcome_risk_policy'])
            self.risk_spec.setdefault('feature_weights', previous['online'])
            if 'outcome_risk_scale' in settings:
                self.risk_spec['scale'] = settings['outcome_risk_scale']
            with torch.random.fork_rng(devices=[]):
                policy_member = outcome_risk_network(self.net, self.risk_spec)
            policy_member.feature_net.requires_grad_(False)
            policy_member.safety_head.eval().requires_grad_(False)
        self.policy = QEnsemble([policy_member], dihedral=True) if settings.get('dihedral_policy') else policy_member
        self.prediction_policy = self.policy if settings.get('dihedral_prediction') else None
        self.target = QNet(settings['contextual']).eval()
        self.bootstrap_policies = ((self.policy, QEnsemble([self.target], dihedral=True).eval())
                                   if settings.get('dihedral_bootstrap') else None)
        self.optimizer = torch.optim.Adam(self.net.parameters(), lr=settings['lr'])
        self.safety_weight = settings.get('outcome_safety_weight', 0.)
        self.safety_head = None
        if self.safety_weight:
            with torch.random.fork_rng(devices=[]):
                self.safety_head = torch.nn.Conv2d(self.net.net[-1].in_channels, 1, 1)
            torch.nn.init.zeros_(self.safety_head.weight)
            torch.nn.init.zeros_(self.safety_head.bias)
        has_saved_head = previous is not None and 'safety_head' in previous and not transfer
        if self.safety_head is not None and has_saved_head:
            self.safety_head.load_state_dict(previous['safety_head'])
            self.optimizer.add_param_group({'params': self.safety_head.parameters()})
        self.replay = Replay(settings['buffer'], self.env.shape)
        self.steps = 0
        self.optimizer_updates = 0
        if previous is not None:
            self.net.restore(previous['online'])
        self.ema_online = None
        if settings.get('ema_eval_decay') is not None:
            saved_average = previous.get('ema_online') if previous is not None and not transfer else None
            self.ema_online = {name: value.clone() for name, value in (saved_average or self.net.state_dict()).items()}
        if previous is None or transfer:
            if self.safety_head is not None:
                self.optimizer.add_param_group({'params': self.safety_head.parameters()})
            self.target.load_state_dict(self.net.state_dict())
            return
        self.target.restore(previous['target'])
        self.replay.restore(previous['replay'])
        self.steps = previous['steps']
        if not reset_optimizer:
            saved_optimizer = previous['optimizer']
            if self.safety_head is None and has_saved_head:
                base_group = saved_optimizer['param_groups'][0]
                states = {key: saved_optimizer['state'][key] for key in base_group['params'] if key in saved_optimizer['state']}
                saved_optimizer = dict(state=states, param_groups=[base_group])
            self.optimizer.load_state_dict(saved_optimizer)
        if self.safety_head is not None and not has_saved_head:
            self.optimizer.add_param_group({'params': self.safety_head.parameters()})
        original_optimizer = previous['optimizer']['state']
        self.optimizer_updates = previous.get('optimizer_updates', max((int(state['step'].item()) for state in original_optimizer.values()), default=0))
        reward_settings = {'first_reward_scale': 1., 'safe_scale': 1., 'mine_penalty': -20., 'win_bonus': 100.}
        if source_settings is not None and any(settings.get(key, default) != source_settings.get(key, default)
                                                for key, default in reward_settings.items()):
            self.replay.relabel(settings)
        if 'torch_rng' in previous:
            torch.set_rng_state(previous['torch_rng'])
        for group in self.optimizer.param_groups:
            group['lr'] = settings['lr']

    def snapshot(self):
        payload = {'online': self.net.state_dict(), 'target': self.target.state_dict(),
                   'optimizer': self.optimizer.state_dict(), 'replay': self.replay.snapshot(),
                   'steps': self.steps, 'optimizer_updates': self.optimizer_updates, 'torch_rng': torch.get_rng_state()}
        if self.ema_online is not None:
            payload['ema_online'] = self.ema_online
        if self.safety_head is not None:
            payload['safety_head'] = self.safety_head.state_dict()
        if self.risk_spec is not None:
            payload['outcome_risk_policy'] = self.risk_spec
        return payload

    def play(self, seed, stage, block, game, lifetime, step_budget=None, *, stop_playing=None, on_step=None):
        cfg = self.settings
        env = self.env
        # Each pair uses the same board and exploration seed sequence for game k.
        board_seed = np.random.SeedSequence([0, seed, stage, block, game])
        rng = np.random.default_rng(np.random.SeedSequence([1, seed, stage, block, game]))
        aug_rng = (np.random.default_rng(np.random.SeedSequence([2, seed, stage, block, game]))
                   if cfg.get('augment') else None)
        state = env.reset(seed=board_seed)
        reward, loss, updates = 0., 0., 0
        epsilon = None
        while not env.done and (step_budget is None or env.steps < step_budget):
            if stop_playing is not None and stop_playing():
                break
            epsilon = max(cfg['eps_end'], 1 - (1 - cfg['eps_end']) * self.steps / cfg['decay_steps'])
            if self.replay.size < cfg['warmup']:
                epsilon = 1.
            top_k = cfg.get('late_exploration_top_k') if 5 * env.opened >= 4 * env.safe_cells else None
            action = choose_action(state, rng, self.policy, epsilon, env.mine_count, exploration_top_k=top_k)
            following, gain, done, info = env.step(action)
            if gain < 0:
                gain = cfg.get('mine_penalty', -20.)
            else:
                gain = info['newly_opened'] * cfg.get('safe_scale', 1.)
                if info['steps'] == 1:
                    gain *= cfg.get('first_reward_scale', 1.)
                if info['won']:
                    gain += cfg.get('win_bonus', 100.)
            self.replay.add(state, action, gain, following, done)
            state = following
            reward += gain
            self.steps += 1
            lifetime['steps'] += 1
            if self.replay.size >= max(cfg['batch'], cfg['warmup']) and self.steps % cfg['train_every'] == 0:
                transform = int(aug_rng.integers(8 if env.height == env.width else 4)) if aug_rng is not None else 0
                loss += optimize(self.net, self.target, self.optimizer, self.replay, cfg['batch'], rng,
                                 cfg['gamma'], env.mine_count, transform, all_flips=cfg.get('augment_all_flips', False),
                                 n_steps=cfg.get('n_step_return', 1), bootstrap_policies=self.bootstrap_policies,
                                 prediction_policy=self.prediction_policy, safety_head=self.safety_head,
                                 safety_weight=self.safety_weight)
                if self.ema_online is not None:
                    with torch.no_grad():
                        for name, parameter in self.net.named_parameters():
                            self.ema_online[name].lerp_(parameter, 1 - cfg['ema_eval_decay'])
                if cfg.get('target_tau') is not None:
                    with torch.no_grad():
                        for target, online in zip(self.target.parameters(), self.net.parameters(), strict=True):
                            target.lerp_(online, cfg['target_tau'])
                updates += 1
                self.optimizer_updates += 1
            if cfg.get('target_tau') is None and self.steps % cfg['target_every'] == 0:
                self.target.load_state_dict(self.net.state_dict())
            if on_step is not None:
                on_step()
        return reward, loss, updates, epsilon, env.done


@torch.no_grad()
def evaluate(stage, net, count, batch_size, seed_base, stop, *, on_loss=None, on_scored_loss=None):
    start = monotonic()
    env = make_env(stage)
    first = (env.height // 2) * env.width + env.width // 2
    environments = [make_env(stage) for _ in range(min(count, batch_size))]
    records = []
    for offset in range(0, count, batch_size):
        boards = []
        for index, game in enumerate(environments[:count - offset]):
            seed = seed_base + offset + index
            game.reset(seed=seed)
            board, reward, _, _ = game.step(first)
            rng = np.random.default_rng(np.random.SeedSequence([seed, 123]))
            row = dict(seed=seed, first_click=first, first_opened=game.opened, reward=reward,
                       loss_phase='', loss_pattern='')
            if game.done:
                finish_record(records, row, game)
            else:
                boards.append((game, rng, board, row))
        while boards:
            stop()
            scores = None
            if net is None:
                actions = [int(rng.choice(np.flatnonzero(game.action_mask()))) for game, rng, _, _ in boards]
            else:
                batch = torch.from_numpy(np.stack([board for _, _, board, _ in boards]))
                mask = batch.flatten(1) == HIDDEN
                scores = net(batch, env.mine_count).masked_fill(~mask, -torch.inf)
                actions = scores.argmax(1).tolist()
            remaining = []
            for i, ((game, rng, board, row), action) in enumerate(zip(boards, actions, strict=True)):
                after, reward, _, _ = game.step(action)
                row['reward'] += reward
                if not game.done:
                    remaining.append((game, rng, after, row))
                    continue
                elif not game.won:
                    if on_loss is not None:
                        on_loss(row['seed'], board, action, game.mine_count)
                    if on_scored_loss is not None and scores is not None:
                        on_scored_loss(row['seed'], board, action, game.mine_count, scores[i].cpu().numpy())
                    progress = (game.opened - row['first_opened']) / (game.safe_cells - row['first_opened'])
                    row['loss_phase'] = ('early' if progress < 1 / 3 else 'middle' if progress < 2 / 3 else 'late')
                    rim = board.ravel()[list(game.adjacent[action])]
                    row['loss_pattern'] = ('isolated' if not (rim >= 0).any() else f'frontier_{int(rim.max())}')
                finish_record(records, row, game)
            boards = remaining
    records.sort(key=lambda row: row['seed'])
    return records, summarize(records, env.safe_cells, monotonic() - start)


def finish_record(records, row, env):
    row.update(won=int(env.won), opened=env.opened, actions=env.steps,
               extra_opened=env.opened - row['first_opened'], opened_ratio=env.opened / env.safe_cells,
               extra_ratio=(env.opened - row['first_opened']) / env.safe_cells)
    records.append(row)


def summarize(rows, safe_cells, elapsed):
    n = len(rows)
    wins = sum(row['won'] for row in rows)
    rate = wins / n
    z = 1.959963984540054
    scale = 1 + z * z / n
    center = (rate + z * z / (2 * n)) / scale
    radius = z * sqrt(rate * (1 - rate) / n + z * z / (4 * n * n)) / scale
    means = {key: sum(row[key] for row in rows) / n for key in
             ('opened', 'first_opened', 'extra_opened', 'opened_ratio', 'extra_ratio', 'actions', 'reward')}
    failures = {phase: sum(row['loss_phase'] == phase for row in rows) for phase in ('early', 'middle', 'late')}
    patterns = {}
    for row in rows:
        pattern = row['loss_pattern']
        if pattern:
            patterns[pattern] = patterns.get(pattern, 0) + 1
    return dict(games=n, wins=wins, win_rate=rate, win_ci=[max(0., center - radius), min(1., center + radius)],
                safe_cells=safe_cells, seconds=elapsed, losses_by_phase=failures, failure_patterns=patterns, **means)


def compare(candidate, reference, config):
    if len(candidate) != len(reference):
        raise ValueError('Paired evaluation lengths differ.')
    pairs = list(zip(candidate, reference, strict=True))
    if any(a['seed'] != b['seed'] or a['first_click'] != b['first_click'] for a, b in pairs):
        raise ValueError('Paired evaluation needs identical boards and first clicks.')
    changes = [a['won'] - b['won'] for a, b in pairs]
    gains, losses = changes.count(1), changes.count(-1)
    n = gains + losses
    # Exact two-sided McNemar binomial test, including the zero-discordance case.
    p = min(1., (2 * sum(comb(n, k) for k in range(min(gains, losses) + 1))) / (2 ** n))
    win_gain = (gains - losses) / len(pairs)
    extra = np.array([a['extra_ratio'] - b['extra_ratio'] for a, b in pairs])
    progress_gain = float(extra.mean())
    alpha = config['paired_alpha']
    half = NormalDist().inv_cdf(1 - alpha / 2) * float(extra.std(ddof=1)) / sqrt(len(extra)) if len(extra) > 1 else 0.
    better = (win_gain > 0 and p < alpha) or (
        0 <= win_gain <= config['win_tie_margin'] and p >= alpha and
        progress_gain >= config['min_post_gain'] and progress_gain > half)
    return dict(win_delta=win_gain, wins_gained=gains, wins_lost=losses, win_p=p,
                extra_ratio_delta=progress_gain, extra_delta_ci=[progress_gain - half, progress_gain + half],
                improved=better)
