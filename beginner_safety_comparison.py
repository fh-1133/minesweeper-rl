"""Compare beginner Q continuation and risk calibration from matched self-play."""
from datetime import datetime, timedelta, timezone
from copy import deepcopy
import hashlib
from time import monotonic

from symmetry_experiment import RUN
import numpy as np
import torch
from torch.nn import functional as F

from env import HIDDEN, HIT, MINES, SIZE
from model import PublicRiskMap, Replay, WinProbabilityHead, dihedral_indices, load_model, make_risk_residual, optimize
from research_files import Files, read_json, timestamp
from research_learning import Trainer, compare, evaluate, make_env, summarize
from research_runtime import ROOT, set_process_priority, training_lock


SOURCE = RUN / 'outcome_safety_matched/20261202-105110-outcome/risk_ranking'
ARMS = ('origin', 'control', 'risk_calibrated')


def explore_action(candidates, legal, top_k, rate, rng):
    if rng.random() < rate:
        return candidates[int(rng.integers(min(top_k, legal)))]
    return candidates[0]


def play_late_fork(env, state, action, policy, rng, replay, outcomes, budget, cfg, check):
    branch = env.fork()
    start = replay.size
    top_k = cfg.get('exploration_top_k', 4)
    for offset in range(budget):
        check()
        next_state, reward, done, _ = branch.step(action)
        replay.add(state, action, reward, next_state, done)
        if done:
            outcomes[start:replay.size] = int(branch.won)
            return replay.size - start, True
        if offset + 1 == budget:
            break
        state = next_state
        observed = torch.from_numpy(state[None])
        legal = observed.flatten(1) == HIDDEN
        scores = policy(observed, branch.mine_count).masked_fill(~legal, -torch.inf)
        candidates = scores.topk(top_k, dim=1).indices[0].tolist()
        action = explore_action(candidates, int(legal.sum()), top_k, cfg['exploration'], rng)
    return replay.size - start, False


@torch.no_grad()
def collect(policy, cfg, batch_size, check, progress):
    example = make_env(1)
    replay = Replay(cfg['environment_steps'], example.shape)
    first = example.height // 2 * example.width + example.width // 2
    games = []
    seed = cfg['train_seed']
    limit = cfg['environment_steps']
    exploration_top_k = cfg.get('exploration_top_k', 4)
    probe_rate = cfg.get('probe_rate', 0.)
    probe_top_k = cfg.get('probe_top_k', 8)
    probe_start = cfg.get('probe_start', 0.)
    probe_alternatives = cfg.get('probe_alternatives', 1)
    probe_rng = np.random.default_rng([seed, 311]) if probe_rate else None
    fork_rate = cfg.get('late_fork_rate', 0.)
    fork_rng = np.random.default_rng([seed, 613]) if fork_rate else None
    top_k = max(exploration_top_k, probe_top_k) if probe_rate else exploration_top_k
    if fork_rate:
        top_k = max(top_k, 4)
    probes = 0
    pairs = []
    branches = []
    fork_steps = complete_fork_steps = 0
    outcomes = np.full(limit, -1, dtype=np.int8)
    indices = {}
    while replay.size < limit:
        check()
        active = []
        fork_considered = set()
        for _ in range(min(batch_size, limit - replay.size)):
            env = make_env(1)
            state = env.reset(seed=seed)
            following, reward, done, _ = env.step(first)
            index = replay.size
            replay.add(state, first, reward, following, done)
            if done:
                games.append(dict(seed=seed, won=int(env.won), steps=env.steps))
                outcomes[index] = int(env.won)
            else:
                indices[seed] = [index]
                active.append((env, seed, following, np.random.default_rng([seed, 21])))
            seed += 1
        while active and replay.size < limit:
            check()
            count = min(limit - replay.size, len(active))
            probe_slots = limit - replay.size - count
            observed = torch.from_numpy(np.stack([item[2] for item in active[:count]]))
            hidden = observed.flatten(1) == HIDDEN
            scores = policy(observed, example.mine_count).masked_fill(~hidden, -torch.inf)
            top = scores.topk(top_k, dim=1).indices.tolist()
            legal_counts = hidden.sum(1).tolist()
            remaining = active[count:]
            for (env, board_seed, state, rng), candidates, legal in zip(active[:count], top, legal_counts, strict=True):
                action = explore_action(candidates, legal, exploration_top_k, cfg['exploration'], rng)
                other_clicks = []
                if (probe_rng is not None and probe_slots and legal > 1
                        and env.opened >= probe_start * env.safe_cells
                        and (not probe_start or action in candidates[:probe_top_k])
                        and probe_rng.random() < probe_rate):
                    alternatives = [cell for cell in candidates[:min(probe_top_k, legal)] if cell != action]
                    count_alternates = min(probe_alternatives, probe_slots, len(alternatives))
                    if count_alternates == 1:
                        chosen = [alternatives[int(probe_rng.integers(len(alternatives)))]]
                    else:
                        chosen = probe_rng.choice(alternatives, count_alternates, replace=False).tolist()
                    for alternate in chosen:
                        other_state, other_reward, other_done, _ = env.probe(alternate)
                        other_clicks.append((replay.size, other_state.flat[alternate] == HIT))
                        replay.add(state, alternate, other_reward, other_state, other_done)
                    probe_slots -= count_alternates
                    probes += count_alternates
                fork_index = None
                if (fork_rng is not None and probe_slots and legal > 1 and board_seed not in fork_considered
                        and action in candidates[:4] and env.opened >= cfg['late_fork_start'] * env.safe_cells):
                    fork_considered.add(board_seed)
                    if fork_rng.random() < fork_rate:
                        alternatives = [cell for cell in candidates[:min(4, legal)] if cell != action]
                        alternate = alternatives[int(fork_rng.integers(len(alternatives)))]
                        fork_index = replay.size
                        used, complete = play_late_fork(env, state, alternate, policy, deepcopy(rng), replay, outcomes,
                                                       probe_slots, cfg, check)
                        probe_slots -= used
                        fork_steps += used
                        complete_fork_steps += used if complete else 0
                next_state, reward, done, _ = env.step(action)
                main_index = replay.size
                replay.add(state, action, reward, next_state, done)
                indices[board_seed].append(main_index)
                if fork_index is not None:
                    branches.append((main_index, fork_index))
                if other_clicks:
                    clicks = [(main_index, next_state.flat[action] == HIT), *other_clicks]
                    pairs.extend((safe, mine) for safe, hit in clicks if not hit
                                 for mine, other_hit in clicks if other_hit)
                if done:
                    games.append(dict(seed=board_seed, won=int(env.won), steps=env.steps))
                    outcomes[indices.pop(board_seed)] = int(env.won)
                else:
                    remaining.append((env, board_seed, next_state, rng))
            active = remaining
        indices.clear()
        progress(replay.size, len(games), sum(row['won'] for row in games))
    snapshot = replay.snapshot()
    snapshot['episode_outcomes'] = torch.from_numpy(outcomes)
    if probe_rate:
        snapshot.update(probes=probes, probe_start=probe_start,
                        same_board_pairs=torch.tensor(pairs, dtype=torch.long).reshape(-1, 2))
    if fork_rate:
        ordered = [(a, b) if outcomes[a] == 1 else (b, a) for a, b in branches
                   if {int(outcomes[a]), int(outcomes[b])} == {0, 1}]
        snapshot.update(late_win_pairs=torch.tensor(ordered, dtype=torch.long).reshape(-1, 2),
                        late_forks=len(branches), fork_steps=fork_steps, complete_fork_steps=complete_fork_steps)
    return snapshot, games


def train_control(source, replay, cfg, check, progress):
    settings = cfg['settings']
    trainer = Trainer(1, settings, cfg['optimizer_seed'], source, transfer=True)
    trainer.replay.restore(replay)
    rng = np.random.default_rng(cfg['optimizer_seed'])
    for update in range(1, cfg['optimizer_updates'] + 1):
        check()
        loss = optimize(trainer.net, trainer.target, trainer.optimizer, trainer.replay, settings['batch'], rng,
                        settings['gamma'], trainer.env.mine_count)
        if update % (settings['target_every'] // settings['train_every']) == 0:
            trainer.target.load_state_dict(trainer.net.state_dict())
        if update % 100 == 0:
            progress(update, loss)
    trainer.steps = cfg['environment_steps']
    trainer.optimizer_updates = update
    return trainer.snapshot()


def risk_views(boards, clicked, pooled):
    if not pooled:
        return boards, clicked
    forward, inverse = dihedral_indices(SIZE, SIZE, boards.device)
    return boards.flatten(1)[:, forward].reshape(-1, SIZE, SIZE), inverse[:, clicked].T.reshape(-1)


def risk_training_features(net, states, actions, pooled, check):
    fixed = []
    for boards, clicked in zip(states.split(64), actions.split(64), strict=True):
        check()
        n = len(clicked)
        boards, clicked = risk_views(boards, clicked, pooled)
        _, features = net.q_map(boards, MINES, with_features=True)
        selected = features.flatten(2)[torch.arange(len(clicked)), :, clicked]
        fixed.append(selected.reshape(n, 8, -1) if pooled else selected)
    return torch.cat(fixed)


def win_features(net, head, states, actions, pooled, check):
    local, context = [], []
    for boards, clicked in zip(states.split(64), actions.split(64), strict=True):
        check()
        n = len(clicked)
        boards, clicked = risk_views(boards, clicked, pooled)
        _, features = net.q_map(boards, MINES, with_features=True)
        selected = features.flatten(2)[torch.arange(len(boards)), :, clicked]
        whole = head.context_input(features, boards, MINES)
        local.append(selected.reshape(n, 8, -1) if pooled else selected)
        context.append(whole.reshape(n, 8, -1) if pooled else whole)
    return torch.cat(local), torch.cat(context)


def public_click_logits(public, boards, actions, pooled, clue_head=None):
    n = len(boards)
    boards, actions = risk_views(boards, actions, pooled)
    if clue_head is None:
        scores = public(boards).flatten(1)
        clues = None
    else:
        features = public.encode(boards)
        scores = public.output(features).flatten(1)
        by_cell = clue_head(features).flatten(2).transpose(1, 2)
        clues = by_cell[torch.arange(len(actions)), actions]
        if pooled:
            clues = clues.reshape(n, 8, -1)
    picked = scores.gather(1, actions[:, None]).squeeze(-1)
    return (picked.reshape(n, 8) if pooled else picked), clues


def risk_training_loss(logits, hits, weight, rank, focal, sample_weight, *, pairs=0, pair_rank=0.):
    if logits.ndim == 2:
        # The deployed policy averages the probabilities from the eight views.
        logits = torch.logsumexp(F.logsigmoid(logits), dim=1) - torch.logsumexp(F.logsigmoid(-logits), dim=1)
    if not (rank or focal or sample_weight is not None or pair_rank):
        return F.binary_cross_entropy_with_logits(logits, hits, pos_weight=weight)
    items = F.binary_cross_entropy_with_logits(logits, hits, pos_weight=weight, reduction='none')
    if focal:
        items = items * torch.sigmoid(logits * (1. - 2. * hits)).pow(focal)
    if sample_weight is not None:
        items = items * (sample_weight / sample_weight.mean())
    loss = items.mean()
    if rank:
        safe, mine = logits[hits == 0], logits[hits == 1]
        if safe.numel() and mine.numel():
            loss = loss + rank * F.softplus(safe[:, None] - mine[None, :]).mean()
    if pairs and pair_rank:
        safe, mine = logits[:2 * pairs].reshape(-1, 2).unbind(1)
        loss = loss + pair_rank * F.softplus(safe - mine).mean()
    return loss


def train_risk(source, policy, replay, cfg, check, progress, *, save_partial=None):
    member = policy.members[0]
    feature = member.feature_net
    states, actions, _, following, _ = replay['arrays']
    revealed = following.flatten(1).gather(1, actions[:, None]).squeeze(1)
    hits = (revealed == HIT).float()
    rank = cfg.get('risk_rank_weight', 0.)
    pair_rank = cfg.get('probe_rank', 0.)
    paired_clicks = replay.get('same_board_pairs')
    batch = cfg['settings']['batch']
    pair_count = min(batch // 2, cfg.get('probe_pairs_per_batch', 0),
                     len(paired_clicks) if paired_clicks is not None else 0)
    if pair_count:
        paired_clicks = paired_clicks.numpy()
    focal = cfg.get('risk_focal_gamma', 0.)
    late = cfg.get('risk_late_weight', 0.)
    win_weight = cfg.get('risk_win_weight', 0.)
    if late or win_weight:
        progress_ratio = states.ge(0).flatten(1).sum(1) / (SIZE * SIZE - MINES)
    sample_weights = None
    if late:
        sample_weights = 1. + late * progress_ratio.pow(3)
    pooled = cfg.get('risk_dihedral_loss', False)
    residual = getattr(member, 'risk_residual', None)
    public = getattr(member, 'public_risk', None)
    with torch.no_grad():
        features = risk_training_features(feature, states, actions, pooled, check)
        head = member.safety_head
        original = F.linear(features, head.weight.flatten(1), head.bias).squeeze(-1)
        if residual is not None:
            original = original + residual(features).squeeze(-1)
        if public is not None:
            previous_logits = []
            for boards, clicked in zip(states.split(64), actions.split(64), strict=True):
                check()
                previous_logits.append(public_click_logits(public, boards, clicked, pooled)[0])
            original = original + torch.cat(previous_logits)
    clue_weight = cfg.get('risk_clue_aux', 0.)
    clue_head = None
    win_head = None
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(cfg['optimizer_seed'])
        if cfg.get('risk_residual_width') and residual is None:
            residual = make_risk_residual(head.in_channels, cfg['risk_residual_width'])
        if cfg.get('risk_public_width') and public is None:
            public = PublicRiskMap(cfg['risk_public_width'])
        if clue_weight:
            clue_head = torch.nn.Conv2d(public.output.in_channels, HIT, 1)
            if 'clue_training' in source['outcome_risk_policy']:
                clue_head.load_state_dict(source['outcome_risk_policy']['clue_training'])
        if win_weight:
            win_head = policy.win_head
            if win_head is None:
                win_head = WinProbabilityHead()
                torch.nn.init.zeros_(win_head.output.weight)
                torch.nn.init.zeros_(win_head.output.bias)

    if win_head is not None:
        win_start = cfg['risk_win_late_start']
        episode_outcomes = replay['episode_outcomes']
        win_labels = episode_outcomes.clamp_min(0).float()
        win_weights = ((progress_ratio - win_start) / (1. - win_start)).clamp(0., 1.)
        win_weights = win_weights * episode_outcomes.ge(0)
        if not win_weights.any():
            raise ValueError('The win head needs outcomes from completed self-play.')
        with torch.no_grad():
            win_local, win_context = win_features(member.value_net, win_head, states, actions, pooled, check)
        win_pairs = replay.get('late_win_pairs')
        win_pair_count = min(cfg.get('risk_win_pairs_per_batch', 0), len(win_pairs) if win_pairs is not None else 0)
        win_pair_rng = np.random.default_rng([cfg['optimizer_seed'], 613])
        win_pair_weight = cfg.get('risk_win_pair_weight', 0.)

    lr = cfg['settings']['lr'] * cfg.get('risk_lr_factor', 1.)
    optimizers = []
    for spec_key, prefix, module in (('head', 'risk', head), ('residual', 'risk_residual', residual),
                                     ('public_map', 'risk_public', public), ('clue_training', 'risk_clue', clue_head),
                                     ('win_probability_policy', 'risk_win', win_head)):
        if module is None:
            continue
        module.requires_grad_(True)
        optimizer = torch.optim.Adam(module.parameters(), lr=lr)
        optimizer_key = f'{prefix}_optimizer'
        updates_key = f'{prefix}_total_updates'
        prior = 0
        if cfg.get('resume_risk_optimizer') and optimizer_key in source:
            optimizer.load_state_dict(deepcopy(source[optimizer_key]))
            for group in optimizer.param_groups:
                group['lr'] = lr
            prior = source.get(updates_key, source.get('risk_updates', 0) if prefix == 'risk' else 0)
        optimizers.append((spec_key, module, optimizer, optimizer_key, updates_key, prior))
    rng = np.random.default_rng(cfg['optimizer_seed'])
    weight = torch.tensor(cfg.get('risk_positive_weight', 4.))
    if int(hits.sum()) == 0:
        raise ValueError('Risk calibration needs clicked-mine outcomes as well as safe clicks.')
    def snapshot(updates):
        spec = dict(source['outcome_risk_policy'])
        if cfg.get('risk_symmetry_weight'):
            spec['symmetry_penalty'] = dict(weight=cfg['risk_symmetry_weight'], late_start=cfg['risk_symmetry_late_start'])
        result = dict(source, outcome_risk_policy=spec, risk_updates=updates,
                      risk_environment_steps=replay.get('fresh_steps', len(features)))
        for spec_key, module, optimizer, optimizer_key, updates_key, prior in optimizers:
            if spec_key == 'win_probability_policy':
                result[spec_key] = dict(head=module.state_dict(), weight=win_weight, late_start=win_start)
                if rerank := cfg.get('risk_win_rerank'):
                    result[spec_key]['rerank'] = rerank
            else:
                spec[spec_key] = module.state_dict()
            result[optimizer_key] = optimizer.state_dict()
            result[updates_key] = prior + updates
        return result

    completed = 0
    try:
        for update in range(1, cfg['optimizer_updates'] + 1):
            check()
            idx = rng.choice(len(features), batch, replace=False)
            if pair_count:
                selected = paired_clicks[rng.choice(len(paired_clicks), pair_count, replace=False)].ravel()
                idx = np.concatenate((selected, idx[~np.isin(idx, selected)][:batch - len(selected)]))
            sampled = features[idx]
            score = F.linear(sampled, head.weight.flatten(1), head.bias).squeeze(-1)
            if residual is not None:
                score = score + residual(sampled).squeeze(-1)
            clues = None
            if public is not None:
                adapted, clues = public_click_logits(public, states[idx], actions[idx], pooled, clue_head)
                score = score + adapted
            loss = risk_training_loss(score, hits[idx], weight, rank, focal,
                                      sample_weights[idx] if sample_weights is not None else None,
                                      pairs=pair_count, pair_rank=pair_rank)
            loss = loss + cfg['risk_anchor'] * F.mse_loss(score, original[idx])
            if clues is not None:
                safe = hits[idx] == 0
                if safe.any():
                    targets = revealed[idx][safe].long()
                    if pooled:
                        targets = targets.repeat_interleave(8)
                    loss = loss + clue_weight * F.cross_entropy(clues[safe].reshape(-1, HIT), targets)
                else:
                    loss = loss + 0. * clues.sum()
            if win_head is not None:
                logits = win_head(win_local[idx], win_context[idx])
                labels = win_labels[idx]
                if pooled:
                    labels = labels[:, None].expand_as(logits)
                errors = F.binary_cross_entropy_with_logits(logits, labels, reduction='none')
                if pooled:
                    errors = errors.mean(1)
                weights = win_weights[idx]
                loss = loss + (errors * weights).sum() / weights.sum().clamp_min(1e-6)
                if win_pair_count:
                    selected_pairs = win_pairs[win_pair_rng.choice(len(win_pairs), win_pair_count, replace=False)]
                    paired_logits = win_head(win_local[selected_pairs], win_context[selected_pairs])
                    pair_targets = torch.zeros_like(paired_logits)
                    pair_targets[:, 0] = 1.
                    loss = loss + .25 * F.binary_cross_entropy_with_logits(paired_logits, pair_targets)
                    loss = loss + win_pair_weight * F.softplus(paired_logits[:, 1] - paired_logits[:, 0]).mean()
            for _, _, optimizer, _, _, _ in optimizers:
                optimizer.zero_grad(set_to_none=True)
            loss.backward()
            for _, _, optimizer, _, _, _ in optimizers:
                optimizer.step()
            completed = update
            if update % 100 == 0:
                progress(update, loss.item())
    except Exception:
        if completed and save_partial is not None:
            save_partial(snapshot(completed))
        raise
    return snapshot(completed), int(hits.sum())


def safe_move_rank(board, action, scores, safe):
    legal = np.flatnonzero(board.ravel() == HIDDEN)
    ordered = legal[np.argsort(-scores[legal], kind='stable')]
    safe = set(safe) - {action}
    best = next(((rank, scores[cell]) for rank, cell in enumerate(ordered, 1) if cell in safe), None)
    if best is None:
        return 0, None
    rank, score = best
    return rank, float(scores[action] - score)


def evaluate_arm(files, prefix, path, arm, cfg, batch_size, check, progress):
    from minesweeper_analysis import infer

    # Audit is isolated from collection, training and action selection.
    missed = {}

    def audit(seed, board, action, mines, scores):
        missed[seed] = safe_move_rank(board, action, scores, infer(board, mines).safe)

    def attach_ranks(records):
        for row in records:
            rank, gap = missed.get(row['seed'], (0, None))
            row.update(missed_safe_loss=int(rank > 0), best_safe_rank=rank or None, best_safe_score_gap=gap)

    model = load_model(path / f'{arm}.pt')
    rows = []
    started = monotonic()
    block = batch_size * 20
    try:
        for offset in range(0, cfg['eval_games'], block):
            progress(arm, offset)
            chunk, _ = evaluate(1, model, min(block, cfg['eval_games'] - offset), batch_size,
                                cfg['eval_seed'] + offset, check, on_scored_loss=audit)
            rows.extend(chunk)
    except Exception:
        if rows and cfg.get('preserve_partial'):
            attach_ranks(rows)
            files.csv(f'{prefix}/{arm}_partial_boards.csv', rows)
        raise
    attach_ranks(rows)
    metrics = summarize(rows, make_env(1).safe_cells, monotonic() - started)
    missed_rows = [row for row in rows if row['missed_safe_loss']]
    metrics['missed_safe_losses'] = len(missed_rows)
    metrics['safe_rank_audit'] = {
        label: dict(total=len(group), in_top_4=sum(row['best_safe_rank'] <= 4 for row in group),
                    in_top_8=sum(row['best_safe_rank'] <= 8 for row in group),
                    top_8_gap_le_1=sum(row['best_safe_rank'] <= 8 and row['best_safe_score_gap'] <= 1. for row in group))
        for label, group in (
            ('all', missed_rows),
            ('after_80_percent', [row for row in missed_rows if row['opened_ratio'] >= .80]),
            ('after_90_percent', [row for row in missed_rows if row['opened_ratio'] >= .90]),
        )
    }
    files.csv(f'{prefix}/{arm}_boards.csv', rows)
    files.json(f'{prefix}/{arm}_metrics.json', metrics)
    return rows, metrics


def write_results(files, prefix, plan, cfg, training, evaluations):
    rows = []
    for arm, (_, m) in evaluations.items():
        rows.append({key: m[key] for key in ('wins', 'games', 'win_rate', 'opened_ratio', 'extra_ratio',
                                             'missed_safe_losses')} | dict(arm=arm))
    pairs = {name: compare(evaluations['risk_calibrated'][0], evaluations[name][0], cfg) for name in ('origin', 'control')}
    target_met = evaluations['risk_calibrated'][1]['win_rate'] >= cfg['win_target']
    files.csv(f'{prefix}/comparison.csv', rows)
    files.json(f'{prefix}/summary.json', dict(plan=plan, config=cfg, training=training, results=rows, paired=pairs,
                                             target_met=target_met))
    lines = ['# 초급 독립 평가 승률 90% 연구 · 자기 플레이 위험 점수 보정', '',
             '독립 5,000판에서 82.28%를 기록한 초급 정책을 원본으로 삼았습니다. '
             '두 학습 모델은 같은 자기 플레이 12,000스텝과 3,000회 업데이트를 사용했습니다. '
             '대조군은 Double DQN으로 Q값을 갱신했습니다. 후보는 원본 Q망과 위험 특징 추출기를 고정하고 '
             '실제로 누른 칸의 안전 또는 지뢰 결과로 위험 점수만 보정했습니다. 두 정책 모두 8방향 평균을 유지했습니다.',
             '새 평가 5,000판의 패배를 종료 후 공개판으로 진단했습니다. 안전 대안 진단은 학습과 플레이에서 분리했습니다.', '',
             '| 모델 | 승리 | 승률 | 전체 안전 칸 공개율 | 첫 클릭 후 추가 공개율 | 안전 대안이 있던 패배 |',
             '|---|---|---:|---:|---:|---:|']
    for row, label in zip(rows, ('82.28% 원본', 'DQN 대조군', '자기 플레이 위험 점수 보정'), strict=True):
        lines.append(f'| {label} | {row["wins"]:,}/{row["games"]:,} | {row["win_rate"]:.2%} | '
                     f'{row["opened_ratio"]:.2%} | {row["extra_ratio"]:.2%} | {row["missed_safe_losses"]:,} |')
    base = pairs['origin']
    lines.extend(['', f'후보의 원본 대비 승률 차이는 {base["win_delta"] * 100:+.2f}%p '
                      f'(짝비교 p={base["win_p"]:.4g})입니다. 목표 90% 달성 여부는 '
                      f'{"달성" if target_met else "미달"}입니다.', ''])
    files.write(f'{prefix}/report.md', '\n'.join(lines).encode('utf-8'))


def main():
    config = read_json(ROOT / 'research_round3_config.json')
    files = Files(RUN, config['limits'])
    prefix = datetime.now(timezone.utc).astimezone().strftime('beginner_90_matched/%Y%m%d-%H%M%S')
    path = RUN / prefix
    path.mkdir(parents=True, exist_ok=False)
    print(f'Study directory: {path}', flush=True)
    files.space(75_000_000)
    set_process_priority('below_normal')
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    deployment = read_json(SOURCE / 'deployment.json')
    if (deployment['stage'], deployment['confirmed'], deployment['win_rate']) != (1, True, .8228):
        raise ValueError('The origin must be the confirmed 82.28% beginner policy.')
    model = SOURCE / deployment['model']
    raw = model.read_bytes()
    plan = dict(stage=1, source=model.relative_to(RUN).as_posix(), checkpoint_sha256=hashlib.sha256(raw).hexdigest())
    files.write(f'{prefix}/origin.pt', raw)
    del raw
    files.json(f'{prefix}/plan.json', plan)
    files.json(f'{prefix}/status.json', dict(phase='starting', updated_at=timestamp()))
    cfg = dict(environment_steps=12000, optimizer_updates=3000, train_seed=126_500_000, eval_seed=127_000_000,
               eval_games=5000, optimizer_seed=67, exploration=.08, risk_anchor=.1, win_target=.90,
               paired_alpha=config['paired_alpha'], win_tie_margin=config['win_tie_margin'],
               min_post_gain=config['min_post_gain'], settings=dict(config['base'], contextual=True, lr=.00004,
                                                                  dihedral_policy=True, outcome_risk_policy=True))
    try:
        with training_lock():
            end = datetime.now(timezone.utc) + timedelta(minutes=90)
            cfg['deadline'] = end.isoformat()

            def status(phase, **data):
                files.json(f'{prefix}/status.json', dict(phase=phase, updated_at=timestamp(), **data))

            def check():
                if datetime.now(timezone.utc) >= end:
                    raise RuntimeError('The separate study reached its time limit.')

            source = files.load(path / 'origin.pt')
            policy = load_model(path / 'origin.pt').requires_grad_(False)
            status('self_play', steps=0, target_steps=cfg['environment_steps'])
            replay, games = collect(policy, cfg, config['eval_batch'], check, lambda n, g, w:
                                    status('self_play', steps=n, target_steps=cfg['environment_steps'], games=g, wins=w))
            replay['pos'] = replay['size'] % cfg['settings']['buffer']
            files.weights(f'{prefix}/self_play_replay.pt', replay, 3_000_000)
            files.csv(f'{prefix}/self_play_games.csv', games)
            outputs = {}
            for arm in ('control', 'risk_calibrated'):
                status('train', arm=arm, updates=0, target_updates=cfg['optimizer_updates'])

                def progress(n, loss):
                    status('train', arm=arm, updates=n, target_updates=cfg['optimizer_updates'], loss=loss)

                if arm == 'control':
                    outputs[arm] = train_control(source, replay, cfg, check, progress)
                else:
                    outputs[arm], hits = train_risk(source, policy, replay, cfg, check, progress)
                files.weights(f'{prefix}/{arm}.pt', outputs[arm], 5_000_000)
            if (outputs['control']['steps'], outputs['control']['optimizer_updates'],
                    outputs['risk_calibrated']['risk_environment_steps'], outputs['risk_calibrated']['risk_updates']) != (
                    cfg['environment_steps'], cfg['optimizer_updates'], cfg['environment_steps'], cfg['optimizer_updates']):
                raise ValueError('The two policies must have the same budget.')
            training = dict(steps=replay['size'], updates=cfg['optimizer_updates'], games=len(games),
                            wins=sum(game['won'] for game in games), clicked_mines=hits)
            files.json(f'{prefix}/training.json', training)
            del outputs, source, policy, replay
            results = {arm: evaluate_arm(files, prefix, path, arm, cfg, config['eval_batch'], check,
                                         lambda name, n: status('evaluate', arm=name, evaluated=n,
                                                                target_games=cfg['eval_games'])) for arm in ARMS}
            write_results(files, prefix, plan, cfg, training, results)
    except BaseException as error:
        files.json(f'{prefix}/status.json', dict(phase='error', detail=str(error), updated_at=timestamp()))
        raise
    files.json(f'{prefix}/status.json', dict(phase='completed', updated_at=timestamp()))


if __name__ == '__main__':
    main()
