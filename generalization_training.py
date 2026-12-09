"""Matched CPU-time calibration across four environment schedules."""

from collections import Counter, defaultdict, deque
from copy import deepcopy
from time import monotonic, process_time

import numpy as np
import torch
from torch.nn import functional as F

from beginner_safety_comparison import explore_action, risk_training_loss
from env import HIDDEN, HIT, MinesweeperEnv
from generalization_eval import assess, center
from generalization_study import RUN, SOURCE, compact
from model import load_model
from research_files import read_json
from research_learning import compare


ARMS = ('control', 'direct', 'curriculum', 'mixed')


class BudgetSpent(Exception):
    pass


def choose_board(arm, level, curriculum, rng, fraction):
    if arm == 'control':
        return (9, 9, 10)
    if arm == 'direct':
        return (16, 16, 40)
    if arm == 'curriculum':
        return tuple(curriculum[level]['board'])
    if rng.random() < .40 - .20 * fraction:
        return (9, 9, 10)
    size = int(rng.integers(9, 17))
    return (size, size, int(round(size * size * rng.uniform(.12, .16))))


@torch.no_grad()
def rollouts(policy, arm, level, cfg, rng, first_seed, clock_ratio, cap):
    states = defaultdict(list)
    started, completed = Counter(), Counter()
    total_steps = wins = 0
    work = []
    for index in range(cfg['train_environments_per_round']):
        if cap():
            break
        spec = choose_board(arm, level, cfg['curriculum'], rng, clock_ratio)
        h, w, mines = spec
        env = MinesweeperEnv(height=h, width=w, mines=mines)
        seed = first_seed + index
        board = env.reset(seed=seed)
        first = center(env)
        following, reward, done, _ = env.step(first)
        states[spec].append((board, first, following, reward))
        total_steps += 1
        started[spec] += 1
        if done:
            completed[spec] += 1
            wins += env.won
        else:
            work.append((spec, env, following))
    while work and total_steps < cfg['train_transition_steps']:
        if cap():
            break
        groups = defaultdict(list)
        for spec, env, board in work:
            groups[spec].append((env, board))
        work = []
        for spec, options in groups.items():
            room = cfg['train_transition_steps'] - total_steps
            if not room or cap():
                break
            options = options[:room]
            stack = torch.from_numpy(np.stack([board for _, board in options]))
            hidden = stack.flatten(1) == HIDDEN
            scores = policy(stack, spec[-1]).masked_fill(~hidden, -torch.inf)
            top = scores.topk(4, dim=1).indices.tolist()
            for (env, board), candidates, legal in zip(options, top, hidden.sum(1).tolist(), strict=True):
                action = explore_action(candidates, legal, 4, cfg['training_exploration'], rng)
                following, reward, done, _ = env.step(action)
                total_steps += 1
                states[spec].append((board, action, following, reward))
                if done:
                    completed[spec] += 1
                    wins += env.won
                else:
                    work.append((spec, env, following))
    return states, total_steps, started, completed, wins


@torch.no_grad()
def cache_batch(transitions, spec, member, cap):
    boards, actions, following, rewards = zip(*transitions, strict=True)
    boards = torch.from_numpy(np.stack(boards))
    following = torch.from_numpy(np.stack(following))
    actions = torch.tensor(actions, dtype=torch.long)
    hits = (following.flatten(1).gather(1, actions[:, None]).squeeze(1) == HIT).float()
    progress = boards.ge(0).flatten(1).sum(1).float() / (spec[0] * spec[1] - spec[-1])
    features, priors = [], []
    for chunk, clicked in zip(boards.split(64), actions.split(64), strict=True):
        cap()
        _, local = member.feature_net.q_map(chunk, spec[-1], with_features=True)
        features.append(local.flatten(2)[torch.arange(len(clicked)), :, clicked])
        prior = member.learned_risk(chunk, local).flatten(1).gather(1, clicked[:, None]).squeeze(1)
        priors.append(prior)
    return boards, actions, torch.cat(features), torch.cat(priors), hits, progress, following, torch.tensor(rewards)


def optimize_group(member, optimizers, data, cfg, rng):
    idx = torch.from_numpy(rng.choice(len(data[0]), min(64, len(data[0])), replace=False))
    boards, actions, features, prior, hits, progress = (x[idx] for x in data[:6])
    score = F.linear(features, member.safety_head.weight.flatten(1), member.safety_head.bias).squeeze(-1)
    public = member.public_risk(boards).flatten(1).gather(1, actions[:, None]).squeeze(1)
    score = score + public
    sample_weights = 1. + cfg['risk_late_weight'] * progress.pow(3)
    loss = risk_training_loss(score, hits, torch.tensor(cfg['risk_positive_weight']), 0., 0., sample_weights)
    loss = loss + cfg['risk_anchor'] * F.mse_loss(score, prior)
    for optimizer in optimizers:
        optimizer.zero_grad(set_to_none=True)
    loss.backward()
    for optimizer in optimizers:
        optimizer.step()
    return float(loss.item())


def load_adaptation(run, origin, files, arm):
    checkpoint = run / f'{arm}_resume.pt'
    source = files.load(checkpoint if checkpoint.is_file() else run / 'origin.pt')
    policy = load_model(checkpoint if checkpoint.is_file() else run / 'origin.pt').requires_grad_(False)
    member = policy.members[0]
    keys = ('risk_optimizer', 'risk_public_optimizer')
    modules = (member.safety_head, member.public_risk)
    optimizers = []
    for key, module in zip(keys, modules, strict=True):
        optimizer = torch.optim.Adam(module.requires_grad_(True).parameters())
        optimizer.load_state_dict(deepcopy(source[key]))
        optimizers.append(optimizer)
    if any(not torch.equal(weight, source['online'][key]) for key, weight in origin['online'].items()):
        raise ValueError('The value network must stay identical to the initial checkpoint.')
    saved = source.get('generalization', {})
    return source, policy, member, optimizers, keys, saved


def train_arm(run, arm, cfg, files, prefix, check, *, replicate=False):
    origin = files.load(run / 'origin.pt')
    source, policy, member, optimizers, keys, saved = load_adaptation(run, origin, files, arm)
    schedule = arm.removeprefix('replication_')
    batches = deque(saved.get('replay', ()), maxlen=3)
    cpu0, wall0 = process_time(), monotonic()
    seconds = cfg['train_cpu_seconds']
    level = saved.get('curriculum_level', 0)
    gates = saved.get('gates', [])
    seed = cfg['seeds']['training'] if not replicate else cfg['seeds']['replication']
    first_seed = saved.get('next_seed', seed)
    rng = np.random.default_rng([seed, 494])
    if 'rng' in saved:
        rng.bit_generator.state = saved['rng']
    steps, updates, wins, rounds = (saved.get(key, 0) for key in ('steps', 'updates', 'wins', 'rounds'))
    started, completed = (Counter(saved.get(key, {})) for key in ('started', 'completed'))
    history = saved.get('history', [])

    def elapsed():
        return saved.get('cpu_seconds', 0.) + process_time() - cpu0

    def cap():
        check()
        if elapsed() >= seconds:
            raise BudgetSpent

    def budget_used():
        check()
        return elapsed() >= seconds

    def snapshot():
        spec = dict(source['outcome_risk_policy'], head=member.safety_head.state_dict(),
                    public_map=member.public_risk.state_dict())
        data = dict(steps=steps, updates=updates, wins=wins, rounds=rounds, started=dict(started),
                    completed=dict(completed), cpu_seconds=elapsed(), wall_seconds=saved.get('wall_seconds', 0.) + monotonic() - wall0,
                    curriculum_level=level, gates=gates, next_seed=first_seed,
                    rng=rng.bit_generator.state, replay=list(batches), history=history)
        ckpt = dict(origin, outcome_risk_policy=spec, generalization=data)
        for key, optimizer in zip(keys, optimizers, strict=True):
            ckpt[key] = optimizer.state_dict()
        for tag in ('risk', 'risk_public'):
            key = f'{tag}_total_updates'
            ckpt[key] = origin.get(key, 0) + updates
        return ckpt

    try:
        while True:
            cap()
            raw, amount, new_starts, new_completions, new_wins = rollouts(policy, schedule, level, cfg, rng,
                                                                         first_seed, elapsed() / seconds, budget_used)
            first_seed += sum(new_starts.values())
            steps += amount
            started.update({','.join(map(str, k)): n for k, n in new_starts.items()})
            completed.update({','.join(map(str, k)): n for k, n in new_completions.items()})
            wins += new_wins
            cached = {spec: cache_batch(items, spec, member, cap) for spec, items in raw.items()}
            batches.append(cached)
            pool = defaultdict(list)
            for replay in batches:
                for spec, parts in replay.items():
                    pool[spec].append(parts)
            data = [tuple(torch.cat(block) for block in zip(*parts, strict=True)) for parts in pool.values()]
            probability = np.array([len(x[0]) for x in data], dtype=float)
            probability /= probability.sum()
            for _ in range(cfg['train_updates_per_round']):
                cap()
                loss = optimize_group(member, optimizers, data[int(rng.choice(len(data), p=probability))], cfg, rng)
                updates += 1
            rounds += 1
            history.append(dict(round=rounds, cpu_seconds=elapsed(), steps=steps, updates=updates,
                                curriculum_level=level, loss=loss))
            if not replicate and elapsed() >= seconds / 2 and not (run / f'{arm}_mid.pt').is_file():
                files.weights(f'{prefix}/{arm}_mid.pt', snapshot(), 20_000_000)
                files.json(f'{prefix}/{arm}_mid_training.json', history[-1])
            if schedule == 'curriculum' and level < len(cfg['curriculum']) - 1:
                goal = cfg['curriculum'][level]
                tests = []
                for i in range(2):
                    gate_seed = cfg['seeds']['promotion'] + rounds * 1000 + i * 100
                    _, info = assess(goal['board'], policy, cfg['promotion_games_per_set'], cfg['batch'], gate_seed, cap)
                    tests.append(dict(seed=gate_seed, win_rate=info['win_rate'], opened_ratio=info['opened_ratio']))
                promote = all(t['win_rate'] >= goal['win'] and t['opened_ratio'] >= goal['opened'] for t in tests)
                promote &= abs(tests[0]['win_rate'] - tests[1]['win_rate']) <= cfg['promotion_max_win_spread']
                gates.append(dict(round=rounds, level=level, tests=tests, promoted=promote))
                if promote:
                    level += 1
            files.weights(f'{prefix}/{arm}_resume.pt', snapshot(), 20_000_000)
            print(f'{arm}: CPU {elapsed():.1f}s, {steps} steps, {updates} updates, stage {level+1}', flush=True)
    except BudgetSpent:
        pass
    except Exception:
        files.weights(f'{prefix}/{arm}_resume.pt', snapshot(), 20_000_000)
        raise
    checkpoint = snapshot()
    if not updates:
        raise ValueError(f'{arm} did not perform an optimizer update.')
    files.weights(f'{prefix}/{arm}.pt', checkpoint, 20_000_000)
    metrics = {key: value for key, value in checkpoint['generalization'].items() if key not in ('rng', 'replay')}
    files.json(f'{prefix}/{arm}_training.json', metrics)
    return metrics


def fit_arms(run, config, files, prefix, check):
    source_manifest = read_json(SOURCE.with_suffix('.json'))
    best = read_json((RUN / source_manifest['source']).parent / 'plan.json')['config']
    cfg = dict(config, training_exploration=best['exploration'], risk_anchor=best['risk_anchor'],
               risk_late_weight=best['risk_late_weight'], risk_positive_weight=best['risk_positive_weight'])
    plan = dict(cfg, objective='existing public-risk continuation with a frozen value network; environment schedule only',
                cpu_budget_includes_promotion=True)
    files.json(f'{prefix}/training_plan.json', plan)
    training = {}
    for arm in ARMS:
        check()
        record = run / f'{arm}_training.json'
        training[arm] = read_json(record) if record.is_file() else train_arm(run, arm, cfg, files, prefix, check)
    policies = ('origin', *ARMS)
    totals, comparisons = [], {}
    for label in cfg['transfer_test_boards']:
        records = {}
        for arm in policies:
            check()
            record = run / f'test_{label}_{arm}.json'
            if record.is_file():
                from generalization_study import csv_rows
                rows = csv_rows(run / f'test_{label}_{arm}_boards.csv')
                metrics = read_json(record)
            else:
                model = load_model(run / f'{arm}.pt').requires_grad_(False)
                rows, metrics = assess(cfg['boards'][label], model, cfg['test_games'], cfg['batch'], cfg['seeds']['test'], check)
                files.csv(f'{prefix}/test_{label}_{arm}_boards.csv', rows)
                files.json(f'{prefix}/test_{label}_{arm}.json', metrics)
            records[arm] = rows
            totals.append(compact(label, arm, metrics))
            print(f'Test {label} {arm}: {metrics["wins"]}/{metrics["games"]}', flush=True)
        paired = dict(paired_alpha=cfg['comparison_paired_alpha'], win_tie_margin=.005, min_post_gain=.002)
        comparisons[label] = {arm: {ref: compare(records[arm], records[ref], paired)
                                    for ref in ('origin', 'control') if ref != arm} for arm in ARMS}
        comparisons[label]['curriculum']['mixed'] = compare(records['curriculum'], records['mixed'], paired)
        files.csv(f'{prefix}/transfer_comparison.csv', totals)
        files.json(f'{prefix}/transfer_summary.json', dict(training=training, evaluations=totals, paired=comparisons))

    points = []
    for label in ('A', 'G'):
        base = next(row for row in totals if row['environment'] == label and row['arm'] == 'origin')
        for arm in ARMS:
            final = next(row for row in totals if row['environment'] == label and row['arm'] == arm)
            for point, data, steps, seconds in (('origin', base, 0, 0.),
                    ('final', final, training[arm]['steps'], training[arm]['cpu_seconds'])):
                points.append(dict(environment=label, arm=arm, point=point, win_rate=data['win_rate'],
                                   steps=steps, train_cpu_seconds=seconds, games=data['games']))
            mid = run / f'{arm}_mid.pt'
            if mid.is_file():
                test = run / f'test_{label}_{arm}_mid.json'
                if test.is_file():
                    result = read_json(test)
                else:
                    _, result = assess(cfg['boards'][label], load_model(mid), cfg['test_games'], cfg['batch'],
                                       cfg['seeds']['test'], check)
                    files.json(f'{prefix}/test_{label}_{arm}_mid.json', result)
                progress = read_json(run / f'{arm}_mid_training.json')
                points.append(dict(environment=label, arm=arm, point='mid', win_rate=result['win_rate'],
                                   steps=progress['steps'], train_cpu_seconds=progress['cpu_seconds'], games=result['games']))
    files.csv(f'{prefix}/training_trajectory.csv', points)

    ordered = sorted(('direct', 'curriculum', 'mixed'), key=lambda arm: comparisons['G'][arm]['origin']['win_delta'],
                     reverse=True)
    candidate = next((arm for arm in ordered if all(comparisons['G'][arm][ref]['win_delta'] >= .03 and
                     comparisons['G'][arm][ref]['win_p'] < cfg['comparison_paired_alpha'] for ref in ('origin', 'control'))
                     and comparisons['A'][arm]['origin']['win_delta'] >= -.03), None)
    if candidate is None:
        files.json(f'{prefix}/replication.json', dict(candidate=None, reason='중급에서 기준·대조군을 3%p 이상 및 p<0.01로 앞서고 초급 하락이 3%p 이내인 후보가 없었습니다.'))
        return
    repeat = {}
    repeat_seed = cfg['seeds']['replication'] + 1_000_000
    for arm in ('control', candidate):
        tagged = f'replication_{arm}'
        record = run / f'{tagged}_training.json'
        if not record.is_file():
            train_arm(run, tagged, cfg, files, prefix, check, replicate=True)
        policy = load_model(run / f'{tagged}.pt')
        per_board = {}
        for label in cfg['transfer_test_boards']:
            rows, metrics = assess(cfg['boards'][label], policy, cfg['test_games'], cfg['batch'], repeat_seed, check)
            files.csv(f'{prefix}/{tagged}_{label}_boards.csv', rows)
            per_board[label] = metrics
        repeat[arm] = per_board
    files.json(f'{prefix}/replication.json', dict(candidate=candidate, train_seed=cfg['seeds']['replication'],
                                                test_seed=repeat_seed, results=repeat))
