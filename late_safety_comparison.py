"""Compare a frozen late-game safety head with matched risk continuation."""

from datetime import datetime, timedelta, timezone
from hashlib import sha256
from time import monotonic

from beginner_safety_comparison import collect, evaluate_arm, risk_views, train_risk
from env import HIT, MINES, SIZE
from model import PublicRiskMap, load_model, spatial_batch
from research_files import Files, read_json
from research_learning import compare
from research_runtime import ROOT, set_process_priority, training_lock

import numpy as np
import torch
from torch.nn import functional as F


RUN = ROOT / 'research_round3'
SOURCE = 'models/preserved/beginner-r38-88.04.pt'
LATE_POLICY = {'start': .90, 'candidates': 4, 'q_prior': .05, 'margin': .03}
ARMS = ('origin', 'control', 'late_safety')
LABELS = {'origin': '88.04% 원본', 'control': '기존 위험 보정 이어 학습', 'late_safety': '별도 후반 안전 보정층'}


@torch.no_grad()
def cache_prior(policy, states, actions, check):
    member = policy.members[0]
    cached = []
    for batch, clicked in zip(states.split(64), actions.split(64), strict=True):
        check()
        viewed, positions = risk_views(batch, clicked, True)
        _, features = member.feature_net.q_map(viewed, MINES, with_features=True)
        risk = member.learned_risk(viewed, features).flatten(1)
        cached.append(risk.gather(1, positions[:, None]).reshape(len(batch), 8))
    return torch.cat(cached)


def train_late_safety(source, policy, replay, cfg, check, progress):
    states, actions, _, following, _ = replay['arrays']
    late = states.ge(0).flatten(1).sum(1) >= LATE_POLICY['start'] * (SIZE * SIZE - MINES)
    local_index = torch.full((len(states),), -1, dtype=torch.long)
    local_index[late] = torch.arange(int(late.sum()))
    pairs = local_index[replay['same_board_pairs']]
    if not len(pairs) or pairs.min() < 0:
        raise ValueError('All safety pairs must be actual late-game clicks.')
    states, actions = states[late], actions[late]
    hits = (following[late].flatten(1).gather(1, actions[:, None]).squeeze(1) == HIT).float()
    if not torch.all(hits[pairs[:, 0]] == 0) or not torch.all(hits[pairs[:, 1]] == 1):
        raise ValueError('The paired targets must be observed safety and mine outcomes.')
    prior = cache_prior(policy, states, actions, check)
    torch.manual_seed(cfg['optimizer_seed'])
    head = PublicRiskMap(cfg['late_head_width'])
    optimizer = torch.optim.Adam(head.parameters(), lr=cfg['late_head_lr'])
    rng = np.random.default_rng(cfg['optimizer_seed'])
    pair_count = min(cfg['late_pairs_per_batch'], len(pairs))
    batch_size = cfg['settings']['batch']
    prefix_size = pair_count * 2

    for update in range(1, cfg['optimizer_updates'] + 1):
        check()
        paired = pairs[rng.choice(len(pairs), pair_count, replace=False)].flatten()
        ordinary = torch.from_numpy(rng.choice(len(states), batch_size - prefix_size, replace=False))
        batch = torch.cat((paired, ordinary))
        direction = int(rng.integers(8))
        viewed, clicked, _ = spatial_batch(states[batch], actions[batch], states[batch], direction)
        corrections = head(viewed).flatten(1).gather(1, clicked[:, None]).squeeze(1)
        logits = prior[batch, direction] + corrections
        safety, mine = logits[:prefix_size].reshape(-1, 2).unbind(1)
        loss = F.binary_cross_entropy_with_logits(logits, hits[batch])
        loss += cfg['late_rank_weight'] * F.softplus(safety - mine).mean()
        loss += cfg['late_anchor'] * corrections.square().mean()
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
        if update % 500 == 0:
            progress(update, loss.item())

    for item in optimizer.state.values():
        if int(item['step']) != cfg['optimizer_updates']:
            raise ValueError('The late-head Adam update count differs from the plan.')
    result = dict(source, late_safety_policy=dict(config=LATE_POLICY, weights=head.state_dict(),
                                                  optimizer=optimizer.state_dict(), updates=update))
    return result, dict(late_transitions=len(states), late_mine_clicks=int(hits.sum()),
                        outcome_pairs=len(pairs), optimizer_updates=update, environment_steps=replay['size'])


def late_miss(row):
    return int(row['opened_ratio'] >= LATE_POLICY['start'] and row['missed_safe_loss'])


def check_gate(original, late_policy, replay):
    observed = replay['arrays'][0]
    opened = observed.ge(0).flatten(1).sum(1)
    late = opened >= LATE_POLICY['start'] * (SIZE * SIZE - MINES)
    with torch.no_grad():
        for boards in (observed[~late][:32], torch.cat((observed[~late][:16], observed[late][:16]))):
            safe_open = boards.ge(0).flatten(1).sum(1)
            early = safe_open < LATE_POLICY['start'] * (SIZE * SIZE - MINES)
            before, after = original(boards), late_policy(boards)
            torch.testing.assert_close(before[early], after[early], rtol=0., atol=0.)
            hidden = boards.flatten(1) < 0
            top = before.masked_fill(~hidden, -torch.inf).topk(4, dim=1).indices
            covered = torch.zeros_like(hidden).scatter_(1, top, True)
            if ((before != after) & ~covered).any():
                raise ValueError('A change outside the original top four is forbidden.')
            torch.testing.assert_close(after.sort(1).values, before.sort(1).values, rtol=0., atol=0.)


def same_before_gate(original, candidate):
    threshold = LATE_POLICY['start']
    return all((a['opened_ratio'] >= threshold) == (b['opened_ratio'] >= threshold)
               and (a['opened_ratio'] >= threshold or
                    all(a[k] == b[k] for k in ('opened', 'actions', 'won', 'reward')))
               for a, b in zip(original, candidate, strict=True))


def compare_late_misses(candidate, reference, cfg):
    def successes(rows):
        return [dict(row, won=1 - late_miss(row)) for row in rows]

    result = compare(successes(candidate), successes(reference), cfg)
    return dict(avoided=result['wins_gained'], added=result['wins_lost'], p=result['win_p'])


def report(files, prefix, plan, cfg, training, evaluations):
    for arm, (rows, _) in evaluations.items():
        reference_rows = evaluations['origin'][0]
        if len(rows) != cfg['eval_games'] or any(
            (a['seed'], a['first_click'], a['first_opened']) != (b['seed'], b['first_click'], b['first_opened'])
            for a, b in zip(rows, reference_rows, strict=True)
        ):
            raise ValueError(f'{arm} has a different evaluation cohort.')
    original, candidate = (evaluations[arm][0] for arm in ('origin', 'late_safety'))
    if not same_before_gate(original, candidate):
        raise ValueError('The late policy changed outcomes before its activation threshold.')
    results = []
    for arm, (boards, metrics) in evaluations.items():
        results.append(dict(arm=arm, wins=metrics['wins'], games=metrics['games'], win_rate=metrics['win_rate'],
                            opened_ratio=metrics['opened_ratio'], after_90_losses=sum(
                                row['opened_ratio'] >= LATE_POLICY['start'] and not row['won'] for row in boards),
                            after_90_missed_safe=sum(map(late_miss, boards))))
    paired = {arm: dict(wins=compare(candidate, evaluations[arm][0], cfg),
                        late_misses=compare_late_misses(candidate, evaluations[arm][0], cfg))
              for arm in ('origin', 'control')}
    files.csv(f'{prefix}/comparison.csv', results)
    files.json(f'{prefix}/summary.json', dict(plan=plan, config=cfg, training=training, results=results, paired=paired))
    lines = ['# 후반 전용 안전 보정층 비교', '',
             f'88.04% 원본에서 새 자기 플레이 {cfg["environment_steps"]:,}스텝을 수집했습니다. '
             f'대조군과 후보는 같은 리플레이로 각각 {cfg["optimizer_updates"]:,}회 학습했습니다.',
             '후보는 기존 가중치를 고정하고, 실제 클릭의 안전·지뢰 결과로 별도 보정층을 학습했습니다. '
             '안전 칸을 90% 이상 연 뒤 8방향 Q 평균 상위 네 칸의 순서만 조건부로 바꿉니다.',
             '세 정책을 같은 새 5,000판과 중앙 첫 클릭에서 비교했습니다. 확정 안전 대안은 패배가 끝난 뒤 공개판으로만 진단했습니다.', '',
             '| 정책 | 완승 | 승률 | 90% 공개 이후 전체 패배 | 90% 공개 이후 안전 대안 누락 패배 |',
             '|---|---:|---:|---:|---:|']
    lines.extend(f'| {LABELS[row["arm"]]} | {row["wins"]:,} | {row["win_rate"]:.2%} | '
                 f'{row["after_90_losses"]:,} | {row["after_90_missed_safe"]:,} |' for row in results)
    for arm, delta in paired.items():
        wins, missed = delta['wins'], delta['late_misses']
        lines.extend(['', f'{LABELS[arm]} 대비 승률 차이 {100 * wins["win_delta"]:+.2f}%p '
                      f'(짝비교 p={wins["win_p"]:.4g}). 후반 안전 대안 누락을 피한 판 {missed["avoided"]:,}개, '
                      f'새로 누락한 판 {missed["added"]:,}개(p={missed["p"]:.4g}).'])
    files.write(f'{prefix}/report.md', '\n'.join(lines).encode('utf-8'))


def main():
    limits = read_json(ROOT / 'research_round3_config.json')
    source_path = RUN / SOURCE
    archive = read_json(source_path.with_suffix('.json'))
    origin = source_path.read_bytes()
    digest = sha256(origin).hexdigest()
    if digest != archive['sha256']:
        raise ValueError('The preserved 88.04% checkpoint hash differs.')
    reference = read_json((RUN / archive['source']).parent / 'plan.json')['config']
    cfg = dict(reference, environment_steps=24_000, optimizer_updates=3000, eval_games=5000,
               train_seed=341_000_000, eval_seed=351_000_000, optimizer_seed=197,
               exploration=.08, probe_rate=.50, probe_start=.90, probe_top_k=4, probe_alternatives=3,
               probe_rank=0., probe_pairs_per_batch=0, risk_history_replays=0,
               late_head_width=12, late_head_lr=.0003, late_pairs_per_batch=8, late_rank_weight=.25, late_anchor=.025)
    now = datetime.now(timezone(timedelta(hours=9)))
    prefix = now.strftime('late_safety_matched/%Y%m%d-%H%M%S')
    path = RUN / prefix
    files = Files(RUN, limits['limits'])
    set_process_priority('below_normal')
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    with training_lock():
        path.mkdir(parents=True)
        print(f'Study directory: {path}', flush=True)
        plan = dict(stage=1, source=SOURCE, source_sha256=digest, first_click=40, late_policy=LATE_POLICY)
        files.json(f'{prefix}/plan.json', dict(plan=plan, config=cfg))
        files.write(f'{prefix}/origin.pt', origin)
        source = files.load(path / 'origin.pt')
        original = load_model(path / 'origin.pt').requires_grad_(False)

        def check():
            if (path / 'stop.request').is_file():
                raise KeyboardInterrupt('Safe stop requested.')

        started = monotonic()
        replay, games = collect(original, cfg, limits['eval_batch'], check, lambda *args: None)
        files.weights(f'{prefix}/self_play_replay.pt', replay, 8_000_000)
        files.csv(f'{prefix}/self_play_games.csv', games)
        print(f'Self-play: {replay["size"]} steps, {replay["probes"]} probes, '
              f'{len(replay["same_board_pairs"])} safety pairs.', flush=True)
        control, _ = train_risk(source, load_model(path / 'origin.pt').requires_grad_(False), replay, cfg, check,
                                lambda n, loss: print(f'Control updates: {n}', flush=True))
        files.weights(f'{prefix}/control.pt', control, 1_000_000)
        candidate, training = train_late_safety(source, original, replay, cfg, check,
                                                lambda n, loss: print(f'Late safety updates: {n}', flush=True))
        if (control['risk_environment_steps'], control['risk_updates']) != (training['environment_steps'],
                                                                           training['optimizer_updates']):
            raise ValueError('Training budgets differ.')
        if any(not torch.equal(weight, candidate['online'][key]) for key, weight in source['online'].items()):
            raise ValueError('The baseline Q weights must remain frozen.')
        training.update(probes=replay['probes'], games=len(games), seconds=monotonic() - started)
        files.weights(f'{prefix}/late_safety.pt', candidate, 1_000_000)
        files.json(f'{prefix}/training.json', training)
        check_gate(original, load_model(path / 'late_safety.pt'), replay)
        del replay, original, control, candidate, source

        def progress(arm, n):
            print(f'Evaluate {arm}: {n}/{cfg["eval_games"]}', flush=True)

        evaluations = {}
        for arm in ARMS:
            evaluations[arm] = evaluate_arm(files, prefix, path, arm, cfg, limits['eval_batch'], check, progress)
            print(f'{arm}: {evaluations[arm][1]["win_rate"]:.2%}', flush=True)
        if sha256(source_path.read_bytes()).hexdigest() != digest:
            raise ValueError('The preserved checkpoint changed during this run.')
        report(files, prefix, plan, cfg, training, evaluations)
        print(f'Results saved: {path / "report.md"}', flush=True)


if __name__ == '__main__':
    main()
