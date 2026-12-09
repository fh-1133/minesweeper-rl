"""Compare late training exploration over the four highest-scoring hidden cells."""
from contextlib import ExitStack
from datetime import datetime, timedelta, timezone
import hashlib
from statistics import mean
from time import sleep

from long_range_comparison import CHECKPOINT, MODEL
from spatial_kernel_comparison import PREVIOUS_STUDY
from symmetry_experiment import RUN, train_arm
import torch

from env import HIT, STAGES
from research_files import Files, read_json, timestamp
from research_learning import compare
from research_runtime import ROOT, set_process_priority, training_lock
from transfer_comparison import evaluate_arm


ARMS = ('control', 'late_top4')


def replay_outcomes(checkpoint, start, steps):
    if checkpoint['steps'] != start + steps or checkpoint['replay']['size'] != start + steps:
        raise ValueError('The complete experiment segment must be present in the replay buffer.')
    s, a, _, ns, done = (value[start:] for value in checkpoint['replay']['arrays'])
    hit = ns.flatten(1).gather(1, a[:, None]).squeeze(1) == HIT
    won = done & ~hit
    _, _, mines = STAGES[2]
    safe = s.shape[-2] * s.shape[-1] - mines
    late = 5 * (s.flatten(1) >= 0).sum(1) >= 4 * safe
    return dict(wins=int(won.sum()), late_steps=int(late.sum()), late_losses=int((late & hit).sum()),
                late_wins=int((late & won).sum()), complete_games=int(done.sum()))


def write_results(files, prefix, plan, cfg, training, evaluations):
    rows = []
    reaching = {}
    for arm, (boards, metrics) in evaluations.items():
        failures = [row for row in boards if not row['won']]
        reaching[arm] = {row['seed'] for row in boards if 5 * row['opened'] >= 4 * metrics['safe_cells']}
        reached = len(reaching[arm])
        rows.append(dict(arm=arm, wins=metrics['wins'], games=metrics['games'], win_rate=metrics['win_rate'],
                         reached_80_percent=reached, win_rate_after_80_percent=metrics['wins'] / reached if reached else None,
                         opened_ratio=metrics['opened_ratio'], extra_ratio=metrics['extra_ratio'],
                         failure_opened_ratio=mean(x['opened_ratio'] for x in failures) if failures else None,
                         failures_one_cell_short=sum(x['opened'] == metrics['safe_cells'] - 1 for x in failures),
                         training_wins=training[arm]['outcomes']['wins'],
                         training_late_steps=training[arm]['outcomes']['late_steps']))
    original, candidate = (evaluations[arm][0] for arm in ARMS)
    if any(a['first_opened'] != b['first_opened'] for a, b in zip(candidate, original, strict=True)):
        raise ValueError('The matched boards must have identical first-click openings.')
    paired = compare(candidate, original, cfg)
    shared = reaching['control'] & reaching['late_top4']
    shared_result = dict(games=len(shared), **{arm: sum(row['won'] for row in evaluations[arm][0] if row['seed'] in shared)
                                              for arm in ARMS})
    files.csv(f'{prefix}/comparison.csv', rows)
    files.json(f'{prefix}/summary.json', dict(plan=plan, config=cfg, training=training, results=rows,
                                             paired=paired, both_reached_80_percent=shared_result))
    lines = ['# 중급 후반 탐험 비교', '',
             f'두 정책은 정규 검증 16.00%의 `{MODEL}`에서 출발했습니다. 각 {cfg["environment_steps"]:,}스텝과 '
             f'{cfg["optimizer_updates"]:,}회 업데이트를 사용했습니다. 대조군은 동일한 체크포인트와 학습 시드로 '
             '미리 학습한 모델입니다. 보상, 8방향 Q 평균, 목표망과 탐험 확률은 동일합니다. 후보는 공개된 안전 칸이 '
             '80% 이상일 때 탐험할 행동을 기존 정책이 높게 평가한 미공개 상위 네 칸에서 고릅니다. '
             '동일한 새 5,000판은 기존 중앙 첫 클릭과 탐험 없는 정책으로 평가했습니다.', '',
             '| 모델 | 전체 승률 | 80% 도달 후 승률 | 전체 안전 칸 공개율 | 패배한 판 공개율 | 한 칸 남기고 진 판 | 추가 학습 중 완승 |',
             '|---|---:|---:|---:|---:|---:|---:|']
    for row, label in zip(rows, ('대조군', '후반 상위 4칸 탐험'), strict=True):
        reached = row['reached_80_percent']
        late = f'{row["wins"]:,}/{reached:,} ({row["win_rate_after_80_percent"]:.2%})' if reached else '—'
        failed = f'{row["failure_opened_ratio"]:.2%}' if row['failure_opened_ratio'] is not None else '—'
        lines.append(f'| {label} | {row["wins"]:,}/{row["games"]:,} ({row["win_rate"]:.2%}) | {late} | '
                     f'{row["opened_ratio"]:.2%} | {failed} | {row["failures_one_cell_short"]:,} | {row["training_wins"]:,} |')
    lines.extend(['', f'전체 승률 차이 {paired["win_delta"] * 100:+.2f}%p (판별 짝비교 p={paired["win_p"]:.3g}). '
                      f'양쪽 모두 80%까지 도달한 {shared_result["games"]:,}판에서 대조군 {shared_result["control"]:,}승과 '
                      f'후보 {shared_result["late_top4"]:,}승을 기록했습니다.', ''])
    files.write(f'{prefix}/report.md', '\n'.join(lines).encode('utf-8'))


def main():
    config = read_json(ROOT / 'research_round3_config.json')
    files = Files(RUN, config['limits'])
    prefix = datetime.now(timezone.utc).astimezone().strftime('late_exploration_matched/%Y%m%d-%H%M%S')
    path = RUN / prefix
    path.mkdir(parents=True, exist_ok=False)
    print(f'Study directory: {path}', flush=True)
    files.space(100_000_000)
    set_process_priority('below_normal')
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    previous = read_json(PREVIOUS_STUDY / 'summary.json')
    plan = dict(previous['plan'], control_source=(PREVIOUS_STUDY / 'control.pt').relative_to(RUN).as_posix())
    origin = (RUN / CHECKPOINT).read_bytes()
    if plan['model_id'] != MODEL or hashlib.sha256(origin).hexdigest() != plan['checkpoint_sha256']:
        raise ValueError('The origin must match the requested 16% intermediate checkpoint.')
    training = {'control': previous['training']['control'].copy()}
    cfg = dict(previous['config'], eval_seed=123_000_000)
    steps, updates = cfg['environment_steps'], cfg['optimizer_updates']
    settings = plan['settings']
    if (training['control']['settings'] != settings or not settings['dihedral_policy'] or
            (training['control']['steps'], training['control']['updates'], cfg['eval_games']) != (12_000, 3_000, 5000)):
        raise ValueError('The control training settings and budget must match the requested experiment.')
    source = files.load(CHECKPOINT)
    control = files.load(plan['control_source'])
    start = source['steps']
    if control['optimizer_updates'] != source['optimizer_updates'] + updates:
        raise ValueError('The saved control update count must match the training budget.')
    training['control']['outcomes'] = replay_outcomes(control, start, steps)
    if training['control']['outcomes']['complete_games'] != training['control']['games']:
        raise ValueError('Control replay episode endings must match the completed training games.')
    del source, control
    files.write(f'{prefix}/origin.pt', origin)
    del origin
    files.write(f'{prefix}/control.pt', (RUN / plan['control_source']).read_bytes())
    files.json(f'{prefix}/plan.json', plan)
    files.json(f'{prefix}/status.json', dict(phase='waiting_for_training_lock', updated_at=timestamp()))
    try:
        with ExitStack() as lock:
            while True:
                try:
                    lock.enter_context(training_lock())
                    break
                except SystemExit:
                    sleep(5)
            end = datetime.now(timezone.utc) + timedelta(hours=1)
            cfg['deadline'] = end.isoformat()

            def check():
                if datetime.now(timezone.utc) >= end:
                    raise RuntimeError('The separate study reached its time limit.')

            training['late_top4'] = train_arm(files, prefix, path, plan, cfg, 'late_top4',
                                             settings=dict(settings, late_exploration_top_k=4))
            training['late_top4']['outcomes'] = replay_outcomes(files.load(path / 'late_top4.pt'), start, steps)
            if training['late_top4']['outcomes']['complete_games'] != training['late_top4']['games']:
                raise ValueError('Candidate replay episode endings must match the completed training games.')
            files.json(f'{prefix}/training.json', training)
            evaluations = {arm: evaluate_arm(files, prefix, arm, 2, cfg['eval_games'], cfg['eval_seed'],
                                             config['eval_batch'], check) for arm in ARMS}
            write_results(files, prefix, plan, cfg, training, evaluations)
    except BaseException as error:
        files.json(f'{prefix}/status.json', dict(phase='error', detail=str(error), updated_at=timestamp()))
        raise
    files.json(f'{prefix}/status.json', dict(phase='completed', updated_at=timestamp()))


if __name__ == '__main__':
    main()
