"""Compare learned public-number attention with the existing intermediate policy."""
from datetime import datetime, timedelta, timezone
import hashlib
from statistics import mean

from long_range_comparison import CHECKPOINT, MODEL, add_policy_branch
from spatial_kernel_comparison import PREVIOUS_STUDY, compare_kernel, measure
from symmetry_experiment import RUN, train_arm
import torch

from research_files import Files, read_json, timestamp
from research_runtime import ROOT, set_process_priority, training_lock


ARMS = ('control', 'public_attention')


def add_attention(trainer):
    add_policy_branch(trainer, 'public_attention', lambda net: net.enable_public_attention())


def write_results(files, prefix, plan, cfg, training, evaluations):
    rows = []
    for arm in ARMS:
        boards, metrics = evaluations[arm]
        losses = [board['opened_ratio'] for board in boards if not board['won']]
        rows.append(dict(arm=arm, steps=training[arm]['steps'], updates=training[arm]['updates'],
                         wins=metrics['wins'], games=metrics['games'], win_rate=metrics['win_rate'],
                         extra_ratio=metrics['extra_ratio'], failure_opened_ratio=mean(losses) if losses else None,
                         training_cpu_seconds=training[arm]['cpu_seconds'], evaluation_cpu_seconds=metrics['cpu_seconds'],
                         evaluation_cpu_seconds_per_1000_actions=metrics['cpu_seconds_per_1000_actions']))
    paired = compare_kernel(training, evaluations, 'public_attention', cfg)
    files.csv(f'{prefix}/comparison.csv', rows)
    files.json(f'{prefix}/summary.json', dict(plan=plan, config=cfg, training=training, results=rows, paired=paired))
    lines = ['# 공개 숫자 어텐션 비교', '',
             f'중급 정규 검증 16.00%의 `{MODEL}`에서 두 모델을 같은 시드로 학습했습니다. 각 '
             f'{cfg["environment_steps"]:,}스텝과 {cfg["optimizer_updates"]:,}회 업데이트를 사용했습니다. '
             '보상, 8방향 Q 평균, 위험 점수와 탐험 설정을 유지했습니다.',
             '후보는 평균 점수 상위 미공개 8칸에 보드 전체의 공개 숫자를 참조하는 8차원 어텐션의 보정값을 더합니다. '
             '상대 거리를 회전과 반사에 따라 같은 방식으로 표현합니다. 보정 출력은 0에서 시작했습니다. '
             '기존 검증과 분리한 중앙 첫 클릭 5,000판을 사용했습니다.', '',
             '| 모델 | 승리 | 승률 | 첫 클릭 후 추가 공개율 | 패배한 판의 평균 공개율 | 학습 CPU초 | 평가 CPU초 |',
             '|---|---:|---:|---:|---:|---:|---:|']
    for row, label in zip(rows, ('대조군', '공개 숫자 어텐션'), strict=True):
        failed = f'{row["failure_opened_ratio"]:.2%}' if row['failure_opened_ratio'] is not None else '—'
        lines.append(f'| {label} | {row["wins"]:,}/{row["games"]:,} | {row["win_rate"]:.2%} | '
                     f'{row["extra_ratio"]:.2%} | {failed} | {row["training_cpu_seconds"]:.2f} | '
                     f'{row["evaluation_cpu_seconds"]:.2f} |')
    lines.extend(['', f'후보의 승률 차이 {paired["win_delta"] * 100:+.2f}%p (판별 짝비교 p={paired["win_p"]:.3g}). '
                      f'추가 공개율 차이 {paired["extra_ratio_delta"] * 100:+.2f}%p. '
                      f'대조군을 100%로 잡으면 후보에 든 학습 CPU 시간은 {paired["training_cpu_ratio"]:.1%}, '
                      f'평가 행동당 CPU 시간은 {paired["evaluation_cpu_per_action_ratio"]:.1%}입니다.', ''])
    files.write(f'{prefix}/report.md', '\n'.join(lines).encode('utf-8'))


def main():
    config = read_json(ROOT / 'research_round3_config.json')
    files = Files(RUN, config['limits'])
    prefix = datetime.now(timezone.utc).astimezone().strftime('public_attention_matched/%Y%m%d-%H%M%S')
    path = RUN / prefix
    path.mkdir(parents=True, exist_ok=False)
    print(f'Study directory: {path}', flush=True)
    files.space(100_000_000)
    set_process_priority('below_normal')
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    previous = read_json(PREVIOUS_STUDY / 'summary.json')
    plan = previous['plan']
    data = (RUN / CHECKPOINT).read_bytes()
    settings = plan['settings']
    if (plan['model_id'] != MODEL or hashlib.sha256(data).hexdigest() != plan['checkpoint_sha256'] or
            not settings['dihedral_policy'] or not settings['outcome_risk_policy']):
        raise ValueError('The origin must match the requested 16% intermediate checkpoint.')
    files.write(f'{prefix}/origin.pt', data)
    del data
    files.json(f'{prefix}/plan.json', plan)
    files.json(f'{prefix}/status.json', dict(phase='starting', updated_at=timestamp()))
    try:
        with training_lock():
            end = datetime.now(timezone.utc) + timedelta(minutes=90)
            cfg = dict(previous['config'], eval_seed=124_000_000, deadline=end.isoformat())

            def check():
                if datetime.now(timezone.utc) >= end:
                    raise RuntimeError('The separate study reached its time limit.')

            training = {}
            for arm in ARMS:
                setup = add_attention if arm == 'public_attention' else None
                training[arm] = train_arm(files, prefix, path, plan, cfg, arm, settings=settings, adapt=setup)
                files.json(f'{prefix}/training.json', training)
            evaluations = {arm: measure(files, prefix, arm, cfg, config['eval_batch'], check) for arm in ARMS}
            write_results(files, prefix, plan, cfg, training, evaluations)
    except BaseException as error:
        files.json(f'{prefix}/status.json', dict(phase='error', detail=str(error), updated_at=timestamp()))
        raise
    files.json(f'{prefix}/status.json', dict(phase='completed', updated_at=timestamp()))


if __name__ == '__main__':
    main()
