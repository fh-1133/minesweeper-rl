"""Test a contiguous 5x5 input convolution and conditionally compare a 7x7 convolution."""
import argparse
from datetime import datetime, timezone
import hashlib
from time import process_time

from long_range_comparison import CHECKPOINT, MODEL, add_policy_branch
from symmetry_experiment import RUN, pause_research, resume_research, train_arm
import torch

from research_files import Files, read_json, timestamp
from research_gui_data import parse_time
from research_learning import compare
from research_runtime import ROOT, set_process_priority, training_lock
from transfer_comparison import evaluate_arm


PREVIOUS_STUDY = RUN / 'long_range_matched/20261202-175528'
CPU_OVERHEAD_LIMIT = 1.25


def measure(files, prefix, arm, cfg, batch, check):
    start = process_time()
    rows, metrics = evaluate_arm(files, prefix, arm, 2, cfg['eval_games'], cfg['eval_seed'], batch, check)
    cpu = process_time() - start
    return rows, dict(metrics, cpu_seconds=cpu, cpu_seconds_per_1000_actions=1000 * cpu / sum(r['actions'] for r in rows))


def compare_kernel(training, evaluations, arm, cfg):
    control, _ = evaluations['control']
    candidate, _ = evaluations[arm]
    if any(a['first_opened'] != b['first_opened'] for a, b in zip(candidate, control, strict=True)):
        raise ValueError('The matched boards must have identical first-click openings.')
    scores = compare(candidate, control, cfg)
    training_ratio = training[arm]['cpu_seconds'] / training['control']['cpu_seconds']
    cpu_per_action = lambda name: evaluations[name][1]['cpu_seconds_per_1000_actions']
    return dict(scores, training_cpu_ratio=training_ratio,
                evaluation_cpu_per_action_ratio=cpu_per_action(arm) / cpu_per_action('control'))


def report(files, prefix, plan, cfg, training, evaluations, comparisons, gate):
    rows = []
    for arm, (boards, metrics) in evaluations.items():
        safe = metrics['safe_cells']
        late = sum(not row['won'] and 5 * row['opened'] >= 4 * safe for row in boards)
        rows.append(dict(arm=arm, steps=training[arm]['steps'], updates=training[arm]['updates'],
                         wins=metrics['wins'], games=metrics['games'], win_rate=metrics['win_rate'],
                         losses_after_80_percent=late, reached_80_percent=late + metrics['wins'],
                         training_cpu_seconds=training[arm]['cpu_seconds'], evaluation_cpu_seconds=metrics['cpu_seconds'],
                         evaluation_cpu_seconds_per_1000_actions=metrics['cpu_seconds_per_1000_actions']))
    files.csv(f'{prefix}/comparison.csv', rows)
    files.json(f'{prefix}/summary.json', dict(plan=plan, config=cfg, training=training, results=rows,
                                             comparisons=comparisons, seven_by_seven=gate))
    lines = ['# 중급 입력 합성곱 비교', '',
             f'시작 모델은 정규 검증 16.00%의 `{MODEL}`입니다. 각 {cfg["environment_steps"]:,}스텝과 '
             f'{cfg["optimizer_updates"]:,}회 업데이트, 같은 학습 시드·보상 및 8방향 Q 평균을 사용했습니다. '
             '대조군은 동일 조건으로 앞선 실험에서 학습한 전체 체크포인트와 그때 측정한 학습 CPU 시간을 재사용했습니다. '
             '모든 모델은 이번 실행에서 동일한 새 5,000판을 평가했습니다.',
             '후보는 첫 합성곱에 인접한 5×5 또는 7×7 영역을 읽는 8채널 경로를 추가했습니다. '
             '초기 출력은 0으로 설정해 시작 정책과 목표망의 Q값을 보존했습니다.', '',
             '| 조건 | 승리 | 승률 | 80% 공개 후 패배 | 학습 CPU초 | 평가 CPU초 | 평가 행동 1,000회당 CPU초 |',
             '|---|---:|---:|---:|---:|---:|---:|']
    for row in rows:
        lines.append(f'| {row["arm"]} | {row["wins"]:,}/{row["games"]:,} | {row["win_rate"]:.2%} | '
                     f'{row["losses_after_80_percent"]:,} | {row["training_cpu_seconds"]:.2f} | '
                     f'{row["evaluation_cpu_seconds"]:.2f} | {row["evaluation_cpu_seconds_per_1000_actions"]:.2f} |')
    for arm, scores in comparisons.items():
        lines.extend(['', f'{arm} 승률 차이 {scores["win_delta"] * 100:+.2f}%p '
                      f'(판별 짝비교 p={scores["win_p"]:.3g}). 학습 CPU 시간 {scores["training_cpu_ratio"]:.1%}, '
                      f'평가 행동당 CPU 시간 {scores["evaluation_cpu_per_action_ratio"]:.1%}입니다. 대조군을 100%로 잡았습니다.'])
    lines.extend(['', f'7×7 실행 판단 — {gate["detail"]}', ''])
    files.write(f'{prefix}/report.md', '\n'.join(lines).encode('utf-8'))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--after-experiment', required=True)
    args = parser.parse_args()
    config = read_json(ROOT / 'research_round3_config.json')
    files = Files(RUN, config['limits'])
    prefix = datetime.now(timezone.utc).astimezone().strftime('spatial_kernel_matched/%Y%m%d-%H%M%S')
    path = RUN / prefix
    path.mkdir(parents=True, exist_ok=False)
    print(f'Study directory: {path}', flush=True)
    files.space(100_000_000)
    set_process_priority('below_normal')
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    previous = read_json(PREVIOUS_STUDY / 'summary.json')
    plan = dict(previous['plan'], control_source=(PREVIOUS_STUDY / 'control.pt').relative_to(RUN).as_posix())
    original = (RUN / CHECKPOINT).read_bytes()
    if plan['model_id'] != MODEL or hashlib.sha256(original).hexdigest() != plan['checkpoint_sha256']:
        raise ValueError('The archived control must come from the requested 16.00% checkpoint.')
    training = {'control': previous['training']['control']}
    cfg = dict(previous['config'], eval_seed=122_000_000)
    if (training['control']['settings'] != plan['settings'] or not plan['settings']['dihedral_policy'] or
            (training['control']['steps'], training['control']['updates'], cfg['eval_games']) != (12_000, 3_000, 5000)):
        raise ValueError('The archived control settings or training budget do not match.')
    control = files.load(plan['control_source'])
    source = files.load(CHECKPOINT)
    if (control['steps'] - source['steps'], control['optimizer_updates'] - source['optimizer_updates']) != (12_000, 3_000):
        raise ValueError('The archived control checkpoint does not match the training budget.')
    del control, source
    files.write(f'{prefix}/origin.pt', original)
    del original
    files.write(f'{prefix}/control.pt', (RUN / plan['control_source']).read_bytes())
    files.json(f'{prefix}/plan.json', plan)
    files.json(f'{prefix}/status.json', dict(phase='waiting', experiment=args.after_experiment, updated_at=timestamp()))
    paused = pause_research(args.after_experiment)
    try:
        files.json(f'{prefix}/paused.json', paused)
        files.write(f'{prefix}/main-before-comparison.pt', (RUN / paused['saved']['checkpoint']).read_bytes())
        end = parse_time(paused['budget_end'])
        cfg['deadline'] = paused['budget_end']

        def check():
            if end and datetime.now(timezone.utc) >= end:
                raise RuntimeError('The original training window has ended.')

        def train_kernel(arm, kernel):
            def adapt(trainer):
                add_policy_branch(trainer, 'early_spatial', lambda net: net.enable_early_spatial(kernel))
            training[arm] = train_arm(files, prefix, path, plan, cfg, arm, settings=plan['settings'], adapt=adapt)
            files.json(f'{prefix}/training.json', training)

        with training_lock():
            train_kernel('5x5', 5)
            evaluations = {arm: measure(files, prefix, arm, cfg, config['eval_batch'], check) for arm in ('control', '5x5')}
            scores = compare_kernel(training, evaluations, '5x5', cfg)
            comparisons = {'5x5': scores}
            gain = scores['win_delta'] >= .01 and scores['win_p'] < cfg['paired_alpha']
            affordable = max(scores['training_cpu_ratio'], scores['evaluation_cpu_per_action_ratio']) <= CPU_OVERHEAD_LIMIT
            needed = 1.2 * (training['5x5']['wall_seconds'] + evaluations['5x5'][1]['seconds']) + 90
            time_left = not end or (end - datetime.now(timezone.utc)).total_seconds() >= needed
            if not gain:
                detail = '5×5가 승률 +1%p 및 짝비교 p<0.01 기준을 충족하지 않아 종료했습니다.'
            elif not affordable:
                detail = '5×5의 학습 CPU 시간 또는 평가 행동당 CPU 시간이 대조군보다 25%를 초과해 종료했습니다.'
            elif not time_left:
                detail = '성능과 CPU 기준을 충족했습니다. 기존 마감까지 새 조건의 학습과 평가를 완료할 예상 시간이 부족했습니다.'
            else:
                detail = '5×5가 성능과 CPU 기준을 충족해 7×7 비교를 시작했습니다.'
            gate = dict(started=bool(gain and affordable and time_left), detail=detail)
            report(files, prefix, plan, cfg, training, evaluations, comparisons, gate)
            if gate['started']:
                train_kernel('7x7', 7)
                evaluations['7x7'] = measure(files, prefix, '7x7', cfg, config['eval_batch'], check)
                comparisons['7x7'] = compare_kernel(training, evaluations, '7x7', cfg)
                gate['detail'] = '5×5가 성능 및 CPU 기준을 충족해 7×7까지 평가했습니다.'
                report(files, prefix, plan, cfg, training, evaluations, comparisons, gate)
    except BaseException as error:
        files.json(f'{prefix}/status.json', dict(phase='error', detail=str(error), updated_at=timestamp()))
        raise
    finally:
        launcher = resume_research(paused, path)
    files.json(f'{prefix}/status.json', dict(phase='completed', original_resume_launcher_pid=launcher, updated_at=timestamp()))


if __name__ == '__main__':
    main()
