"""Compare the intermediate transfer and scratch policies at the same training budget."""
import argparse
from datetime import datetime, timezone
from time import monotonic

from symmetry_experiment import (
    RUN, pause_research, policy_checkpoint, resume_research,
)
import torch

from env import STAGES
from model import load_model
from research_files import Files, read_json, timestamp
from research_gui_data import parse_time
from research_learning import Trainer, compare, evaluate, summarize
from research_runtime import ROOT, set_process_priority, training_lock


def train_scratch(files, prefix, job, config, steps, updates, check):
    settings = job['settings']
    trainer = Trainer(job['stage'], settings, config['seed'] + job['stage'] * 1000)
    lifetime = {'steps': 0}
    games = 0
    last_progress = 0
    while lifetime['steps'] < steps:
        check()
        _, _, _, epsilon, finished = trainer.play(
            config['seed'], job['stage'], job['block'], games, lifetime,
            step_budget=steps - lifetime['steps'],
        )
        games += int(finished)
        if lifetime['steps'] - last_progress >= 500 or lifetime['steps'] == steps:
            last_progress = lifetime['steps']
            files.json(f'{prefix}/status.json', dict(
                phase='train', arm='scratch', steps=last_progress, target_steps=steps,
                updates=trainer.optimizer_updates, target_updates=updates, updated_at=timestamp(),
            ))
    if trainer.steps != steps or trainer.optimizer_updates != updates:
        raise ValueError('Scratch checkpoint did not match the transfer training budget.')
    training = dict(games=games, steps=trainer.steps, updates=trainer.optimizer_updates,
                    epsilon=epsilon, partial_game=not finished)
    checkpoint = policy_checkpoint(trainer.snapshot(), settings)
    estimate = trainer.replay.size * (2 * trainer.env.n_actions + 13) + 2_000_000
    files.weights(f'{prefix}/scratch.pt', checkpoint, estimate)
    return training


def evaluate_arm(files, prefix, arm, stage, eval_games, eval_seed, batch, check):
    model = load_model(files.root / prefix / f'{arm}.pt')
    rows = []
    started = monotonic()
    for offset in range(0, eval_games, batch * 20):
        files.json(f'{prefix}/status.json', dict(phase='evaluate', arm=arm, evaluated=len(rows),
                                                target_games=eval_games, updated_at=timestamp()))
        new, _ = evaluate(stage, model, min(batch * 20, eval_games - offset), batch, eval_seed + offset, check)
        rows.extend(new)
    height, width, mines = STAGES[stage]
    metrics = summarize(rows, height * width - mines, monotonic() - started)
    files.csv(f'{prefix}/{arm}_boards.csv', rows)
    files.json(f'{prefix}/{arm}_metrics.json', metrics)
    return rows, metrics


def write_results(files, prefix, training, evaluations, eval_seed, checkpoint):
    rows = []
    for arm in ('transfer', 'scratch'):
        _, metrics = evaluations[arm]
        rows.append(dict(arm=arm, steps=training[arm]['steps'], updates=training[arm]['updates'],
                         wins=metrics['wins'], games=metrics['games'], win_rate=metrics['win_rate'],
                         opened_ratio=metrics['opened_ratio'], extra_ratio=metrics['extra_ratio']))
    paired = compare(evaluations['transfer'][0], evaluations['scratch'][0],
                     dict(paired_alpha=.01, win_tie_margin=.005, min_post_gain=.002))
    files.csv(f'{prefix}/comparison.csv', rows)
    files.json(f'{prefix}/summary.json', dict(
        source_checkpoint=checkpoint, eval_seed=eval_seed, training=training,
        evaluation={arm: value[1] for arm, value in evaluations.items()}, paired=paired,
    ))
    labels = {'transfer': '초급 정책에서 이어 학습', 'scratch': '중급에서 처음부터 학습'}
    lines = ['# 중급 전이학습과 무작위 초기화 비교', '',
             f'전이 쪽은 기존 중급 체크포인트 `{checkpoint}`를 사용했습니다. 새 학습은 처음부터 시작해 '
             f'같은 시드와 보상 설정에서 {rows[0]["steps"]:,} 환경 스텝과 {rows[0]["updates"]:,}회 업데이트를 맞췄습니다.',
             f'두 모델 모두 중앙 첫 클릭과 8방향 Q 평균을 적용했습니다. 이전 검증과 분리한 시드 '
             f'{eval_seed:,}부터 같은 {rows[0]["games"]:,}판을 평가했습니다. 전이 쪽에는 초급 Q 가중치와 학습된 위험 점수가 함께 포함됩니다.', '',
             '| 초기화 방식 | 승리 | 승률 | 전체 안전 칸 공개율 | 첫 클릭 후 추가 안전 칸 공개율 |',
             '|---|---:|---:|---:|---:|']
    for row in rows:
        lines.append(f'| {labels[row["arm"]]} | {row["wins"]:,}/{row["games"]:,} | {row["win_rate"]:.2%} | '
                     f'{row["opened_ratio"]:.2%} | {row["extra_ratio"]:.2%} |')
    lines.extend(['', f'전이 쪽의 승률 차이는 {paired["win_delta"] * 100:+.2f}%p, 추가 공개율 차이는 '
                      f'{paired["extra_ratio_delta"] * 100:+.2f}%p입니다. 같은 판의 양쪽 승패를 짝지어 비교했습니다.', ''])
    files.write(f'{prefix}/report.md', '\n'.join(lines).encode('utf-8'))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--checkpoint', required=True)
    parser.add_argument('--eval-seed', type=int, required=True)
    parser.add_argument('--after-experiment', required=True)
    args = parser.parse_args()
    config = read_json(ROOT / 'research_round3_config.json')
    files = Files(RUN, config['limits'])
    prefix = datetime.now(timezone.utc).astimezone().strftime('transfer_matched/%Y%m%d-%H%M%S')
    path = RUN / prefix
    path.mkdir(parents=True, exist_ok=False)
    print(f'Study directory: {path}', flush=True)
    files.space(30_000_000)
    set_process_priority('below_normal')
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    transfer = read_json(RUN / 'experiments/s2-transfer/result.json')
    transfer_job = read_json(RUN / 'experiments/s2-transfer/settings.json')
    scratch_job = read_json(RUN / 'experiments/s2-scratch/settings.json')
    settings = transfer_job['settings'].copy()
    if not settings.pop('outcome_risk_policy') or not settings.get('dihedral_policy') or (
            settings != scratch_job['settings'] or transfer_job['block'] != scratch_job['block'] or scratch_job['source']):
        raise ValueError('The intermediate arms must share training settings and seeds.')
    training = {'transfer': transfer['training']}
    steps, updates = training['transfer']['steps'], training['transfer']['updates']
    previous = files.load(args.checkpoint)
    deployed = files.load(transfer['model'])
    if (previous['steps'] != steps or previous['optimizer_updates'] != updates or
            'outcome_risk_policy' not in previous or previous['online'].keys() != deployed['online'].keys() or
            any(not torch.equal(weight, deployed['online'][name]) for name, weight in previous['online'].items())):
        raise ValueError('The full checkpoint does not match the recorded transfer result.')
    files.weights(f'{prefix}/transfer.pt', previous, (RUN / args.checkpoint).stat().st_size + 256_000)
    del previous, deployed
    files.json(f'{prefix}/status.json', dict(phase='waiting', experiment=args.after_experiment, updated_at=timestamp()))
    paused = pause_research(args.after_experiment)
    try:
        files.json(f'{prefix}/paused.json', paused)
        end = parse_time(paused['budget_end'])

        def check():
            if end and datetime.now(timezone.utc) >= end:
                raise RuntimeError('The original training window has ended.')

        with training_lock():
            training['scratch'] = train_scratch(files, prefix, scratch_job, config, steps, updates, check)
            stage = scratch_job['stage']
            evaluations = {arm: evaluate_arm(files, prefix, arm, stage, 5000, args.eval_seed,
                                             config['eval_batch'], check) for arm in ('scratch', 'transfer')}
            write_results(files, prefix, training, evaluations, args.eval_seed, args.checkpoint)
    except BaseException as error:
        files.json(f'{prefix}/status.json', dict(phase='error', detail=str(error), updated_at=timestamp()))
        raise
    finally:
        launcher = resume_research(paused, path)
    files.json(f'{prefix}/status.json', dict(phase='completed', original_resume_launcher_pid=launcher, updated_at=timestamp()))


if __name__ == '__main__':
    main()
