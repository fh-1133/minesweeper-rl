"""Compare expert offline Q-learning with the original Q weights frozen."""
from datetime import datetime, timedelta, timezone
import hashlib
from statistics import mean

from symmetry_experiment import RUN
import torch

from expert_demo_comparison import train_offline
from long_range_comparison import CHECKPOINT, MODEL, add_policy_branch
from research_files import Files, read_json, timestamp
from research_learning import Trainer, compare
from research_runtime import ROOT, set_process_priority, training_lock
from transfer_comparison import evaluate_arm


DEMO_STUDY = RUN / 'expert_demo_matched/20261202-221347'
LABELS = {'origin': '16% 원본', 'expert_offline': '전문 시범 · Q망 전체 갱신',
          'frozen_q': '전문 시범 · 원본 Q망 고정과 보정층'}


def add_correction(trainer, boards):
    trainer.net.requires_grad_(False)
    add_policy_branch(trainer, 'q_correction', lambda net: net.enable_q_correction(), board=boards)
    trainer.target.requires_grad_(False)
    trainable = {name for name, param in trainer.net.named_parameters() if param.requires_grad}
    expected = {f'q_correction.{name}' for name, _ in trainer.net.q_correction.named_parameters()}
    if trainable != expected:
        raise ValueError('Only the correction layer may be trained.')


def write_results(files, prefix, reference, plan, cfg, training, boards, metrics):
    results = [row for row in reference['results'] if row['arm'] in ('origin', 'expert_offline')]
    failures = [row['opened_ratio'] for row in boards if not row['won']]
    results.append(dict(arm='frozen_q', wins=metrics['wins'], games=metrics['games'], win_rate=metrics['win_rate'],
                        opened_ratio=metrics['opened_ratio'], extra_ratio=metrics['extra_ratio'],
                        failure_opened_ratio=mean(failures) if failures else None))
    paired = {}
    for arm, directory in (('origin', RUN / plan['evaluation_source']), ('expert_offline', DEMO_STUDY)):
        other = files.read_csv(directory / f'{arm}_boards.csv')
        if any(a['first_opened'] != int(b['first_opened']) for a, b in zip(boards, other, strict=True)):
            raise ValueError('First-click openings must match the stored evaluations.')
        paired[arm] = compare(boards, other, cfg)
    files.csv(f'{prefix}/comparison.csv', results)
    files.json(f'{prefix}/summary.json', dict(plan=plan, config=cfg, training=training, results=results, paired=paired))
    lines = ['# 중급 전문 시범에서 Q망 고정과 보정층 비교', '',
             f'두 학습 방식은 16.00% 원본과 이전 전문 시범 {training["steps"]:,}스텝을 공유했습니다. '
             f'같은 보상과 8방향 Q 평균, 학습률 {cfg["offline_lr"]:g}, 보수적 Q 손실 가중치 '
             f'{cfg["conservative_weight"]:g}, {training["updates"]:,}회 업데이트를 적용했습니다.',
             '새 방식은 원본 Q망을 고정하고 특징 맵에 작은 1×1 합성곱 보정층을 추가했습니다. '
             '초기 보정값은 0이었습니다. 학습 후에도 기존 Q망의 모든 가중치가 원본과 일치함을 확인했습니다. '
             '학습 시범과 겹치지 않는 기존 5,000판에서 정책을 평가했습니다.', '',
             '| 모델 | 승리 | 승률 | 전체 안전 칸 공개율 | 첫 클릭 후 추가 공개율 | 패배한 판 공개율 |',
             '|---|---:|---:|---:|---:|---:|']
    for row in results:
        failed = f'{row["failure_opened_ratio"]:.2%}' if row['failure_opened_ratio'] is not None else '—'
        lines.append(f'| {LABELS[row["arm"]]} | {row["wins"]:,}/{row["games"]:,} | {row["win_rate"]:.2%} | '
                     f'{row["opened_ratio"]:.2%} | {row["extra_ratio"]:.2%} | {failed} |')
    whole, original = paired['expert_offline'], paired['origin']
    lines.extend(['', f'보정층의 승률 차이는 전체 Q망 갱신 대비 {whole["win_delta"] * 100:+.2f}%p '
                      f'(짝비교 p={whole["win_p"]:.4g}), 원본 대비 {original["win_delta"] * 100:+.2f}%p '
                      f'(p={original["win_p"]:.4g})였습니다.', ''])
    files.write(f'{prefix}/report.md', '\n'.join(lines).encode('utf-8'))


def main():
    config = read_json(ROOT / 'research_round3_config.json')
    files = Files(RUN, config['limits'])
    prefix = datetime.now(timezone.utc).astimezone().strftime('frozen_q_demo_matched/%Y%m%d-%H%M%S')
    path = RUN / prefix
    path.mkdir(parents=True, exist_ok=False)
    print(f'Study directory: {path}', flush=True)
    files.space(100_000_000)
    set_process_priority('below_normal')
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    reference = read_json(DEMO_STUDY / 'summary.json')
    cfg = reference['config'].copy()
    steps, updates = cfg['environment_steps'], cfg['optimizer_updates']
    plan = dict(reference['plan'], demonstration_source=(DEMO_STUDY / 'expert_replay.pt').relative_to(RUN).as_posix())
    origin = (RUN / CHECKPOINT).read_bytes()
    if (plan['model_id'] != MODEL or hashlib.sha256(origin).hexdigest() != plan['checkpoint_sha256'] or
            (steps, updates, cfg['eval_games']) != (12000, 3000, 5000) or
            (reference['training']['steps'], reference['training']['updates']) != (steps, updates)):
        raise ValueError('The study must match the previous checkpoint and training budgets.')
    demo_bytes = (RUN / plan['demonstration_source']).read_bytes()
    plan['demonstration_sha256'] = hashlib.sha256(demo_bytes).hexdigest()
    files.write(f'{prefix}/origin.pt', origin)
    files.write(f'{prefix}/expert_replay.pt', demo_bytes)
    del origin, demo_bytes
    files.json(f'{prefix}/plan.json', plan)
    files.json(f'{prefix}/status.json', dict(phase='starting', updated_at=timestamp()))
    try:
        with training_lock():
            end = datetime.now(timezone.utc) + timedelta(minutes=90)
            cfg['deadline'] = end.isoformat()

            def check():
                if datetime.now(timezone.utc) >= end:
                    raise RuntimeError('The separate study reached its time limit.')

            def progress(update, loss):
                files.json(f'{prefix}/status.json', dict(phase='train', updates=update, target_updates=updates,
                                                        loss=loss, updated_at=timestamp()))

            source = files.load(path / 'origin.pt')
            demo = files.load(path / 'expert_replay.pt')
            if demo['size'] != steps or demo['pos'] != steps:
                raise ValueError('The same complete expert replay is required.')
            trainer = Trainer(2, dict(plan['settings'], lr=cfg['offline_lr']), cfg['train_seed'], source)
            trainer.replay.restore(demo)
            add_correction(trainer, demo['arrays'][0][1:9])
            del demo
            progress(0, None)
            train_offline(trainer, steps, updates, cfg, check, progress)
            state = trainer.snapshot()
            if any(not torch.equal(weight, state['online'][name]) for name, weight in source['online'].items()):
                raise ValueError('Original online Q weights changed during correction training.')
            correction_steps = {int(trainer.optimizer.state[param]['step']) for param in trainer.net.q_correction.parameters()}
            if (state['steps'] - source['steps'], state['optimizer_updates'] - source['optimizer_updates'],
                    correction_steps) != (steps, updates, {updates}):
                raise ValueError('Correction training did not match the update budget.')
            training = dict(reference['training'], frozen_source=True,
                            trainable_parameters=sum(param.numel() for param in trainer.net.q_correction.parameters()))
            files.weights(f'{prefix}/frozen_q.pt', dict(state, frozen_q_demo=training), steps * 525 + 2_000_000)
            files.json(f'{prefix}/training.json', training)
            del state, trainer, source
            boards, metrics = evaluate_arm(files, prefix, 'frozen_q', 2, cfg['eval_games'], cfg['eval_seed'],
                                           config['eval_batch'], check)
            write_results(files, prefix, reference, plan, cfg, training, boards, metrics)
    except BaseException as error:
        files.json(f'{prefix}/status.json', dict(phase='error', detail=str(error), updated_at=timestamp()))
        raise
    files.json(f'{prefix}/status.json', dict(phase='completed', updated_at=timestamp()))


if __name__ == '__main__':
    main()
