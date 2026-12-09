"""Compare a wider Q-map receptive field against the existing intermediate policy."""
import argparse
from datetime import datetime, timezone
import hashlib

from symmetry_experiment import RUN, pause_research, resume_research, train_arm
import torch

from research_files import Files, read_json, timestamp
from research_gui_data import parse_time
from research_learning import compare, make_env
from research_runtime import ROOT, set_process_priority, training_lock
from transfer_comparison import evaluate_arm


MODEL = 's2-p04-control'
CHECKPOINT = 'models/checkpoints/resume-00002627.pt'
ARMS = ('control', 'long_range')


def add_long_range(trainer):
    add_policy_branch(trainer, 'long_range', lambda net: net.enable_long_range())


def add_policy_branch(trainer, name, enable, *, board=None):
    mines = trainer.env.mine_count
    if board is None:
        env = make_env(2)
        env.reset(seed=121_100_000)
        observed, _, _, _ = env.step(8 * env.width + 8)
        board = torch.from_numpy(observed).unsqueeze(0)
    with torch.no_grad():
        online = trainer.policy(board, mines)
        target = trainer.target(board, mines)
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(20261202)
        enable(trainer.net)
        enable(trainer.target)
    branch = getattr(trainer.net, name)
    getattr(trainer.target, name).load_state_dict(branch.state_dict())
    trainer.target.eval()
    trainer.optimizer.add_param_group({'params': branch.parameters()})
    with torch.no_grad():
        if (not torch.equal(online, trainer.policy(board, mines)) or
                not torch.equal(target, trainer.target(board, mines))):
            raise ValueError('The added convolution must preserve the initial Q outputs exactly.')


def write_results(files, prefix, plan, cfg, results, evaluations):
    rows = []
    for arm in ARMS:
        boards, metrics = evaluations[arm]
        safe = metrics['safe_cells']
        late_losses = sum(not row['won'] and 5 * row['opened'] >= 4 * safe for row in boards)
        rows.append(dict(arm=arm, steps=results[arm]['steps'], updates=results[arm]['updates'],
                         wins=metrics['wins'], games=metrics['games'], win_rate=metrics['win_rate'],
                         losses_after_80_percent=late_losses, extra_ratio=metrics['extra_ratio']))
    original, candidate = (evaluations[arm][0] for arm in ARMS)
    if any(a['first_opened'] != b['first_opened'] for a, b in zip(candidate, original, strict=True)):
        raise ValueError('The matched boards did not have identical first-click openings.')
    paired = compare(candidate, original, cfg)
    files.csv(f'{prefix}/comparison.csv', rows)
    files.json(f'{prefix}/summary.json', dict(plan=plan, config=cfg, training=results, comparison=rows, paired=paired))
    lines = ['# 중급에서 더 넓은 범위를 보는 합성곱 비교', '',
             f'두 실험은 검증 16.00%의 전체 체크포인트 `{MODEL}`에서 함께 시작했습니다. 보상, 8방향 Q 평균 및 '
             '학습된 위험 점수를 유지했습니다. 후보는 팽창률 2와 4의 3×3 합성곱을 추가했습니다. '
             '이 경로의 초기 출력은 0이며, Q값을 계산하는 지역 범위를 이론상 11×11에서 23×23으로 넓힙니다.',
             f'각 {cfg["environment_steps"]:,}스텝, {cfg["optimizer_updates"]:,}회 업데이트로 맞췄습니다. '
             '기존 검증과 분리한 동일 5,000판에서 중앙 첫 클릭을 사용했습니다. '
             '마지막 열은 안전 칸 216개 중 173개 이상을 열고 패배한 판을 셉니다.', '',
             '| 조건 | 승리 | 승률 | 80% 이상 공개 후 패배 |', '|---|---:|---:|---:|']
    for row, label in zip(rows, ('기존 합성곱', '넓은 범위의 합성곱 추가'), strict=True):
        lines.append(f'| {label} | {row["wins"]:,}/{row["games"]:,} | {row["win_rate"]:.2%} | '
                     f'{row["losses_after_80_percent"]:,} |')
    lines.extend(['', f'새 구조의 승률 차이는 {paired["win_delta"] * 100:+.2f}%p '
                      f'(같은 평가판의 승패 짝비교 p={paired["win_p"]:.3g})입니다.', ''])
    files.write(f'{prefix}/report.md', '\n'.join(lines).encode('utf-8'))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--after-experiment', required=True)
    args = parser.parse_args()
    config = read_json(ROOT / 'research_round3_config.json')
    files = Files(RUN, config['limits'])
    prefix = datetime.now(timezone.utc).astimezone().strftime('long_range_matched/%Y%m%d-%H%M%S')
    path = RUN / prefix
    path.mkdir(parents=True, exist_ok=False)
    print(f'Study directory: {path}', flush=True)
    files.space(100_000_000)
    set_process_priority('below_normal')
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    model = read_json(RUN / f'experiments/{MODEL}/result.json')
    settings = model['settings']
    original = files.load(CHECKPOINT)
    deployed = files.load(model['model'])
    if (model['stage'] != 2 or model['metrics']['win_rate'] != .16 or not settings['dihedral_policy'] or
            not settings['outcome_risk_policy'] or 'long_range.0.weight' in original['online'] or
            original['online'].keys() != deployed['online'].keys() or any(
                not torch.equal(value, deployed['online'][key]) for key, value in original['online'].items())):
        raise ValueError('The complete checkpoint must match the existing 16.00% intermediate policy.')
    if original['replay']['size'] < max(settings['warmup'], settings['batch']) or settings['train_every'] != 4:
        raise ValueError('The comparison requires a warm replay buffer and one update per four steps.')
    del original, deployed
    data = (RUN / CHECKPOINT).read_bytes()
    plan = dict(stage=2, model_id=MODEL, source_checkpoint=CHECKPOINT, settings=settings,
                checkpoint_sha256=hashlib.sha256(data).hexdigest())
    files.write(f'{prefix}/origin.pt', data)
    del data
    files.json(f'{prefix}/plan.json', plan)
    files.json(f'{prefix}/status.json', dict(phase='waiting', experiment=args.after_experiment, updated_at=timestamp()))
    paused = pause_research(args.after_experiment)
    try:
        files.json(f'{prefix}/paused.json', paused)
        saved = paused['saved']['checkpoint']
        files.write(f'{prefix}/main-before-comparison.pt', (RUN / saved).read_bytes())
        end = parse_time(paused['budget_end'])
        cfg = dict(train_seed=60, eval_seed=121_000_000, eval_games=5000, environment_steps=12_000,
                   optimizer_updates=3_000, paired_alpha=config['paired_alpha'], win_tie_margin=config['win_tie_margin'],
                   min_post_gain=config['min_post_gain'], deadline=paused['budget_end'])

        def check():
            if end and datetime.now(timezone.utc) >= end:
                raise RuntimeError('The original training window has ended.')

        with training_lock():
            results = {arm: train_arm(files, prefix, path, plan, cfg, arm, settings=settings,
                                     adapt=add_long_range if arm == 'long_range' else None) for arm in ARMS}
            files.json(f'{prefix}/training.json', results)
            evaluations = {arm: evaluate_arm(files, prefix, arm, 2, cfg['eval_games'], cfg['eval_seed'],
                                             config['eval_batch'], check) for arm in ARMS}
            write_results(files, prefix, plan, cfg, results, evaluations)
    except BaseException as error:
        files.json(f'{prefix}/status.json', dict(phase='error', detail=str(error), updated_at=timestamp()))
        raise
    finally:
        launcher = resume_research(paused, path)
    files.json(f'{prefix}/status.json', dict(phase='completed', original_resume_launcher_pid=launcher, updated_at=timestamp()))


if __name__ == '__main__':
    main()
