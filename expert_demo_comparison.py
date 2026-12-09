"""Train intermediate Double DQN from public expert trajectories with conservative Q updates."""
from datetime import datetime, timedelta, timezone
import hashlib
from statistics import mean

from symmetry_experiment import RUN
import numpy as np
import torch

from long_range_comparison import CHECKPOINT, MODEL
from model import Replay, optimize
from minesweeper_analysis import infer, solver_action
from research_files import Files, read_json, timestamp
from research_learning import Trainer, compare, make_env
from research_runtime import ROOT, set_process_priority, training_lock
from transfer_comparison import evaluate_arm


REFERENCE = RUN / 'win_probability_matched/20261202-212051'
LABELS = {'origin': '16% 원본', 'control': '기존 DQN 이어 학습', 'win_probability': '자기 플레이 완승 확률',
          'expert_offline': '전문 시범 오프라인 강화학습'}


def collect_expert(steps, seed_base, check, progress):
    env = make_env(2)
    first = (env.height // 2) * env.width + env.width // 2
    replay = Replay(steps, env.shape)
    games = []
    wins = 0
    seed = seed_base
    while replay.size < steps:
        board = env.reset(seed=seed)
        rng = np.random.default_rng(seed)
        while not env.done and replay.size < steps:
            check()
            action = first if env.steps == 0 else solver_action(board, infer(board, env.mine_count), rng)
            following, reward, done, _ = env.step(action)
            replay.add(board, action, reward, following, done)
            board = following
            if replay.size % 500 == 0 and not done:
                progress(replay.size, len(games), wins)
        if env.done:
            wins += int(env.won)
            games.append(dict(seed=seed, steps=env.steps, won=int(env.won), opened=env.opened))
        progress(replay.size, len(games), wins)
        seed += 1
    return replay, games


def train_offline(trainer, steps, updates, cfg, check, progress):
    settings = trainer.settings
    rng = np.random.default_rng(cfg['train_seed'])
    for update in range(1, updates + 1):
        check()
        loss = optimize(trainer.net, trainer.target, trainer.optimizer, trainer.replay, settings['batch'], rng,
                        settings['gamma'], trainer.env.mine_count, conservative_weight=cfg['conservative_weight'])
        if not np.isfinite(loss):
            raise ValueError('The offline Q-learning loss became non-finite.')
        trainer.optimizer_updates += 1
        if update % (settings['target_every'] // settings['train_every']) == 0:
            trainer.target.load_state_dict(trainer.net.state_dict())
        if update % 100 == 0:
            progress(update, loss)
    trainer.steps += steps


def write_results(files, prefix, reference, plan, cfg, training, boards, metrics):
    summary = reference['results'].copy()
    failures = [board['opened_ratio'] for board in boards if not board['won']]
    summary.append(dict(arm='expert_offline', wins=metrics['wins'], games=metrics['games'], win_rate=metrics['win_rate'],
                        opened_ratio=metrics['opened_ratio'], extra_ratio=metrics['extra_ratio'],
                        failure_opened_ratio=mean(failures) if failures else None))
    paired = {}
    for arm in ('origin', 'control', 'win_probability'):
        other = files.read_csv(REFERENCE / f'{arm}_boards.csv')
        if any(a['first_opened'] != int(b['first_opened']) for a, b in zip(boards, other, strict=True)):
            raise ValueError('First-click openings must match the saved evaluations.')
        paired[arm] = compare(boards, other, cfg)
    files.csv(f'{prefix}/comparison.csv', summary)
    files.json(f'{prefix}/summary.json', dict(plan=plan, config=cfg, training=training, results=summary, paired=paired))
    lines = ['# 중급 전문 시범 오프라인 강화학습', '',
             f'16.00% 원본에서 분기해 공개판만 보는 전문 풀이기의 {training["steps"]:,} 환경 스텝을 수집했습니다. '
             f'종료 {training["complete_games"]:,}판 중 {training["expert_wins"]:,}판이 완승이었습니다. '
             '기록에는 공개판, 실제 클릭, 환경 보상, 다음 공개판과 종료 여부를 담았습니다.',
             f'Double DQN을 {training["updates"]:,}회 업데이트했습니다. 기존 보상과 8방향 Q 평균을 유지했습니다. '
             f'기록에 없는 행동의 Q값을 지나치게 높이지 않도록 보수적 Q 손실(가중치 {cfg["conservative_weight"]:g})을 '
             f'추가했고 학습률은 {cfg["offline_lr"]:g}였습니다. 새 모델은 기존 세 정책이 평가된 동일한 5,000판을 플레이했습니다.', '',
             '| 모델 | 승리 | 승률 | 전체 안전 칸 공개율 | 첫 클릭 후 추가 공개율 | 패배한 판 공개율 |',
             '|---|---:|---:|---:|---:|---:|']
    for row in summary:
        failed = f'{row["failure_opened_ratio"]:.2%}' if row['failure_opened_ratio'] is not None else '—'
        lines.append(f'| {LABELS[row["arm"]]} | {row["wins"]:,}/{row["games"]:,} | {row["win_rate"]:.2%} | '
                     f'{row["opened_ratio"]:.2%} | {row["extra_ratio"]:.2%} | {failed} |')
    change = paired['origin']
    lines.extend(['', f'16.00% 원본 대비 승률 차이는 {change["win_delta"] * 100:+.2f}%p '
                      f'(짝비교 p={change["win_p"]:.4g})였습니다.', ''])
    files.write(f'{prefix}/report.md', '\n'.join(lines).encode('utf-8'))


def main():
    config = read_json(ROOT / 'research_round3_config.json')
    files = Files(RUN, config['limits'])
    prefix = datetime.now(timezone.utc).astimezone().strftime('expert_demo_matched/%Y%m%d-%H%M%S')
    path = RUN / prefix
    path.mkdir(parents=True, exist_ok=False)
    print(f'Study directory: {path}', flush=True)
    files.space(100_000_000)
    set_process_priority('below_normal')
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    reference = read_json(REFERENCE / 'summary.json')
    plan = dict(reference['plan'], evaluation_source=REFERENCE.relative_to(RUN).as_posix())
    origin = (RUN / CHECKPOINT).read_bytes()
    settings = plan['settings']
    if (plan['model_id'] != MODEL or hashlib.sha256(origin).hexdigest() != plan['checkpoint_sha256'] or
            not settings['dihedral_policy'] or not settings['outcome_risk_policy']):
        raise ValueError('The run must use the requested preserved 16% intermediate checkpoint.')
    if any(settings[key] != value for key, value in dict(first_reward_scale=1., safe_scale=1.,
                                                       mine_penalty=-20., win_bonus=100.).items()):
        raise ValueError('The expert recording uses the original environment reward.')
    files.write(f'{prefix}/origin.pt', origin)
    del origin
    files.json(f'{prefix}/plan.json', plan)
    cfg = dict(reference['config'], expert_seed=125_500_000, offline_lr=0.00008, conservative_weight=.5)
    steps, updates = cfg['environment_steps'], cfg['optimizer_updates']
    if (reference['training']['control']['steps'], reference['training']['control']['updates']) != (steps, updates):
        raise ValueError('The saved DQN comparison must have the same step and update budget.')
    files.json(f'{prefix}/status.json', dict(phase='starting', updated_at=timestamp()))
    try:
        with training_lock():
            end = datetime.now(timezone.utc) + timedelta(minutes=90)
            cfg['deadline'] = end.isoformat()

            def check():
                if datetime.now(timezone.utc) >= end:
                    raise RuntimeError('The separate study reached its time limit.')

            def status(phase, **data):
                files.json(f'{prefix}/status.json', dict(phase=phase, updated_at=timestamp(), **data))

            status('collect_expert', steps=0, target_steps=steps)
            replay, games = collect_expert(steps, cfg['expert_seed'], check, lambda n, count, wins:
                                           status('collect_expert', steps=n, target_steps=steps, games=count, wins=wins))
            demonstrations = dict(replay.snapshot(), pos=steps % settings['buffer'])
            files.weights(f'{prefix}/expert_replay.pt', demonstrations, steps * 525 + 100_000)
            files.csv(f'{prefix}/expert_games.csv', games)
            source = files.load(path / 'origin.pt')
            trainer = Trainer(2, dict(settings, lr=cfg['offline_lr']), cfg['train_seed'], source)
            trainer.replay.restore(demonstrations)
            del replay, demonstrations
            status('train', updates=0, target_updates=updates)
            train_offline(trainer, steps, updates, cfg, check,
                          lambda n, loss: status('train', updates=n, target_updates=updates, loss=loss))
            if (trainer.steps - source['steps'], trainer.optimizer_updates - source['optimizer_updates']) != (steps, updates):
                raise ValueError('Offline training must match both budgets.')
            training = dict(steps=steps, updates=updates, complete_games=len(games),
                            expert_wins=sum(game['won'] for game in games),
                            incomplete_steps=steps-sum(game['steps'] for game in games))
            files.weights(f'{prefix}/expert_offline.pt', dict(trainer.snapshot(), expert_offline=training),
                          steps * 525 + 2_000_000)
            files.json(f'{prefix}/training.json', training)
            del source, trainer
            boards, metrics = evaluate_arm(files, prefix, 'expert_offline', 2, cfg['eval_games'],
                                           cfg['eval_seed'], config['eval_batch'], check)
            write_results(files, prefix, reference, plan, cfg, training, boards, metrics)
    except BaseException as error:
        files.json(f'{prefix}/status.json', dict(phase='error', detail=str(error), updated_at=timestamp()))
        raise
    files.json(f'{prefix}/status.json', dict(phase='completed', updated_at=timestamp()))


if __name__ == '__main__':
    main()
