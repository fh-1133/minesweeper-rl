"""Learn final win probability from the preserved intermediate policy's own games."""
from datetime import datetime, timedelta, timezone
import hashlib
from statistics import mean

from symmetry_experiment import RUN
import numpy as np
import torch
from torch.nn import functional as F

from env import HIDDEN
from long_range_comparison import CHECKPOINT, MODEL
from model import WinProbabilityHead, load_model
from research_files import Files, read_json, timestamp
from research_learning import compare, make_env
from research_runtime import ROOT, set_process_priority, training_lock
from transfer_comparison import evaluate_arm


PREVIOUS = RUN / 'public_attention_matched/20261202-200414'
ARMS = ('origin', 'control', 'win_probability')


@torch.no_grad()
def collect_games(policy, step_limit, seed_base, batch_size, check, progress):
    example = make_env(2)
    first = (example.height // 2) * example.width + example.width // 2
    steps, next_seed, discarded = 0, seed_base, 0
    episodes, states, actions, labels = [], [], [], []

    def record(seed, game, moves):
        episodes.append(dict(seed=seed, won=int(game.won), opened=game.opened, steps=game.steps))
        for board, action in moves:
            states.append(board)
            actions.append(action)
            labels.append(int(game.won))

    while steps < step_limit:
        check()
        active = []
        for _ in range(min(batch_size, step_limit - steps)):
            game = make_env(2)
            seed = next_seed
            next_seed += 1
            before = game.reset(seed=seed)
            board, _, _, _ = game.step(first)
            steps += 1
            moves = [(before, first)]
            if game.done:
                record(seed, game, moves)
            else:
                active.append((seed, game, board, moves))
        while active and steps < step_limit:
            check()
            count = min(len(active), step_limit - steps)
            batch = torch.from_numpy(np.stack([entry[2] for entry in active[:count]]))
            legal = batch.flatten(1) == HIDDEN
            choices = policy(batch, example.mine_count).masked_fill(~legal, -torch.inf).argmax(1).tolist()
            remaining = active[count:]
            for (seed, game, board, moves), action in zip(active[:count], choices, strict=True):
                moves.append((board, action))
                after, _, _, _ = game.step(action)
                steps += 1
                if game.done:
                    record(seed, game, moves)
                else:
                    remaining.append((seed, game, after, moves))
            active = remaining
        discarded += sum(len(moves) for _, _, _, moves in active)
        progress(steps, len(episodes), sum(row['won'] for row in episodes))
    if len(states) + discarded != step_limit or len(set(labels)) != 2:
        raise ValueError('Self-play must account for every environment step and contain both outcomes.')
    return dict(states=torch.from_numpy(np.stack(states)), actions=torch.tensor(actions),
                won=torch.tensor(labels, dtype=torch.float32)), episodes, discarded


@torch.no_grad()
def cache_features(value, head, data, check):
    local, context = [], []
    for boards, actions in zip(data['states'].split(64), data['actions'].split(64), strict=True):
        check()
        _, features = value.q_map(boards, 40, with_features=True)
        selected = features.flatten(2)[torch.arange(len(boards)), :, actions]
        local.append(selected)
        context.append(head.context_input(features, boards, 40))
    return torch.cat(local), torch.cat(context)


def train_win_head(policy, data, config, check, progress):
    torch.manual_seed(config['train_seed'])
    head = WinProbabilityHead()
    optimizer = torch.optim.Adam(head.parameters(), lr=config['head_lr'])
    local, context = cache_features(policy.members[0].value_net, head, data, check)
    labels = data['won']
    rng = torch.Generator().manual_seed(config['train_seed'])
    for update in range(1, config['optimizer_updates'] + 1):
        check()
        sample = torch.randint(len(labels), (config['head_batch'],), generator=rng)
        logits = head(local[sample], context[sample])
        loss = F.binary_cross_entropy_with_logits(logits, labels[sample])
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
        if update % 100 == 0:
            progress(update, loss.item())
    return dict(head=head.state_dict(), optimizer=optimizer.state_dict(), weight=config['win_weight'], updates=update)


def write_results(files, prefix, plan, cfg, training, evaluations):
    table = []
    for arm in ARMS:
        boards, metrics = evaluations[arm]
        failures = [row['opened_ratio'] for row in boards if not row['won']]
        table.append(dict(arm=arm, wins=metrics['wins'], games=metrics['games'], win_rate=metrics['win_rate'],
                          opened_ratio=metrics['opened_ratio'], extra_ratio=metrics['extra_ratio'],
                          failure_opened_ratio=mean(failures) if failures else None))
    origin = evaluations['origin'][0]
    for arm in ('control', 'win_probability'):
        if any(a['first_opened'] != b['first_opened'] for a, b in zip(origin, evaluations[arm][0], strict=True)):
            raise ValueError('Each model must have the same first-click openings.')
    comparisons = {name: compare(evaluations[a][0], evaluations[b][0], cfg) for name, a, b in (
        ('control_vs_origin', 'control', 'origin'), ('win_probability_vs_control', 'win_probability', 'control'),
        ('win_probability_vs_origin', 'win_probability', 'origin'),
    )}
    files.csv(f'{prefix}/comparison.csv', table)
    files.json(f'{prefix}/summary.json', dict(plan=plan, config=cfg, training=training, results=table, paired=comparisons))
    own = training['win_probability']
    lines = ['# 중급 자기 플레이 완승 확률 비교', '',
             '정규 검증 승률 16.00%의 정책에서 분기했습니다. 기존 이어 학습 모델은 같은 원본에서 '
             f'{cfg["environment_steps"]:,}스텝과 {cfg["optimizer_updates"]:,}회 업데이트를 완료한 보존 모델입니다. '
             '새 방식은 그만큼의 환경 스텝을 원본의 자기 플레이에 사용하고, 실제 누른 칸과 최종 승패로 완승 확률을 학습했습니다. '
             '원본 Q 가중치, 보상 설정과 8방향 Q 평균을 유지했습니다.',
             f'자기 플레이 종료 {own["complete_games"]:,}판 중 {own["wins"]:,}판을 이겼습니다. '
             f'완승 판의 선택 {own["winning_actions"]:,}개와 패배 판의 선택 {own["losing_actions"]:,}개가 완승 확률 학습에 포함됐습니다. '
             f'예산 끝에 미완료인 판의 {own["incomplete_steps"]:,}스텝은 환경 예산에 포함했습니다.', '',
             '| 모델 | 승리 | 승률 | 전체 안전 칸 공개율 | 첫 클릭 후 추가 공개율 | 패배한 판 공개율 |',
             '|---|---:|---:|---:|---:|---:|']
    for row, label in zip(table, ('16% 원본', '기존 DQN 이어 학습', '완승 확률 추가'), strict=True):
        failed = f'{row["failure_opened_ratio"]:.2%}' if row['failure_opened_ratio'] is not None else '—'
        lines.append(f'| {label} | {row["wins"]:,}/{row["games"]:,} | {row["win_rate"]:.2%} | '
                     f'{row["opened_ratio"]:.2%} | {row["extra_ratio"]:.2%} | {failed} |')
    lines.extend(['', '세 정책을 동일한 중앙 첫 클릭, 동일한 새 5,000판에서 평가했습니다. 완승 확률은 원본의 '
                      '8방향 점수 상위 미공개 8칸을 재평가하는 데 사용했습니다.', ''])
    reference = comparisons['win_probability_vs_origin']
    continued = comparisons['win_probability_vs_control']
    lines.extend([f'완승 확률 모델은 원본 대비 승률 {reference["win_delta"] * 100:+.2f}%p '
                  f'(짝비교 p={reference["win_p"]:.5g}), 기존 이어 학습 대비 '
                  f'{continued["win_delta"] * 100:+.2f}%p (p={continued["win_p"]:.3g})였습니다. '
                  f'기존 짝비교 기준은 p<{cfg["paired_alpha"]:g}입니다.', ''])
    files.write(f'{prefix}/report.md', '\n'.join(lines).encode('utf-8'))


def main():
    config = read_json(ROOT / 'research_round3_config.json')
    files = Files(RUN, config['limits'])
    prefix = datetime.now(timezone.utc).astimezone().strftime('win_probability_matched/%Y%m%d-%H%M%S')
    path = RUN / prefix
    path.mkdir(parents=True, exist_ok=False)
    print(f'Study directory: {path}', flush=True)
    files.space(100_000_000)
    set_process_priority('below_normal')
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    previous = read_json(PREVIOUS / 'summary.json')
    plan = dict(previous['plan'], control_source=(PREVIOUS / 'control.pt').relative_to(RUN).as_posix())
    original = (RUN / CHECKPOINT).read_bytes()
    training = {'control': previous['training']['control']}
    cfg = dict(previous['config'], eval_seed=125_000_000, rollout_seed=124_500_000, win_weight=12.,
               head_batch=64, head_lr=0.0005)
    steps, updates = cfg['environment_steps'], cfg['optimizer_updates']
    if (plan['model_id'] != MODEL or hashlib.sha256(original).hexdigest() != plan['checkpoint_sha256'] or
            not plan['settings']['dihedral_policy'] or training['control']['settings'] != plan['settings'] or
            (training['control']['steps'], training['control']['updates'], cfg['eval_games']) != (steps, updates, 5000)):
        raise ValueError('The original and control must match the 16% model and requested budgets.')
    files.write(f'{prefix}/origin.pt', original)
    del original
    files.write(f'{prefix}/control.pt', (RUN / plan['control_source']).read_bytes())
    files.json(f'{prefix}/plan.json', plan)
    files.json(f'{prefix}/status.json', dict(phase='starting', updated_at=timestamp()))
    try:
        with training_lock():
            end = datetime.now(timezone.utc) + timedelta(hours=3)
            cfg['deadline'] = end.isoformat()

            def check():
                if datetime.now(timezone.utc) >= end:
                    raise RuntimeError('The separate study reached its time limit.')

            def status(phase, **data):
                files.json(f'{prefix}/status.json', dict(phase=phase, updated_at=timestamp(), **data))

            source = files.load(path / 'origin.pt')
            control = files.load(path / 'control.pt')
            if (control['steps'] - source['steps'], control['optimizer_updates'] - source['optimizer_updates']) != (steps, updates):
                raise ValueError('The saved control does not match the environment or update budget.')
            del control
            policy = load_model(path / 'origin.pt').requires_grad_(False)
            status('self_play', steps=0, target_steps=steps)
            data, episodes, discarded = collect_games(
                policy, steps, cfg['rollout_seed'], config['eval_batch'], check,
                lambda n, games, wins: status('self_play', steps=n, target_steps=steps, games=games, wins=wins))
            files.csv(f'{prefix}/self_play_games.csv', episodes)
            files.weights(f'{prefix}/self_play.pt', data, 10_000_000)
            status('train', updates=0, target_updates=updates)
            spec = train_win_head(policy, data, cfg, check,
                                  lambda n, loss: status('train', updates=n, target_updates=updates, bce=loss))
            if spec['updates'] != updates or any(int(state['step']) != updates for state in spec['optimizer']['state'].values()):
                raise ValueError('The separate win head must perform the same number of updates as the control.')
            wins = int(data['won'].sum())
            training['win_probability'] = dict(steps=steps, updates=updates, complete_games=len(episodes),
                                                wins=sum(row['won'] for row in episodes), winning_actions=wins,
                                                losing_actions=len(data['won']) - wins, incomplete_steps=discarded)
            source['win_probability_policy'] = spec
            files.weights(f'{prefix}/win_probability.pt', source, (path / 'origin.pt').stat().st_size + 500_000)
            files.json(f'{prefix}/training.json', training)
            del source, policy, data, spec
            evaluations = {arm: evaluate_arm(files, prefix, arm, 2, cfg['eval_games'], cfg['eval_seed'],
                                             config['eval_batch'], check) for arm in ('control', 'win_probability', 'origin')}
            write_results(files, prefix, plan, cfg, training, evaluations)
    except BaseException as error:
        files.json(f'{prefix}/status.json', dict(phase='error', detail=str(error), updated_at=timestamp()))
        raise
    files.json(f'{prefix}/status.json', dict(phase='completed', updated_at=timestamp()))


if __name__ == '__main__':
    main()
