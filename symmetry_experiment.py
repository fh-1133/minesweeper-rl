"""Compare controlled augmentation or learning-rate changes from a full training checkpoint."""
import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
from statistics import mean
import subprocess
import sys
from time import monotonic, process_time, sleep

from research_runtime import ROOT, limit_native_threads, set_process_priority, training_lock

limit_native_threads(2)
import torch

from research_files import Files, timestamp
from research_gui_data import health, parse_time
from research_learning import Trainer, compare, evaluate

RUN = ROOT / 'research_round3'
EXPERIMENTS = RUN / 'symmetry_four_cpu'
STEP_EXPERIMENTS = RUN / 'symmetry_four_steps'
LR_EXPERIMENTS = RUN / 'learning_rate_matched'
NSTEP_EXPERIMENTS = RUN / 'nstep_matched'
BOOTSTRAP_EXPERIMENTS = RUN / 'bootstrap_matched'
RANDOM_VIEW_EXPERIMENTS = RUN / 'random_view_matched'
FROZEN_FEATURE_EXPERIMENTS = RUN / 'frozen_features_matched'
SOFT_TARGET_EXPERIMENTS = RUN / 'soft_target_matched'
PREDICTION_EXPERIMENTS = RUN / 'prediction_matched'
SETTING_EXPERIMENTS = RUN / 'setting_replication'
SAFETY_OUTCOME_EXPERIMENTS = RUN / 'outcome_safety_matched'
TRAIN_SEED = 45
EVAL_SEED = 83_000_000
ARMS = ('control', 'four_directions')


def read_json(path):
    return json.loads(path.read_text(encoding='utf-8'))


def pause_research(after_experiment=None):
    status_path = RUN / 'status.json'
    if not status_path.is_file():
        if after_experiment:
            raise RuntimeError('No live experiment is available to wait for.')
        return None
    status = read_json(status_path)
    state, alive = health(status)
    if state == 'stopped' or (state == 'dead' and alive is False):
        if after_experiment:
            raise RuntimeError('The original run is already stopped.')
        return None
    if status.get('status') != '실행 중':
        raise RuntimeError('Cannot verify the current training state.')
    if after_experiment:
        result = RUN / 'experiments' / after_experiment / 'result.json'
        print(f'Waiting for {after_experiment} to finish validation.', flush=True)
        while True:
            current = read_json(status_path)
            if current.get('run_token') != status['run_token'] or current.get('status') != '실행 중':
                raise RuntimeError('The original run stopped or changed while waiting for the experiment.')
            if result.is_file() and any(row['id'] == after_experiment for row in read_json(RUN / 'research_state.json')['results']):
                break
            if health(current)[1] is False:
                raise RuntimeError('The original research process exited while waiting for validation.')
            sleep(3)
    subprocess.run([sys.executable, '-X', 'utf8', str(ROOT / 'auto_research.py'),
                    '--run-dir', str(RUN), '--stop'], cwd=ROOT, check=True)
    timeout = monotonic() + 90
    while monotonic() < timeout:
        current = read_json(status_path)
        if current.get('run_token') != status['run_token']:
            raise RuntimeError('The original process was replaced before the comparison.')
        saved = current.get('saved') or {}
        if current.get('status') == '종료':
            if not saved.get('complete') or not (RUN / saved['checkpoint']).is_file():
                raise RuntimeError('The original process stopped without a verified full checkpoint.')
            try:
                with training_lock():
                    return current
            except SystemExit:
                pass  # The original process may still be writing its final report.
        if current.get('status') == '오류로 종료':
            raise RuntimeError('The original process reported a shutdown error.')
        sleep(.25)
    raise RuntimeError('Timed out waiting for safe shutdown of the original process.')


def resume_research(status, path, until=None):
    if status is None:
        return None
    end = until or parse_time(status.get('budget_end'))
    if end and end <= datetime.now(timezone.utc):
        print('Original run window ended; the checkpoint is available for manual resume.', flush=True)
        return None
    args = [sys.executable, '-X', 'utf8', '-u', str(ROOT / 'auto_research.py'),
            '--run-dir', str(RUN), '--config', str(ROOT / 'research_round3_config.json'),
            '--window-start', status['budget_start'], '--threads', str(status['torch_threads']),
            '--priority', status.get('priority') or 'below_normal']
    hours = (end - parse_time(status['budget_start'])).total_seconds() / 3600 if until else status['max_hours']
    args += ['--unlimited'] if hours is None else ['--hours', str(hours)]
    with (path / 'resume.log').open('ab') as log:
        launcher = subprocess.Popen(args, cwd=ROOT, creationflags=getattr(subprocess, 'CREATE_NO_WINDOW', 0),
                                    stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT)
    return launcher.pid


def save_progress(files, prefix, arm, cfg, wall, start, cpu, games, steps, updates, loss, epsilon):
    progress = dict(phase='train', arm=arm, target_cpu_seconds=cfg.get('cpu_seconds'), cpu_seconds=cpu,
                    target_steps=cfg.get('environment_steps'), target_updates=cfg.get('optimizer_updates'),
                    wall_seconds=monotonic() - wall, games=games, steps=steps, updates=updates,
                    mean_loss=loss / updates if updates else None, epsilon=epsilon,
                    initial_steps=start, updated_at=timestamp())
    files.json(f'{prefix}/status.json', progress)
    return progress


def policy_checkpoint(payload, settings):
    if settings.get('dihedral_policy'):
        payload['q_ensemble'] = {'members': [payload['online']], 'reflected': False, 'dihedral': True}
    return payload


def train_arm(files, prefix, path, plan, cfg, arm, settings=None, *, adapt=None):
    if settings is None:
        settings = dict(plan['settings'], augment_all_flips=arm == 'four_directions')
    seed = cfg['train_seed']
    trainer = Trainer(plan['stage'], settings, seed, files.load(path / 'origin.pt'))
    if adapt is not None:
        adapt(trainer)
    start = trainer.steps
    lifetime = {'steps': 0}
    games, updates, loss, cpu, recent, epsilon = 0, 0, 0., 0., 0., None
    wall = monotonic()
    cpu_budget = cfg.get('cpu_seconds')
    step_budget = cfg.get('environment_steps')
    milestones = cfg.get('milestones', {})
    starting_updates = trainer.optimizer_updates
    checkpoint_cpu = 0.
    stop_at = parse_time(cfg.get('deadline'))

    def save_average(steps, updates, suffix=''):
        if trainer.ema_online is not None:
            average = policy_checkpoint(dict(online=trainer.ema_online, stage=plan['stage'],
                                             steps=steps, updates=updates), settings)
            files.weights(f'{prefix}/{arm}-ema{suffix}.pt', average, 500_000)

    def capture_step():
        nonlocal checkpoint_cpu
        steps = lifetime['steps']
        if steps not in milestones or steps == step_budget:
            return
        start_save = process_time()
        updates = trainer.optimizer_updates - starting_updates
        if updates != milestones[steps]:
            raise RuntimeError(f'{arm} failed to match {updates} updates at step {steps}.')
        weights = policy_checkpoint(dict(online=trainer.net.state_dict(), stage=plan['stage'],
                                         steps=steps, updates=updates), settings)
        files.weights(f'{prefix}/{arm}-{steps}.pt', weights, 500_000)
        save_average(steps, updates, f'-{steps}')
        checkpoint_cpu += process_time() - start_save

    save_progress(files, prefix, arm, cfg, wall, start, cpu, games, 0, updates, loss, epsilon)
    while (lifetime['steps'] < step_budget if step_budget is not None else cpu < cpu_budget):
        if stop_at and datetime.now(timezone.utc) >= stop_at:
            raise RuntimeError('The study reached its deadline.')
        start_game = process_time()
        prior_checkpoint_cpu = checkpoint_cpu
        remaining_steps = step_budget - lifetime['steps'] if step_budget is not None else None
        remaining_cpu = cpu_budget - cpu if cpu_budget is not None else None

        def stop_playing():
            return process_time() - start_game >= remaining_cpu

        _, loss_sum, count, last_epsilon, done = trainer.play(
            seed, plan['stage'], 1, games, lifetime, step_budget=remaining_steps,
            stop_playing=stop_playing if remaining_cpu is not None else None,
            on_step=capture_step if milestones else None)
        cpu += process_time() - start_game - (checkpoint_cpu - prior_checkpoint_cpu)
        games += int(done)
        updates += count
        loss += loss_sum
        if last_epsilon is not None:
            epsilon = last_epsilon
        if cpu - recent >= 15 or not done:
            save_progress(files, prefix, arm, cfg, wall, start, cpu, games, lifetime['steps'], updates, loss, epsilon)
            recent = cpu
    if not updates:
        raise RuntimeError(f'{arm} completed no training updates.')
    if step_budget is not None and (lifetime['steps'] != step_budget or updates != cfg['optimizer_updates']):
        raise RuntimeError(f'{arm} failed to match {step_budget} steps and {cfg["optimizer_updates"]} updates.')
    snapshot = policy_checkpoint(trainer.snapshot(), settings)
    estimate = trainer.replay.size * (2 * trainer.env.n_actions + 13) + 2_000_000
    files.weights(f'{prefix}/{arm}.pt', snapshot, estimate)
    save_average(lifetime['steps'], updates)
    progress = save_progress(files, prefix, arm, cfg, wall, start, cpu, games, lifetime['steps'], updates, loss, epsilon)
    return dict(progress, settings=settings, sampled_transitions=updates * settings['batch'],
                network_examples=updates * settings['batch'] * (4 if settings.get('augment_all_flips') else 1))


def evaluate_checkpoint(files, prefix, path, plan, cfg, name):
    from model import load_model
    files.json(f'{prefix}/status.json', dict(phase='evaluate', arm=name, updated_at=timestamp()))
    if name == 'origin' and plan['settings'].get('dihedral_policy'):
        model = load_model(path / 'origin-model.pt')
    else:
        model = load_model(path / f'{name}.pt')
    stop_at = parse_time(cfg.get('deadline'))
    audit = None
    if cfg.get('audit_safe_losses'):
        from minesweeper_analysis import infer
        loss_audit = {}

        def audit(seed, board, action, mine_count):
            facts = infer(board, mine_count)
            loss_audit[seed] = (int(bool(facts.safe)), int(action in facts.mines))

    def check_deadline():
        if stop_at and datetime.now(timezone.utc) >= stop_at:
            raise RuntimeError('The study reached its deadline.')

    rows, metrics = evaluate(plan['stage'], model, cfg['eval_games'], 32, cfg['eval_seed'], check_deadline, on_loss=audit)
    if audit is not None:
        for row in rows:
            missed, mined = loss_audit.get(row['seed'], (0, 0))
            row.update(missed_safe_loss=missed, proven_mine_loss=mined)
        metrics.update(missed_safe_losses=sum(row['missed_safe_loss'] for row in rows),
                       proven_mine_losses=sum(row['proven_mine_loss'] for row in rows))
    files.csv(f'{prefix}/{name}_boards.csv', rows)
    return rows, metrics


def run_comparison(files, prefix, path, plan, cfg):
    by_arm = {arm: train_arm(files, prefix, path, plan, cfg, arm) for arm in ARMS}
    evaluations = {arm: evaluate_checkpoint(files, prefix, path, plan, cfg, arm) for arm in ('origin', *ARMS)}
    a, b = evaluations[ARMS[1]][0], evaluations[ARMS[0]][0]
    comparison = compare(a, b, dict(paired_alpha=.01, win_tie_margin=.005, min_post_gain=.002))
    summary = dict(plan=plan, config=cfg, results={arm: dict(training=by_arm.get(arm), evaluation=metrics)
                                                for arm, (_, metrics) in evaluations.items()}, comparison=comparison)
    files.json(f'{prefix}/summary.json', summary)
    rows = []
    for arm, (_, metrics) in evaluations.items():
        train = by_arm.get(arm, {})
        rows.append(dict(arm=arm, cpu_seconds=train.get('cpu_seconds'), steps=train.get('steps'),
                         updates=train.get('updates'), network_examples=train.get('network_examples'),
                         wins=metrics['wins'], games=metrics['games'], win_rate=metrics['win_rate'],
                         extra_ratio=metrics['extra_ratio']))
    files.csv(f'{prefix}/comparison.csv', rows)
    if 'environment_steps' in cfg:
        title = '# 동일 환경 스텝과 업데이트 횟수의 네 방향 증강 비교'
        budget_note = (f'조건별 환경 스텝 {cfg["environment_steps"]:,}개와 옵티마이저 업데이트 '
                       f'{cfg["optimizer_updates"]:,}회를 맞췄습니다. 프로세스 CPU 시간은 별도로 측정했습니다.')
    else:
        title = '# 동일 CPU 시간의 네 방향 증강 비교'
        budget_note = '종료 시점까지 게임 진행과 최적화의 프로세스 CPU 시간을 집계했습니다.'
    settings = plan['settings']
    reward = (f'양쪽 보상 설정은 안전 칸당 {settings.get("safe_scale", 1):+g}, 지뢰 {settings.get("mine_penalty", -20):+g}, '
              f'완승 보너스 {settings.get("win_bonus", 100):+g}, 첫 클릭 배율 {settings.get("first_reward_scale", 1):g}입니다.')
    lines = [title, '',
             f'공통 시작 모델 `{plan["model_id"]}`. 학습 시드 {TRAIN_SEED}, 평가 시드 {EVAL_SEED}부터 '
             f'{cfg["eval_games"]:,}판, 중앙 첫 클릭. {budget_note}', reward, '',
             '| 조건 | CPU초 | 환경 스텝 | 업데이트 | 승리 | 승률 | 추가 공개율 |',
             '|---|---:|---:|---:|---:|---:|---:|']
    for row in rows:
        cpu_text = f'{row["cpu_seconds"]:.2f}' if row['cpu_seconds'] is not None else '—'
        lines.append(f'| {row["arm"]} | {cpu_text} | {row["steps"] or "—"} | {row["updates"] or "—"} | '
                     f'{row["wins"]}/{row["games"]} | {row["win_rate"]:.2%} | {row["extra_ratio"]:.2%} |')
    lines.extend(['', f'네 방향 후보와 대조군의 승률 차이 {comparison["win_delta"] * 100:+.2f}%p. '
                  f'같은 평가판에서 짝비교 p={comparison["win_p"]:.3g}. 학습 시드 한 쌍의 단기 결과입니다.', ''])
    files.write(f'{prefix}/report.md', '\n'.join(lines).encode('utf-8'))


def run_matched_setting_comparison(files, prefix, path, plan, cfg):
    if cfg.get('dihedral_bootstrap'):
        settings = dict(plan['settings'], lr=cfg['study_lr'], dihedral_bootstrap=False)
        arms = {'single_view_target': settings, 'eight_view_target': dict(settings, dihedral_bootstrap=True)}
        labels = ('기존 학습 목표', '8방향 학습 목표')
        title = '# 동일 학습량의 8방향 Q 학습 목표 비교'
        note = (f'두 조건 모두 학습률 {cfg["study_lr"]:.5f}와 같은 보상을 사용했습니다. 행동과 평가는 모두 8방향 Q 평균입니다. '
                '후보는 다음 상태에서의 행동 선택과 목표 Q 계산에도 8방향 평균을 적용했습니다.')
    elif cfg.get('dihedral_prediction'):
        settings = dict(plan['settings'], lr=cfg['study_lr'], dihedral_prediction=False)
        arms = {'single_view_prediction': settings, 'eight_view_prediction': dict(settings, dihedral_prediction=True)}
        labels = ('단일 방향 예측 손실', '8방향 평균 예측 손실')
        title = '# 동일 학습량의 8방향 예측 손실 비교'
        note = ('후보는 실제 행동에 사용하는 8방향 평균 Q값에 손실을 계산해 역전파했습니다. '
                '다음 상태의 학습 목표, 학습률과 보상은 공통입니다.')
    elif cfg.get('random_view'):
        settings = dict(plan['settings'], lr=cfg['study_lr'], augment=False)
        arms = {'fixed_view': settings, 'random_view': dict(settings, augment=True)}
        labels = ('기존 학습 방향', '무작위 학습 방향')
        title = '# 동일 학습량의 무작위 방향 업데이트 비교'
        note = ('후보는 업데이트마다 방향 하나를 선택해 관측값과 행동 좌표를 함께 변환했습니다. 두 조건의 배치 크기와 '
                '보상은 동일하며 행동과 평가에는 8방향 Q 평균을 사용했습니다.')
    elif cfg.get('frozen_conv_blocks'):
        blocks = cfg['frozen_conv_blocks']
        settings = dict(plan['settings'], lr=cfg['study_lr'], frozen_conv_blocks=0)
        arms = {'unfrozen': settings, 'frozen_features': dict(settings, frozen_conv_blocks=blocks)}
        labels = ('전체 층 업데이트', '초기 층 고정')
        title = '# 동일 학습량의 초기 합성곱 층 고정 비교'
        note = (f'후보는 시작 모델의 앞쪽 합성곱 층 {blocks}개를 고정하고 나머지 층을 강화학습했습니다. '
                '두 조건의 보상, 학습률과 8방향 Q 평균은 동일합니다.')
    elif cfg.get('target_tau'):
        settings = dict(plan['settings'], lr=cfg['study_lr'], target_tau=None)
        arms = {'hard_target': settings, 'soft_target': dict(settings, target_tau=cfg['target_tau'])}
        labels = ('주기적 목표망 동기화', '점진적 목표망 갱신')
        title = '# 동일 학습량의 목표망 갱신 비교'
        note = (f'후보는 매 업데이트에서 목표망을 온라인 모델 쪽으로 {cfg["target_tau"]:.3%} 이동시켰습니다. '
                '두 조건의 보상과 8방향 Q 평균은 동일합니다.')
    elif 'paired_setting' in cfg:
        key = cfg['paired_setting']
        value = cfg['setting_value']
        settings = dict(plan['settings'], lr=cfg['study_lr'])
        arms = {'current_setting': settings, 'retested_setting': dict(settings, **{key: value})}
        labels = ('기존 설정', '재검증 설정')
        title = '# 유망 자동 후보의 별도 재검증'
        note = (f'후보의 변경은 {key} {settings[key]} → {value}입니다. '
                '두 조건의 보상과 행동·평가 시 8방향 Q 평균은 동일합니다.')
    elif 'outcome_safety_weight' in cfg:
        settings = dict(plan['settings'], lr=cfg['study_lr'])
        arms = {'dqn': settings, 'outcome_safety': dict(settings, outcome_safety_weight=cfg['outcome_safety_weight'])}
        labels = ('기존 Double DQN', '선택 결과 보조 목표')
        title = '# 선택한 칸의 결과를 함께 학습한 대조 실험'
        note = ('후보는 자기 플레이에서 선택한 칸의 공개 결과를 추가 목표로 학습했습니다. '
                '두 조건의 보상과 행동·평가 시 8방향 Q 평균은 동일합니다.')
    elif 'n_step_return' in cfg:
        settings = dict(plan['settings'], lr=cfg['study_lr'], n_step_return=1)
        arms = {'one_step': settings, 'three_steps': dict(settings, n_step_return=cfg['n_step_return'])}
        labels = ('1스텝 목표', f'{cfg["n_step_return"]}스텝 목표')
        title = '# 동일 학습량의 다중 스텝 목표 비교'
        note = (f'양쪽 학습률은 {cfg["study_lr"]:.5f}입니다. 새 보상은 추가하지 않았습니다. '
                '연속된 경험에서 기존 보상을 할인해 합산하고, 종료 또는 경험의 연결이 끊긴 곳에서 합산을 멈췄습니다.')
    else:
        arms = {'current_lr': plan['settings'], 'lower_lr': dict(plan['settings'], lr=cfg['lower_learning_rate'])}
        labels = ('기존 학습률', '낮은 학습률')
        title = '# 동일 학습량의 학습률 비교'
        note = '학습률 외에 옵티마이저 초기 상태, 보상, 탐험 설정과 샘플링 절차를 공통으로 유지했습니다.'
        if plan['settings'].get('dihedral_policy'):
            note += ' 행동 선택과 검증에는 동일한 8방향 Q 평균을 사용했습니다.'
    control, candidate = arms
    ema_name = None
    if cfg.get('ema_decay') is not None:
        arms[candidate]['ema_eval_decay'] = cfg['ema_decay']
        ema_name = f'{candidate}-ema'
        note += ' 낮은 학습률의 평균 가중치는 같은 학습에서 기록해 별도로 평가했습니다.'
    training = {arm: train_arm(files, prefix, path, plan, cfg, arm, settings) for arm, settings in arms.items()}
    origin_rows, origin = evaluate_checkpoint(files, prefix, path, plan, cfg, 'origin')
    evaluations = {arm: {} for arm in arms}
    if ema_name:
        evaluations[ema_name] = {}
    pairs = {}
    versus_origin = {}
    ema_vs_raw = {}
    missed_safe_comparison = {}
    paired_config = dict(paired_alpha=.01, win_tie_margin=.005, min_post_gain=.002)
    rows = [dict(arm='origin', lr=None, n_step_return=None, steps=0, updates=0, wins=origin['wins'], games=origin['games'],
                 win_rate=origin['win_rate'], extra_ratio=origin['extra_ratio'])]
    if cfg.get('audit_safe_losses'):
        rows[0].update({key: origin[key] for key in ('missed_safe_losses', 'proven_mine_losses')})
    for step, updates in cfg['milestones'].items():
        matched = {}
        for arm in evaluations:
            settings = arms[candidate if arm == ema_name else arm]
            name = arm if step == cfg['environment_steps'] else f'{arm}-{step}'
            matched[arm], metrics = evaluate_checkpoint(files, prefix, path, plan, cfg, name)
            evaluations[arm][step] = metrics
            rows.append(dict(arm=arm, lr=settings['lr'], n_step_return=settings.get('n_step_return', 1),
                             steps=step, updates=updates, wins=metrics['wins'],
                             games=metrics['games'], win_rate=metrics['win_rate'], extra_ratio=metrics['extra_ratio']))
            if cfg.get('audit_safe_losses'):
                rows[-1].update({key: metrics[key] for key in ('missed_safe_losses', 'proven_mine_losses')})
        pairs[step] = compare(matched[candidate], matched[control], paired_config)
        versus_origin[step] = {arm: compare(values, origin_rows, paired_config) for arm, values in matched.items()}
        if ema_name:
            ema_vs_raw[step] = compare(matched[ema_name], matched[candidate], paired_config)
        if cfg.get('audit_safe_losses'):
            safe_events = {arm: [dict(row, won=1-row['missed_safe_loss']) for row in values]
                           for arm, values in matched.items()}
            cmp = compare(safe_events[candidate], safe_events[control], paired_config)
            missed_safe_comparison[step] = dict(misses_prevented=cmp['wins_gained'], new_misses=cmp['wins_lost'],
                                                p=cmp['win_p'])
    final_comparison = versus_origin[cfg['environment_steps']]

    stability = {}
    for arm, milestones in evaluations.items():
        rates = [metrics['win_rate'] for metrics in milestones.values()]
        stability[arm] = dict(worst=min(rates), mean=mean(rates), variation=max(rates)-min(rates),
                              worst_change=min(rates)-origin['win_rate'], final=rates[-1])
    files.csv(f'{prefix}/comparison.csv', rows)
    files.json(f'{prefix}/summary.json', dict(plan=plan, config=cfg, origin=origin, training=training,
                                             evaluations=evaluations, comparison=pairs, stability=stability,
                                             versus_origin=versus_origin, ema_vs_raw=ema_vs_raw,
                                             missed_safe_comparison=missed_safe_comparison,
                                             candidate_final_vs_origin=final_comparison[candidate]))
    budgets = ', '.join(f'{step:,}스텝 / {updates:,}회' for step, updates in cfg['milestones'].items())
    lines = [title, '', f'공통 시작 모델 `{plan["model_id"]}`. '
             f'학습에는 공통 시드 {cfg["train_seed"]}를 사용했습니다. 평가에는 시드 {cfg["eval_seed"]}부터 '
             f'같은 {cfg["eval_games"]:,}판과 중앙 첫 클릭을 적용했습니다.', '',
             f'평가 시점은 {budgets}입니다. 진행 중인 에피소드를 끊지 않고 중간 가중치를 기록했습니다. {note}', '',
             f'시작 승률은 {origin["wins"]:,}/{origin["games"]:,} ({origin["win_rate"]:.2%})입니다.', '',
             f'| 환경 스텝 | 업데이트 | {labels[0]} 승률 | {labels[1]} 승률 | 차이 | 짝비교 p |',
             '|---:|---:|---:|---:|---:|---:|']
    for step, updates in cfg['milestones'].items():
        a = evaluations[control][step]['win_rate']
        b = evaluations[candidate][step]['win_rate']
        lines.append(f'| {step:,} | {updates:,} | {a:.2%} | {b:.2%} | '
                     f'{(b - a) * 100:+.2f}%p | {pairs[step]["win_p"]:.3g} |')
    lines.extend(['', '성능 유지는 학습 후 평가 중 최저 승률을 우선으로 보고 평균과 변동 폭을 함께 기록했습니다.', '',
                  '| 조건 | 최저 승률 | 평균 승률 | 변동 폭 | 학습 CPU초 |',
                  '|---:|---:|---:|---:|---:|'])
    for arm, label in zip(arms, labels, strict=True):
        s = stability[arm]
        lines.append(f'| {label} | {s["worst"]:.2%} | {s["mean"]:.2%} | '
                     f'{s["variation"] * 100:.2f}%p | {training[arm]["cpu_seconds"]:.2f} |')
    lines.append('')
    for arm, label in zip(arms, labels, strict=True):
        compared = final_comparison[arm]
        lines.append(f'- {label}의 시작 모델 대비 최종 승률 차이 {compared["win_delta"]*100:+.2f}%p '
                     f'· 짝비교 p={compared["win_p"]:.3g}')
    if ema_name:
        lines.extend(['', '## 낮은 학습률의 지수이동평균 가중치', '',
                      '| 환경 스텝 | 현재 가중치 | 평균 가중치 | 차이 | 짝비교 p |',
                      '|---:|---:|---:|---:|---:|'])
        for step in cfg['milestones']:
            a = evaluations[candidate][step]['win_rate']
            b = evaluations[ema_name][step]['win_rate']
            lines.append(f'| {step:,} | {a:.2%} | {b:.2%} | {(b-a)*100:+.2f}%p | {ema_vs_raw[step]["win_p"]:.3g} |')
        compared = final_comparison[ema_name]
        lines.extend(['', f'시작 모델 대비 평균 가중치 최종 승률 차이 {compared["win_delta"]*100:+.2f}%p '
                     f'· 짝비교 p={compared["win_p"]:.3g}.'])
    if cfg.get('audit_safe_losses'):
        lines.extend(['', '## 확정 안전 칸을 놓쳐서 진 판', '',
                      f'시작 모델은 {origin["missed_safe_losses"]:,}판입니다. 지뢰를 밟기 직전의 공개판에서 '
                      '안전하다고 확정되는 대안이 있으면 한 판으로 집계했습니다. 사후 진단에는 공개 숫자만 사용했습니다.', '',
                      '| 환경 스텝 | 대조군 | 후보 | 줄어든 패배 | 늘어난 패배 | 짝비교 p |',
                      '|---:|---:|---:|---:|---:|---:|'])
        for step in cfg['milestones']:
            detail = missed_safe_comparison[step]
            lines.append(f'| {step:,} | {evaluations[control][step]["missed_safe_losses"]:,} | '
                         f'{evaluations[candidate][step]["missed_safe_losses"]:,} | {detail["misses_prevented"]:,} | '
                         f'{detail["new_misses"]:,} | {detail["p"]:.3g} |')
    lines.extend(['', '동일한 평가판을 반복 사용했습니다. 결과는 한 쌍의 학습 시드에서 관찰한 단기 비교입니다.', ''])
    files.write(f'{prefix}/report.md', '\n'.join(lines).encode('utf-8'))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('experiment', type=Path)
    budget = parser.add_mutually_exclusive_group()
    budget.add_argument('--cpu-seconds', type=int)
    budget.add_argument('--environment-steps', type=int)
    variant = parser.add_mutually_exclusive_group()
    variant.add_argument('--lower-learning-rate', type=float)
    variant.add_argument('--n-step-return', type=int, choices=(3,))
    variant.add_argument('--dihedral-bootstrap', action='store_true')
    variant.add_argument('--dihedral-prediction', action='store_true')
    variant.add_argument('--random-view', action='store_true')
    variant.add_argument('--freeze-conv-blocks', type=int, choices=(1, 2))
    variant.add_argument('--soft-target-tau', type=float)
    variant.add_argument('--paired-setting', choices=('eps_end', 'target_every'))
    variant.add_argument('--outcome-safety-weight', type=float)
    parser.add_argument('--setting-value', type=float)
    parser.add_argument('--eval-games', type=int, default=5000)
    parser.add_argument('--eval-seed', type=int)
    parser.add_argument('--train-seed', type=int)
    parser.add_argument('--ema-decay', type=float)
    parser.add_argument('--after-experiment', help='Wait for the named live experiment to finish before requesting safe stop.')
    parser.add_argument('--resume-until', type=datetime.fromisoformat)
    args = parser.parse_args()
    path = args.experiment.resolve()
    target = args.environment_steps if args.environment_steps is not None else (180 if args.cpu_seconds is None else args.cpu_seconds)
    lr_study = args.lower_learning_rate is not None
    nstep_study = args.n_step_return is not None
    two_milestone_study = (nstep_study or args.dihedral_bootstrap or args.dihedral_prediction or args.random_view or
                           args.freeze_conv_blocks or args.soft_target_tau is not None or args.paired_setting or
                           args.outcome_safety_weight is not None)
    expected_parent = (LR_EXPERIMENTS if lr_study else NSTEP_EXPERIMENTS if nstep_study else
                       BOOTSTRAP_EXPERIMENTS if args.dihedral_bootstrap else
                       PREDICTION_EXPERIMENTS if args.dihedral_prediction else
                       RANDOM_VIEW_EXPERIMENTS if args.random_view else
                       FROZEN_FEATURE_EXPERIMENTS if args.freeze_conv_blocks else
                       SOFT_TARGET_EXPERIMENTS if args.soft_target_tau is not None else
                       SETTING_EXPERIMENTS if args.paired_setting else
                       SAFETY_OUTCOME_EXPERIMENTS if args.outcome_safety_weight is not None else
                       STEP_EXPERIMENTS if args.environment_steps is not None else EXPERIMENTS)
    if path.parent != expected_parent or target < 1 or not 1 <= args.eval_games < 100_000:
        parser.error('Use a prepared experiment directory and positive budgets.')
    if args.after_experiment and not args.after_experiment.replace('-', '').isalnum():
        parser.error('Use an experiment ID without path separators.')
    if args.resume_until and (args.resume_until.utcoffset() is None or
                              (args.resume_until - datetime.now(timezone.utc)).total_seconds() < 900):
        parser.error('Use a timezone-aware deadline with at least 15 minutes remaining.')
    if (path / 'status.json').exists():
        parser.error('This experiment has already been started.')
    prefix = path.relative_to(RUN).as_posix()
    plan = read_json(path / 'plan.json')
    train_config = read_json(ROOT / 'research_round3_config.json')
    cfg = dict(eval_games=args.eval_games, train_seed=46 if nstep_study else TRAIN_SEED,
               eval_seed=87_000_000 if nstep_study else 84_000_000 if lr_study else EVAL_SEED)
    if args.resume_until:
        cfg['deadline'] = args.resume_until.isoformat()
    if args.eval_seed is not None:
        if args.eval_seed < 0:
            parser.error('Use a non-negative evaluation seed.')
        cfg['eval_seed'] = args.eval_seed
    if args.train_seed is not None:
        if args.train_seed < 0:
            parser.error('Use a non-negative training seed.')
        cfg['train_seed'] = args.train_seed
    if args.ema_decay is not None:
        if not lr_study or not 0 < args.ema_decay < 1:
            parser.error('EMA comparison needs a learning-rate study and a decay between zero and one.')
        cfg['ema_decay'] = args.ema_decay
    if lr_study and (args.environment_steps is None or not 0 < args.lower_learning_rate < plan['settings']['lr']):
        parser.error('Learning-rate comparison needs an environment step budget and a lower positive learning rate.')
    if nstep_study and args.environment_steps is None:
        parser.error('Multi-step comparison needs an environment step budget.')
    if (two_milestone_study and not nstep_study and
            (args.environment_steps is None or not plan['settings'].get('dihedral_policy'))):
        parser.error('An eight-view policy and an environment step budget are required.')
    if args.soft_target_tau is not None and not 0 < args.soft_target_tau <= 1:
        parser.error('Use a target update fraction in (0, 1].')
    if args.outcome_safety_weight is not None and not 0 < args.outcome_safety_weight <= 4:
        parser.error('Use a positive bounded auxiliary loss weight.')
    if bool(args.paired_setting) != (args.setting_value is not None):
        parser.error('Specify the paired setting and its candidate value together.')
    if args.paired_setting == 'eps_end' and not 0 <= args.setting_value <= 1:
        parser.error('Use an exploration rate in [0, 1].')
    if args.paired_setting == 'target_every' and not (args.setting_value.is_integer() and args.setting_value >= 1):
        parser.error('Use a positive integral synchronization interval.')
    set_process_priority('below_normal')
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    files = Files(RUN, train_config['limits'])
    files.space(40_000_000)
    with (path / 'origin.pt').open('rb') as handle:
        if hashlib.file_digest(handle, 'sha256').hexdigest() != plan['checkpoint_sha256']:
            raise ValueError('The captured checkpoint hash changed.')
    checkpoint = files.load(path / 'origin.pt')
    model = files.load(path / 'origin-model.pt')
    weights = model['online']
    if checkpoint['online'].keys() != weights.keys() or not all(
            torch.equal(weights[key], checkpoint['online'][key]) for key in weights):
        raise ValueError('The captured training checkpoint does not match the selected model.')
    if plan['settings'].get('dihedral_policy'):
        spec = model['q_ensemble']
        if (not spec['dihedral'] or spec['reflected'] or len(spec['members']) != 1 or
                spec['members'][0].keys() != weights.keys() or
                not all(torch.equal(value, spec['members'][0][key]) for key, value in weights.items())):
            raise ValueError('The captured model must use the matched eight-view policy.')
    if args.environment_steps is not None:
        settings = plan['settings']
        start = checkpoint['steps']
        train_every = settings['train_every']
        first_eligible = max(1, max(settings['warmup'], settings['batch']) - checkpoint['replay']['size'])
        def expected_updates_at(steps):
            return max(0, (start + steps) // train_every - (start + first_eligible - 1) // train_every)

        expected_updates = expected_updates_at(target)
        if expected_updates < 1:
            parser.error('The step budget must include at least one optimizer update.')
        cfg.update(environment_steps=target, optimizer_updates=expected_updates)
        if lr_study:
            milestones = {steps: expected_updates_at(steps) for steps in (target // 3, target * 2 // 3, target)}
            if len(milestones) != 3 or not 0 < min(milestones.values()) or len(set(milestones.values())) != 3:
                parser.error('Learning-rate comparison needs three checkpoints with distinct training updates.')
            cfg.update(lower_learning_rate=args.lower_learning_rate, milestones=milestones)
        if two_milestone_study:
            milestones = {step: expected_updates_at(step) for step in (target // 2, target)}
            if not 0 < min(milestones.values()) < max(milestones.values()):
                parser.error('The comparison needs two checkpoints with distinct training updates.')
            cfg.update(study_lr=.00004, milestones=milestones)
            if args.dihedral_bootstrap:
                cfg['dihedral_bootstrap'] = True
            elif args.dihedral_prediction:
                cfg['dihedral_prediction'] = True
            elif args.random_view:
                cfg['random_view'] = True
            elif args.freeze_conv_blocks:
                cfg['frozen_conv_blocks'] = args.freeze_conv_blocks
            elif args.soft_target_tau is not None:
                cfg['target_tau'] = args.soft_target_tau
            elif args.paired_setting:
                value = int(args.setting_value) if args.paired_setting == 'target_every' else args.setting_value
                cfg.update(paired_setting=args.paired_setting, setting_value=value)
            elif args.outcome_safety_weight is not None:
                cfg.update(outcome_safety_weight=args.outcome_safety_weight, audit_safe_losses=True)
            else:
                cfg['n_step_return'] = args.n_step_return
    else:
        cfg['cpu_seconds'] = target
    del checkpoint, weights, model
    if args.after_experiment:
        files.json(f'{prefix}/status.json', dict(phase='waiting', experiment=args.after_experiment, updated_at=timestamp()))
    paused = None
    try:
        paused = pause_research(args.after_experiment)
        if paused:
            files.json(f'{prefix}/paused.json', paused)
            print(f'Paused PID {paused["pid"]} at {paused["games"]} games, {paused["steps"]} steps.', flush=True)
        with training_lock():
            run_study = run_matched_setting_comparison if lr_study or two_milestone_study else run_comparison
            run_study(files, prefix, path, plan, cfg)
    except BaseException as error:
        files.json(f'{prefix}/status.json', dict(phase='error', detail=str(error), updated_at=timestamp()))
        raise
    finally:
        launcher_pid = resume_research(paused, path, args.resume_until)
    files.json(f'{prefix}/status.json', dict(phase='completed', original_resume_launcher_pid=launcher_pid, updated_at=timestamp()))


if __name__ == '__main__':
    main()
