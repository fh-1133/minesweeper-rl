"""Offline curriculum runner. No service is involved once this process starts."""
import argparse
from datetime import datetime, timedelta, timezone
import logging
import os
from pathlib import Path
import signal
import sys
from time import monotonic, perf_counter
from uuid import uuid4

from research_runtime import ROOT, PRIORITIES, limit_native_threads, set_process_priority, training_lock


def arguments():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', type=Path, default=ROOT / 'research_config.json')
    parser.add_argument('--run-dir', type=Path, default=ROOT / 'research')
    parser.add_argument('--hours', type=float)
    parser.add_argument('--window-start', type=datetime.fromisoformat)
    parser.add_argument('--threads', type=int, choices=(1, 2))
    parser.add_argument('--priority', choices=PRIORITIES)
    action = parser.add_mutually_exclusive_group()
    action.add_argument('--status', action='store_true')
    action.add_argument('--stop', action='store_true')
    action.add_argument('--unlimited', action='store_true')
    parser.add_argument('--continue-dihedral', nargs=2, metavar=('SUMMARY', 'CHECKPOINT'),
                        help='Start a branch from a confirmed eight-view policy and its matching full checkpoint.')
    parser.add_argument('--promote-outcome-policy', metavar='MODEL',
                        help='Continue only if the confirmed outcome-risk model passes the strict first-stage gate.')
    args = parser.parse_args()
    args.run_dir = args.run_dir.resolve()
    if ROOT not in args.run_dir.parents:
        parser.error('The run directory must be inside this workspace.')
    if args.promote_outcome_policy and (args.continue_dihedral or args.status or args.stop):
        parser.error('Use the outcome promotion request on its own.')
    return args


def main():
    entry = monotonic()
    entry_time = datetime.now(timezone.utc)
    args = arguments()
    # Keep status and stop commands lightweight and independent of PyTorch.
    import json
    state_path = args.run_dir / 'status.json'
    if args.status or args.stop:
        if not state_path.exists():
            raise SystemExit('No run status exists yet.')
        status = json.loads(state_path.read_text(encoding='utf-8'))
        if args.status:
            print(json.dumps(status, ensure_ascii=False, indent=2))
            return
        if status['status'] != '실행 중':
            raise SystemExit('The last run is already stopped.')
        stop_path = args.run_dir / 'stop.request'
        request = stop_path.with_name(f'.stop-{uuid4().hex}.tmp')
        request.write_text(status['run_token'], encoding='ascii')
        request.replace(stop_path)
        print(f'Safe stop requested for PID {status["pid"]}.')
        return

    config = json.loads(args.config.read_text(encoding='utf-8'))
    limits = config['limits']
    if args.hours is not None:
        limits['hours'] = args.hours
    if args.unlimited:
        limits['hours'] = None
    if args.window_start is not None:
        limits['window_start'] = args.window_start.isoformat()
    if args.threads is not None:
        limits['cpu_threads'] = args.threads
    if args.priority is not None:
        limits['priority'] = args.priority
    validate(config)
    start = datetime.fromisoformat(limits['window_start']) if limits.get('window_start') else entry_time
    end = start + timedelta(hours=limits['hours']) if limits['hours'] is not None else None
    if end is not None and end <= datetime.now(timezone.utc):
        raise SystemExit(f'The configured research window ended at {end.isoformat()}.')
    limit_native_threads(config['limits']['cpu_threads'])
    with training_lock():
        set_process_priority(limits.get('priority', 'normal'))
        import torch
        from research_files import Files, RunLimit, read_json, reports, timestamp
        from research_learning import Trainer, compare, evaluate
        from model import QNet

        torch.set_num_threads(config['limits']['cpu_threads'])
        torch.set_num_interop_threads(1)
        args.run_dir.mkdir(parents=True, exist_ok=True)
        files = Files(args.run_dir, config['limits'])
        files.space(65536)
        (args.run_dir / 'logs').mkdir(exist_ok=True)
        from logging.handlers import RotatingFileHandler
        logging.basicConfig(level=logging.INFO, format='%(asctime)s %(message)s', handlers=[
            RotatingFileHandler(args.run_dir / 'logs' / 'research.log', maxBytes=2_000_000,
                                backupCount=1, encoding='utf-8'), logging.StreamHandler()])
        runner = Research(files, config, entry, start, end, torch, Trainer, QNet, evaluate, compare,
                          RunLimit, read_json, reports, timestamp)
        if args.continue_dihedral:
            runner.continue_dihedral(*args.continue_dihedral)
        signal.signal(signal.SIGINT, runner.request_stop)
        signal.signal(signal.SIGTERM, runner.request_stop)
        if hasattr(signal, 'SIGBREAK'):
            signal.signal(signal.SIGBREAK, runner.request_stop)
        runner.run(args.promote_outcome_policy)


def validate(config):
    import math
    limits = config['limits']
    hours = limits['hours']
    if limits['cpu_threads'] not in (1, 2) or (hours is not None and (not math.isfinite(hours) or hours <= 0)):
        raise SystemExit('Use a positive runtime and one or two CPU threads.')
    if limits.get('priority', 'normal') not in PRIORITIES:
        raise SystemExit('Unsupported priority.')
    positive = ('validation_games', 'final_games', 'eval_batch', 'eval_block_games', 'pilot_games',
                'checkpoint_games', 'checkpoint_seconds', 'progress_games', 'plateau_pairs')
    if any(config[key] < 1 for key in positive) or not 0 <= config['seed'] or not 0 < config['paired_alpha'] < 1:
        raise SystemExit('Invalid experiment counts, seed or paired analysis threshold.')
    if max(config['validation_games'], config['final_games']) >= 100_000:
        raise SystemExit('Evaluation cohorts must contain fewer than 100,000 games.')
    if config.get('strict_promotion') and (config['validation_games'] < 1000 or config['final_games'] < 1000 or
            config['promotion']['1']['win'] < .8 or config['promotion']['1']['checks'] < 2 or
            config['promotion']['2']['win'] < .65 or config['promotion']['2']['checks'] < 2):
        raise SystemExit('Strict curriculum requires at least 1,000 boards, two checks and 80% / 65% thresholds.')
    if any(limits[key] <= 0 for key in ('max_storage_bytes', 'min_free_bytes')) or any(
            limits.get(key) is not None and limits[key] <= 0 for key in ('games', 'improvements')):
        raise SystemExit('Resource caps must be positive.')
    if limits.get('window_start'):
        try:
            if datetime.fromisoformat(limits['window_start']).utcoffset() is None:
                raise ValueError('Missing time zone')
        except (TypeError, ValueError) as error:
            raise SystemExit('window_start must be an ISO 8601 timestamp with a time zone.') from error
    settings = config['base']
    alternatives = [settings] + [dict(settings, **{item['key']: value}) for item in config['candidates']
                                 for value in item['values']]
    for trial in alternatives:
        if trial['buffer'] < max(trial['warmup'], trial['batch']) or not 0 <= trial['eps_end'] <= 1 or not 0 < trial['gamma'] <= 1:
            raise SystemExit('Invalid replay, exploration or discount settings.')
        if any(trial[key] <= 0 for key in ('batch', 'warmup', 'decay_steps', 'train_every', 'target_every', 'lr')):
            raise SystemExit('Invalid training settings.')
    if any(item['key'] not in settings or item['key'] == 'buffer' for item in config['candidates']):
        raise SystemExit('Candidates must change a supported parameter while keeping the replay capacity.')
    stagnation = config.get('stagnation_research')
    if stagnation and (stagnation['checks'] < 2 or not 0 < stagnation['win_gain'] < 1 or
                       not 1000 <= stagnation['confirmation_games'] < 10_000 or stagnation['confirmation_seed'] < 0 or
                       not config.get('pair_environment_steps')):
        raise SystemExit('Stagnation research requires matched steps, repeated checks and independent confirmation.')


class Research:
    def __init__(self, files, config, entry, window_start, window_end, torch, trainer, net, evaluate, compare,
                 limit, read_json, reports, timestamp):
        self.files, self.config = files, config
        self.torch, self.Trainer, self.QNet = torch, trainer, net
        self.evaluate, self.compare = evaluate, compare
        self.Limit, self.read_json, self.reports, self.now = limit, read_json, reports, timestamp
        self.entry = entry
        self.window_start, self.window_end = window_start, window_end
        self.deadline = (monotonic() + (window_end - datetime.now(timezone.utc)).total_seconds()
                         if window_end else float('inf'))
        self.reserve = config['shutdown_reserve_seconds']
        if window_end:
            self.reserve = min(self.reserve, (window_end - window_start).total_seconds() / 5)
        self.game_limit = config['limits'].get('games')
        self.improvement_limit = config['limits'].get('improvements')
        self.started_at = self.now()
        self.checkpoint_time = monotonic()
        self.stop_requested = False
        self.token = uuid4().hex
        self.active_trainer = None
        self.recent_status = None
        self.last_space_check = 0.
        self.last_status_time = 0.
        self.state_path = files.root / 'research_state.json'
        signature = {key: config[key] for key in ('seed', 'validation_games')}
        if self.state_path.exists():
            self.state = read_json(self.state_path)
            if self.state['version'] != 1 or self.state['study'] != signature:
                raise SystemExit('Resume with the original seed and validation size, or use a new --run-dir.')
        else:
            self.state = dict(version=1, study=signature, stage=1, games=0, steps=0, improvements=0,
                              generation=0, elapsed_seconds=0., runs=0, stages={'1': self.new_stage()},
                              results=[], decisions=[], active=None)
        self.previous_seconds = self.state['elapsed_seconds']
        self.state['runs'] += 1
        self.by_id = {result['id']: result for result in self.state['results']}
        self.resumed = None
        if path := (self.state['active'] or {}).get('checkpoint'):
            self.resumed = dict(checkpoint=path, games=self.state['games'], steps=self.state['steps'])
        for stage in self.state['stages'].values():
            if 'best_checkpoint' not in stage:
                pair = stage['pair'] or {}
                if stage['best'] == stage['primary']:
                    stage['best_checkpoint'] = stage['anchor']
                elif stage['best'] == pair.get('control'):
                    stage['best_checkpoint'] = pair.get('control_anchor')
                else:
                    stage['best_checkpoint'] = None

    @staticmethod
    def new_stage():
        return dict(best=None, best_checkpoint=None, anchor=None, primary=None, primary_games=0, pair=None, pair_number=0,
                    tried=[], checks=[], plateau=0, previous_best=None, seconds_per_game=None,
                    last_promotion_check=None)

    @property
    def stage(self):
        return self.state['stage']

    @property
    def stage_state(self):
        return self.state['stages'][str(self.stage)]

    def continue_dihedral(self, summary_name, checkpoint_name):
        root = self.files.root
        summary = (root / summary_name).resolve()
        policy = summary.with_name('dihedral.pt')
        checkpoint = (root / checkpoint_name).resolve()
        if any(root not in path.parents for path in (summary, policy, checkpoint)):
            raise ValueError('The policy and checkpoint must be inside the research directory.')
        if self.state.get('dihedral_policy'):
            raise ValueError('The eight-view branch is already configured. Resume without --continue-dihedral.')
        report = self.read_json(summary)
        plan = report['plan']
        if not report['confirmed'] or report['finalist'] != 'dihedral' or plan['stage'] != self.stage:
            raise ValueError('A confirmed eight-view policy for the current stage is required.')
        member = self.by_id[plan['members'][0]['id']]
        bundle = self.files.load(policy)['q_ensemble']
        snapshot = self.files.load(checkpoint)
        weights = snapshot['online']
        original, = bundle['members']
        if (not bundle['dihedral'] or bundle['reflected'] or
                not {'target', 'optimizer', 'replay', 'steps', 'torch_rng'} <= snapshot.keys() or
                weights.keys() != original.keys() or
                not all(self.torch.equal(weights[key], original[key]) for key in weights)):
            raise ValueError('The eight-view policy does not match a complete training checkpoint.')
        stage = self.stage_state
        active = self.state['active'] or {}
        former_pair = stage['pair'] or {}
        preserve = (active.get('checkpoint'), active.get('source'), stage['anchor'], stage['best_checkpoint'],
                    former_pair.get('control_anchor'))
        source = checkpoint.relative_to(root).as_posix()
        settings = dict(member['settings'], dihedral_policy=True)
        if member['stage'] != self.stage:
            raise ValueError('The source model belongs to a different curriculum stage.')
        self.state['dihedral_policy'] = dict(source=source, settings=settings, stage=self.stage,
                                              summary=summary.relative_to(root).as_posix(),
                                              former_active=self.state['active'], former_stage=stage,
                                              preserved_checkpoints=sorted({path for path in preserve if path}))
        self.state['stages'][str(self.stage)] = dict(self.new_stage(), anchor=source, pair_number=stage['pair_number'],
                                                   tried=stage['tried'], previous_best=stage['previous_best'])
        self.state['active'] = None
        self.resumed = dict(checkpoint=source, games=self.state['games'], steps=self.state['steps'],
                            trainer_steps=snapshot['steps'], replay_transitions=snapshot['replay']['size'],
                            optimizer_states=len(snapshot['optimizer']['state']),
                            optimizer_updates=snapshot.get('optimizer_updates'), epsilon=member['training']['epsilon'])
        self.decision(member['id'], 'dihedral_policy', '8방향 Q 평균 정책으로 전환 · 동일 가중치의 전체 체크포인트 복원')
        logging.info('Eight-view policy initialized from %s: %s', member['id'], self.resumed)

    def request_stop(self, *_):
        self.stop_requested = True

    def elapsed(self):
        return self.previous_seconds + monotonic() - self.entry

    def final_reserve(self):
        estimate = 0.
        for stage in self.state['stages'].values():
            if stage['best']:
                metric = self.by_id[stage['best']]['metrics']
                estimate += metric['seconds'] / metric['games'] * self.config['final_games']
        return max(self.reserve, estimate * 1.6 + self.reserve)

    def time_left(self):
        if self.window_end is None:
            return float('inf')
        return min(self.deadline - monotonic(), (self.window_end - datetime.now(timezone.utc)).total_seconds())

    def check(self, final=False):
        if self.stop_requested:
            raise self.Limit('사용자 중단 요청')
        stop = self.files.root / 'stop.request'
        if stop.exists() and stop.read_text(encoding='ascii').strip() == self.token:
            raise self.Limit('사용자 중단 요청')
        if self.time_left() <= (self.reserve if final else self.final_reserve()):
            raise self.Limit('실행 시간 한도 및 종료 작업 예약')
        if monotonic() - self.last_space_check >= 5:
            self.files.space(2_000_000)
            self.last_space_check = monotonic()
        if self.recent_status and monotonic() - self.last_status_time >= 10:
            self.status('실행 중', self.recent_status['detail'])

    def status(self, status, detail, saved=None):
        active = self.state['active']
        best = self.by_id.get(self.stage_state['best'])
        value = dict(status=status, detail=detail, updated_at=self.now(), started_at=self.started_at,
                     pid=os.getpid(), run_token=self.token, run=self.state['runs'], stage=self.stage,
                     experiment=active['id'] if active else None, phase=active['phase'] if active else None,
                     experiment_games=active['training']['games'] if active else None,
                     experiment_target=active['length'] if active else None,
                     experiment_steps=active['training']['steps'] if active else None,
                     experiment_step_target=active.get('step_budget') if active else None,
                     current_model=active['checkpoint'] or active['source'] or active['id'] if active else None,
                     games=self.state['games'], steps=self.state['steps'], elapsed_seconds=self.elapsed(),
                     run_seconds=monotonic() - self.entry, max_hours=self.config['limits']['hours'],
                     budget_start=self.window_start.astimezone(timezone(timedelta(hours=9))).isoformat(),
                     budget_end=self.window_end.astimezone(timezone(timedelta(hours=9))).isoformat() if self.window_end else None,
                     game_limit=self.game_limit, step_limit=None, improvement_limit=self.improvement_limit,
                     improvements=self.state['improvements'], resumed=self.resumed,
                     torch_threads=self.torch.get_num_threads(), interop_threads=self.torch.get_num_interop_threads(),
                     native_threads=os.environ['OMP_NUM_THREADS'], best_model=best['model'] if best else None,
                     priority=self.config['limits'].get('priority', 'normal'), saved=saved,
                     next=(f'{active["id"]} {active["phase"]} 단계 재개' if active else
                           f'{self.stage}단계의 다음 검증 또는 대조 실험을 이어서 진행'))
        self.files.json('status.json', value)
        self.recent_status = value
        self.last_status_time = monotonic()
        return value

    def commit(self, trainer=None):
        active = self.state['active']
        if trainer is not None:
            self.state['generation'] += 1
            name = f'models/checkpoints/resume-{self.state["generation"]:08d}.pt'
            payload = trainer.snapshot()
            bytes_per_transition = 2 * trainer.env.n_actions + 13
            self.files.weights(name, payload, trainer.replay.size * bytes_per_transition + 2_000_000)
            active['checkpoint'] = name
            self.checkpoint_time = monotonic()
        self.state['elapsed_seconds'] = self.elapsed()
        self.files.json('research_state.json', self.state)
        references = {active['checkpoint'], active['source']} if active else set()
        references.update(self.state.get('dihedral_policy', {}).get('preserved_checkpoints', ()))
        for stage in self.state['stages'].values():
            references.add(stage['anchor'])
            references.add(stage.get('best_checkpoint'))
            references.update(stage.get('preserved_best_checkpoints', ()))
            if stage['pair'] is not None:
                references.add(stage['pair'].get('control_anchor'))
                references.add(stage['pair'].get('source'))
        self.files.prune_checkpoints(references)

    def run(self, promotion_model=None):
        if promotion_model and (self.stage != 1 or self.state['active'] is not None or
                                self.stage_state['pair'] is not None or not self.config.get('strict_promotion')):
            raise ValueError('Outcome promotion requires a completed beginner experiment and strict promotion rules.')
        logging.info('Started PID=%s stage=%s CPU torch=%s interop=%s native=%s hours=%s; %s',
                     os.getpid(), self.stage, self.torch.get_num_threads(), self.torch.get_num_interop_threads(),
                     os.environ['OMP_NUM_THREADS'], self.config['limits']['hours'], self.started_at)
        logging.info('Budget %s to %s; caps games=%s steps=none improvements=%s; committed games=%s steps=%s',
                     self.window_start.isoformat(), self.window_end.isoformat() if self.window_end else 'unlimited', self.game_limit,
                     self.improvement_limit, self.state['games'], self.state['steps'])
        self.commit()
        self.files.json(f'logs/run-{self.state["runs"]:04d}-config.json', self.config)
        self.reports(self.files, self.state, self.status('실행 중', '학습 및 평가 준비'))
        try:
            if promotion_model and not self.promote_outcome_policy(promotion_model):
                self.commit()
                self.reports(self.files, self.state, self.status('종료', '검증 기준 미달 · 초급 학습 상태 보존', self.saved_checkpoint()))
                return
            while True:
                self.check()
                if self.state['active'] is None:
                    self.schedule()
                self.execute()
        except self.Limit as limit:
            reason = str(limit)
            logging.info('Stopping: %s; stage=%s games=%s steps=%s', reason, self.stage,
                         self.state['games'], self.state['steps'])
            try:
                if self.active_trainer is None:
                    self.state = self.read_json(self.state_path)
                    self.by_id = {result['id']: result for result in self.state['results']}
                self.commit(self.active_trainer)
                self.active_trainer = None
                if reason in ('실행 시간 한도 및 종료 작업 예약', '누적 학습 판수 한도', '개선 실험 횟수 한도'):
                    self.final_tests()
                self.commit()
                self.reports(self.files, self.state, self.status('종료', reason, self.saved_checkpoint()))
            except self.Limit as storage:
                logging.warning('Last committed checkpoint preserved: %s', storage)
                try:
                    self.status('종료', f'{reason} · 마지막 정상 체크포인트 보존')
                except self.Limit:
                    logging.warning('Insufficient storage headroom to update the status file.')
        except Exception:
            logging.exception('Unexpected error; restarting uses the last committed checkpoint.')
            try:
                self.status('오류로 종료', '마지막 정상 체크포인트에서 재개 가능')
            except self.Limit:
                pass
            raise

    def saved_checkpoint(self):
        active = self.state['active'] or {}
        stage = self.stage_state
        path = active.get('checkpoint') or stage['anchor'] or stage.get('best_checkpoint')
        if not path:
            return None
        payload = self.files.load(path)
        complete = {'online', 'target', 'optimizer', 'replay', 'steps', 'torch_rng'} <= payload.keys()
        training = active.get('training') or ((self.by_id.get(stage['primary']) or {}).get('training') or {})
        return dict(checkpoint=path, complete=complete, games=self.state['games'], steps=self.state['steps'],
                    epsilon=training.get('epsilon'), optimizer_updates=payload.get('optimizer_updates'))

    def plan(self, role, *, identifier=None, settings=None, source=None, length=0, block=0,
             transfer=False, reset_optimizer=False, purpose='', changes=None, step_budget=None, source_settings=None):
        identifier = identifier or f's{self.stage}-{role}'
        self.check()
        if length and settings.get('dihedral_policy'):
            purpose = f'8방향 Q 평균 정책 · {purpose}'
        if length and self.game_limit is not None and self.state['games'] >= self.game_limit:
            raise self.Limit('누적 학습 판수 한도')
        job = dict(id=identifier, stage=self.stage, role=role, settings=settings, source=source, length=length,
                   block=block, transfer=transfer, reset_optimizer=reset_optimizer, purpose=purpose, changes=changes,
                   step_budget=step_budget, source_settings=source_settings,
                   started_at=self.now(), phase='train' if length else 'evaluate', checkpoint=None,
                   training=dict(games=0, steps=0, reward=0., loss=0., updates=0, seconds=0., epsilon=None,
                                 steady_games=0, steady_seconds=0.))
        self.files.json(f'experiments/{identifier}/settings.json', job)
        self.state['active'] = job
        self.commit()

    def schedule(self):
        stage = self.stage_state
        stage_id = f's{self.stage}'
        base = self.config['base'].copy()
        policy = self.state.get('dihedral_policy')
        if policy:
            baseline = f'{stage_id}-dihedral-baseline'
            if policy['stage'] == self.stage and baseline not in self.by_id:
                self.plan('dihedral_baseline', identifier=baseline, settings=policy['settings'],
                          source=policy['source'], purpose='8방향 Q 평균 정책의 학습 전 기준 평가')
                return
            base['dihedral_policy'] = True
        if stage['previous_best']:
            base['contextual'] = True
        transfer_settings = base
        if stage.get('previous_risk_policy'):
            transfer_settings = dict(base, dihedral_policy=True, outcome_risk_policy=True)
        length = self.config['eval_block_games']
        for role, purpose in [('random', '무작위 비교 기준'), ('initial', '학습 전 CNN 비교 기준')]:
            if f'{stage_id}-{role}' not in self.by_id:
                self.plan(role, settings=base, purpose=purpose)
                return
        bootstrap = self.config.get('bootstrap')
        if self.stage == 1 and bootstrap and f'{stage_id}-reference' not in self.by_id:
            if bootstrap.get('checkpoint'):
                reference = self.files.load(str(ROOT / bootstrap['model']))['online']
                source = str(ROOT / bootstrap['checkpoint'])
                checkpoint = self.files.load(source)
                if not {'target', 'optimizer', 'replay', 'steps', 'torch_rng'} <= checkpoint.keys() or (
                        reference.keys() != checkpoint['online'].keys() or
                        not all(self.torch.equal(value, checkpoint['online'][key]) for key, value in reference.items())):
                    raise ValueError('The reference does not match its full training checkpoint.')
            else:
                source = str(ROOT / bootstrap['model'])
            self.plan('reference', settings=bootstrap['settings'], source=source,
                      purpose='1차 초급 최고 모델을 새 검증 집합에서 재평가')
            return
        legacy = ROOT / 'models' / 'dqn.pt'
        if self.stage == 1 and self.state['games'] == 0 and legacy.is_file() and f'{stage_id}-existing' not in self.by_id:
            self.plan('existing', settings=base, source=str(legacy), purpose='기존 모델의 독립 비교 평가')
            return
        if stage['previous_best'] and f'{stage_id}-zero_shot' not in self.by_id:
            self.plan('zero_shot', settings=transfer_settings, source=stage['previous_best'], purpose='이전 단계 모델의 무학습 전이')
            return
        if stage['primary'] is None:
            previous = stage['previous_best']
            role = 'transfer' if previous else 'base'
            self.plan(role, settings=transfer_settings, source=previous, transfer=bool(previous), length=length,
                      purpose='이전 최고 가중치 이어 학습' if previous else '기존 기본 Double DQN 설정 학습')
            return
        if stage['previous_best'] and f'{stage_id}-scratch' not in self.by_id:
            transfer = self.by_id[f'{stage_id}-transfer']
            scratch_settings = transfer['settings'].copy()
            scratch_settings.pop('outcome_risk_policy', None)
            self.plan('scratch', settings=scratch_settings, length=transfer['training']['games'],
                      purpose='동일 판수의 무작위 초기화 대조군')
            return
        if stage['pair'] is None and self.promote():
            return
        if stage['pair'] is None:
            self.apply_dihedral_continuation()
            self.reanchor_if_regressed(stage)
        focus = self.stage == 1 and self.config.get('beginner_focus_blocks')
        if stage['pair'] is None and focus and stage.get('focus_no_gain', 0) < focus:
            self.plan_continuation(stage, use_primary=True)
            return
        if (stage['pair'] is None and self.improvement_limit is not None and
                self.state['improvements'] >= self.improvement_limit):
            raise self.Limit('개선 실험 횟수 한도')
        if stage['pair'] is None and not self.new_pair(stage):
            self.plan_continuation(stage)
            return
        pair = stage['pair']
        role = 'candidate' if pair.get('control') else 'control'
        settings = pair['candidate'] if role == 'candidate' else pair['settings']
        self.plan(role, identifier=f'{stage_id}-p{stage["pair_number"]:02d}-{role}', settings=settings,
                  source=pair.get('source', stage['anchor']), length=pair['length'], block=stage['pair_number'],
                  reset_optimizer=pair['reset_optimizer'], changes=pair['changes'] if role == 'candidate' else None,
                  step_budget=pair.get('step_budget'), source_settings=pair['settings'],
                  purpose=pair['reason'] if role == 'candidate' else ('같은 체크포인트에서 같은 환경 스텝으로 추가 학습'
                                                                   if pair.get('step_budget') else '같은 체크포인트에서 같은 판수로 추가 학습'))

    def apply_dihedral_continuation(self):
        policy = self.state.get('dihedral_policy')
        if not policy or self.stage != 1:
            return
        path = self.files.root / 'dihedral_continuation.json'
        if not path.is_file():
            return
        try:
            request = self.read_json(path)
            settings = request['settings']
            supported = {'lr', 'ema_eval_decay', 'dihedral_bootstrap', 'n_step_return', 'augment',
                         'frozen_conv_blocks', 'target_tau', 'dihedral_prediction', 'eps_end', 'target_every'}
            if (not 0 < settings['lr'] <= 1 or set(settings) - supported or
                    ('ema_eval_decay' in settings and not 0 < settings['ema_eval_decay'] < 1) or
                    ('dihedral_bootstrap' in settings and type(settings['dihedral_bootstrap']) is not bool) or
                    ('dihedral_prediction' in settings and type(settings['dihedral_prediction']) is not bool) or
                    ('augment' in settings and type(settings['augment']) is not bool) or
                    ('n_step_return' in settings and settings['n_step_return'] not in (1, 3)) or
                    ('frozen_conv_blocks' in settings and settings['frozen_conv_blocks'] not in (0, 1, 2)) or
                    ('target_tau' in settings and not 0 < settings['target_tau'] <= 1) or
                    ('eps_end' in settings and not 0 <= settings['eps_end'] <= 1) or
                    ('target_every' in settings and
                     (type(settings['target_every']) is not int or settings['target_every'] < 1))):
                raise ValueError('Invalid continuation settings.')
        except (OSError, ValueError, TypeError, KeyError):
            logging.warning('Ignoring invalid eight-view continuation configuration: %s', path)
            return
        if policy.get('continuation') == request:
            return
        stage = self.stage_state
        best = self.by_id.get(stage['best'])
        if not stage['best_checkpoint'] or not best or not best['settings'].get('dihedral_policy'):
            return
        if stage['anchor']:
            preserved = set(policy.get('preserved_checkpoints', ()))
            preserved.add(stage['anchor'])
            policy['preserved_checkpoints'] = sorted(preserved)
        stage['anchor'], stage['primary'] = stage['best_checkpoint'], best['id']
        stage['checks'] = [best['id']]
        policy['continuation'] = request
        reason = f'8방향 정책의 새 학습 설정 적용 · 최고 전체 체크포인트에서 재분기 · {request.get("source", path.name)}'
        self.decision(best['id'], 'dihedral_tuning', reason)
        logging.info('Applied eight-view continuation from %s: %s', best['id'], settings)
        self.commit()

    def stagnation_options(self):
        return self.config.get('stagnation_research') if self.stage >= 2 else None

    def win_improves(self, comparison):
        return bool(comparison and comparison['win_delta'] >= self.stagnation_options()['win_gain']
                    and comparison['win_p'] < self.config['paired_alpha'])

    def win_has_stalled(self):
        options = self.stagnation_options()
        if not options:
            return False
        checks = options['checks']
        recent = [result for result in self.state['results'] if result['stage'] == self.stage
                  and result['role'] in ('control', 'candidate', 'continue')][-checks:]
        return len(recent) == checks and not any(
            result['win_progress'] if 'win_progress' in result else self.win_improves(result.get('vs_previous_best'))
            for result in recent)

    def stagnation_candidates(self, best, source):
        metrics, settings = best['metrics'], best['settings']
        candidates = [
            dict(key='n_step_return', values=[3, 5], default=1, reason='여러 클릭 뒤의 결과를 학습 목표에 반영'),
            dict(key='ema_eval_decay', values=[.99, .995], default=None, reason='검증 정책에 Q 가중치의 지수이동평균 적용'),
            dict(key='target_tau', values=[.005, .01], default=None, reason='목표망을 매 업데이트에서 조금씩 갱신'),
            dict(key='lr', values=[settings['lr'] * .4, settings['lr'] * .7],
                 reason='의미 있는 승률 향상 없이 변동하는 Q 가중치의 갱신 폭 축소'),
        ]
        if settings.get('outcome_risk_policy'):
            scale = self.files.load(source)['outcome_risk_policy']['scale']
            isolated = metrics['failure_patterns'].get('isolated', 0)
            frequent = 3 * isolated >= metrics['games'] - metrics['wins'] > 0
            risk = dict(key='outcome_risk_scale', default=scale,
                        values=[round(scale * factor, 3) for factor in ((4 / 3, 2 / 3) if frequent else (2 / 3, 4 / 3))],
                        reason=f'공개 숫자가 인접하지 않은 칸의 패배 {isolated}건 · 학습된 위험 점수의 영향 조정')
            candidates.insert(0 if frequent else 2, risk)
        return [dict(item, adaptive=True) for item in candidates]

    def new_pair(self, stage):
        settings = self.by_id[stage['primary']]['settings']
        continuation = self.state.get('dihedral_policy', {}).get('continuation')
        if continuation and self.stage == 1 and settings.get('dihedral_policy'):
            settings = dict(settings, **continuation['settings'])
        candidates = self.config['candidates']
        rationale = ''
        if self.config.get('diagnostic_selection') and self.stage == 1:
            diagnostic_file = self.files.root / 'diagnostics' / 'baseline' / 'summary.json'
            if diagnostic_file.exists():
                diagnostics = self.read_json(diagnostic_file)['policies']
                reference = next((row for row in diagnostics if row['policy'] == 'round2'), None)
                if reference:
                    failures = reference['loss_classes']
                    if failures['A'] + failures['B'] > failures['C'] + failures['D']:
                        candidates = sorted(candidates, key=lambda item: item['key'] != 'augment')
                        rationale = f' · 별도 진단에서 확정 안전 대안 또는 확정 지뢰 관련 주원인 {failures["A"] + failures["B"]}건'
        # After a plateau, prioritize exploration, step size or discount before throughput changes.
        if stage['plateau'] >= 2 and not self.config.get('diagnostic_selection'):
            priority = ('eps_end', 'lr', 'contextual', 'gamma', 'decay_steps')
            candidates = sorted(candidates, key=lambda item: priority.index(item['key']) if item['key'] in priority else len(priority))
        best = self.by_id.get(stage['best'])
        best_source = stage['best_checkpoint']
        if best and best_source and self.win_has_stalled():
            candidates = self.stagnation_candidates(best, best_source) + candidates
        for item in candidates:
            key = item['key']
            adaptive = item.get('adaptive')
            base = best['settings'] if adaptive else settings
            source = best_source if adaptive else stage['anchor']
            reference = best if adaptive else self.by_id[stage['primary']]
            current = base.get(key, item.get('default'))
            tried = stage.setdefault('stagnation_tried', {}) if adaptive else None
            for value in item['values']:
                tested = tried.get(best['id'], []) if adaptive else stage['tried']
                if value == current or [key, value] in tested:
                    continue
                length = self.config['eval_block_games']
                speed = stage['seconds_per_game']
                remaining_seconds = self.time_left() - self.final_reserve()
                estimate = reference['metrics']['seconds']
                if speed and self.window_end:
                    possible = int((remaining_seconds - 2.5 * estimate) / (2.4 * speed))
                    if possible < min(self.config['pilot_games'], length):
                        return False
                    length = min(length, possible)
                if self.game_limit is not None and self.state['games'] + 2 * length > self.game_limit:
                    remaining = self.game_limit - self.state['games']
                    if remaining < 2:
                        raise self.Limit('누적 학습 판수 한도')
                    length = remaining // 2
                reason = item['reason'] + rationale
                if adaptive:
                    reason = f'승률 정체 · 최고 모델 {best["id"]}에서 대조 · {reason}'
                elif stage['plateau'] >= 2:
                    reason = f'{reason} · 최근 {stage["plateau"]}회 검증 비교에서 설정 개선 근거 부족'
                stage['pair_number'] += 1
                if adaptive:
                    tried.setdefault(best['id'], []).append([key, value])
                    self.decision(best['id'], 'stagnation_trial', f'{reason} · {key} {current} → {value}')
                else:
                    stage['tried'].append([key, value])
                stage['pair'] = dict(settings=base, candidate=dict(base, **{key: value}), source=source, reason=reason,
                                     changes={key: [current, value]}, length=length,
                                     step_budget=self.config.get('pair_environment_steps'),
                                     reset_optimizer=key == 'contextual')
                return True
        return False

    def reanchor_if_regressed(self, stage):
        guard = self.config.get('retain_best_on_regression')
        best = self.by_id.get(stage['best'])
        if not guard or best is None or not stage.get('best_checkpoint') or stage['primary'] == best['id']:
            return
        checks = stage['checks'][-guard['checks']:]
        if len(checks) < guard['checks'] or best['id'] in checks:
            return
        previous_best = self.files.read_csv(best['boards'])
        paired = [self.compare(self.files.read_csv(self.by_id[key]['boards']), previous_best, self.config) for key in checks]
        if all(m['win_delta'] <= -guard['win_drop'] and m['win_p'] < guard['p'] for m in paired):
            degraded = stage['primary']
            stage['anchor'], stage['primary'] = stage['best_checkpoint'], best['id']
            stage['checks'] = [best['id']]
            self.decision(degraded, 'reanchor', f'연속 {len(checks)}개 검증에서 승률 하락 · 최고 전체 체크포인트 {best["id"]}에서 재분기')
            logging.info('Reanchored stage %s to %s after persistent validation regression.', self.stage, best['id'])
            self.commit()

    def plan_continuation(self, stage, use_primary=False):
        first = not use_primary and self.by_id[stage['primary']]['role'] != 'continue'
        reference = stage['best'] if first else stage['primary']
        result = self.by_id[reference]
        source = stage.get('best_checkpoint') if first else stage['anchor']
        length = self.config['eval_block_games']
        speed = stage['seconds_per_game']
        if speed and self.window_end:
            seconds = self.time_left() - self.final_reserve() - 1.4 * result['metrics']['seconds']
            length = min(length, max(1, int(seconds / (1.2 * speed))))
        if self.game_limit is not None:
            length = min(length, self.game_limit - self.state['games'])
            if length <= 0:
                raise self.Limit('누적 학습 판수 한도')
        reason = ('초급 기존 모델을 같은 설정으로 이어 학습' if use_primary else
                  '완료 가능한 대조 실험 후보가 없어 검증 최고 모델의 계열에서 추가 학습')
        if source is None:
            source = result['model']
            reason += ' · 이전 기록에 최고 모델 전체 체크포인트가 없어 보존된 가중치에서 시작'
            settings = result['settings'].copy()
            if result['role'] == 'existing':
                settings['contextual'] = 'context_head.weight' in self.files.load(source)['online']
            weights_only = True
        else:
            settings = result['settings']
            weights_only = False
        continuation = self.state.get('dihedral_policy', {}).get('continuation')
        if continuation and self.stage == 1 and settings.get('dihedral_policy'):
            selected = continuation['settings']
            settings = dict(settings, **selected)
            reason += f' · 학습률 {settings["lr"]:g}'
            if 'eps_end' in selected:
                reason += f' · 후반 탐험률 {settings["eps_end"]:.0%}'
            if 'target_every' in selected:
                reason += f' · 목표망 동기화 {settings["target_every"]:,}스텝'
            if settings.get('ema_eval_decay') is not None:
                reason += f' · EMA 검증 {settings["ema_eval_decay"]:g}'
            if settings.get('dihedral_bootstrap'):
                reason += ' · 8방향 Q 학습 목표'
            if settings.get('dihedral_prediction'):
                reason += ' · 8방향 Q 예측 손실'
            if settings.get('n_step_return', 1) > 1:
                reason += f' · {settings["n_step_return"]}스텝 목표'
            if settings.get('augment'):
                reason += ' · 무작위 방향 업데이트'
            if settings.get('frozen_conv_blocks'):
                reason += f' · 초기 합성곱 {settings["frozen_conv_blocks"]}개 고정'
            if settings.get('target_tau') is not None:
                reason += f' · 목표망 갱신율 {settings["target_tau"]:g}'
        stage['pair_number'] += 1
        block = stage['pair_number']
        self.plan('continue', identifier=f's{self.stage}-p{block:02d}-continue', settings=settings,
                  source=source, length=length, block=block, transfer=weights_only, purpose=reason)

    def execute(self):
        job = self.state['active']
        if job is None:
            return
        logging.info('%s %s stage=%s games=%s/%s', job['id'], job['phase'], self.stage,
                     job['training']['games'], job['length'])
        self.status('실행 중', job['purpose'])
        if job['phase'] == 'train':
            self.train(job)
        self.verify(job)

    def train(self, job):
        if job['role'] == 'candidate' and not job.get('counted'):
            self.state['improvements'] += 1
            job['counted'] = True
            self.commit()
        cfg = self.config
        source = job['checkpoint'] or job['source']
        trainer = self.Trainer(self.stage, job['settings'], self.training_seed(),
                               self.files.load(source) if source else None,
                               transfer=job['transfer'] and not job['checkpoint'],
                               reset_optimizer=job['reset_optimizer'] and not job['checkpoint'],
                               source_settings=None if job['checkpoint'] else job.get('source_settings'))
        self.active_trainer = trainer
        train = job['training']
        budget = job.get('step_budget')
        if job['checkpoint'] and self.resumed and source == self.resumed['checkpoint']:
            self.resumed.update(trainer_steps=trainer.steps, replay_transitions=trainer.replay.size,
                                optimizer_states=len(trainer.optimizer.state), epsilon=train['epsilon'])
            logging.info('Restored %s: games=%s steps=%s trainer_steps=%s replay=%s optimizer_states=%s epsilon=%s',
                         source, self.resumed['games'], self.resumed['steps'], trainer.steps,
                         trainer.replay.size, len(trainer.optimizer.state), train['epsilon'])
            self.status('실행 중', job['purpose'])
        while (train['steps'] < budget if budget else train['games'] < job['length']):
            self.check()
            if self.game_limit is not None and self.state['games'] >= self.game_limit:
                raise self.Limit('누적 학습 판수 한도')
            start, old_steps = perf_counter(), self.state['steps']
            warm = trainer.replay.size >= max(job['settings']['warmup'], job['settings']['batch'])
            remaining = budget - train['steps'] if budget else None
            reward, loss, updates, epsilon, finished = trainer.play(
                cfg['seed'], self.stage, job['block'], train['games'], self.state, remaining)
            duration = perf_counter() - start
            train['seconds'] += duration
            if warm:
                train['steady_games'] = train.get('steady_games', 0) + 1
                train['steady_seconds'] = train.get('steady_seconds', 0.) + duration
            train['steps'] += self.state['steps'] - old_steps
            train['games'] += int(finished)
            self.state['games'] += int(finished)
            if not finished:
                train['partial_game'] = True
            train['reward'] += reward
            train['loss'] += loss
            train['updates'] += updates
            train['epsilon'] = epsilon
            done = train['games']
            if finished and (done % cfg['progress_games'] == 0 or done == cfg['pilot_games']):
                stats = self.training_summary(train)
                steady_games = train.get('steady_games', 0)
                speed = train['steady_seconds'] / steady_games if steady_games >= 25 else train['seconds'] / done
                self.stage_state['seconds_per_game'] = speed
                target = f'{train["steps"]}/{budget} experiment steps' if budget else f'{done}/{job["length"]} games'
                logging.info('%s %s total=%s steps=%s epsilon=%.3f speed=%.1f steps/s loss=%s',
                             job['id'], target, self.state['games'], self.state['steps'],
                             epsilon, stats['steps_per_second'], stats['mean_loss'])
                self.status('실행 중', job['purpose'])
                if done == cfg['pilot_games']:
                    self.files.json(f'experiments/{job["id"]}/pilot.json', dict(
                        **stats, seconds_per_game=speed, games_after_warmup=steady_games,
                        estimated_block_seconds=speed * job['length'],
                        estimated_games_in_remaining_time=(max(0, int((self.time_left()
                            - self.final_reserve()) / speed)) if self.window_end else None),
                        warmup_complete=trainer.replay.size >= job['settings']['warmup']))
            if done % cfg['checkpoint_games'] == 0 or done == cfg['pilot_games'] or monotonic() - self.checkpoint_time >= cfg['checkpoint_seconds']:
                self.commit(trainer)
        job['phase'] = 'evaluate'
        self.commit(trainer)
        self.active_trainer = None

    def training_seed(self):
        return self.config['seed'] + self.stage * 1000

    @staticmethod
    def training_summary(train):
        attempted = train['games'] + int(train.get('partial_game', False))
        return dict(games=train['games'], steps=train['steps'], mean_reward=train['reward'] / max(1, attempted),
                    mean_loss=train['loss'] / train['updates'] if train['updates'] else None,
                    updates=train['updates'], epsilon=train['epsilon'], seconds=train['seconds'], partial_game=bool(train.get('partial_game')),
                    steps_per_second=train['steps'] / max(train['seconds'], 1e-9))

    def verify(self, job):
        role = job['role']
        settings = job['settings']
        net = None
        risk_spec = None
        if role != 'random':
            self.torch.manual_seed(self.training_seed())
            source = job['checkpoint'] or job['source']
            weights = None
            if source:
                payload = self.files.load(source)
                weights = payload['online']
                if settings.get('ema_eval_decay') is not None:
                    weights = payload.get('ema_online', weights)
                if settings.get('outcome_risk_policy'):
                    risk_spec = payload['outcome_risk_policy']
                del payload
            contextual = 'context_head.weight' in weights if weights is not None else settings['contextual']
            net = self.QNet(contextual).eval()
            if weights is not None:
                net.restore(weights)
        policy = net
        if net is not None and settings.get('dihedral_policy'):
            from model import QEnsemble, outcome_risk_network
            member = outcome_risk_network(net, risk_spec) if risk_spec is not None else net
            policy = QEnsemble([member], dihedral=True).eval()
        self.status('실행 중', f'{job["purpose"]} · 검증 평가')
        seed = self.config.get('validation_seed_base', 1_000_000) + (self.stage - 1) * 100_000
        records, metrics = self.evaluate(self.stage, policy, self.config['validation_games'],
                                         self.config['eval_batch'], seed, self.check)
        result = self.result(job, metrics, seed)
        self.files.csv(result['boards'], records)
        if job['length']:
            result['model'] = f'models/validated/{job["id"]}.pt'
            self.save_validation_model(result, net, risk_spec)
            matched = True
            if role == 'candidate' and job.get('step_budget'):
                control = self.by_id[self.stage_state['pair']['control']]['training']
                matched = all(control[key] == result['training'][key] for key in ('steps', 'updates'))
            options = self.stagnation_options()
            beginner_confirmation = (self.stage == 1 and settings.get('dihedral_policy') and
                                     self.config.get('dihedral_pair_confirmation_games'))
            if matched and role == 'candidate' and (options or beginner_confirmation):
                control = self.by_id[self.stage_state['pair']['control']]
                comparison = self.paired(records, control)
                matched = self.win_improves(comparison) if options else comparison['improved']
                if matched:
                    result['confirmation'] = self.confirm_pair(job, control, policy)
                    comparison = result['confirmation']['comparison']
                    matched = self.win_improves(comparison) if options else comparison['improved']
            if options and role == 'candidate':
                result['confirmed_win_gain'] = matched
            if matched:
                self.choose_best(result, records, net, job['checkpoint'], risk_spec)
            self.complete_training(job, result, records)
            if options and role in ('control', 'candidate', 'continue'):
                result['win_progress'] = self.stage_state['best'] == result['id']
        elif role == 'dihedral_baseline':
            self.stage_state['primary'] = job['id']
            self.choose_best(result, records, net, job['source'])
        elif role in ('existing', 'zero_shot', 'reference'):
            result['model'] = job['source']
            if role == 'reference':
                stage = self.stage_state
                has_full = bool(self.config['bootstrap'].get('checkpoint'))
                stage['anchor'] = job['source'] if has_full else None
                stage['primary'] = job['id']
                self.choose_best(result, records, net, stage['anchor'])
                self.decision(result['id'], 'reference', f'1차 최고 가중치 확인 · 전체 학습 상태 복원 {"가능" if has_full else "불가"}')
            elif role == 'existing':
                self.choose_best(result, records, net)
        self.finish_result(result)
        self.state['active'] = None
        self.commit()
        self.reports(self.files, self.state, self.status('실행 중', f'{job["id"]} 평가 완료'))
        if role == 'candidate' and self.stage == 1 and self.config.get('audit_first_pair') and job['block'] == 1:
            self.audit_pair(result)

    def confirm_pair(self, job, control, policy):
        from model import load_model

        options = self.stagnation_options()
        if options:
            count = options['confirmation_games']
            seed = options['confirmation_seed'] + self.stage * 10_000_000
        else:
            count = self.config['dihedral_pair_confirmation_games']
            seed = self.config['dihedral_pair_confirmation_seed']
        seed += job['block'] * 10_000
        prefix = f'experiments/{job["id"]}'
        self.status('실행 중', f'{job["purpose"]} · 독립 {count:,}판 확인')
        baseline = load_model(self.files.root / control['model'])
        control_rows, control_metrics = self.evaluate(self.stage, baseline, count, self.config['eval_batch'], seed, self.check)
        candidate_rows, candidate_metrics = self.evaluate(self.stage, policy, count, self.config['eval_batch'], seed, self.check)
        self.files.csv(f'{prefix}/confirmation-control.csv', control_rows)
        self.files.csv(f'{prefix}/confirmation-candidate.csv', candidate_rows)
        return dict(seed_base=seed, control=control_metrics, candidate=candidate_metrics,
                    comparison=self.compare(candidate_rows, control_rows, self.config))

    def audit_pair(self, candidate):
        from benchmark_research import run_policy
        count = self.config['audit_first_pair']
        seed = self.config['diagnostic_seed']
        control = self.by_id[candidate['comparison']['reference']]
        for result in (control, candidate):
            folder = f'diagnostics/{result["id"]}'
            self.status('실행 중', f'{result["id"]} 행동과 패배 원인 진단')
            rows, metrics = run_policy(result['id'], 'dqn', count, seed, self.files.root / result['model'], progress=self.check)
            self.files.csv(f'{folder}/boards.csv', rows)
            self.files.json(f'{folder}/summary.json', dict(games=count, seed_base=seed, policies=[metrics]))
            logging.info('%s diagnostic wins=%s/%s failures=%s', result['id'], metrics['wins'], count, metrics['loss_classes'])

    def result(self, job, metrics, seed):
        identifier = job['id']
        return dict(id=identifier, stage=job['stage'], role=job['role'], started_at=job['started_at'],
                    ended_at=self.now(), purpose=job['purpose'], settings=job['settings'], changes=job.get('changes'),
                    training=self.training_summary(job['training']) if job.get('length') else None,
                    lifetime_games=self.state['games'], lifetime_steps=self.state['steps'], elapsed_seconds=self.elapsed(),
                    metrics=metrics, seed_base=seed, boards=f'experiments/{identifier}/boards.csv', model=None,
                    comparison=None, next_reason=None)

    def paired(self, candidate, reference):
        other = self.files.read_csv(reference['boards'])
        return self.compare(candidate, other, self.config)

    def choose_best(self, result, records, net, checkpoint=None, risk_spec=None):
        stage = self.stage_state
        former = self.by_id.get(stage['best'])
        comparison = self.paired(records, former) if former else None
        result['vs_previous_best'] = comparison
        improved = self.win_improves(comparison) if self.stagnation_options() else comparison and comparison['improved']
        if former is None or improved:
            result['model'] = f'models/best/stage-{self.stage}/{result["id"]}.pt'
            self.save_validation_model(result, net, risk_spec)
            if self.stagnation_options() and stage.get('best_checkpoint'):
                preserved = stage.setdefault('preserved_best_checkpoints', [])
                if stage['best_checkpoint'] not in preserved:
                    preserved.append(stage['best_checkpoint'])
            stage['best'] = result['id']
            stage['best_checkpoint'] = checkpoint

    def save_validation_model(self, result, net, risk_spec=None):
        weights = net.state_dict()
        payload = {'online': weights, 'stage': self.stage}
        if risk_spec is not None:
            payload['outcome_risk_policy'] = risk_spec
        elif result['settings'].get('dihedral_policy'):
            payload['q_ensemble'] = {'members': [weights], 'reflected': False, 'dihedral': True}
        self.files.weights(result['model'], payload, 500_000)

    def complete_training(self, job, result, records):
        stage, role = self.stage_state, job['role']
        pair = stage['pair']
        if role in ('base', 'transfer'):
            stage['anchor'], stage['primary'] = job['checkpoint'], job['id']
            stage['primary_games'] += job['length']
            stage['checks'].append(job['id'])
            result['next_reason'] = ('동일 판수의 처음부터 학습한 모델을 비교' if role == 'transfer'
                                     else '학습 기준 모델 확보 후 동일 판수 대조 실험')
        elif role == 'continue':
            if job['source'] != stage['anchor']:
                stage['checks'] = []
            stage['anchor'], stage['primary'] = job['checkpoint'], job['id']
            stage['primary_games'] += job['length']
            stage['checks'].append(job['id'])
            comparison = result['vs_previous_best']
            stage['focus_no_gain'] = 0 if not comparison or comparison['improved'] else stage.get('focus_no_gain', 0) + 1
            result['next_reason'] = '검증 뒤 같은 계열에서 추가 학습하며 승급 조건을 확인'
            self.decision(result['id'], 'continued', f'{job["purpose"]} · {result["next_reason"]}')
        elif role == 'scratch':
            previous = self.by_id[f's{self.stage}-transfer']
            result['comparison'] = dict(reference=previous['id'], **self.paired(records, previous))
            diff = result['comparison']
            result['next_reason'] = (f'처음부터 학습한 모델과 전이 모델 비교 · 전이 대비 승률 {diff["win_delta"] * 100:+.2f}%p '
                                     f'(p={diff["win_p"]:.3g}), 추가 공개율 {diff["extra_ratio_delta"] * 100:+.2f}%p · '
                                     '전이 계열에서 개선 실험 진행')
            self.decision(result['id'], 'transfer_comparison', result['next_reason'])
        elif role == 'control':
            pair['control'], pair['control_anchor'] = job['id'], job['checkpoint']
            result['next_reason'] = f'동일 학습량으로 {pair["reason"]}'
        elif role == 'candidate':
            control = self.by_id[pair['control']]
            comparison = self.paired(records, control)
            if job.get('step_budget'):
                same_steps = control['training']['steps'] == result['training']['steps']
                same_updates = control['training']['updates'] == result['training']['updates']
                comparison.update(matched_env_steps=same_steps, matched_optimizer_updates=same_updates)
                if not (same_steps and same_updates):
                    comparison['improved'] = False
            result['comparison'] = dict(reference=control['id'], **comparison)
            confirmation = (result.get('confirmation') or {}).get('comparison')
            accepted = result.get('confirmed_win_gain',
                                  comparison['improved'] and (confirmation is None or confirmation['improved']))
            stage['plateau'] = 0 if accepted else stage['plateau'] + 1
            stage['anchor'] = job['checkpoint'] if accepted else pair['control_anchor']
            stage['primary'] = job['id'] if accepted else control['id']
            stage['primary_games'] += (result if accepted else control)['training']['games']
            stage['checks'].append(stage['primary'])
            stage['pair'] = None
            stage['focus_no_gain'] = 0
            decision = '후보 채택' if accepted else '대조군 유지'
            result['next_reason'] = (f'{decision} · 승률 차이 {comparison["win_delta"] * 100:+.2f}%p '
                                     f'(p={comparison["win_p"]:.3g}) · 추가 공개율 차이 '
                                     f'{comparison["extra_ratio_delta"] * 100:+.2f}%p · {pair["reason"]}')
            if confirmation is not None:
                result['next_reason'] += (f' · 독립 재검증 승률 차이 {confirmation["win_delta"] * 100:+.2f}%p '
                                          f'(p={confirmation["win_p"]:.3g})')
            elif self.stagnation_options():
                result['next_reason'] += ' · 정규 검증의 승률 향상 기준으로 독립 재검증 대상 선정'
            if stage['plateau'] >= self.config['plateau_pairs']:
                result['next_reason'] += ' · 최근 정체를 검토하고 남은 예산에서 다음 후보 또는 승급 심사 진행'
            self.decision(result['id'], 'accepted' if accepted else 'retained_control', result['next_reason'])

    def promote(self):
        stage = self.stage_state
        gate = self.config['promotion'].get(str(self.stage))
        if gate is None:
            return False
        if self.config.get('strict_promotion'):
            return self.strict_promote(stage, gate)
        review = [stage['primary'], gate, self.config['plateau_pairs']]
        if stage['last_promotion_check'] == review:
            return False
        stage['last_promotion_check'] = review
        checks = [self.by_id[key]['metrics'] for key in stage['checks'][-gate['checks']:]]
        n = stage['primary_games']
        reason = f'{n:,}판 학습 · 안정성 평가 {len(checks)}/{gate["checks"]}회'
        standard = (n >= gate['min_games'] and len(checks) == gate['checks'] and
                    all(m['win_rate'] >= gate['win'] and m['extra_ratio'] >= gate['extra_ratio'] for m in checks))
        fallback = (n >= gate['fallback_games'] and len(checks) == gate['checks'] and
                    stage['plateau'] >= self.config['plateau_pairs'] and
                    all(m['win_ci'][0] >= gate['fallback_win'] and m['extra_ratio'] >= gate['fallback_extra_ratio'] for m in checks))
        if standard or fallback:
            stage_limit = '기본 승급 기준 충족' if standard else '충분한 학습 후 반복 정체를 확인해 사전 정의한 완화 기준 적용'
            self.decision(stage['primary'], 'promotion', f'{reason} · {stage_limit} · {self.stage + 1}단계로 전이')
            source = self.by_id[stage['best']]['model']
            stage['anchor'] = None
            self.state['stage'] += 1
            self.state['stages'][str(self.stage)] = self.new_stage()
            self.stage_state['previous_best'] = source
            self.commit()
            logging.info('Promoted to stage %s: %s', self.stage, stage_limit)
            return True
        if checks:
            last = checks[-1]
            reason += f' · 최신 승률 {last["win_rate"]:.2%}, 추가 공개율 {last["extra_ratio"]:.2%}'
        self.decision(stage['primary'], 'hold', f'{reason} · 데이터와 기준을 확인하며 현재 난이도 유지')
        return False

    def promote_outcome_policy(self, model_name):
        from hashlib import sha256
        from model import load_model

        root = self.files.root
        model_path = (root / model_name).resolve()
        if root not in model_path.parents or model_path.suffix != '.pt':
            raise ValueError('The requested policy must be a model inside this research directory.')
        deployment = self.read_json(model_path.with_name('deployment.json'))
        if (not deployment.get('confirmed') or deployment.get('stage') != 1 or deployment.get('model') != model_path.name or
                'outcome_risk_policy' not in self.files.load(model_path)):
            raise ValueError('The requested model must be a confirmed beginner outcome-risk policy.')
        identifier = f's1-outcome-risk-{sha256(model_path.read_bytes()).hexdigest()[:12]}'
        primary = self.by_id.get(identifier)
        if primary is None:
            start = self.now()
            self.status('실행 중', '학습된 위험 점수 정책 · 승급 전 정규 검증')
            seed = self.config.get('validation_seed_base', 1_000_000)
            rows, metrics = self.evaluate(1, load_model(model_path), self.config['validation_games'],
                                          self.config['eval_batch'], seed, self.check)
            settings = dict(self.config['base'], contextual=True, dihedral_policy=True, outcome_risk_policy=True)
            job = dict(id=identifier, stage=1, role='existing', settings=settings, started_at=start,
                       purpose='학습된 위험 점수 정책 · 승급 전 정규 검증')
            primary = self.result(job, metrics, seed)
            primary['model'] = model_path.relative_to(root).as_posix()
            self.files.csv(primary['boards'], rows)
            self.finish_result(primary)
            self.commit()
        return self.strict_promote(self.stage_state, self.config['promotion']['1'], primary)

    def strict_promote(self, stage, gate, primary=None):
        external_policy = primary is not None
        if primary is None:
            primary = self.by_id[stage['primary']]
        if stage['last_promotion_check'] == primary['id']:
            return False
        if primary['metrics']['win_rate'] < gate['win']:
            stage['last_promotion_check'] = primary['id']
            self.decision(primary['id'], 'hold', f'검증 승률 {primary["metrics"]["win_rate"]:.2%} · 승급 목표 {gate["win"]:.0%}')
            return False

        from model import load_model
        model = load_model(self.files.root / primary['model'])
        attempt = stage['pair_number']
        prefix = f'{primary["id"]}-promotion'
        for index in range(gate['checks'] + 1):
            final = index == gate['checks']
            identifier = f'{prefix}-{index + 1}'
            cohort = (self.stage * 2 + int(final)) * 10**12 + attempt * 10**8 + index * 100_000
            count = self.config['final_games' if final else 'validation_games']
            record = self.by_id.get(identifier)
            if record is None:
                start = self.now()
                role = 'promotion_test' if final else 'promotion_validation'
                purpose = '승급 독립 테스트' if final else f'승급 검증 {index + 1}/{gate["checks"]}'
                self.status('실행 중', purpose)
                rows, metrics = self.evaluate(self.stage, model, count, self.config['eval_batch'], cohort, self.check)
                job = dict(id=identifier, stage=self.stage, role=role, settings=primary['settings'],
                           started_at=start, purpose=purpose)
                record = self.result(job, metrics, cohort)
                record['model'] = primary['model']
                self.files.csv(record['boards'], rows)
                self.finish_result(record)
                self.commit()
            if record['metrics']['win_rate'] < gate['win']:
                stage['last_promotion_check'] = primary['id']
                self.decision(identifier, 'hold', f'승급 보류 · {record["purpose"]} {record["metrics"]["win_rate"]:.2%} / {gate["win"]:.0%}')
                self.commit()
                return False

        self.decision(primary['id'], 'promotion', f'분리 검증 {gate["checks"]}회와 독립 테스트에서 모두 {gate["win"]:.0%} 이상')
        source = primary['model']
        if external_policy:
            policy = self.state.setdefault('dihedral_policy', {'stage': 1})
            preserved = set(policy.get('preserved_checkpoints', ()))
            preserved.update(path for path in (stage['anchor'], stage['best_checkpoint']) if path)
            policy['preserved_checkpoints'] = sorted(preserved)
            stage['best'] = stage['primary'] = primary['id']
            stage['best_checkpoint'] = None
        stage['anchor'] = None
        self.state['stage'] += 1
        self.state['stages'][str(self.stage)] = self.new_stage()
        self.stage_state['previous_best'] = source
        if primary['settings'].get('outcome_risk_policy'):
            self.stage_state['previous_risk_policy'] = True
        self.commit()
        logging.info('Promoted to stage %s after independent checks.', self.stage)
        return True

    def decision(self, identifier, kind, reason):
        self.state['decisions'].append(dict(id=identifier, stage=self.stage, time=self.now(), kind=kind, reason=reason))

    def finish_result(self, result):
        self.files.json(f'experiments/{result["id"]}/result.json', result)
        self.state['results'].append(result)
        self.by_id[result['id']] = result
        m = result['metrics']
        logging.info('%s wins=%s/%s (%0.2f%%) opened=%0.2f%% post-first=%0.2f%% eval=%0.1fs', result['id'],
                     m['wins'], m['games'], 100*m['win_rate'], 100*m['opened_ratio'], 100*m['extra_ratio'], m['seconds'])

    def final_tests(self):
        for number, stage in sorted(self.state['stages'].items(), reverse=True):
            best = self.by_id.get(stage['best'])
            if not best:
                continue
            start = self.now()
            self.status('실행 중', f'{number}단계 최고 모델의 독립 최종 테스트')
            try:
                self.check(final=True)
                from model import load_model
                model = load_model(self.files.root / best['model'])
                seed = self.config.get('final_seed_base', 100_000_000) + self.state['runs'] * 1_000_000 + (int(number) - 1) * 100_000
                rows, metrics = self.evaluate(int(number), model, self.config['final_games'], self.config['eval_batch'],
                                              seed, lambda: self.check(final=True))
                job = dict(id=f's{number}-final-run{self.state["runs"]:04d}', stage=int(number), role='final',
                           settings=best['settings'], started_at=start, purpose='모델 선택과 분리한 독립 최종 테스트')
                result = self.result(job, metrics, seed)
                result['model'] = best['model']
                self.files.csv(result['boards'], rows)
                self.finish_result(result)
                self.commit()
            except self.Limit as limit:
                self.decision(best['id'], 'final_deferred', f'{number}단계 최종 평가 보류 · {limit}')
                logging.info('Final evaluation deferred: %s', limit)
                break


if __name__ == '__main__':
    main()
