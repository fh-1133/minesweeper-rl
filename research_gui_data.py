"""Read-only dashboard data and subprocess commands, using only the standard library."""
from datetime import datetime, timedelta, timezone
import csv
import json
import os
from pathlib import Path
import subprocess
import sys
from uuid import uuid4

from research_runtime import PRIORITIES, ROOT

KST = timezone(timedelta(hours=9))
RUN = ROOT / 'research_round3'
ROUND2 = ROOT / 'research_round2'
ARCHIVE = ROOT / 'research'
CONFIG = ROOT / 'research_round3_config.json'
PREFERENCES = ROOT / 'research_gui_settings.json'
STAGES = {1: '초급 · 9×9 · 지뢰 10개', 2: '중급 · 16×16 · 지뢰 40개', 3: '고급 · 30×16 · 지뢰 99개'}
PRIORITY_LABELS = {'idle': '매우 낮음', 'below_normal': '낮음', 'normal': '보통'}
HIDDEN = getattr(subprocess, 'CREATE_NO_WINDOW', 0)
PYTHON = ROOT / '.venv' / 'Scripts' / 'python.exe' if os.name == 'nt' else Path(sys.executable)
NON_VALIDATION = {'final', 'promotion_test', 'promotion_validation'}
OVERNIGHT_ACTIVE = {'self_play', 'train', 'evaluate', 'confirm'}


def parse_time(value):
    try:
        date = datetime.fromisoformat(value)
        return date if date.utcoffset() is not None else None
    except (TypeError, ValueError):
        return None


def process_alive(pid, started):
    """Return None when the OS prevents verification. Request read-only process access."""
    if not isinstance(pid, int) or pid <= 0:
        return None
    if os.name != 'nt':
        try:
            os.kill(pid, 0)
            return True
        except ProcessLookupError:
            return False
        except PermissionError:
            return None
    import ctypes
    from ctypes import wintypes
    kernel = ctypes.WinDLL('kernel32', use_last_error=True)
    kernel.OpenProcess.argtypes = (wintypes.DWORD, wintypes.BOOL, wintypes.DWORD)
    kernel.OpenProcess.restype = wintypes.HANDLE
    kernel.CloseHandle.argtypes = (wintypes.HANDLE,)
    kernel.WaitForSingleObject.argtypes = (wintypes.HANDLE, wintypes.DWORD)
    kernel.WaitForSingleObject.restype = wintypes.DWORD
    kernel.GetProcessTimes.argtypes = (wintypes.HANDLE, *(ctypes.POINTER(wintypes.FILETIME),) * 4)
    handle = kernel.OpenProcess(0x101000, False, pid)  # SYNCHRONIZE | PROCESS_QUERY_LIMITED_INFORMATION
    if not handle:
        return False if ctypes.get_last_error() in (87, 1168) else None
    try:
        wait = kernel.WaitForSingleObject(handle, 0)
        if wait == 0:
            return False
        if wait != 258:
            return None
        if started:
            times = [wintypes.FILETIME() for _ in range(4)]
            if not kernel.GetProcessTimes(handle, *(ctypes.byref(t) for t in times)):
                return None
            created = (times[0].dwHighDateTime << 32) | times[0].dwLowDateTime
            created_seconds = created / 10_000_000 - 11_644_473_600
            if created_seconds > started.timestamp() + 1:
                return False
        return True
    finally:
        kernel.CloseHandle(handle)


def health(status):
    if not status:
        return 'unknown', None
    alive = process_alive(status.get('pid'), parse_time(status.get('started_at')))
    if status.get('status') != '실행 중':
        return 'stopped', alive
    if alive is False:
        return 'dead', False
    updated = parse_time(status.get('updated_at'))
    if not updated or (datetime.now(KST) - updated).total_seconds() > 55:
        return 'stale', alive
    return ('active' if alive is True else 'unknown'), alive


class DashboardData:
    def __init__(self, run=RUN, archive=ARCHIVE):
        self.run, self.archive = run, archive
        self.cache = {}

    def read(self, path):
        former = self.cache.get(path)
        try:
            stat = path.stat()
            key = (stat.st_mtime_ns, stat.st_size)
            if former and former[0] == key:
                return former[1]
            value = json.loads(path.read_text(encoding='utf-8'))
        except FileNotFoundError:
            return former[1] if former else {}
        except (OSError, ValueError):
            return former[1] if former else {}
        self.cache[path] = key, value
        return value

    def state(self, study=None):
        if self.is_overnight(study):
            data = self.read(study / 'state.json')
            results, games, steps = [], 0, 0
            for pair in data.get('results', []):
                games += pair['training']['games']
                steps += pair['training']['steps']
                for item in pair['results']:
                    arm = item['arm']
                    role = {'origin': '기준', 'control': 'control', 'risk_calibrated': 'candidate'}[arm]
                    results.append(dict(id=f'{pair["pair"]:04d}-{arm}', role=role, stage=1, metrics=item,
                                        lifetime_games=games, lifetime_steps=steps))
            return dict(results=results, games=games, steps=steps, stage=1)
        return self.read((study or self.run) / 'research_state.json')

    def is_overnight(self, study):
        return study is not None and study.parent == self.run / 'beginner_90_overnight'

    def overnight_study(self):
        directory = self.run / 'beginner_90_overnight'
        return next((path.parent for path in sorted(directory.glob('*/status.json'), reverse=True)
                     if self.read(path)), None)

    def beginner_to_resume(self):
        study = self.overnight_study()
        if not study:
            return None
        status = self.read(study / 'status.json')
        if not status.get('target_confirmed') and self.stopped_saved(dict(status, overnight=study)):
            return study
        return None

    def studies(self):
        night = self.overnight_study()
        return ([('초급 야간', night)] if night else []) + [('3차', self.run), ('2차', ROUND2), ('1차', self.archive)]

    def status(self):
        standard = self.read(self.run / 'status.json')
        night = self.overnight_study()
        if not night:
            return standard
        raw = self.read(night / 'status.json')
        night_updated, standard_updated = (parse_time(x.get('updated_at')) for x in (raw, standard))
        state = self.read(night / 'state.json')
        phase = raw.get('phase')
        active = phase in OVERNIGHT_ACTIVE
        started_at = state.get('started_at')
        night_alive = process_alive(raw.get('pid'), parse_time(started_at)) if active else False
        standard_active = standard.get('status') == '실행 중' and health(standard)[1] is not False
        if not night_updated or standard_active or (
                night_alive is False and standard_updated and standard_updated > night_updated):
            return standard
        shown = raw if active else raw.get('last_progress', raw)
        pair = shown.get('pair')
        pair_path = night / 'pairs' / f'{pair:04d}' if isinstance(pair, int) else None
        history = self.state(night)
        games, steps = history['games'], history['steps']
        if pair_path and pair > len(state.get('results', [])):
            n, g = self.overnight_training(pair_path, shown)
            steps = steps + n if n is not None else None
            games = games + g if g is not None else None
        last = state['results'][-1] if state.get('results') else {}
        recent = next((x for x in last.get('results', []) if x.get('arm') == 'risk_calibrated'), {})
        best = raw.get('best') or {}
        current = best.get('model')
        arm = raw.get('arm')
        if pair_path and phase in ('evaluate', 'confirm') and arm in ('origin', 'control', 'risk_calibrated'):
            path = pair_path / f'{arm}.pt'
            if path.is_file():
                current = path.relative_to(self.run).as_posix()
        started = parse_time(state.get('study_started_at') or state.get('started_at'))
        ended = datetime.now(KST) if active else night_updated
        return dict(raw, status='실행 중' if active else '종료', stage=1, overnight=night,
                    started_at=started_at, budget_end=raw.get('deadline'), priority='below_normal',
                    current_model=current, recent=recent, best_model=best.get('model'),
                    elapsed_seconds=(ended - started).total_seconds() if started else None,
                    games=games, steps=steps, self_play_steps=shown.get('steps'), experiment=f'야간 {pair}회차' if pair else None,
                    detail=raw.get('reason') or shown.get('variant'))

    def overnight_training(self, pair, status):
        if status.get('phase') == 'self_play':
            return status.get('steps'), status.get('games')
        training = self.read(pair / 'training.json')
        if training:
            return training.get('steps'), training.get('games')
        try:
            with (pair / 'self_play_games.csv').open(encoding='utf-8-sig', newline='') as handle:
                games = sum(1 for _ in csv.DictReader(handle))
        except OSError:
            return None, None
        plan = self.read(pair / 'plan.json')
        return plan.get('config', {}).get('environment_steps'), games

    def best(self, stage, study=None):
        if self.is_overnight(study):
            best = self.read(study / 'state.json').get('best')
            if stage != 1 or not best or not best.get('model'):
                return None
            return dict(id=f'초급 야간 · {best["win_rate"]:.2%}', metrics=best, model=str(self.run / best['model']))
        state = self.state(study)
        name = state.get('stages', {}).get(str(stage), {}).get('best')
        return next((r for r in reversed(state.get('results', [])) if r['id'] == name), None)

    def model(self, study, result):
        if not result or not result.get('model'):
            return None
        path = (study / result['model']).resolve()
        if ROOT in path.parents and path.suffix == '.pt' and path.is_file():
            return path
        return None

    def models(self, stage):
        items = {}
        for label, study in self.studies():
            best = self.best(stage, study)
            if path := self.model(study, best):
                name = best['id'] if self.is_overnight(study) else f'{label} 최고 · {best["id"]}'
                items[name] = path
        policy_labels = {'reflection': '4방향 Q 평균', 'dihedral': '8방향 Q 평균',
                         'checkpoints': '체크포인트 Q 평균', 'checkpoint_reflection': '체크포인트·반전 Q 평균'}
        for report in sorted((self.run / 'inference_policy').glob('*/summary.json'), reverse=True):
            study = self.read(report)
            name = study.get('finalist')
            if not study.get('confirmed') or study.get('plan', {}).get('stage') != stage or name not in policy_labels:
                continue
            rate = study.get('holdout', {}).get(name, {}).get('win_rate')
            if isinstance(rate, (int, float)) and (path := self.model(report.parent, {'model': f'{name}.pt'})):
                items[f'별도 검증 · {policy_labels[name]} · {rate:.2%}'] = path
        for manifest in sorted((self.run / 'outcome_safety_matched').glob('*/risk_ranking/deployment.json'), reverse=True):
            result = self.read(manifest)
            rate = result.get('win_rate')
            if result.get('confirmed') and result.get('stage') == stage and isinstance(rate, (int, float)):
                if path := self.model(manifest.parent, result):
                    items.setdefault(f'별도 검증 · 학습된 위험 점수 · {rate:.2%}', path)
        for label, study in self.studies():
            for result in reversed(self.state(study).get('results', [])):
                if result['stage'] == stage and result.get('training') and (path := self.model(study, result)):
                    if path not in items.values():
                        items[f'{label} · {result["id"]}'] = path
        return items

    def diagnostics(self, study=None):
        home = (study or self.run) / 'diagnostics'
        reviews = []
        for path in sorted(home.glob('*/summary.json')):
            sample = self.read(path)
            reviews.extend((path.parent.name, row) for row in sample.get('policies', []))
        return reviews

    def stopped_saved(self, status):
        if night := status.get('overnight'):
            state = self.read(night / 'state.json')
            return bool(status.get('phase') == 'stopped' and state.get('finished_at') and
                        self.model(self.run, state.get('best')))
        saved = status.get('saved') or {}
        state = self.state()
        if not saved.get('complete') or saved.get('games') != state.get('games') or saved.get('steps') != state.get('steps'):
            return False
        stage = state.get('stages', {}).get(str(state.get('stage')), {})
        references = {(state.get('active') or {}).get('checkpoint'), stage.get('anchor'), stage.get('best_checkpoint')}
        path = saved.get('checkpoint')
        return path in references and self.model(self.run, {'model': path}) is not None

    def request_overnight_stop(self, status):
        study = status.get('overnight')
        if not self.is_overnight(study):
            raise ValueError('현재 야간 실행을 확인할 수 없습니다.')
        raw = self.read(study / 'status.json')
        if raw.get('phase') not in OVERNIGHT_ACTIVE or raw.get('pid') != status.get('pid'):
            raise ValueError('야간 실행 상태가 바뀌었습니다. 새로고침 후 다시 시도하세요.')
        (study / 'stop.request').touch(exist_ok=True)

    def log(self, status=None):
        if status and (night := status.get('overnight')):
            state = self.read(night / 'state.json')
            lines = []
            for pair in state.get('results', [])[-15:]:
                rates = ' / '.join(f'{x["win_rate"]:.2%}' for x in pair['results'])
                decision = '후보 채택' if pair['accepted'] else '기준 모델 유지'
                lines.append(f'{pair["pair"]}회차 · {pair["variant"]} · 원본 / 대조 / 후보 {rates} · {decision}')
            lines.append(f'{status.get("updated_at", "")} · {status.get("experiment") or "초급 야간"} · '
                         f'{status.get("detail") or status["phase"]}')
            return '\n'.join(lines)
        path = self.run / 'logs' / 'research.log'
        try:
            with path.open('rb') as handle:
                handle.seek(max(0, path.stat().st_size - 14000))
                return '\n'.join(handle.read().decode('utf-8', errors='replace').splitlines()[-60:])
        except OSError:
            return '아직 읽을 수 있는 학습 로그가 없습니다.'


def start_command(run, settings, started):
    command = [str(PYTHON), '-X', 'utf8', '-u', str(ROOT / 'auto_research.py'),
               '--run-dir', str(run), '--config', str(CONFIG), '--window-start', started.isoformat(),
               '--threads', str(settings['threads']), '--priority', settings['priority']]
    return command + (['--unlimited'] if settings['unlimited'] else ['--hours', str(settings['hours'])])


def start_training(run, settings, started):
    return launch_training(run, start_command(run, settings, started))


def start_beginner_training(run, study):
    command = [str(PYTHON), '-X', 'utf8', '-u', str(ROOT / 'beginner_overnight.py'),
               '--until-target', '--continue-from', str(study)]
    return launch_training(run, command)


def launch_training(run, command):
    run = run.resolve()
    if ROOT not in run.parents:
        raise ValueError('학습 기록 경로는 프로젝트 폴더 안에 있어야 합니다.')
    logs = run / 'logs'
    logs.mkdir(parents=True, exist_ok=True)
    log = logs / f'launcher-gui-{datetime.now(KST):%Y%m%d-%H%M%S}-{uuid4().hex[:8]}.log'
    with log.open('xb') as output:
        process = subprocess.Popen(command, cwd=ROOT, creationflags=HIDDEN,
                                   stdin=subprocess.DEVNULL, stdout=output, stderr=subprocess.STDOUT)
    return process, log


def stop_command(run):
    return [str(PYTHON), '-X', 'utf8', str(ROOT / 'auto_research.py'), '--run-dir', str(run), '--stop']


def preview_command(action, stage, policy, model=None):
    command = [str(PYTHON), '-X', 'utf8', str(ROOT / 'main.py'), '--threads', '1', action,
               '--stage', str(stage), '--policy', policy, '--center-first', '--managed-preview']
    return command + (['--model', str(model)] if model else [])


def preview_options():
    return {'cwd': ROOT, 'env': dict(os.environ, MINESWEEPER_PREVIEW='1'),
            'creationflags': HIDDEN | (PRIORITIES['idle'] if os.name == 'nt' else 0),
            'stdout': subprocess.PIPE, 'stderr': subprocess.STDOUT, 'encoding': 'utf-8', 'errors': 'replace'}
