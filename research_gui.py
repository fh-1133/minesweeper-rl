"""Windows dashboard for the independent Minesweeper research process."""
from datetime import datetime
import json
import math
import os
from pathlib import Path
import shutil
import subprocess
from time import monotonic
import tkinter as tk
from tkinter import messagebox, ttk
from uuid import uuid4

from research_gui_data import (CONFIG, HIDDEN, KST, NON_VALIDATION, PREFERENCES, PRIORITY_LABELS, ROOT, RUN,
                               STAGES, DashboardData, health, parse_time, preview_command, preview_options,
                               start_beginner_training, start_training, stop_command)

MISSING = '미확인'
INK, MUTED, PAPER, EDGE, TEAL, NAVY = '#172b39', '#516775', '#f3f7f8', '#dce6ea', '#006c66', '#132f3a'
HEALTH = {'active': '학습 실행 중', 'stopped': '학습 중단됨', 'dead': '프로세스 종료 감지',
          'stale': '상태 갱신 지연', 'unknown': '실행 상태 미확인'}
DEFAULTS = dict(hours=8., unlimited=False, threads=2, priority='below_normal', games=1000, delay=250, stage=1, model='')


def percent(value):
    return MISSING if value is None else f'{value:.2%}'


def number(value):
    return MISSING if value is None else f'{value:,}'


def duration(seconds):
    if seconds is None:
        return MISSING
    hours, rest = divmod(max(0, int(seconds)), 3600)
    minutes, seconds = divmod(rest, 60)
    return f'{hours:02d}:{minutes:02d}:{seconds:02d}'


def place_text(parent, text, row, **options):
    label = ttk.Label(parent, text=text, **options)
    label.grid(row=row, column=0, sticky='w')
    return label


class ResearchManager:
    def __init__(self, root, data=None, preferences=PREFERENCES):
        self.root, self.data, self.preferences = root, data or DashboardData(), preferences
        self.settings = dict(DEFAULTS, **self.data.read(preferences))
        stage = self.settings['stage']
        self.stage = stage if type(stage) is int and stage in STAGES else DEFAULTS['stage']
        self.settings['stage'] = self.stage
        self.config = self.data.read(CONFIG)
        self.model_map = {}
        self.field = {}
        self.launch = self.stopping = self.preview = None
        self.pending = None
        self.status = {}
        self.health = 'unknown'
        self.alive = None
        self.last_log = ''
        self.stop_message = ''
        self.research_message = tk.StringVar(value='')
        self.notice = tk.StringVar(value='')
        self.stage_name = tk.StringVar()
        self.model_name = tk.StringVar(value=self.settings['model'])
        root.title('지뢰찾기 강화학습 관리 · 3차 연구')
        root.geometry('1140x795')
        root.minsize(965, 700)
        root.configure(bg=PAPER)
        self.styles()
        self.build()
        self.tick()

    def styles(self):
        style = ttk.Style(self.root)
        style.theme_use('clam')
        self.root.option_add('*Font', ('Malgun Gothic', 10))
        style.configure('.', background=PAPER, foreground=INK, font=('Malgun Gothic', 10))
        style.configure('TButton', background='#ffffff', bordercolor=EDGE, padding=(10, 6))
        style.map('TButton', background=[('active', '#e4f1f1'), ('disabled', '#e9eff1')],
                  foreground=[('disabled', '#647986')])
        style.configure('Primary.TButton', background=TEAL, foreground='white', padding=(12, 6))
        style.map('Primary.TButton', background=[('active', '#005955'), ('disabled', '#e0e9ea')],
                  foreground=[('disabled', '#647986')])
        style.configure('Stop.TButton', foreground='#972e28')
        style.configure('Header.TFrame', background=NAVY)
        style.configure('Header.TLabel', background=NAVY, foreground='white', font=('Malgun Gothic', 19, 'bold'))
        style.configure('HeaderDetail.TLabel', background=NAVY, foreground='#cae5ea')
        style.configure('Card.TFrame', background='white')
        style.configure('Card.TLabel', background='white', foreground=INK)
        style.configure('CardTitle.TLabel', background='white', foreground=INK, font=('Malgun Gothic', 12, 'bold'))
        style.configure('Key.TLabel', background='white', foreground=MUTED, font=('Malgun Gothic', 9))
        style.configure('Value.TLabel', background='white', foreground=INK, font=('Malgun Gothic', 10, 'bold'))
        style.configure('Note.TLabel', foreground=MUTED)
        style.configure('Treeview', rowheight=27, background='white', fieldbackground='white')

    def build(self):
        self.root.columnconfigure(0, weight=1)
        self.root.rowconfigure(1, weight=1)
        header = ttk.Frame(self.root, style='Header.TFrame', padding=(22, 13))
        header.grid(row=0, column=0, sticky='ew')
        header.columnconfigure(0, weight=1)
        ttk.Label(header, text='지뢰찾기 강화학습', style='Header.TLabel').grid(row=0, column=0, sticky='w')
        ttk.Label(header, textvariable=self.research_message, style='HeaderDetail.TLabel').grid(row=0, column=1, sticky='e')
        body = ttk.Frame(self.root, padding=(16, 12))
        body.grid(row=1, column=0, sticky='nsew')
        body.columnconfigure(0, weight=1)
        body.rowconfigure(3, weight=1)
        actions = ttk.Frame(body)
        actions.grid(row=0, column=0, sticky='ew', pady=(0, 10))
        for col in range(6):
            actions.columnconfigure(col, weight=1, uniform='actions')
        for col, (name, command, style) in enumerate((
                ('학습 시작', lambda: self.start(False), 'Primary.TButton'),
                ('학습 안전 중단', self.stop, 'Stop.TButton'),
                ('3차 학습 재개', lambda: self.start(True), 'Primary.TButton'),
                ('초급 90% 학습 재개', lambda: self.start(True, beginner=True), 'Primary.TButton'),
                ('학습 상태 새로고침', self.refresh, 'TButton'),
                ('학습 설정 변경', self.settings_dialog, 'TButton'))):
            button = ttk.Button(actions, text=name, command=command, style=style)
            button.grid(row=0, column=col, sticky='ew', padx=(0, 7) if col < 5 else 0)
            if col < 4:
                setattr(self, ('start_button', 'stop_button', 'resume_button', 'beginner_button')[col], button)

        cards = ttk.Frame(body)
        cards.grid(row=1, column=0, sticky='ew')
        groups = (('프로세스', ('현재 난이도', '학습 PID', '현재 모델', '실험 ID', '학습·평가 단계', '현재 실험 학습량')),
                  ('학습 성과', ('누적 게임 수', '누적 환경 스텝', '선택 최고 검증 승률', '최근 검증 승률', '최근 첫 클릭 후 추가 공개율', '승급 목표 · 달성도')),
                  ('실행 예산', ('누적 학습 시간', '이번 실행 남은 시간', '예정 종료 시각', 'CPU 스레드', '프로세스 우선순위', 'SSD 여유 공간')))
        for col, (title, labels) in enumerate(groups):
            cards.columnconfigure(col, weight=1, uniform='cards')
            card = ttk.Frame(cards, style='Card.TFrame', padding=(12, 9))
            card.grid(row=0, column=col, sticky='nsew', padx=(0, 8) if col < 2 else 0)
            place_text(card, title, 0, style='CardTitle.TLabel')
            for line, label in enumerate(labels, 1):
                ttk.Label(card, text=label, style='Key.TLabel').grid(row=line, column=0, sticky='w', pady=(5, 0))
                value = self.field[label] = tk.StringVar(value=MISSING)
                ttk.Label(card, textvariable=value, style='Value.TLabel', wraplength=170, justify='left').grid(
                    row=line, column=1, sticky='w', padx=(8, 0), pady=(5, 0))

        models = ttk.Frame(body, style='Card.TFrame', padding=(12, 10))
        models.grid(row=2, column=0, sticky='ew', pady=10)
        for col in range(4):
            models.columnconfigure(col, weight=1, uniform='models')
        ttk.Label(models, text='재생·평가 모델', style='CardTitle.TLabel').grid(row=0, column=0, sticky='w')
        self.stage_box = ttk.Combobox(models, textvariable=self.stage_name, state='readonly', width=26)
        self.stage_box.grid(row=0, column=1, sticky='ew', padx=4)
        self.stage_box.bind('<<ComboboxSelected>>', self.change_stage)
        self.model_box = ttk.Combobox(models, textvariable=self.model_name, state='readonly', width=27)
        self.model_box.grid(row=0, column=2, columnspan=2, sticky='ew', padx=(4, 0))
        for index, (name, command) in enumerate((
                ('최고 성능 모델 플레이', lambda: self.play('best')), ('선택 모델 플레이', lambda: self.play('selected')),
                ('무작위 AI 플레이', lambda: self.play('random')), ('모델 성능 평가', self.evaluate),
                ('학습 성능 그래프 확인', self.charts), ('연구 보고서 열기', self.report),
                ('실험 결과 폴더 열기', self.folder), ('전문 풀이 알고리즘 플레이', lambda: self.play('solver')))):
            button = ttk.Button(models, text=name, command=command)
            button.grid(row=1 + index // 4, column=index % 4, sticky='ew', padx=(0, 6), pady=(6, 0))
            if index < 4 or index == 7:
                setattr(self, ('best_button', 'selected_button', 'random_button', 'eval_button')[index] if index < 4 else 'solver_button', button)

        log_frame = ttk.Frame(body, style='Card.TFrame', padding=(12, 9))
        log_frame.grid(row=3, column=0, sticky='nsew')
        log_frame.columnconfigure(0, weight=1)
        log_frame.rowconfigure(1, weight=1)
        place_text(log_frame, '최근 학습 로그', 0, style='CardTitle.TLabel')
        self.log = tk.Text(log_frame, height=6, wrap='none', bg='#182f3c', fg='#e0edf0', font=('Consolas', 10),
                           padx=9, pady=7, relief='flat', state='disabled')
        self.log.grid(row=1, column=0, sticky='nsew', pady=(6, 0))
        scroll = ttk.Scrollbar(log_frame, orient='vertical', command=self.log.yview)
        scroll.grid(row=1, column=1, sticky='ns', pady=(6, 0))
        self.log.configure(yscrollcommand=scroll.set)
        ttk.Label(body, textvariable=self.notice, style='Note.TLabel', wraplength=1050).grid(row=4, column=0, sticky='w', pady=(7, 0))

    def tick(self):
        try:
            self.refresh()
        finally:
            self.root.after(2000, self.tick)

    def refresh(self):
        self.status = status = self.data.status()
        self.health, self.alive = health(status)
        self.poll_commands()
        state = self.data.state()
        night = status.get('overnight')
        self.root.title('지뢰찾기 강화학습 관리 · 초급 90% 연구' if night else '지뢰찾기 강화학습 관리 · 3차 연구')
        stage = status.get('stage', state.get('stage'))
        best = self.data.best(stage, night) or {}
        validations = [r for r in state.get('results', []) if r['stage'] == stage and r['role'] not in NON_VALIDATION]
        recent = status.get('recent', {}) if night else (validations[-1]['metrics'] if validations else {})
        recent_win = recent.get('win_rate')
        gate = self.config.get('promotion', {}).get(str(stage))
        target = ('최종 난이도' if stage == 3 else MISSING)
        if night:
            target = ('독립 검증 목표 달성' if status.get('target_confirmed')
                      else f'승률 90% 연구 목표\n최근 {percent(recent_win)} / 90%')
        elif gate:
            target = f'{gate["win"]:.0%} · 검증 {gate["checks"]}회와 독립 테스트'
            target += f'\n최근 {percent(recent_win)} / {gate["win"]:.0%}'
        end = parse_time(status.get('budget_end'))
        remaining = (end - datetime.now(KST)).total_seconds() if end and self.alive else None
        unlimited = bool(status) and 'max_hours' in status and status['max_hours'] is None
        phase = {'self_play': '자기 플레이', 'train': '학습', 'evaluate': '검증 평가', 'confirm': '독립 재검증',
                 'promotion': '승급 평가', 'final': '독립 최종 평가'}.get(status.get('phase'))
        experiment_count = number(status.get('experiment_games'))
        if night:
            control = '위험 보정 대조군' if status.get('control_kind') == 'risk' else 'DQN 대조군'
            arm = {'origin': '기준 모델', 'control': control, 'risk_calibrated': '위험 보정 후보'}.get(status.get('arm'))
            if arm and phase:
                phase += f' · {arm}'
            for progress, total, unit in (('steps', 'target_steps', '스텝'), ('updates', 'target_updates', '회'),
                                          ('evaluated', 'target_games', '판')):
                if status.get(total) is not None:
                    current = status.get(progress) if progress != 'steps' else status.get('self_play_steps')
                    experiment_count = f'{number(current)} / {status[total]:,}{unit}'
                    break
        elif status.get('experiment_step_target'):
            experiment_count = f'{number(status.get("experiment_steps"))} / {status["experiment_step_target"]:,}스텝'
        elif status.get('experiment_target'):
            experiment_count += f' / {status["experiment_target"]:,}판'
        threads = status.get('torch_threads')
        model = status.get('current_model') or (status.get('saved') or {}).get('checkpoint') or status.get('best_model')
        # Names and display order follow the dashboard cards.
        values = (STAGES.get(stage, MISSING), str(status.get('pid') or MISSING), Path(model).name if model else MISSING,
                  status.get('experiment') or MISSING, phase or status.get('detail') or MISSING, experiment_count,
                  number(status.get('games', state.get('games'))), number(status.get('steps', state.get('steps'))),
                  percent(best.get('metrics', {}).get('win_rate')), percent(recent_win), percent(recent.get('extra_ratio')), target,
                  duration(status.get('elapsed_seconds')), '시간 제한 없음' if unlimited and self.alive else duration(remaining),
                  end.astimezone(KST).strftime('%m-%d %H:%M:%S KST') if end else ('제한 없음' if unlimited else MISSING),
                  f'{threads}개 · inter-op {status.get("interop_threads", MISSING)}개' if threads else MISSING,
                  PRIORITY_LABELS.get(status.get('priority'), MISSING), f'{shutil.disk_usage(ROOT).free / 1e9:.2f} GB')
        for variable, value in zip(self.field.values(), values, strict=True):
            variable.set(value)
        self.research_message.set(self.stop_message or ('학습 프로세스 시작 확인 중' if self.pending else HEALTH[self.health]))
        active = self.alive is True or (status.get('status') == '실행 중' and self.alive is None)
        busy = self.pending is not None or self.launch is not None or self.stopping is not None
        self.start_button.configure(state='disabled' if active or busy or state else 'normal')
        self.resume_button.configure(state='disabled' if active or busy or not state else 'normal')
        self.beginner_button.configure(state='disabled' if active or busy or not self.data.beginner_to_resume() else 'normal')
        self.stop_button.configure(state='normal' if active and not busy and status.get('status') == '실행 중' and
                                   self.stop_message != '안전 중단 및 저장 확인 중' else 'disabled')
        self.update_models()
        log = self.data.log(status)
        if log != self.last_log:
            at_end = self.log.yview()[1] >= .99
            self.log.configure(state='normal')
            self.log.delete('1.0', 'end')
            self.log.insert('1.0', log)
            self.log.configure(state='disabled')
            if at_end:
                self.log.see('end')
            self.last_log = log

    def update_models(self):
        choices = [label + ('' if self.data.models(stage) else ' (모델 없음)') for stage, label in STAGES.items()]
        if self.stage_name.get() != choices[self.stage - 1] or tuple(self.stage_box['values']) != tuple(choices):
            self.stage_box.configure(values=choices)
            self.stage_box.current(self.stage - 1)
        self.model_map = self.data.models(self.stage)
        self.model_box.configure(values=tuple(self.model_map) or ('학습된 모델 없음',))
        if self.model_name.get() not in self.model_map:
            self.model_box.current(0)
        for name in ('best_button', 'selected_button', 'eval_button', 'random_button', 'solver_button'):
            requires_model = name in ('best_button', 'selected_button', 'eval_button')
            getattr(self, name).configure(state='disabled' if self.preview or (not self.model_map and requires_model) else 'normal')

    def change_stage(self, _event=None):
        stage = self.stage_box.current() + 1
        if stage in STAGES:
            self.stage = stage
            self.update_models()

    def poll_commands(self):
        if self.pending:
            log = self.pending['log']
            night, token = self.status.get('overnight'), self.status.get('run_token')
            previous = self.pending['beginner_study']
            started = (night and night != previous) if previous else (token and token != self.pending['token'])
            if started and self.status.get('status') == '실행 중' and self.alive is not False:
                self.pending = None
                self.launch = None
                self.notice.set(f'학습 프로세스 PID {self.status["pid"]}와 연결되었습니다.')
            elif self.launch.poll() is not None:
                self.pending = None
                self.launch = None
                try:
                    with log.open('rb') as handle:
                        handle.seek(max(0, log.stat().st_size - 2000))
                        detail = handle.read().decode('utf-8', errors='replace').strip()
                except OSError:
                    detail = ''
                self.notice.set(f'학습 실행 오류 · {log.name}')
                if detail:
                    self.text_window('학습 실행 로그', detail)
            elif monotonic() > self.pending['deadline']:
                self.pending['deadline'] = math.inf
                self.notice.set(f'학습 프로세스를 기다리는 중입니다 · {log.name}')
        if self.stopping and self.stopping.poll() is not None:
            output, _ = self.stopping.communicate()
            if self.stopping.returncode:
                self.stop_message = ''
            self.notice.set(output.strip())
            self.stopping = None
        if self.stop_message == '안전 중단 및 저장 확인 중' and self.health in ('stopped', 'dead') and self.alive is False:
            saved_label = '최고 모델' if self.status.get('overnight') else '체크포인트'
            self.stop_message = (f'안전 중단 완료 · {saved_label} 확인' if self.health == 'stopped' and self.data.stopped_saved(self.status)
                                 else '프로세스 중단됨 · 전체 저장 미확인')
        if self.preview and self.preview.poll() is not None:
            output, _ = self.preview.communicate()
            failed = self.preview.returncode != 0
            self.preview = None
            detail = output.strip()
            if failed:
                self.notice.set(detail.splitlines()[-1] if detail else '모델 실행에 실패했습니다.')
                if detail:
                    self.text_window('모델 실행 오류', detail)
            elif detail:
                self.text_window('모델 실행 결과', detail)
                self.notice.set(detail.splitlines()[0])

    def start(self, resume, *, beginner=False):
        started = datetime.now(KST)
        if self.pending or self.launch or self.stopping or self.alive is True or (self.status.get('status') == '실행 중' and self.alive is None):
            return
        study = self.data.beginner_to_resume() if beginner else None
        if (beginner and study is None) or (not beginner and bool(self.data.state()) != resume):
            return
        try:
            self.launch, log = (start_beginner_training(self.data.run, study) if study else
                                start_training(self.data.run, self.settings, started))
        except (OSError, ValueError) as error:
            self.notice.set(str(error))
            return
        self.stop_message = ''
        self.pending = dict(token=self.status.get('run_token'), beginner_study=study, deadline=monotonic() + 90, log=log)
        checkpoint = self.data.read(study / 'state.json').get('best', {}).get('model') if study else (
            (self.status.get('saved') or {}).get('checkpoint'))
        message = ('초급 90% 연구 재개 중' if study else
                   ('마지막 학습 체크포인트로 재개 중' if resume else '새 학습 시작 중'))
        self.notice.set(f'{message} · {Path(checkpoint).name}' if resume and checkpoint else message)
        self.refresh()

    def stop(self):
        if (self.stopping or self.stop_message == '안전 중단 및 저장 확인 중' or
                self.status.get('status') != '실행 중' or self.alive is False):
            return
        try:
            if self.status.get('overnight'):
                self.data.request_overnight_stop(self.status)
                self.notice.set('초급 야간 학습에 안전 중단을 요청했습니다.')
            else:
                self.stopping = subprocess.Popen(stop_command(self.data.run), cwd=ROOT, creationflags=HIDDEN,
                                                  stdout=subprocess.PIPE, stderr=subprocess.STDOUT, encoding='utf-8')
        except (OSError, ValueError) as error:
            self.notice.set(str(error))
            return
        self.stop_message = '안전 중단 및 저장 확인 중'
        self.refresh()

    def run_preview(self, command, message):
        if self.preview:
            return
        try:
            self.preview = subprocess.Popen(command, **preview_options())
            self.notice.set(message)
            self.update_models()
        except OSError as error:
            self.notice.set(str(error))

    def play(self, choice):
        path = None if choice in ('random', 'solver') else (next(iter(self.model_map.values()), None) if choice == 'best'
                                                              else self.model_map.get(self.model_name.get()))
        if choice in ('best', 'selected') and not path:
            return
        cmd = preview_command('play', self.stage, 'dqn' if path else choice, path)
        self.run_preview(cmd + ['--delay', str(self.settings['delay'])], '플레이 창을 여는 중입니다.')

    def evaluate(self):
        path = self.model_map.get(self.model_name.get())
        if not path:
            return
        out = self.data.run / 'manual_evaluations' / f'{path.stem}-{uuid4().hex[:10]}.csv'
        seed = 50_000_000 + self.stage * 100_000
        cmd = preview_command('evaluate', self.stage, 'dqn', path)
        self.run_preview(cmd + ['--episodes', str(self.settings['games']), '--seed', str(seed),
                                '--output', str(out), '--storage-root', str(self.data.run)],
                         f'선택 모델을 별도 시드로 {self.settings["games"]:,}판 평가 중입니다.')

    def text_window(self, title, content):
        window = tk.Toplevel(self.root)
        window.title(title)
        window.geometry('850x530')
        text = tk.Text(window, wrap='word', padx=14, pady=12)
        scroll = ttk.Scrollbar(window, command=text.yview)
        scroll.pack(side='right', fill='y')
        text.pack(fill='both', expand=True)
        text.configure(yscrollcommand=scroll.set)
        text.insert('1.0', content)
        text.configure(state='disabled')

    def report(self):
        if night := self.status.get('overnight'):
            try:
                content = (night / 'report.md').read_text(encoding='utf-8')
            except OSError as error:
                self.notice.set(str(error))
            else:
                self.text_window('연구 보고서 · 초급 야간', content)
            return
        for _, study in self.data.studies():
            path = study / 'outputs' / 'research_report.md'
            if path.is_file():
                content = path.read_text(encoding='utf-8')
                diagnosis = study / 'outputs' / 'diagnostic_report.md'
                if diagnosis.is_file():
                    content += '\n\n' + diagnosis.read_text(encoding='utf-8')
                self.text_window(f'연구 보고서 · {study.name}', content)
                return
        self.notice.set('저장된 연구 보고서가 없습니다.')

    def folder(self):
        path = self.status.get('overnight') or (self.data.run / 'experiments')
        if path.is_dir():
            try:
                os.startfile(path)
            except OSError as error:
                self.notice.set(str(error))
        else:
            self.notice.set('저장된 실험 결과 폴더가 없습니다.')

    def charts(self):
        PerformanceWindow(self.root, self.data, 1 if self.status.get('overnight') else self.stage)

    def settings_dialog(self):
        window = tk.Toplevel(self.root)
        window.title('학습 설정')
        window.transient(self.root)
        window.grab_set()
        frame = ttk.Frame(window, padding=18)
        frame.pack(fill='both', expand=True)
        hours = tk.StringVar(value=self.settings['hours'])
        unlimited = tk.BooleanVar(value=self.settings['unlimited'])
        threads = tk.StringVar(value=self.settings['threads'])
        priority = tk.StringVar(value=PRIORITY_LABELS[self.settings['priority']])
        games = tk.StringVar(value=self.settings['games'])
        delay = tk.StringVar(value=self.settings['delay'])
        model = tk.StringVar(value=self.model_name.get())
        entries = (('최대 학습 시간 (시간)', hours, None), ('CPU 연산 스레드', threads, ('1', '2')),
                   ('학습 프로세스 우선순위', priority, tuple(PRIORITY_LABELS.values())),
                   ('모델 평가 게임 수', games, None), ('AI 플레이 간격 (ms)', delay, None),
                   ('시각화 난이도', None, tuple(STAGES.values())), ('시각화 모델', model, tuple(self.model_map)))
        for row, (label, variable, options) in enumerate(entries):
            place_text(frame, label, row)
            item = (ttk.Combobox(frame, textvariable=variable, values=options, state='readonly', width=30)
                    if options is not None else ttk.Entry(frame, textvariable=variable, width=32))
            item.grid(row=row, column=1, sticky='ew', padx=(14, 0), pady=4)
            if row == 5:
                stage_menu = item
                stage_menu.current(self.stage - 1)
            if row == 6:
                model_menu = item

        def populate(_event):
            choices = tuple(self.data.models(stage_menu.current() + 1))
            model_menu.configure(values=choices or ('학습된 모델 없음',))
            model_menu.current(0)

        stage_menu.bind('<<ComboboxSelected>>', populate)
        ttk.Checkbutton(frame, text='시간 제한 없이 학습', variable=unlimited).grid(row=7, column=0, columnspan=2, sticky='w', pady=5)
        ttk.Label(frame, text='3차 학습은 다음 시작·재개 시 시간·스레드·우선순위 설정을 반영합니다.\n'
                  '초급 90% 연구는 CPU 2개, 낮은 우선순위로 독립 검증 목표까지 진행합니다.', style='Note.TLabel', wraplength=450).grid(
                      row=8, column=0, columnspan=2, sticky='w', pady=5)

        def save():
            try:
                h = float(hours.get())
                n, ms = int(games.get()), int(delay.get())
                if not math.isfinite(h) or not 0 < h <= 87_600 or not 1 <= n < 100_000 or ms < 1:
                    raise ValueError
            except ValueError:
                messagebox.showerror('설정 확인', '시간은 양수, 평가 판수는 1~99,999, 플레이 간격은 1ms 이상을 입력하세요.', parent=window)
                return
            stage = stage_menu.current() + 1
            if stage not in STAGES:
                messagebox.showerror('설정 확인', '시각화 난이도를 선택하세요.', parent=window)
                return
            values = dict(hours=h, unlimited=unlimited.get(), threads=int(threads.get()), games=n, delay=ms,
                          priority=next(key for key, label in PRIORITY_LABELS.items() if label == priority.get()),
                          stage=stage, model=model.get())
            temp = self.preferences.with_suffix(f'.{uuid4().hex}.tmp')
            try:
                temp.write_text(json.dumps(values, ensure_ascii=False, indent=2), encoding='utf-8')
                temp.replace(self.preferences)
            except OSError as error:
                messagebox.showerror('설정 저장 실패', str(error), parent=window)
                return
            self.settings = values
            self.stage = stage
            self.model_name.set(model.get())
            self.update_models()
            self.notice.set('설정 저장 완료 · 학습 설정은 다음 시작 또는 재개 시 적용됩니다.')
            window.destroy()

        ttk.Button(frame, text='저장', command=save, style='Primary.TButton').grid(row=9, column=1, sticky='e', pady=(8, 0))


class PerformanceWindow:
    def __init__(self, parent, data, stage):
        self.data = data
        self.studies = data.studies()
        self.overnight = False
        current = data.status().get('overnight') or data.run
        selected_study = next((index for index, (_, path) in enumerate(self.studies) if path == current), 0)
        window = tk.Toplevel(parent)
        window.title('학습 성능 비교')
        window.geometry('940x630')
        frame = ttk.Frame(window, padding=13)
        frame.pack(fill='both', expand=True)
        filters = ttk.Frame(frame)
        filters.pack(fill='x', pady=(0, 8))
        self.study = ttk.Combobox(filters, state='readonly', values=tuple(f'{label} 연구' for label, _ in self.studies), width=12)
        self.stage = ttk.Combobox(filters, state='readonly', values=tuple(STAGES.values()), width=24)
        self.metric = ttk.Combobox(filters, state='readonly', width=29,
                                   values=('학습 판수 대비 승률', '환경 스텝 대비 승률', '첫 클릭 후 추가 공개율'))
        for widget, index in ((self.study, selected_study), (self.stage, stage - 1), (self.metric, 0)):
            widget.pack(side='left', padx=(0, 8))
            widget.current(index)
            widget.bind('<<ComboboxSelected>>', lambda _e: self.refresh())
        ttk.Button(filters, text='새로고침', command=self.refresh).pack(side='right')
        tabs = ttk.Notebook(frame)
        tabs.pack(fill='both', expand=True)
        graph = ttk.Frame(tabs)
        tabs.add(graph, text='학습 추이')
        self.canvas = tk.Canvas(graph, bg='white', highlightthickness=0)
        self.canvas.pack(fill='both', expand=True)
        self.canvas.bind('<Configure>', lambda _e: self.draw())
        self.experiments = self.table(tabs, '실험별 성능', ('실험 ID', '구분', '누적 판수', '환경 스텝', '승률', '추가 공개율'))
        self.best = self.table(tabs, '난이도별 최고 성능', ('연구', '난이도', '최고 모델', '검증 승률', '추가 공개율', '무작위 승률', '무작위 추가 공개율'))
        self.audit = self.table(tabs, '행동 및 패배 진단', ('정책', '승률', '안전 행동률', '확정 지뢰', 'A', 'B', 'C', 'D', 'E'))
        self.rows = []
        self.solver_rate = None
        self.refresh()

    def table(self, tabs, name, columns):
        frame = ttk.Frame(tabs)
        tabs.add(frame, text=name)
        table = ttk.Treeview(frame, columns=columns, show='headings')
        scroll = ttk.Scrollbar(frame, command=table.yview)
        scroll.pack(side='right', fill='y')
        table.pack(fill='both', expand=True)
        table.configure(yscrollcommand=scroll.set)
        for column in columns:
            table.heading(column, text=column)
            table.column(column, width=96 if len(columns) > 7 else 110, anchor='center')
        return table

    def refresh(self):
        study = self.studies[max(0, self.study.current())][1]
        latest = self.data.studies()
        if latest != self.studies:
            self.studies = latest
            self.study.configure(values=tuple(f'{label} 연구' for label, _ in latest))
            self.study.current(next((i for i, (_, path) in enumerate(latest) if path == study), 0))
            study = latest[self.study.current()][1]
        self.overnight = self.data.is_overnight(study)
        stage = self.stage.current() + 1
        self.rows = [r for r in self.data.state(study).get('results', []) if r['stage'] == stage]
        self.experiments.delete(*self.experiments.get_children())
        self.best.delete(*self.best.get_children())
        self.audit.delete(*self.audit.get_children())
        self.solver_rate = None
        if stage == 1:
            for dataset, metrics in self.data.diagnostics(study):
                if metrics['policy'] == 'solver' and dataset == 'baseline':
                    self.solver_rate = metrics['win_rate']
                policy = metrics['policy'] + (' (독립)' if dataset == 'independent' else '')
                failures = sum(metrics['loss_classes'].values())
                counts = [f'{amount} ({amount / failures:.1%})' if failures else '0'
                          for amount in (metrics['loss_classes'][key] for key in 'ABCDE')]
                self.audit.insert('', 'end', values=(policy, percent(metrics['win_rate']), percent(metrics['safe_choice_rate']),
                                  percent(metrics['proven_mine_rate']), *counts))
        labels = dict(random='무작위', initial='미학습 CNN', reference='1차 기준', final='최종 테스트',
                      promotion_test='승급 독립 테스트', promotion_validation='승급 검증',
                      continue_='추가 학습', control='대조군', candidate='개선 후보', solver='평가 전용 풀이')
        labels['continue'] = labels.pop('continue_')
        for row in reversed(self.rows):
            m = row['metrics']
            self.experiments.insert('', 'end', values=(row['id'], labels.get(row['role'], row['role']),
                                    number(row['lifetime_games']), number(row['lifetime_steps']),
                                    percent(m['win_rate']), percent(m['extra_ratio'])))
        for research, path in self.studies:
            state = self.data.state(path)
            for stage, name in STAGES.items():
                best = self.data.best(stage, path) or {}
                random = next((r['metrics'] for r in state.get('results', []) if r['stage'] == stage and r['role'] == 'random'), {})
                m = best.get('metrics', {})
                self.best.insert('', 'end', values=(research, name.split(' · ')[0], best.get('id', '모델 없음'),
                                 percent(m.get('win_rate')), percent(m.get('extra_ratio')),
                                 percent(random.get('win_rate')), percent(random.get('extra_ratio'))))
        self.draw()

    def draw(self):
        c = self.canvas
        c.delete('all')
        width, height = max(400, c.winfo_width()), max(315, c.winfo_height())
        selected = self.metric.current()
        key = 'extra_ratio' if selected == 2 else 'win_rate'
        axis = 'lifetime_steps' if selected == 1 else 'lifetime_games'
        points = [row for row in self.rows if (row['role'] == 'candidate' if self.overnight else
                                                row['role'] not in NON_VALIDATION | {'random', 'initial', 'solver'})]
        baseline = next((row['metrics'][key] for row in self.rows if row['role'] == 'random'), None)
        c.create_text(62, 24, text=self.metric.get(), anchor='w', fill=INK, font=('Malgun Gothic', 13, 'bold'))
        if not points and baseline is None:
            c.create_text(width / 2, height / 2, text='이 난이도에 기록된 검증 결과가 없습니다.', fill=MUTED)
            return
        max_x = max((row[axis] for row in points), default=0)
        left, right, top, bottom = 68, width - 32, 60, height - 65
        for step in range(5):
            y = bottom - step * (bottom - top) / 4
            c.create_line(left, y, right, y, fill=EDGE)
            c.create_text(left - 9, y, text=f'{step * 25}%', anchor='e', fill=MUTED)
        for step in range(5):
            x = left + step * (right - left) / 4
            c.create_text(x, bottom + 14, text=f'{int(max_x * step / 4):,}', fill=MUTED)
        c.create_text((left + right) / 2, bottom + 38, text='누적 환경 스텝' if selected == 1 else '누적 학습 판수', fill=MUTED)
        if baseline is not None:
            y = bottom - baseline * (bottom - top)
            c.create_line(left, y, right, y, fill='#ab6439', dash=(4, 4), width=2)
            c.create_text(right, max(top + 10, y - 12), text=f'무작위 {baseline:.2%}', anchor='e', fill='#884421')
        if selected != 2 and self.stage.current() == 0:
            goal = (.9, '초급 연구 목표 90%') if self.overnight else (.8, '초급 승급 목표 80%')
            for rate, name, color in ((*goal, '#845471'),
                                      (self.solver_rate, '전문 풀이기 · 별도 진단 시드', '#356d91')):
                if rate is not None:
                    y = bottom - rate * (bottom - top)
                    c.create_line(left, y, right, y, fill=color, dash=(3, 4))
                    c.create_text(right, max(top + 10, y - 10), text=name if rate == goal[0] else f'{name} {rate:.2%}', anchor='e', fill=color)
        coords = [(left + row[axis] * (right - left) / max(1, max_x), bottom - row['metrics'][key] * (bottom - top)) for row in points]
        if len(coords) > 1:
            c.create_line(*[v for xy in coords for v in xy], fill=TEAL, width=2)
        for (x, y), row in zip(coords, points, strict=True):
            dot = c.create_oval(x - 4, y - 4, x + 4, y + 4, fill=TEAL, outline='white')
            label = f'{row["id"]}  {row["metrics"][key]:.2%}  ·  {row[axis]:,}'
            c.tag_bind(dot, '<Enter>', lambda _e, s=label: c.create_text(left, top - 12, anchor='w', text=s, fill=INK, tags='point_info'))
            c.tag_bind(dot, '<Leave>', lambda _e: c.delete('point_info'))


def main():
    root = tk.Tk()
    ResearchManager(root)
    root.mainloop()


if __name__ == '__main__':
    main()
