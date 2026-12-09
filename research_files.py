"""Atomic experiment artifacts and reports generated from the run manifest."""
import csv
from datetime import datetime, timedelta, timezone
from html import escape
import io
import json
import os
from pathlib import Path
import re
import shutil
from time import sleep

import torch

from env import STAGES


def timestamp():
    return datetime.now(timezone(timedelta(hours=9))).isoformat(timespec='seconds')


class RunLimit(Exception):
    pass


def read_json(path):
    return json.loads(path.read_text(encoding='utf-8'))


def atomic_replace(temporary, destination):
    # Windows can briefly hold a destination open during an otherwise atomic write.
    for delay in (0.02, 0.05, 0.1, 0.2, 0.4):
        try:
            temporary.replace(destination)
            return
        except PermissionError:
            if os.name != 'nt':
                raise
            sleep(delay)
    temporary.replace(destination)


def scandir_bytes(root):
    total = 0
    pending = [root]
    while pending:
        directory = pending.pop()
        try:
            with os.scandir(directory) as entries:
                for entry in entries:
                    try:
                        if entry.is_dir(follow_symlinks=False):
                            pending.append(entry.path)
                        elif entry.is_file():
                            total += entry.stat().st_size
                    except FileNotFoundError:
                        continue
        except (FileNotFoundError, NotADirectoryError):
            if directory == root:
                raise
    return total


class Files:
    def __init__(self, root, limits):
        self.root = root
        self.limits = limits

    def space(self, incoming):
        free = shutil.disk_usage(self.root).free
        if free - incoming < self.limits['min_free_bytes']:
            raise RunLimit('SSD 여유 공간 하한')
        if self.storage_bytes() + incoming > self.limits['max_storage_bytes']:
            raise RunLimit('추가 저장 용량 상한')

    def storage_bytes(self):
        return scandir_bytes(self.root)

    def write(self, name, payload):
        self.space(len(payload))
        path = self.root / name
        path.parent.mkdir(parents=True, exist_ok=True)
        temp = path.with_suffix(path.suffix + '.tmp')
        with temp.open('wb') as handle:
            handle.write(payload)
            handle.flush()
            os.fsync(handle.fileno())
        atomic_replace(temp, path)

    def json(self, name, content):
        self.write(name, (json.dumps(content, ensure_ascii=False, indent=2) + '\n').encode('utf-8'))

    def csv(self, name, rows):
        if not rows:
            return
        data = io.StringIO(newline='')
        writer = csv.DictWriter(data, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
        self.write(name, data.getvalue().encode('utf-8-sig'))

    def read_csv(self, name):
        with (self.root / name).open(newline='', encoding='utf-8-sig') as handle:
            rows = list(csv.DictReader(handle))
        for row in rows:
            for key in ('seed', 'first_click', 'won'):
                row[key] = int(row[key])
            row['extra_ratio'] = float(row['extra_ratio'])
        return rows

    def weights(self, name, payload, estimate):
        self.space(estimate)
        path = self.root / name
        path.parent.mkdir(parents=True, exist_ok=True)
        temp = path.with_suffix('.pt.tmp')
        try:
            with temp.open('wb') as handle:
                torch.save(payload, handle)
                handle.flush()
                os.fsync(handle.fileno())
            if temp.stat().st_size > estimate:
                raise RuntimeError('Checkpoint exceeded its storage estimate.')
            atomic_replace(temp, path)
        finally:
            temp.unlink(missing_ok=True)

    def load(self, name):
        return torch.load(self.root / name, map_location='cpu', weights_only=True)

    def prune_checkpoints(self, references):
        for path in (self.root / 'models' / 'checkpoints').glob('resume-*.pt'):
            if re.fullmatch(r'resume-\d{8}\.pt', path.name) and path.relative_to(self.root).as_posix() not in references:
                try:
                    path.unlink(missing_ok=True)
                except PermissionError:
                    if os.name != 'nt':
                        raise


def history_rows(state):
    for result in state['results']:
        metrics = result['metrics']
        train = result['training'] or {}
        yield dict(id=result['id'], stage=result['stage'], role=result['role'], started_at=result['started_at'],
                   ended_at=result['ended_at'], lifetime_games=result['lifetime_games'], steps=result['lifetime_steps'],
                   games=train.get('games'), mean_train_reward=train.get('mean_reward'),
                   loss=train.get('mean_loss'), epsilon=train.get('epsilon'), train_seconds=train.get('seconds'),
                   steps_per_second=train.get('steps_per_second'), elapsed_hours=result['elapsed_seconds'] / 3600,
                   wins=metrics['wins'], eval_games=metrics['games'], win_rate=metrics['win_rate'],
                   win_ci_low=metrics['win_ci'][0], win_ci_high=metrics['win_ci'][1],
                   opened=metrics['opened'], first_opened=metrics['first_opened'], extra_opened=metrics['extra_opened'],
                   opened_ratio=metrics['opened_ratio'], extra_ratio=metrics['extra_ratio'], actions=metrics['actions'],
                   reward=metrics['reward'], eval_seconds=metrics['seconds'], model=result['model'])


def reports(files, state, status):
    rows = list(history_rows(state))
    files.csv('outputs/experiment_history.csv', rows)
    order = sorted((row for row in rows if row['role'] not in ('final', 'promotion_test', 'promotion_validation')),
                   key=lambda row: (row['stage'], -row['win_rate'], -row['extra_ratio']))
    best_ids = {stage['best'] for stage in state['stages'].values()}
    files.csv('outputs/leaderboard.csv', [dict(row, selected=row['id'] in best_ids) for row in order])
    files.csv('outputs/decisions.csv', state['decisions'])
    results = {item['id']: item for item in state['results']}
    elapsed = status['elapsed_seconds']
    lines = ['# 지뢰찾기 강화학습 연구 보고서', '',
             f'{status["updated_at"]} 기준 {status["status"]} · {status["stage"]}단계 · '
             f'누적 {state["games"]:,}판 / {state["steps"]:,}스텝 · 누적 실행 {elapsed / 3600:.3f}시간 · '
             f'개선 실험 시작 {state["improvements"]}회', '',
             f'현재 상태 — {status["detail"]}', '',
             f'이번 실행 예산 — {status["budget_start"]}부터 {status["budget_end"] or "사용자 중단까지"}', '',
             '평가는 각 난이도에서 동일한 시드와 중앙 첫 클릭을 사용했습니다. 마지막 테스트는 실행별 별도 시드에서 진행하며 '
             '모델 선택에는 검증 결과만 사용합니다. 최초 공개율, 추가 공개율, 전체 공개율의 분모는 해당 판의 전체 안전 칸 수입니다.', '',
             '## 난이도별 모델 및 비교', '',
             '| 단계 | 최고 모델 | 검증 승리 | 안전 칸 공개율 | 첫 클릭 후 추가 공개율 | 무작위 대비 추가 공개율 | 초기 모델 대비 추가 공개율 |',
             '|---|---|---|---|---|---|---|']
    for number, stage in state['stages'].items():
        best = results.get(stage['best'])
        h, w, mines = STAGES[int(number)]
        if best is None:
            lines.append(f'| {number} ({w}×{h}, {mines}) | 평가 대기 | — | — | — | — | — |')
            continue
        m = best['metrics']
        def delta(role):
            baseline = results.get(f's{number}-{role}')
            return f'{(m["extra_ratio"] - baseline["metrics"]["extra_ratio"]) * 100:+.2f}%p' if baseline else '—'
        lines.append(f'| {number} ({w}×{h}, {mines}) | `{best["model"]}` | {m["wins"]}/{m["games"]} '
                     f'({m["win_rate"]:.2%}) | {m["opened_ratio"]:.2%} | {m["extra_ratio"]:.2%} | '
                     f'{delta("random")} | {delta("initial")} |')
    for number, stage in state['stages'].items():
        best = results.get(stage['best'])
        if best:
            m = best['metrics']
            low, high = m['win_ci']
            win_deltas = [f'{label} 대비 {(m["win_rate"] - results[f"s{number}-{role}"]["metrics"]["win_rate"]) * 100:+.2f}%p'
                          for role, label in [('random', '무작위'), ('initial', '초기 모델')]
                          if f's{number}-{role}' in results]
            fail = m['losses_by_phase']
            pattern = max(m['failure_patterns'], key=m['failure_patterns'].get, default='—')
            lines.extend(['', f'- {number}단계 검증 승률 95% 구간 {low:.2%}–{high:.2%}. '
                          f'{" · ".join(win_deltas)}. 패배 초반/중반/후반 {fail["early"]}/{fail["middle"]}/{fail["late"]}판. '
                          f'최다 패배 행동의 공개 이웃 유형 `{pattern}`.'])
    lines.extend(['', '## 전이와 최종 테스트', '',
                  '| 실험 | 추가 학습 판수 | 승리 | 전체 안전 칸 공개율 | 첫 클릭 후 추가 공개율 |',
                  '|---|---|---|---|---|'])
    for result in state['results']:
        if result['role'] in ('zero_shot', 'transfer', 'scratch', 'final', 'promotion_validation', 'promotion_test'):
            m = result['metrics']
            games = result['training']['games'] if result['training'] else 0
            lines.append(f'| {result["id"]} | {games} | {m["wins"]}/{m["games"]} ({m["win_rate"]:.2%}) | '
                         f'{m["opened_ratio"]:.2%} | {m["extra_ratio"]:.2%} |')
    lines.extend(['', '## 개선과 승급 판단', ''])
    lines.extend(f'- {item["id"]} · {item["reason"]}' for item in state['decisions'])
    lines.extend(['', '## 한계와 다음 실험', '',
                  '승률 차이는 동일 검증판의 결과 쌍으로 비교합니다. 검증판을 반복 사용하므로 최종 테스트로 일반화 성능을 확인합니다. '
                  '패배 위치 집계는 선택된 칸의 공개 이웃을 요약하며 지뢰의 실제 위치는 정책이나 특징 계산에 사용하지 않습니다. '
                  '지뢰찾기에는 공개 정보만으로 안전한 칸을 확정할 수 없는 판이 포함됩니다.', '',
                  f'다음 작업 — {status["next"]}', '',
                  '세부 설정과 원시 판별 결과는 `experiments/`에, 성능 추이는 `outputs/trends.html`에 저장합니다.', ''])
    files.write('outputs/research_report.md', '\n'.join(lines).encode('utf-8'))
    files.write('outputs/trends.html', charts(rows).encode('utf-8'))


def charts(rows):
    panels = []
    series = [('win_rate', '검증 승률'), ('opened', '열린 안전 칸 수'), ('extra_opened', '첫 클릭 후 추가로 열린 칸 수'),
              ('mean_train_reward', '학습 평균 보상'), ('loss', '평균 손실'), ('epsilon', '탐험률'),
              ('win_rate', '실험별 검증 승률'), ('win_rate', '누적 실행 시간 대비 검증 승률')]
    colors = ['#2068a4', '#00806d', '#a34234']
    for index, (key, title) in enumerate(series):
        x_key = 'elapsed_hours' if index == 7 else 'lifetime_games'
        points = [(position if index == 6 else row[x_key], row) for position, row in enumerate(rows)
                  if row['role'] != 'final' and row[key] is not None]
        if not points:
            continue
        xmax = max(max(x for x, _ in points), 1e-9)
        low = min(0, min(row[key] for _, row in points))
        high = max(row[key] for _, row in points)
        ceiling = max(high, low + 1e-9)
        marks = []
        for x, row in points:
            px = 55 + 660 * x / xmax
            py = 185 - 150 * (row[key] - low) / (ceiling - low)
            label = escape(f'{row["id"]} · {row[key]:.4g} · {x:.4g}')
            marks.append(f'<circle cx="{px:.1f}" cy="{py:.1f}" r="4.5" fill="{colors[row["stage"] - 1]}">'
                         f'<title>{label}</title></circle>')
        x_label = '실험 순서' if index == 6 else '시간' if index == 7 else '학습 판수'
        panels.append(f'<section><h2>{title}</h2><svg viewBox="0 0 756 230" role="img" aria-label="{title}">'
                      f'<path d="M55 35V185H715" fill="none" stroke="#798798"/>'
                      f'<text x="5" y="39">{high:.3g}</text><text x="5" y="190">{low:.3g}</text>'
                      f'<text x="55" y="209">0</text><text x="660" y="209">{xmax:.4g} {x_label}</text>'
                      f'{"".join(marks)}</svg></section>')
    return ('<!doctype html><html lang="ko"><meta charset="utf-8"><title>지뢰찾기 학습 추이</title>'
            '<style>body{background:#f4f7fa;color:#1a2d42;font:16px system-ui;margin:32px auto;padding:0 20px;max-width:900px}'
            'section{background:white;border:1px solid #d6e0e9;margin:18px 0;padding:14px 20px}'
            'h2{font-size:18px}svg{width:100%;display:block;font-size:13px;fill:#334c65}</style>'
            '<h1>지뢰찾기 학습 추이</h1><p>파랑 9×9 · 초록 16×16 · 적갈색 30×16</p>'
            + (''.join(panels) if panels else '<p>첫 평가 결과를 기다리는 중입니다.</p>') + '</html>')
