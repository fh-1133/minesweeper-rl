"""Generate a Korean diagnostic report from completed local research records."""
import csv
import json
from math import comb

from research_files import Files
from research_runtime import ROOT


def read(path, default):
    return json.loads(path.read_text(encoding='utf-8')) if path.exists() else default


def rate(value):
    return '미측정' if value is None else f'{value:.2%}'


def paired_wins(left, right):
    def board_wins(path):
        with path.open(newline='', encoding='utf-8-sig') as handle:
            return {int(row['seed']): (int(row['first_click']), int(row['won'])) for row in csv.DictReader(handle)}

    a, b = board_wins(left), board_wins(right)
    if a.keys() != b.keys() or not a or any(a[key][0] != b[key][0] for key in a):
        raise ValueError('Independent comparison needs paired seeds and first clicks.')
    changes = [a[key][1] - b[key][1] for key in a]
    plus, minus = changes.count(1), changes.count(-1)
    discordant = plus + minus
    p = min(1., 2 * sum(comb(discordant, i) for i in range(min(plus, minus) + 1)) / 2**discordant)
    return (plus - minus) / len(changes), p


def generate():
    root = ROOT / 'research_round3'
    previous = read(ROOT / 'research_round2' / 'research_state.json', {})
    state = read(root / 'research_state.json', {})
    baseline = read(root / 'diagnostics' / 'baseline' / 'summary.json', {})
    old = [r for r in previous.get('results', []) if r['role'] in ('reference', 'continue')]
    lines = ['# 초급 지뢰찾기 정체 진단 및 3차 대조 실험', '',
             '## 2차 검증 추세', '', '| 추가 학습 판수 | 환경 스텝 | 승리 | 검증 승률 |', '|---:|---:|---:|---:|']
    for item in old:
        m = item['metrics']
        lines.append(f'| {item["lifetime_games"]:,} | {item["lifetime_steps"]:,} | {m["wins"]}/{m["games"]} | {m["win_rate"]:.2%} |')
    if old:
        stage = previous['stages']['1']
        selected = next(item for item in old if item['id'] == stage['best'])
        observed = max(old, key=lambda item: item['metrics']['win_rate'])
        lines.extend(['', f'보존 선택 모델 `{selected["id"]}` {selected["metrics"]["win_rate"]:.2%}, '
                      f'표본에서 가장 높은 결과 `{observed["id"]}` {observed["metrics"]["win_rate"]:.2%}. '
                      '두 모델 사이의 작은 차이는 짝비교에서 채택 기준을 충족하지 않았습니다. '
                      '증가 폭이 줄었다는 관찰만으로 수렴을 판정할 수 없습니다.'])
    lines.extend(['', '## 게임과 시드', '',
                  '36개 시드·난이도 조합에서 중앙 첫 클릭, 첫 영역의 안전, 공개 숫자와 이웃 지뢰 합계, '
                  '행동 마스크를 재검사했습니다. 12개 초급 부분 보드에서 확률 계산기를 전수 열거 결과와 비교했습니다. '
                  '기본 환경 검사에서는 승패, 보상, 결정 시드, Double DQN 최적화를 확인했습니다. 게임 생성 규칙은 기존과 같습니다.', '',
                  f'아래 기본 진단은 시드 {baseline.get("seed_base", "미측정")}부터 같은 게임판과 중앙 첫 클릭을 공통 적용했습니다. '
                  '제약 부분집합을 줄인 뒤 프런티어 연결 성분을 열거하고 전체 지뢰 수와 미인접 칸의 조합 수로 가중합니다. '
                  '행동당 열거 노드 2,500개를 넘으면 추정 점수를 사용합니다. 증명된 칸만 확정 안전 또는 확정 지뢰로 표시합니다.', '',
                  '| 정책 | 승리 | 전체 공개율 | 추가 공개율 | 평균 행동 | 관측 무추측 완승 | 확정 안전 선택률 | 정확 계산률 | 추측 생존율 | 판단 시간(ms) | A/B/C/D/E |',
                  '|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|'])
    diagnostic_sets = [baseline] + [read(path, {}) for path in sorted((root / 'diagnostics').glob('s1-*/summary.json'))]
    for dataset in diagnostic_sets:
        for m in dataset.get('policies', []):
            split = '/'.join(str(m['loss_classes'][key]) for key in 'ABCDE')
            lines.append(f'| {m["policy"]} | {m["wins"]}/{m["games"]} ({m["win_rate"]:.2%}) | {rate(m["opened_ratio"])} | '
                         f'{rate(m["extra_ratio"])} | {m["actions"]:.2f} | {rate(m["no_guess_win_rate"])} | '
                         f'{rate(m["safe_choice_rate"])} | {rate(m["exact_fraction"])} | {rate(m["guess_survival"])} | '
                         f'{1000 * (m["decision_seconds"] or 0):.2f} | {split} |')
    lines.extend(['', '주 원인 A는 확정 안전 대안 누락, B는 확정 지뢰 선택, C는 더 안전한 확률 대안 누락, '
                  'D는 동일 최소 위험 선택 후 패배, E는 계산 한계입니다. B를 A보다 먼저 집계하며 CSV의 안전 대안 열에 중복을 남겼습니다. '
                  'D는 해당 행동에 대한 진단입니다. 관측 무추측 완승률은 평가 정책이 실제로 도달한 경로의 비율입니다.', ''])
    reference = next((m for m in baseline.get('policies', []) if m['policy'] == 'round2'), None)
    if reference:
        failures = reference['loss_classes']
        avoidable = failures['A'] + failures['B']
        lines.append(f'2차 선택 모델의 패배 {reference["games"] - reference["wins"]}건 중 {avoidable}건은 확정 정보와 관련됐습니다. '
                     f'기존 보상은 공개 안전 칸당 +1, 지뢰 -20, 완승 추가 +100입니다. '
                     f'중앙 첫 클릭은 평균 {reference["first_opened"]:.2f}칸을 자동으로 엽니다. '
                     '첫 보상의 영향은 따로 실험할 가설입니다. 관측된 오류는 우선 공간 패턴 학습을 검증할 근거입니다.')
    lines.extend(['', '## 대조 실험', '', '| 실험 | 변경 | 게임 | 환경 스텝 | 업데이트 | 시간(초) | 검증 승률 |',
                  '|---|---|---:|---:|---:|---:|---:|'])
    completed = [r for r in state.get('results', []) if r['role'] in ('control', 'candidate')]
    for item in completed:
        t = item['training']
        changes = ', '.join(f'{key} {old} → {new}' for key, (old, new) in (item['changes'] or {}).items()) or '기존 설정'
        lines.append(f'| `{item["id"]}` | {changes} | {t["games"]:,} | {t["steps"]:,} | {t["updates"]:,} | {t["seconds"]:.1f} | '
                     f'{rate(item["metrics"]["win_rate"])} |')
    for item in completed:
        if comparison := item.get('comparison'):
            lines.extend(['', f'- `{item["id"]}` 대 `{comparison["reference"]}`. 승률 차이 {comparison["win_delta"]*100:+.2f}%p, '
                          f'짝비교 p={comparison["win_p"]:.3g}. {"채택" if comparison["improved"] else "대조군 유지"}.'])
    independent = read(root / 'diagnostics' / 'independent' / 'summary.json', {})
    if independent:
        lines.extend(['', '## 별도 독립 진단', ''])
        lines.extend(f'- {m["policy"]} {m["wins"]}/{m["games"]} ({m["win_rate"]:.2%})' for m in independent['policies'])
        folder = root / 'diagnostics' / 'independent'
        if (folder / 'symmetry.csv').is_file() and (folder / 'matched-control.csv').is_file():
            difference, p = paired_wins(folder / 'symmetry.csv', folder / 'matched-control.csv')
            lines.append(f'- 증강 후보와 대조군의 독립 승률 차이 {difference * 100:+.2f}%p, 짝비교 p={p:.3g}. '
                         '독립 집합의 점수는 모델 자동 선택에 사용하지 않습니다.')
    current = state.get('stages', {}).get(str(state.get('stage')), {})
    lines.extend(['', '## 현재 상태', '',
                  f'선택 모델 `{current.get("best", "미확인")}`. 초급 승급은 1,000판 이상의 분리 검증 두 번과 독립 평가에서 모두 80% 이상입니다. '
                  '미완료 실험은 이후 대조 기록에서 판단합니다. 전문 풀이기의 실측 성능은 평가 기준이며 이론적 한계는 별도 문제입니다.', ''])
    Files(root, dict(max_storage_bytes=5_000_000_000, min_free_bytes=10_000_000_000)).write(
        'outputs/diagnostic_report.md', '\n'.join(lines).encode('utf-8'))


if __name__ == '__main__':
    generate()
