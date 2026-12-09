"""Summarize the generalization records and render standalone plots with Pillow."""

from collections import Counter
from decimal import Decimal, ROUND_HALF_UP
from functools import lru_cache
from math import comb
from pathlib import Path
import argparse
import csv
import json

from PIL import Image, ImageDraw, ImageFont


LABELS = {'origin': '원본', 'control': '초급 이어 학습', 'direct': '직접 전이',
          'curriculum': '교육과정', 'mixed': '혼합 학습'}
FAILURES = {'single_clue': '단일 숫자로 확정', 'multiple_clues': '여러 숫자로 확정', 'global_mines': '전역 지뢰 수로 확정',
            'certain_safe_scope_unresolved': '확정 안전칸 있음·필요 추론 범위 미확인',
            'guess_required': '완전 탐색에서 확정 안전칸 없음', 'solver_unresolved': '계산 한도로 판단 유보'}
COLORS = ('#126960', '#91521F', '#365E95', '#705D89', '#276758')
INK, MUTED, GRID, PAPER = '#183137', '#4C6264', '#D3DFDA', '#FBFCF8'


def read(path):
    return json.loads(path.read_text(encoding='utf-8-sig'))


def csv_data(path):
    with path.open(encoding='utf-8-sig', newline='') as handle:
        return list(csv.DictReader(handle))


def paired_wins(candidate, reference):
    changes=[]
    for x,y in zip(candidate,reference,strict=True):
        assert all(x[key]==y[key] for key in ('seed','first_click','first_opened'))
        changes.append(int(x['won'])-int(y['won']))
    gains, losses=changes.count(1),changes.count(-1)
    n=gains+losses
    p=min(1., 2*sum(comb(n,k) for k in range(min(gains,losses)+1))/2**n)
    return (gains-losses)/len(changes),p


def pct(x, digits=2):
    if x is None:
        return '—'
    rounded = (Decimal(str(x)) * 100).quantize(Decimal(10) ** -digits, rounding=ROUND_HALF_UP)
    return f'{rounded:.{digits}f}%'


def pp(value):
    return ('+' if value >= 0 else '') + pct(value) + 'p'


def spec_name(spec):
    h, w, m = spec
    return f'{h}×{w} · {m}'


@lru_cache(maxsize=16)
def font(size, bold=False):
    return ImageFont.truetype('C:/Windows/Fonts/' + ('malgunbd.ttf' if bold else 'malgun.ttf'), size)


def text(draw, x, y, label, size=19, color=INK, *, bold=False, anchor=None):
    draw.text((x, y), str(label), font=font(size, bold), fill=color, anchor=anchor)


def chart(title, wave):
    image = Image.new('RGB', (1170, 760), PAPER)
    d = ImageDraw.Draw(image)
    text(d, 60, 36, title, 33, bold=True)
    text(d, 60, 88, wave, 18, MUTED)
    return image, d


def curves(path, title, description, xlabel, ymin, ymax, xmin, xmax, xticks, series, note):
    im, d = chart(title, description)
    x0, y0, x1, y1 = 128, 182, 1090, 592

    def xy(x, y):
        return (x0 + (x - xmin) / (xmax - xmin) * (x1 - x0), y1 - (y - ymin) / (ymax - ymin) * (y1 - y0))

    for i in range(6):
        value = ymin + i / 5 * (ymax - ymin)
        y = xy(xmin, value)[1]
        d.line((x0,y,x1,y), fill=GRID, width=2)
        text(d, x0-15, y, f'{value:.0%}', 17, MUTED, anchor='rm')
    for value, label in xticks:
        x = xy(value, ymin)[0]
        d.line((x,y1,x,y1+7), fill=MUTED, width=2)
        text(d, x, y1+13, label, 17, MUTED, anchor='mt')
    for i, (label, points) in enumerate(series):
        color = COLORS[i % len(COLORS)]
        x = 132 + 234 * (i % 4)
        y = 138 + 27 * (i // 4)
        d.line((x,y,x+28,y), fill=color, width=5)
        text(d,x+37,y,label,16,MUTED,anchor='lm')
        marks = [xy(p[0],p[1]) for p in points]
        if len(marks) > 1:
            d.line(marks, fill=color, width=4)
        for (x, y), point in zip(marks, points, strict=True):
            if len(point)==4:
                top, bot = xy(point[0], max(ymin,min(ymax,point[3])))[1], xy(point[0],max(ymin,min(ymax,point[2])))[1]
                d.line((x,top,x,bot),fill=color,width=2)
                d.line((x-6,top,x+6,top),fill=color,width=2)
                d.line((x-6,bot,x+6,bot),fill=color,width=2)
            d.ellipse((x-5,y-5,x+5,y+5),fill=color)
    text(d,(x0+x1)/2,649,xlabel,20,MUTED,anchor='mt')
    text(d,62,704,note,16,MUTED)
    im.save(path)


def failure_plot(path, run, config):
    im,d = chart('패배 시점의 안전 칸 공개율', '환경별 패배를 분모로 한 판 진행률 분포')
    x0,y0,w,h = 242,169,81,47
    for i,(label,spec) in enumerate(config['boards'].items()):
        p=run/f'baseline_{label}_failures.csv'
        rates=[float(row['opened_ratio']) for row in csv_data(p)] if p.is_file() else []
        counts=Counter(min(9,int(r*10)) for r in rates)
        y=y0+i*h
        text(d,63,y+h/2,f'{label}  {spec_name(spec)}',17,anchor='lm')
        for j in range(10):
            x=x0+j*w
            rate=counts[j]/len(rates) if rates else 0.
            t=min(1.,rate/.5)
            color=tuple(round(a+(b-a)*t) for a,b in zip((234,242,238),(19,100,92))) if rates else '#E7E8E5'
            d.rectangle((x+1,y+1,x+w-2,y+h-2),fill=color)
            text(d,x+w/2,y+h/2,f'{rate:.0%}' if rates and counts[j] else '—',16,
                 '#FFFFFF' if t>.68 else MUTED,anchor='mm')
        text(d,x0+10*w+14,y+h/2,f'{len(rates):,}패',15,MUTED,anchor='lm')
    for j in range(10):
        text(d,x0+j*w+w/2,610,f'{j*10}–{(j+1)*10}%',14,MUTED,anchor='mt')
    text(d,62,704,'보드 전체 안전 칸 대비 공개율입니다. 패배가 없는 환경은 회색으로 표시했습니다.',16,MUTED)
    im.save(path)


def render(run, config, baselines, transferred):
    pilot = {label:row['pilot'] for label,row in baselines.items()}
    spec = config['boards']

    def point(label, x):
        m=pilot[label]
        return (x,m['win_rate'],*m['win_ci'])

    curves(run/'board_size_win_rates.png','판 크기와 승률', '지뢰 밀도가 비슷한 환경끼리 비교한 무학습 승률과 95% 윌슨 구간',
           '전체 칸 수',0,1,65,505,[(81,'9×9'),(144,'12×12'),(256,'16×16'),(480,'16×30')],
           [('밀도 약 12.5%', [point(c,spec[c][0]*spec[c][1]) for c in 'ACFH']),
            ('밀도 약 16%', [point(c,spec[c][0]*spec[c][1]) for c in 'BDG'])],
           f'각 환경 예비 평가 {config["baseline_games"]}판. 모양이 다른 환경의 난수 시드는 동일한 게임판을 뜻하지 않습니다.')
    def density(label):
        h,w,m=spec[label]
        return 100*m/(h*w)

    curves(run/'mine_density_win_rates.png','지뢰 밀도와 승률','동일한 보드 크기에서 지뢰 수만 바꾼 무학습 비교',
           '지뢰 밀도',0,1,2,22,[(x,f'{x}%') for x in (4,8,12,16,20)],
           [(name,[point(c,density(c)) for c in subset]) for name,subset in [('9×9','AB'),('12×12','CD'),('16×16','EFG'),('16×30','HI')]],
           f'각 환경 예비 평가 {config["baseline_games"]}판. 세로 막대는 승률의 95% 윌슨 신뢰구간입니다.')
    failure_plot(run/'failure_progress.png',run,config)
    if transferred and (run/'training_trajectory.csv').is_file():
        trajectory=csv_data(run/'training_trajectory.csv')
        for field, name, outfile in [('train_cpu_seconds','누적 학습 CPU 시간(초)','training_time_win_rates.png'),
                                     ('steps','누적 실제 환경 스텝','training_steps_win_rates.png')]:
            max_x=max(float(row[field]) for row in trajectory)
            max_y=max(.40, max(float(row['win_rate']) for row in trajectory if row['environment']=='G')+.03)
            curves(run/outfile,'중급 승률과 학습량','같은 16×16 · 지뢰 40개 테스트에서 원본, 중간 체크포인트, 최종 체크포인트 비교',
                   name,0,max_y,0,max_x*1.05,[(max_x*i/4, f'{max_x*i/4:,.0f}') for i in range(5)],
                   [(LABELS[arm], sorted((float(row[field]),float(row['win_rate'])) for row in trajectory
                     if row['environment']=='G' and row['arm']==arm)) for arm in ('control','direct','curriculum','mixed')],
                   '중간 체크포인트가 있으면 가운데 점을 사용합니다. 선은 관측점을 연결한 것입니다.')


def report(run, config, audit, base, transfer):
    stages=config['boards']
    P={label:item['pilot'] for label,item in base.items()}
    F={label:item.get('metrics', item['pilot']) for label,item in base.items()}
    lines=['# 지뢰찾기 강화학습 일반화 연구', '',
           '기준은 초급에서 독립 5,000판 승률 88.04%로 채택한 모델입니다. 기존 모델과 운영 기록을 보존했고, 모든 새 학습에서 실제 지뢰 위치나 풀이 규칙을 입력·마스크에 사용하지 않았습니다.', '',
           f'무학습 비교에서 16×16·지뢰 32개의 승률은 {pct(F["F"]["win_rate"])}, 지뢰 40개는 {pct(F["G"]["win_rate"])}였습니다. 중급 지뢰 40개의 {F["G"]["games"]-F["G"]["wins"]:,}패 가운데 {F["G"]["certainly_safe_missed"]:,}판에는 공개 정보로 확정할 수 있는 안전 칸이 있었습니다.', '',
           '## 1. 구현과 학습 조건', '',
           f'- 저장 정책의 실제 모듈은 총 **{audit["total"]:,}개** 파라미터입니다. Q망 {audit["parameters"]["value_net"]:,}개, 위험 특징망 {audit["parameters"]["feature_net"]:,}개, 기존 위험 출력층 {audit["parameters"]["safety_head"]:,}개, 공개 숫자 위험망 {audit["parameters"]["public_risk"]:,}개입니다. 위험 감점 계수는 {audit["risk_scale"]:g}입니다.',
           '- Q망과 위험망의 국소 이론 수용 영역은 각각 11×11입니다. Q망에는 전체 특징 평균, 지뢰 밀도, 전체 칸 대비 공개 비율도 들어갑니다. 이 요약 입력은 먼 숫자끼리의 위치 관계를 직접 표현하지 않습니다.',
           '- 입력은 미공개·0~8·종료 지뢰 코드의 원핫 표현입니다. 공개 위험망은 숫자 8차원 임베딩과 전체 칸 대비 공개율을 사용합니다. 총 지뢰 수는 밀도로 들어가며, 정확한 남은 지뢰 수나 깃발 정보는 없었습니다.',
           '- 9개 조건 모두 중앙 첫 클릭과 인접 칸을 보호했습니다. 패딩·마스킹·8방향 역좌표의 형태 검사를 통과했고, 16×30에서는 전치된 뷰를 원래 크기로 되돌렸습니다. 환경은 지뢰에서 즉시 패배하거나 안전 칸 모두를 열면 끝납니다. 크기에 고정된 최대 행동 제한은 없습니다.',
           '- 기존 위험 보정 학습은 중앙 첫 클릭 이후 상위 후보에서 탐험하고, 평가는 탐험을 끈 8방향 Q 평균입니다. 8방향은 추론의 회전·반사이며 최종 채택 설정에는 학습 증강이 없습니다. 기존 위험 학습 도우미의 크기 상수는 그대로 보존하고 새 실험에서 모양과 지뢰 수별 리플레이를 사용했습니다.',
           '- 환경 보상은 안전 칸당 +1, 지뢰 −20, 완승 추가 +100입니다. 완승 시 총 보상은 초급 171, 중급 316, 16×30·지뢰 99개 481입니다. 새 실험은 보상과 Q망을 고정했습니다. 보상 스케일 차이가 성능 저하를 일으켰는지는 별도 실험 없이 판정할 수 없습니다.', '',
           '## 2. 무학습 일반화 성능', '',
           f'균형 비교에는 환경마다 새 {config["baseline_games"]}판을 평가했습니다. A·F·G는 총 1,000판으로 확장했습니다. 크기와 지뢰 수가 같은 모델 비교는 같은 보드와 중앙 첫 클릭을 사용합니다. 서로 다른 환경의 같은 시드 번호는 구성 지뢰가 같은 판을 뜻하지 않습니다.', '',
           '| 환경 | 보드·지뢰 | 밀도 | 예비 승률 | 본평가 승수/판수 | 본평가 승률 [95% 구간] | 공개율 | 평균 생존 클릭 | 지뢰 클릭률¹ | 패배판 평균 공개율 |',
           '|---|---|---:|---:|---:|---:|---:|---:|---:|---:|']
    for label,spec in stages.items():
        m=F[label]
        density=(Decimal(100*spec[-1])/Decimal(spec[0]*spec[1])).quantize(Decimal('.01'),rounding=ROUND_HALF_UP)
        ci='–'.join(pct(v) for v in m['win_ci'])
        lines.append(f'| {label} | {spec_name(spec)} | {density:.2f}% | {pct(P[label]["win_rate"])} | {m["wins"]:,}/{m["games"]:,} | {pct(m["win_rate"])} [{ci}] | {pct(m["opened_ratio"])} | {m["mean_safe_actions"]:.2f} | {pct(m["mine_rate_after_first"])} | {pct(m["loss_opened_ratio"])} |')
    lines.extend(['', '¹ 안전이 보장된 중앙 첫 클릭을 제외했습니다. 평균 생존 클릭은 안전했던 클릭 수로, 첫 클릭을 포함합니다.', '',
                  '### 크기, 밀도와 상호작용', '',
                  f'- **초급 재현.** 새 1,000판의 {pct(F["A"]["win_rate"])}는 기존 독립 5,000판의 88.04%와 일관됩니다. 새 95% 구간 하한도 90% 미만이므로 안정적 90% 달성으로 해석하지 않았습니다.',
                  '- **밀도가 비슷한 크기 비교.** 12.35~12.50% 밀도에서 A/C/F/H의 승률은 ' + ' / '.join(pct(P[c]['win_rate']) for c in 'ACFH') + '였습니다. 밀도가 거의 같아도 큰 보드의 완승률은 떨어졌습니다. H는 종횡비도 함께 달라집니다.',
                  '- **밀도만 바꾼 관측 비교.** 16×16의 지뢰 10/32/40개에서 E/F/G의 승률은 ' + ' / '.join(pct(P[c]['win_rate']) for c in 'EFG') + '였습니다. 같은 크기에서 밀도를 크게 낮추면 승률이 회복됐습니다.',
                  '- **크기와 밀도의 결합.** 거의 같은 두 밀도대를 비교한 승률 차이는 9×9에서 ' + f'{100*(P["A"]["win_rate"]-P["B"]["win_rate"]):.2f}%p, 12×12에서 {100*(P["C"]["win_rate"]-P["D"]["win_rate"]):.2f}%p, 16×16에서 {100*(P["F"]["win_rate"]-P["G"]["win_rate"]):.2f}%p입니다. 크기가 커질 때 밀도 차이의 손실 폭이 커지는 패턴입니다. 밀도가 완전히 같지 않고 160판 비교이므로 상호작용의 정밀한 인과 추정은 아닙니다.',
                  '- **판단 오류 누적.** 가까운 밀도의 A/C/F/H에서 첫 클릭 제외 지뢰 클릭률은 ' + ' / '.join(pct(F[c]['mine_rate_after_first']) for c in 'ACFH') + ', 평균 안전 클릭 수는 ' + ' / '.join(f'{F[c]["mean_safe_actions"]:.1f}' for c in 'ACFH') + '였습니다. 단순 완승률과 클릭 단위 오류율을 구분했습니다. 이 클릭 평균은 어떤 상태에서 생존했는지에 영향을 받으므로 순수한 판단 정확도로 해석하지 않습니다.', '',
                  '## 3. 실패 원인', '',
                  '실패 단계는 패배 직전 전체 안전 칸 공개율 1/3 미만, 1/3~2/3 미만, 2/3 이상으로 구분합니다. 솔버는 패배한 공개판만 진단합니다. 제약 탐색을 끝냈고 확정 안전 칸이 없었던 경우에만 추측 필요로 집계했습니다.', '',
                  '| 환경 | 초반/중반/후반 패배 | 확정 안전 대안 누락 | 추측 필요 | 판단 유보 | 선택 Q가 낮을수록 지뢰인 AUC |',
                  '|---|---:|---:|---:|---:|---:|'])
    failure_rows=[]
    for label,m in F.items():
        stages_m=m['losses_by_phase']; counts=m['failure_diagnosis']
        phases='/'.join(str(stages_m[k]) for k in ('early','middle','late'))
        auc=m.get('q_risk',{}).get('low_q_auc')
        lines.append(f'| {label} | {phases} | {m["certainly_safe_missed"]:,} | {counts.get("guess_required",0):,} | {counts.get("solver_unresolved",0):,} | {f"{auc:.3f}" if auc is not None else "—"} |')
        for key,name in FAILURES.items():
            failure_rows.append(dict(environment=label, category=key, label=name, count=counts.get(key,0),
                                     games=m['games'], losses=m['games']-m['wins']))
    with (run/'failure_categories.csv').open('w',encoding='utf-8-sig',newline='') as handle:
        writer=csv.DictWriter(handle,fieldnames=list(failure_rows[0])); writer.writeheader(); writer.writerows(failure_rows)
    lines.extend(['','Q값 AUC는 실제로 선택한 칸에서 저점수가 지뢰 클릭을 순위화하는지를 나타냅니다. 0.5 부근은 구별력이 낮고, 0.5 미만이면 이 선택 표본에서는 점수와 실제 결과의 관계가 역전됐다는 뜻입니다. 상태 구성에 영향을 받으므로 확률 보정이나 모든 미공개 칸에 대한 정확도와 구별합니다. 세부 사유 수와 실제 클릭 로그를 CSV에 남겼습니다.', '',
                  '### 공개 정보만 쓰는 참고 솔버', '', '| 환경 | 같은 판에서 강화학습 완승 | 참고 솔버 완승 | 솔버 승률 |', '|---|---:|---:|---:|'])
    for label in config['boards']:
        target=run/f'solver_{label}.json'
        if target.is_file():
            m=read(target)
            agent=csv_data(run/f'baseline_{label}_boards.csv')[:m['games']]
            solver=csv_data(run/f'solver_{label}_boards.csv')
            assert [(r['seed'],r['first_click'],r['first_opened']) for r in agent] == [(r['seed'],r['first_click'],r['first_opened']) for r in solver]
            lines.append(f'| {label} | {sum(int(r["won"]) for r in agent)}/{m["games"]} | {m["wins"]}/{m["games"]} | {pct(m["win_rate"])} |')
    lines.extend(['', '솔버는 확정 안전 수를 우선 선택하고 필요할 때 확률을 비교합니다. 계산 한도에 걸리면 근사 위험 점수를 사용하므로 절대적인 상한으로 해석하지 않습니다.', '',
                  '## 4. 학습 환경 다양화 비교', ''])
    if not transfer:
        lines.append('네 학습 방식은 실행 중이거나 비교가 아직 끝나지 않았습니다.')
    else:
        lines.extend(['공통 Q망·보상·위험 보정 손실·초기 옵티마이저를 유지했습니다. 변경한 독립변수는 자기 플레이에 사용하는 환경 일정입니다. CPU 예산에는 교육과정 승급 평가도 포함합니다. 게임 길이와 연산량이 달라 같은 CPU 시간에 모인 환경 스텝과 업데이트 수는 서로 달랐습니다.', '',
                      '| 방식 | CPU 초 | 벽시계 초 | 시작/완료 게임 | 환경 스텝 | 업데이트 | 학습 환경 수 | 교육과정 최종 단계 |',
                      '|---|---:|---:|---:|---:|---:|---:|---:|'])
        for arm,m in transfer['training'].items():
            lines.append(f'| {LABELS[arm]} | {m["cpu_seconds"]:.1f} | {m["wall_seconds"]:.1f} | {sum(m["started"].values()):,}/{sum(m["completed"].values()):,} | {m["steps"]:,} | {m["updates"]:,} | {len(m["started"])} | {m["curriculum_level"]+1 if arm=="curriculum" else "—"} |')
        c=transfer['training']['curriculum']
        lines.extend(['',f'교육과정은 각 단계의 두 독립 24판 평가에서 관측 승률과 공개율의 기준을 모두 충족하고, 두 승률 차이가 25%p 이내일 때만 올렸습니다. 70%의 초급 출발 기준에서 54%·36%·22%·13%로 완화했습니다. 기준은 기존 초급 80% 승급, 중급 15%대 검증, 새 밀도 사전 실험으로부터 정한 소표본 연구용 문턱입니다. 완료한 승급 판단은 {len(c["gates"])}회였습니다.', '',
                      '### 독립 테스트 승률', '', '| 환경 | 원본 | 초급 이어 학습 | 직접 전이 | 교육과정 | 혼합 |', '|---|---:|---:|---:|---:|---:|'])
        arms=('origin','control','direct','curriculum','mixed')
        pair={(r['environment'],r['arm']):r for r in transfer['evaluations']}
        completed=[label for label in config['transfer_test_boards'] if all((label,arm) in pair for arm in arms)]
        for label in completed:
            vals=[pct(pair[label,arm]['win_rate']) for arm in arms]
            lines.append('| '+label+' | '+' | '.join(vals)+' |')
        if completed:
            lines.extend(['', '### 전체 안전 칸 공개율', '', '| 환경 | 원본 | 초급 이어 학습 | 직접 전이 | 교육과정 | 혼합 |',
                          '|---|---:|---:|---:|---:|---:|'])
            for label in completed:
                vals=[pct(pair[label,arm]['opened_ratio']) for arm in arms]
                lines.append('| '+label+' | '+' | '.join(vals)+' |')
        if len(completed)==len(config['transfer_test_boards']):
            means={arm:sum(pair[label,arm]['win_rate'] for label in completed)/len(completed) for arm in arms}
            best=max(('direct','curriculum','mixed'),key=means.get)
            g=max(('direct','curriculum','mixed'),key=lambda arm:pair['G',arm]['win_rate'])
            data=transfer['paired']['G'][g]['origin']
            cd=transfer['paired']['G']['curriculum']['mixed']
            ct=paired_wins(csv_data(run/'test_G_curriculum_boards.csv'),csv_data(run/'test_G_direct_boards.csv'))
            lines.extend(['',f'- 여섯 환경 승률의 단순 평균이 가장 높은 개선 방식은 **{LABELS[best]} ({pct(means[best])})**였습니다. 원본의 평균은 {pct(means["origin"])}입니다. 각 조건에 같은 비중을 준 탐색 지표입니다.',
                          f'- 지뢰 40개 중급에서 세 학습 후보 중 가장 높은 방식은 **{LABELS[g]} ({pct(pair["G",g]["win_rate"])})**입니다. 같은 판 기준 원본 대비 {pp(data["win_delta"])}, 짝비교 p={data["win_p"]:.4g}입니다.',
                          f'- 중급에서 교육과정의 혼합 대비 차이는 {pp(cd["win_delta"])}(p={cd["win_p"]:.4g}), 직접 전이 대비 {pp(ct[0])}(p={ct[1]:.4g})입니다. 초급 보존과 16×30 무학습 전이 결과도 표에서 확인할 수 있습니다.'])
            phase_rows=[]
            lines.extend(['', '### 패배 시점과 실제 지뢰 클릭의 변화', '',
                          '| 환경 | 방식 | 초반/중반/후반 패배 | 첫 클릭 제외 지뢰 클릭률 |', '|---|---|---:|---:|'])
            for label in completed:
                for arm in arms:
                    m=read(run/f'test_{label}_{arm}.json')
                    values=m['losses_by_phase']
                    phase_rows.append(dict(environment=label,arm=arm,games=m['games'],wins=m['wins'],
                                           **values,mine_rate_after_first=m['mine_rate_after_first']))
                    if label in ('G','H','I'):
                        stages_m='/'.join(str(values[key]) for key in ('early','middle','late'))
                        lines.append(f'| {label} | {LABELS[arm]} | {stages_m} | {pct(m["mine_rate_after_first"])} |')
            with (run/'transfer_failure_comparison.csv').open('w',encoding='utf-8-sig',newline='') as handle:
                writer=csv.DictWriter(handle,fieldnames=list(phase_rows[0])); writer.writeheader(); writer.writerows(phase_rows)
        if (run/'replication.json').is_file():
            r=read(run/'replication.json')
            if r.get('candidate'):
                candidate=r['candidate']
                lines.extend(['',f'### 다른 시드에서 재학습 및 재평가', '',
                              f'{LABELS[candidate]} 후보와 초급 이어 학습을 독립 학습 시드 {r["train_seed"]:,}, 평가 시드 {r["test_seed"]:,}에서 반복했습니다.', '',
                              '| 환경 | 반복 대조군 | 반복 후보 | 같은 판 차이 | 짝비교 p |', '|---|---:|---:|---:|---:|'])
                for label in config['transfer_test_boards']:
                    a=csv_data(run/f'replication_{candidate}_{label}_boards.csv')
                    b=csv_data(run/f'replication_control_{label}_boards.csv')
                    delta,p=paired_wins(a,b)
                    ctrl=r['results']['control'][label]['win_rate']
                    target=r['results'][candidate][label]['win_rate']
                    lines.append(f'| {label} | {pct(ctrl)} | {pct(target)} | {pp(delta)} | {p:.4g} |')
            else:
                lines.append('- 다른 학습 시드 복제를 생략했습니다. '+r['reason'])
    largest = max((abs(P[a]['win_rate']-P[b]['win_rate']), a, b) for a,b in [('A','B'),('C','D'),('E','G'),('H','I')])
    lines.extend(['', '## 5. 확인한 사실, 가설과 한계', '',
                  f'- **확인한 사실.** 비교 범위에서 큰 성능 손실은 밀도 증가와 큰 판이 결합할 때 나타났습니다. 같은 크기에서 관측한 가장 큰 밀도 효과는 {largest[1]}–{largest[2]}의 {largest[0]*100:.2f}%p입니다. 같은 밀도에서도 판이 커지면 완승률이 내려갔고, 16×16 저밀도는 크기만으로 실패를 설명할 수 없음을 보여 줍니다.',
                  '- **가능한 설명.** 공개 숫자 주변에서 학습한 행동 일부는 다른 크기에서도 유효합니다. 더 많은 판단을 이어 가야 하고 밀집한 제약 범위가 넓어지면 실수가 완승 손실로 누적됩니다. 수용 영역과 전역 요약 방식도 가능한 기여 요인입니다.',
                  '- **해석의 한계.** 지뢰 수·밀도·균일 배치 조건의 실제 난도는 분리된 완전 요인 실험이 아닙니다. 체크포인트 성능 또는 한 번의 훈련 시드로 일반 법칙 전체의 학습 여부를 입증할 수 없습니다. 실패 로그와 크기 검사만으로 구조 및 보상의 인과 효과를 특정할 수도 없습니다.',
                  '- **생략한 구조 실험.** 새 구조를 우선 비교할 근거로 볼 구현 오류는 발견되지 않았고, 같은 모델이 저밀도 큰 판에서 회복했습니다. 기존 장거리 CNN·5×5·경량 어텐션 중급 실험도 유의한 승급 개선을 보여주지 않았기에 이번 실험에서는 구조를 고정했습니다.',
                  '- **생략한 보상 변경.** 이번 자료에서는 더 많이 공개하는 정책이 항상 더 많이 이기는 패턴이 없지만, 이것만으로 단기 공개 보상 편향을 확인할 수 없습니다. 환경 다양화의 효과를 분리하기 위해 보상을 유지했습니다.',
                  '- **16×30 다음 실험.** 큰 판의 지뢰 수를 60·72·84·99개로 바꿔 급락 구간을 찾고, 저밀도 16×30을 포함한 혼합 학습을 16×16까지의 혼합 학습과 비교할 가치가 있습니다. 평가에서는 16×30·지뢰 60/99개 승률, 초급 유지, 초반 확정 안전 대안 누락률을 같이 확인합니다.', '',
                  '## 6. 원자료', '',
                  '- `config.json`, `training_plan.json`, `audit.json`, [원본 체크포인트](origin.pt), [교육과정 체크포인트](curriculum.pt), [독립 반복 교육과정 체크포인트](replication_curriculum.pt)',
                  '- `baseline_comparison.csv`, `failure_categories.csv`, 보드별 판 단위·클릭 단위·실패 진단 CSV',
                  '- `transfer_comparison.csv`, `transfer_failure_comparison.csv`, `training_trajectory.csv`, `transfer_summary.json`, `replication.json`',
                  '- [판 크기와 승률](board_size_win_rates.png), [지뢰 밀도와 승률](mine_density_win_rates.png), [패배 시점 분포](failure_progress.png)',
                  '- [CPU 시간 대비 중급 승률](training_time_win_rates.png), [환경 스텝 대비 중급 승률](training_steps_win_rates.png)', ''])
    (run/'report.md').write_text('\n'.join(lines),encoding='utf-8')


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('run',type=Path)
    run=p.parse_args().run
    cfg=read(run/'config.json')
    audit=read(run/'audit.json')
    baselines=read(run/'baseline_summary.json')
    transfers=read(run/'transfer_summary.json') if (run/'transfer_summary.json').is_file() else None
    render(run,cfg,baselines,transfers)
    report(run,cfg,audit,baselines,transfers)


if __name__=='__main__':
    main()
