"""Evaluate the frozen, independently verified beginner policy on intermediate boards."""

from hashlib import sha256
from time import monotonic, process_time

from research_files import Files, read_json, timestamp
from research_runtime import ROOT, limit_native_threads, set_process_priority, training_lock


RUN = ROOT / 'research_round3'
BEGINNER = 'models/preserved/beginner-r38-88.04.pt'
REFERENCE = 'win_probability_matched/20261202-212051'


def late_metrics(rows):
    reached = [row for row in rows if row['opened_ratio'] >= .80]
    wins = sum(row['won'] for row in reached)
    return dict(reached_80=len(reached), losses_after_80=len(reached) - wins,
                win_rate_after_80=wins / len(reached) if reached else None)


def main():
    limit_native_threads(2)
    import torch
    from model import load_model
    from research_learning import compare, evaluate, summarize

    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    set_process_priority('below_normal')
    config = read_json(ROOT / 'research_round3_config.json')
    files = Files(RUN, config['limits'])
    reference = read_json(RUN / REFERENCE / 'summary.json')['config']
    seed, games = reference['eval_seed'], reference['eval_games']
    batch_size = config['eval_batch']
    source = RUN / BEGINNER
    archive = read_json(source.with_suffix('.json'))
    digest = sha256(source.read_bytes()).hexdigest()
    if digest != archive['sha256']:
        raise ValueError('The frozen beginner model does not match its preservation manifest.')
    right = files.read_csv(RUN / REFERENCE / 'origin_boards.csv')
    if [row['seed'] for row in right] != list(range(seed, seed + games)):
        raise ValueError('The reference board list differs from the evaluation plan.')
    for row in right:
        for key in ('first_opened', 'opened', 'actions', 'extra_opened'):
            row[key] = int(row[key])
        for key in ('reward', 'opened_ratio'):
            row[key] = float(row[key])

    started = timestamp()
    prefix = f'beginner_zero_shot_intermediate/{started[:19].replace("-", "").replace(":", "").replace("T", "-")}'
    directory = RUN / prefix
    with training_lock():
        directory.mkdir(parents=True)
        print(f'Output: {directory}', flush=True)
        plan = dict(stage=2, board=[16, 16], mines=40, first_click=136, seeds=[seed, seed + games - 1],
                    games=games, batch_size=batch_size, model=BEGINNER, sha256=digest,
                    comparison=f'{REFERENCE}/origin_boards.csv', training_steps=0, optimizer_updates=0,
                    torch_threads=torch.get_num_threads(), interop_threads=torch.get_num_interop_threads())
        files.json(f'{prefix}/plan.json', plan)
        net = load_model(source).requires_grad_(False)

        def check():
            if (directory / 'stop.request').is_file():
                raise SystemExit('Evaluation safely stopped.')

        rows = []
        start_wall, start_cpu = monotonic(), process_time()
        block = batch_size * 20
        for offset in range(0, games, block):
            part, _ = evaluate(2, net, min(block, games - offset), batch_size, seed + offset, check)
            rows.extend(part)
            files.csv(f'{prefix}/boards.csv', rows)
            files.json(f'{prefix}/status.json', dict(phase='evaluate', evaluated=len(rows), games=games,
                                                  updated_at=timestamp(), wins=sum(row['won'] for row in rows)))
            print(f'Evaluated {len(rows)}/{games}', flush=True)
        if any((a['seed'], a['first_click'], a['first_opened']) != (b['seed'], b['first_click'], b['first_opened'])
               for a, b in zip(rows, right, strict=True)):
            raise ValueError('Evaluation must match the prior boards and first-click exposure.')
        if sha256(source.read_bytes()).hexdigest() != digest:
            raise ValueError('The preserved model changed while evaluation was running.')
        source_metrics = summarize(rows, 216, monotonic() - start_wall) | late_metrics(rows)
        source_metrics['cpu_seconds'] = process_time() - start_cpu
        reference_metrics = summarize(right, 216, 0.) | late_metrics(right)
        delta = compare(rows, right, reference)
        summary = dict(plan=plan, initial_beginner_evaluation=archive['evaluation'],
                       evaluation=source_metrics, intermediate_reference=reference_metrics, paired=delta,
                       finished_at=timestamp())
        files.json(f'{prefix}/summary.json', summary)
        lines = ['# 초급 최종 채택 모델의 중급 무학습 평가', '',
                 '독립 초급 평가 88.04% 체크포인트를 중급 16×16·지뢰 40개에 그대로 적용했습니다. '
                 '두 정책은 기존 중급 비교와 동일한 5,000판에서 중앙 첫 클릭으로 평가했습니다. '
                 '초급 모델은 가중치 갱신 없이 8방향 Q 평균과 학습된 위험 점수를 그대로 사용했습니다.', '',
                 '| 정책 | 승수 | 승률 | 전체 안전 칸 공개율 | 첫 클릭 후 추가 공개율 |',
                 '|---|---:|---:|---:|---:|']
        for label, metrics in [('초급 모델을 중급에 그대로 적용', source_metrics),
                               ('중급 학습을 거친 기존 모델', reference_metrics)]:
            lines.append(f'| {label} | {metrics["wins"]:,} | {metrics["win_rate"]:.2%} | '
                         f'{metrics["opened_ratio"]:.2%} | {metrics["extra_ratio"]:.2%} |')
        lines.extend(['', f'같은 판에서 중급 기존 모델 대비 승률 차이 {delta["win_delta"] * 100:+.2f}%p '
                           f'(짝비교 p={delta["win_p"]:.4g}). 95% 윌슨 구간과 판별 기록을 함께 저장했습니다.'])
        files.write(f'{prefix}/report.md', ('\n'.join(lines) + '\n').encode('utf-8'))
        files.json(f'{prefix}/status.json', dict(phase='complete', evaluated=len(rows), games=games,
                                              updated_at=timestamp(), wins=source_metrics['wins']))
        print(f'Win rate: {source_metrics["win_rate"]:.2%}. Results saved.', flush=True)


if __name__ == '__main__':
    main()
