"""Screen and independently evaluate inference policies built from learned Q functions."""
import argparse
import json
from pathlib import Path

from research_runtime import ROOT, limit_native_threads, set_process_priority

limit_native_threads(1)
import torch

from model import load_model
from research_files import Files, timestamp
from research_learning import compare, evaluate

RUN = ROOT / 'research_round3'
SCREEN_SEED, TEST_SEED = 85_000_000, 86_000_000
LABELS = {'origin': '최고 모델 단독', 'reflection': '최고 모델의 반전 Q 평균', 'checkpoints': '상위 체크포인트 3개 Q 평균',
          'dihedral': '최고 모델의 회전·반사 8방향 Q 평균', 'checkpoint_reflection': '상위 3개 모델의 반전 Q 평균'}


def read_json(path):
    return json.loads(path.read_text(encoding='utf-8'))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('experiment', type=Path)
    parser.add_argument('--extended', action='store_true')
    args = parser.parse_args()
    path = args.experiment.resolve()
    if path.parent != RUN / 'inference_policy' or (path / 'status.json').exists():
        parser.error('Use a prepared, unstarted inference policy experiment.')
    prefix = path.relative_to(RUN).as_posix()
    plan = read_json(path / 'plan.json')
    config = read_json(ROOT / 'research_round3_config.json')
    files = Files(RUN, config['limits'])
    set_process_priority('idle')
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    members = [files.load(path / entry['copy'])['online'] for entry in plan['members']]
    if args.extended:
        baseline, test_seed = 'reflection', 88_000_000
        profiles = [('reflection', members[:1], True, False), ('dihedral', members[:1], False, True),
                    ('checkpoint_reflection', members, True, False)]
    else:
        baseline, test_seed = 'origin', TEST_SEED
        profiles = [('reflection', members[:1], True, False), ('checkpoints', members, False, False)]
    for name, chosen, reflected, dihedral in profiles:
        payload = {'q_ensemble': {'members': chosen, 'reflected': reflected, 'dihedral': dihedral}, 'stage': plan['stage']}
        files.weights(f'{prefix}/{name}.pt', payload, len(chosen) * 500_000)

    def measure(group, name, seed, games):
        files.json(f'{prefix}/status.json', dict(phase=group, policy=name, updated_at=timestamp()))
        model = load_model(path / f'{name}.pt')
        values, metrics = evaluate(plan['stage'], model, games, 32, seed, lambda: None)
        files.csv(f'{prefix}/{group}-{name}.csv', values)
        print(f'{group} {name} {metrics["wins"]}/{games} ({metrics["win_rate"]:.2%})', flush=True)
        return values, metrics

    candidates = [name for name, *_ in profiles if name != baseline]
    screen = {name: measure('screen', name, SCREEN_SEED, 1000) for name in (baseline, *candidates)}
    finalist = max(candidates, key=lambda name: screen[name][1]['win_rate'])
    files.json(f'{prefix}/selection.json', dict(finalist=finalist, seed=SCREEN_SEED,
               screen={name: metrics for name, (_, metrics) in screen.items()}))
    test = {name: measure('holdout', name, test_seed, 5000) for name in (baseline, finalist)}
    comparison = compare(test[finalist][0], test[baseline][0], config)
    confirmed = comparison['win_delta'] > 0 and comparison['win_p'] < config['paired_alpha']
    result = dict(plan=plan, screen_seed=SCREEN_SEED, holdout_seed=test_seed, baseline=baseline,
                  finalist=finalist, confirmed=confirmed,
                  screen={name: row[1] for name, row in screen.items()}, holdout={name: row[1] for name, row in test.items()},
                  comparison=comparison)
    files.json(f'{prefix}/summary.json', result)
    table = [dict(cohort=group, policy=name, wins=m['wins'], games=m['games'], win_rate=m['win_rate'],
                  extra_ratio=m['extra_ratio'], seconds=m['seconds'])
             for group, mapping in (('screen', screen), ('holdout', test)) for name, (_, m) in mapping.items()]
    files.csv(f'{prefix}/comparison.csv', table)
    lines = ['# 학습된 Q값을 결합한 정책 비교', '',
             '가중치와 보상을 고정하고, 공개판에서 기존 Q값을 평균했습니다. 첫 클릭은 모두 중앙입니다. '
             f'선별용 시드 {SCREEN_SEED:,}부터 진행한 1,000판으로 후보 하나를 정한 뒤, '
             f'별도 시드 {test_seed:,}부터 5,000판에서 {LABELS[baseline]} 정책과 비교했습니다.', '',
             '| 평가 | 정책 | 승리 | 승률 | 평가 초 |', '|---|---|---:|---:|---:|']
    for row in table:
        group = '선별' if row['cohort'] == 'screen' else '별도 검증'
        lines.append(f'| {group} | {LABELS[row["policy"]]} | {row["wins"]:,}/{row["games"]:,} | '
                     f'{row["win_rate"]:.2%} | {row["seconds"]:.2f} |')
    lines.extend(['', f'별도 검증 승률 차이 {comparison["win_delta"] * 100:+.2f}%p, '
                  f'짝비교 p={comparison["win_p"]:.3g}. 승률 개선 채택 기준 {"충족" if confirmed else "미충족"}.', ''])
    files.write(f'{prefix}/report.md', '\n'.join(lines).encode('utf-8'))
    files.json(f'{prefix}/status.json', dict(phase='completed', updated_at=timestamp()))


if __name__ == '__main__':
    main()
