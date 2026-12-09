"""Evaluate public-board solvers and recorded DQNs on the same independent games."""
import argparse
from collections import Counter
import json
from pathlib import Path
from time import perf_counter

from research_runtime import ROOT, limit_native_threads, set_process_priority

if __name__ == '__main__':
    limit_native_threads(1)
import numpy as np
import torch

from env import HIDDEN, MinesweeperEnv
from minesweeper_analysis import infer, solver_action
from model import choose_action, load_model
from research_files import Files
from research_learning import summarize


def run_policy(name, mode, games, seed_base, model=None, *, audit=True, progress=None):
    env = MinesweeperEnv()
    net = load_model(model) if model else None
    start = perf_counter()
    records, totals = [], Counter()
    for number in range(games):
        if progress is not None:
            progress()
        seed = seed_base + number
        env.reset(seed)
        rng = np.random.default_rng(np.random.SeedSequence([seed, 123]))
        board, reward, done, info = env.step(40)
        first = info['opened']
        loss, pattern, loss_phase = '', '', ''
        game = Counter()
        while not done:
            tick = perf_counter()
            # DQN/random decisions are fully completed before any audit of their action.
            action = choose_action(board, rng, net) if mode in ('random', 'dqn') else None
            analysis = infer(board, env.mine_count, exact=mode != 'basic') if audit or action is None else None
            if action is None:
                action = solver_action(board, analysis, rng, basic=mode == 'basic')
            game['decision_seconds'] += perf_counter() - tick
            game['moves'] += 1
            if analysis:
                known_safe = bool(analysis.safe)
                guessed = not known_safe and (analysis.exact or mode == 'basic')
                chosen_risk = analysis.probabilities[action]
                risk_gap = chosen_risk - min(analysis.probabilities.values())
                game['available_safe'] += known_safe
                game['chosen_safe'] += action in analysis.safe
                game['chosen_mine'] += action in analysis.mines
                game['guess'] += guessed
                game['unresolved'] += not known_safe and not analysis.exact
                game['exact'] += analysis.exact
                phase = (env.opened - first) / max(1, env.safe_cells - first)
                phase = 'early' if phase < 1/3 else 'mid' if phase < 2/3 else 'late'
                game[f'{phase}_available_safe'] += known_safe
                game[f'{phase}_chosen_safe'] += action in analysis.safe
                game['large_component'] += analysis.largest_component >= 8
                game['large_chosen_safe'] += analysis.largest_component >= 8 and action in analysis.safe
                if analysis.exact:
                    game['risk_sum'] += chosen_risk
                    game['risk_gap'] += risk_gap
            state_before = board
            board, gain, done, info = env.step(action)
            reward += gain
            if analysis and guessed:
                game['guess_survived'] += gain >= 0
            if done and not info['won']:
                progress_fraction = (env.opened - first) / max(1, env.safe_cells - first)
                loss_phase = 'early' if progress_fraction < 1/3 else 'middle' if progress_fraction < 2/3 else 'late'
                if analysis:
                    # Primary labels are exclusive. Keep the overlapping safe-alternative flag as well.
                    loss = ('B' if action in analysis.mines else 'A' if known_safe else
                            'E' if not analysis.exact else 'C' if risk_gap > 1e-12 else 'D')
                    game['failure_with_safe_alternative'] += known_safe
                    game['loss_hidden'] = int((state_before == HIDDEN).sum())
                    game['loss_proven_mines'] = len(analysis.mines)
                    if analysis.exact:
                        game['loss_unlocated_mines'] = env.mine_count - len(analysis.mines)
                rim = state_before.ravel()[list(env.adjacent[action])]
                pattern = ','.join(str(i) for i in sorted(rim[rim >= 0])) or 'isolated'
        totals.update(game)
        totals[f'failure_{loss}'] += bool(loss)
        totals['no_guess_wins'] += info['won'] and game['chosen_safe'] == game['moves']
        fields = ['moves', 'available_safe', 'chosen_safe', 'chosen_mine', 'guess', 'guess_survived', 'unresolved', 'exact',
                  'risk_sum', 'risk_gap', 'early_available_safe', 'early_chosen_safe', 'mid_available_safe', 'mid_chosen_safe',
                  'late_available_safe', 'late_chosen_safe', 'large_component', 'large_chosen_safe',
                  'failure_with_safe_alternative', 'decision_seconds']
        opened = info['opened']
        records.append(dict(seed=seed, first_click=40, won=int(info['won']), opened=opened, first_opened=first,
                            extra_opened=opened - first, opened_ratio=opened / env.safe_cells,
                            extra_ratio=(opened - first) / env.safe_cells, actions=info['steps'], reward=reward,
                            loss_phase=loss_phase, failure_class=loss, loss_pattern=pattern, loss_hidden=game.get('loss_hidden'),
                            loss_proven_mines=game.get('loss_proven_mines'), loss_unlocated_mines=game.get('loss_unlocated_mines'),
                            **{field: game[field] for field in fields}))
    metrics = summarize(records, env.safe_cells, perf_counter() - start)
    def fraction(numerator, denominator):
        return totals[numerator] / totals[denominator] if totals[denominator] else None
    metrics.update(policy=name, mode=mode, assumed_guess_rate=fraction('guess', 'moves'), guess_survival=fraction('guess_survived', 'guess'),
                   no_guess_win_rate=totals['no_guess_wins'] / games, safe_choice_rate=fraction('chosen_safe', 'available_safe'),
                   proven_mine_rate=fraction('chosen_mine', 'moves'), exact_fraction=fraction('exact', 'moves'),
                   average_mine_probability=fraction('risk_sum', 'exact'), average_risk_gap=fraction('risk_gap', 'exact'),
                   decision_seconds=fraction('decision_seconds', 'moves'),
                   loss_classes={key: totals[f'failure_{key}'] for key in 'ABCDE'},
                   losses_with_safe_alternative=totals['failure_with_safe_alternative'],
                   totals=dict(totals))
    return records, metrics


def write_comparison(files, directory, models, games, seed):
    output = []
    for name, mode, path in models:
        rows, metrics = run_policy(name, mode, games, seed, path)
        files.csv(f'{directory}/{name}.csv', rows)
        output.append(metrics)
        files.json(f'{directory}/summary.json', dict(games=games, seed_base=seed, policies=output))
        print(f'{name}: {metrics["wins"]}/{games} {metrics["win_rate"]:.2%} · {metrics["seconds"]:.1f}s', flush=True)
    fields = ('policy', 'games', 'wins', 'win_rate', 'opened_ratio', 'extra_ratio', 'actions', 'no_guess_win_rate',
              'guess_survival', 'decision_seconds', 'safe_choice_rate', 'proven_mine_rate', 'exact_fraction')
    files.csv(f'{directory}/comparison.csv', [{k: result[k] for k in fields} for result in output])
    return output


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--games', default=1000, type=int)
    parser.add_argument('--seed', default=81_000_000, type=int)
    parser.add_argument('--run-dir', default='research_round3', type=Path)
    parser.add_argument('--group', default='baseline', choices=('baseline', 'independent'))
    parser.add_argument('--model', action='append', default=[], metavar='NAME=PATH')
    parser.add_argument('--no-solvers', action='store_true')
    parser.add_argument('--priority', choices=('idle', 'below_normal'), default='below_normal')
    args = parser.parse_args()
    root = args.run_dir.resolve()
    if ROOT not in root.parents or not 1 <= args.games < 100_000:
        parser.error('Use a workspace run directory and a valid game count.')
    target = f'diagnostics/{args.group}'
    if (root / target / 'summary.json').exists():
        parser.error('This diagnostic group already exists. Choose a new run directory or group.')
    root.mkdir(parents=True, exist_ok=True)
    set_process_priority(args.priority)
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    files = Files(root, dict(max_storage_bytes=5_000_000_000, min_free_bytes=10_000_000_000))
    models = [] if args.no_solvers else [('random', 'random', None), ('logic', 'basic', None), ('solver', 'solver', None)]
    for specification in args.model:
        name, sep, path = specification.partition('=')
        if not sep or not name.replace('-', '').isalnum():
            parser.error('Model names must be letters, numbers or hyphens.')
        models.append((name, 'dqn', Path(path)))
    write_comparison(files, target, models, args.games, args.seed)


if __name__ == '__main__':
    main()
