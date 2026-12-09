"""Frozen-policy and public-solver evaluation for the separate generalization study."""

from collections import Counter, defaultdict
from time import monotonic

import numpy as np
import torch

from env import HIDDEN, MinesweeperEnv
from minesweeper_analysis import enumerate_component, infer, solver_action
from research_learning import finish_record, summarize


def center(env):
    return env.width * (env.height // 2) + env.width // 2


def local_certainty(board, budget):
    """Check clue constraints without the global mine count."""
    flat = board.ravel().tolist()
    from env import board_geometry
    adjacent, _ = board_geometry(*board.shape)
    hidden = {i for i, value in enumerate(flat) if value == HIDDEN}
    constraints = {frozenset(hidden.intersection(adjacent[i])): value
                   for i, value in enumerate(flat) if 0 <= value <= 8}
    constraints.pop(frozenset(), None)
    if any(total == 0 for total in constraints.values()):
        return 'single_clue', True
    by_cell = defaultdict(set)
    for group in constraints:
        for cell in group:
            by_cell[cell].add(group)
    unseen = set(by_cell)
    remaining = [budget]
    while unseen:
        variables = {min(unseen)}
        pending = list(variables)
        groups = set()
        while pending:
            for group in by_cell[pending.pop()] - groups:
                groups.add(group)
                pending.extend(group - variables)
                variables.update(group)
        unseen.difference_update(variables)
        completion = enumerate_component(variables, groups, constraints, by_cell, len(variables), remaining)
        if completion is None:
            return None, False
        counts, hits = completion
        if counts and any(not sum(hit.values()) for hit in hits.values()):
            return 'multiple_clues', True
    return None, True


def failure_diagnosis(board, action, mines, node_budget):
    analysis = infer(board, mines, node_budget=node_budget)
    if analysis.safe:
        local, exact_local = local_certainty(board, node_budget)
        category = local or ('global_mines' if exact_local else 'certain_safe_scope_unresolved')
    else:
        category = 'guess_required' if analysis.exact else 'solver_unresolved'
    return dict(category=category, sure_safe_available=len(analysis.safe),
                solver_exact=int(analysis.exact), solver_selected_risk=analysis.probabilities.get(action),
                largest_component=analysis.largest_component)


def safe_first(env, seed):
    env.reset(seed=seed)
    first = center(env)
    board, reward, _, _ = env.step(first)
    row = dict(seed=seed, first_click=first, first_opened=env.opened, reward=reward,
               loss_phase='', loss_pattern='')
    return board, row


@torch.inference_mode()
def policy_boards(board_spec, policy, count, batch, seed, check, *, diagnosis=True, node_budget=2500):
    h, w, mines = board_spec
    environments = [MinesweeperEnv(height=h, width=w, mines=mines) for _ in range(min(count, batch))]
    results, losses, clicks = [], [], []
    for offset in range(0, count, batch):
        active = [(env, *safe_first(env, seed + offset + i))
                  for i, env in enumerate(environments[:count - offset])]
        while active:
            check()
            boards = torch.from_numpy(np.stack([board for _, board, _ in active]))
            scores = policy(boards, mines).masked_fill(boards.flatten(1) != HIDDEN, -torch.inf)
            values, actions = scores.max(1)
            following = []
            for (env, board, row), action, score in zip(active, actions.tolist(), values.tolist(), strict=True):
                if env.won:
                    finish_record(results, row, env)
                    continue
                after, reward, done, _ = env.step(action)
                row['reward'] += reward
                hit = int(done and not env.won)
                opened_ratio = env.opened / env.safe_cells
                if diagnosis:
                    clicks.append(dict(seed=row['seed'], action=action, step=env.steps, q=score, hit=hit,
                                       opened_ratio=opened_ratio))
                if not done:
                    following.append((env, after, row))
                    continue
                if hit:
                    row['loss_phase'] = 'early' if opened_ratio < 1 / 3 else 'middle' if opened_ratio < 2 / 3 else 'late'
                    adjacent = board.ravel()[list(env.adjacent[action])]
                    row['loss_pattern'] = 'frontier' if (adjacent >= 0).any() else 'isolated'
                    if diagnosis:
                        data = failure_diagnosis(board, action, mines, node_budget)
                        losses.append(dict(seed=row['seed'], step=env.steps, action=action, q=score,
                                           opened_ratio=opened_ratio, phase=row['loss_phase'], **data))
                finish_record(results, row, env)
            active = following
    results.sort(key=lambda row: row['seed'])
    return results, losses, clicks


def solver_boards(board_spec, count, seed, check, budget):
    h, w, mines = board_spec
    env = MinesweeperEnv(height=h, width=w, mines=mines)
    out = []
    for offset in range(count):
        board, row = safe_first(env, seed + offset)
        approx = 0
        while not env.done:
            check()
            analysis = infer(board, mines, exact=False)
            if not analysis.safe:
                analysis = infer(board, mines, node_budget=budget)
                approx += not analysis.exact
            action = solver_action(board, analysis, None)
            board, reward, _, _ = env.step(action)
            row['reward'] += reward
        row['approximate_guesses'] = approx
        finish_record(out, row, env)
    return out


def stats(board_spec, results, losses, clicks, seconds):
    h, w, mines = board_spec
    result = summarize(results, h * w - mines, seconds)
    failed = [row for row in results if not row['won']]
    total_clicks = sum(row['actions'] for row in results)
    result.update(mean_safe_actions=(total_clicks - len(failed)) / len(results),
                  mine_rate=len(failed) / total_clicks,
                  mine_rate_after_first=len(failed) / (total_clicks - len(results)) if total_clicks > len(results) else 0.,
                  loss_opened_ratio=sum(row['opened_ratio'] for row in failed) / len(failed) if failed else None,
                  certainly_safe_missed=sum(row['sure_safe_available'] > 0 for row in losses),
                  failure_diagnosis=dict(Counter(row['category'] for row in losses)))
    if clicks:
        result['q_risk'] = risk_curve(clicks)
    return result


def risk_curve(clicks):
    """Assess the score on actions that were actually played, excluding forced starts."""
    ordered = sorted(clicks, key=lambda row: row['q'])
    size = len(ordered)
    bins = [ordered[k * size // 5:(k + 1) * size // 5] for k in range(5)]
    buckets = defaultdict(lambda: [0, 0])
    for row in ordered:
        buckets[row['q']][row['hit']] += 1
    safe_before = favorable = 0
    mines = sum(row['hit'] for row in ordered)
    for _, (safe, hit) in sorted(buckets.items()):
        favorable += safe_before * hit + safe * hit / 2
        safe_before += safe
    auc = 1 - favorable / (mines * safe_before) if mines and safe_before else None
    return dict(low_q_auc=auc, quintiles=[dict(n=len(block), q_min=block[0]['q'], q_max=block[-1]['q'],
                     mine_rate=sum(r['hit'] for r in block) / len(block)) for block in bins if block])


def assess(board_spec, policy, count, batch, seed, check):
    started = monotonic()
    rows, losses, clicks = policy_boards(board_spec, policy, count, batch, seed, check, diagnosis=False)
    return rows, stats(board_spec, rows, losses, clicks, monotonic() - started)
