"""Public-board constraint analysis for evaluation and demonstration only."""
from collections import Counter, defaultdict
from dataclasses import dataclass
from math import comb

from env import HIDDEN, board_geometry


@dataclass
class Analysis:
    safe: set
    mines: set
    probabilities: dict
    exact: bool
    largest_component: int = 0


def infer(board, mine_count, *, exact=True, node_budget=2500):
    flat = board.ravel().tolist()
    hidden = {i for i, value in enumerate(flat) if value == HIDDEN}
    if not hidden:
        return Analysis(set(), set(), {}, True)
    adjacent, _ = board_geometry(*board.shape)
    constraints = {}
    for cell, value in enumerate(flat):
        if 0 <= value <= 8 and (variables := hidden.intersection(adjacent[cell])):
            constraints[frozenset(variables)] = value
    safe, mines = set(), set()
    # Reduce local constraints and derive differences for overlapping subsets.
    while True:
        reduced = {}
        for group, count in constraints.items():
            rest = group - safe - mines
            if rest:
                reduced[rest] = count - len(group & mines)
        unknown = hidden - safe - mines
        remain = mine_count - len(mines)
        if remain == 0:
            safe.update(unknown)
            break
        if remain == len(unknown):
            mines.update(unknown)
            break
        before = len(safe) + len(mines)
        for group, count in reduced.items():
            if count == 0:
                safe.update(group)
            elif count == len(group):
                mines.update(group)
        if len(safe) + len(mines) > before:
            constraints = reduced
            continue
        groups = sorted(reduced, key=len)
        differences = {}
        for i, left in enumerate(groups):
            for right in groups[i + 1:]:
                if left < right:
                    rest = right - left
                    if rest not in reduced:
                        differences[rest] = reduced[right] - reduced[left]
        constraints = reduced | differences
        if not differences or len(constraints) > 180:
            break
    unknown = hidden - safe - mines
    remain = mine_count - len(mines)
    constraints = {g - safe - mines: k - len(g & mines) for g, k in constraints.items() if g - safe - mines}
    probabilities = dict.fromkeys(safe, 0.) | dict.fromkeys(mines, 1.)
    if not unknown:
        return Analysis(safe, mines, probabilities, True)
    if exact:
        result = exact_risks(constraints, unknown, remain, node_budget)
        if result is not None:
            risks, largest = result
            safe.update(i for i, risk in risks.items() if risk == 0.)
            mines.update(i for i, risk in risks.items() if risk == 1.)
            return Analysis(safe, mines, probabilities | risks, True, largest)
    # Approximate scores on unresolved cells. Only proven cells get a 0 or 1.
    prior = remain / len(unknown)
    local = defaultdict(list)
    for cells, total in constraints.items():
        for cell in cells:
            local[cell].append(total / len(cells))
    probabilities.update({i: min(.999, max(.001, (prior + sum(local[i])) / (1 + len(local[i])))) for i in unknown})
    return Analysis(safe, mines, probabilities, False)


def combine(left, right, limit):
    result = Counter()
    for a, first in left.items():
        for b, second in right.items():
            if a + b <= limit:
                result[a + b] += first * second
    return result


def exact_risks(constraints, unknown, remain, node_budget):
    by_cell = defaultdict(set)
    for group in constraints:
        for cell in group:
            by_cell[cell].add(group)
    unseen = set(by_cell)
    components = []
    largest = 0
    budget = [node_budget]
    while unseen:
        connected = {min(unseen)}
        groups = set()
        queue = list(connected)
        while queue:
            for group in by_cell[queue.pop()] - groups:
                groups.add(group)
                queue.extend(group - connected)
                connected.update(group)
        unseen.difference_update(connected)
        largest = max(largest, len(connected))
        result = enumerate_component(connected, groups, constraints, by_cell, remain, budget)
        if result is None:
            return None
        components.append(result)
    far = unknown - by_cell.keys()
    free = {k: comb(len(far), k) for k in range(min(len(far), remain) + 1)}
    prefix = [{0: 1}]
    for counts, _ in components:
        prefix.append(combine(prefix[-1], counts, remain))
    total = sum(ways * free.get(remain - k, 0) for k, ways in prefix[-1].items())
    if not total:
        return None
    risks = {}
    if far:
        numerator = sum(ways * comb(len(far) - 1, remain - k - 1) for k, ways in prefix[-1].items()
                        if 1 <= remain - k <= len(far))
        risks.update(dict.fromkeys(far, numerator / total))
    suffix = free
    for index in range(len(components) - 1, -1, -1):
        counts, hits = components[index]
        other = combine(prefix[index], suffix, remain)
        for cell, hist in hits.items():
            risks[cell] = sum(ways * other.get(remain - k, 0) for k, ways in hist.items()) / total
        suffix = combine(counts, suffix, remain)
    return risks, largest


def enumerate_component(cells, groups, constraints, by_cell, maximum, budget):
    cells = sorted(cells, key=lambda cell: (-len(by_cell[cell]), cell))
    groups = sorted(groups, key=lambda group: (len(group), tuple(sorted(group))))
    ids = {group: i for i, group in enumerate(groups)}
    memberships = [tuple(ids[group] for group in by_cell[cell]) for cell in cells]
    residual = [constraints[group] for group in groups]
    unassigned = [len(group) for group in groups]
    distributions = Counter()
    hits = {cell: Counter() for cell in cells}
    selected = []

    def visit(index, mines):
        budget[0] -= 1
        if budget[0] < 0:
            return False
        if index == len(cells):
            distributions[mines] += 1
            for cell in selected:
                hits[cell][mines] += 1
            return True
        targets = memberships[index]
        for group in targets:
            unassigned[group] -= 1
        complete = True
        for bit in (0, 1):
            if mines + bit > maximum or any(not 0 <= residual[g] - bit <= unassigned[g] for g in targets):
                continue
            for g in targets:
                residual[g] -= bit
            if bit:
                selected.append(cells[index])
            complete = visit(index + 1, mines + bit)
            if bit:
                selected.pop()
            for g in targets:
                residual[g] += bit
            if not complete:
                break
        for group in targets:
            unassigned[group] += 1
        return complete

    return (distributions, hits) if visit(0, 0) else None


def solver_action(board, analysis, rng, *, basic=False):
    hidden = {i for i, value in enumerate(board.ravel()) if value == HIDDEN}
    choices = analysis.safe or hidden - analysis.mines
    if basic:
        return int(rng.choice(sorted(choices)))
    adjacent, _ = board_geometry(*board.shape)
    return min(choices, key=lambda cell: (analysis.probabilities[cell], -len(hidden.intersection(adjacent[cell])), cell))
