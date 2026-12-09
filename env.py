"""Minesweeper with first-click protection and public observations."""
from copy import copy, deepcopy
from functools import lru_cache
import numpy as np

SIZE, MINES, HIDDEN, HIT = 9, 10, -1, 9
N_ACTIONS = SIZE * SIZE
STAGES = {1: (9, 9, 10), 2: (16, 16, 40), 3: (16, 30, 99)}


def neighbors(r, c, height=SIZE, width=SIZE):
    for rr in range(max(0, r-1), min(height, r+2)):
        for cc in range(max(0, c-1), min(width, c+2)):
            if (rr, cc) != (r, c):
                yield rr, cc


@lru_cache(maxsize=8)
def board_geometry(height, width):
    adjacent = []
    candidates = []
    indices = np.arange(height * width)
    for action in indices:
        r, c = divmod(int(action), width)
        adjacent.append(tuple(rr * width + cc for rr, cc in neighbors(r, c, height, width)))
        allowed = np.ones(indices.size, dtype=bool)
        allowed[[action, *adjacent[-1]]] = False
        candidates.append(indices[allowed])
    return adjacent, candidates


class MinesweeperEnv:
    def __init__(self, seed=None, *, height=SIZE, width=SIZE, mines=MINES):
        if min(height, width) < 1 or not 0 < mines <= height * width - min(height, 3) * min(width, 3):
            raise ValueError('Board must fit the mines and the largest protected first-click area.')
        self.height, self.width, self.mine_count = height, width, mines
        self.shape = (height, width)
        self.n_actions = height * width
        self.safe_cells = self.n_actions - mines
        self.adjacent, self.candidates = board_geometry(height, width)
        self.rng = np.random.default_rng(seed)
        self.reset()

    def reset(self, seed=None):
        if seed is not None:
            self.rng = np.random.default_rng(seed)
        self.board = np.full(self.shape, HIDDEN, dtype=np.int8)
        self.mines = np.zeros(self.shape, dtype=bool)
        self.counts = np.zeros(self.shape, dtype=np.int8)
        self.started = self.done = self.won = False
        self.steps = self.opened = 0
        return self.board.copy()

    def _place(self, action):
        # First click and all its valid neighbors are protected; no further help.
        self.mines.flat[self.rng.choice(self.candidates[action], self.mine_count, replace=False)] = True
        padded = np.pad(self.mines, 1)
        for dr, dc in ((0, 0), (0, 1), (0, 2), (1, 0), (1, 2), (2, 0), (2, 1), (2, 2)):
            self.counts += padded[dr:dr + self.height, dc:dc + self.width]
        self.started = True

    def action_mask(self):
        return (self.board.ravel() == HIDDEN) & (not self.done)

    def fork(self):
        """Copy a started episode so its public decisions can branch."""
        if not self.started:
            raise ValueError('Fork only after the first click places the mines.')
        branch = copy(self)
        branch.board = self.board.copy()
        branch.rng = deepcopy(self.rng)
        return branch

    def probe(self, action):
        """Play one alternate click without changing the active game."""
        return self.fork().step(action)

    def step(self, action):
        if self.done:
            raise ValueError('Episode is finished; reset first.')
        if not isinstance(action, (int, np.integer)) or not 0 <= action < self.n_actions:
            raise ValueError(f'Action must be an integer in [0,{self.n_actions - 1}].')
        board = self.board.ravel()
        mines = self.mines.ravel()
        counts = self.counts.ravel()
        if board[action] != HIDDEN:
            raise ValueError('Cannot open an already revealed cell.')
        if not self.started:
            self._place(action)
        self.steps += 1
        if mines[action]:
            board[action] = HIT
            self.done = True
            reward, newly = -20.0, 0
        else:
            board[action] = counts[action]
            queue = [action] if counts[action] == 0 else []
            newly = 1
            while queue:
                for index in self.adjacent[queue.pop()]:
                    if board[index] == HIDDEN:
                        board[index] = counts[index]
                        newly += 1
                        if counts[index] == 0:
                            queue.append(index)
            self.opened += newly
            self.won = self.opened == self.safe_cells
            self.done = self.won
            reward = float(newly) + (100.0 if self.won else 0.0)
        return self.board.copy(), reward, self.done, {
            'won': self.won, 'opened': self.opened, 'steps': self.steps, 'newly_opened': newly
        }
