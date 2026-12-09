"""
Smart-factory grid environment for AGV navigation (Gymnasium API).

Matches the proposal design:
  * One AGV on a 10 x 10 factory grid
  * Start position and destination, fixed obstacles (machines / shelves)
  * Four actions: up, down, left, right
  * Reward: +100 reach destination, -1 per movement step, -10 for trying to
    enter an obstacle or leave the map (the AGV stays where it is)

The observation contains the information listed on the "State Space" slide:
current vehicle position, destination position, and the factory map with
obstacle locations.
"""
from __future__ import annotations

from collections import deque

import gymnasium as gym
import numpy as np
from gymnasium import spaces

GRID = 10
MAX_STEPS = 100

REWARD_GOAL = 100.0
REWARD_STEP = -1.0
REWARD_COLLISION = -10.0
# Potential-based reward shaping (Ng, Harada & Russell, 1999):
#   F(s, s') = SHAPING_COEF * (GAMMA * phi(s') - phi(s)),  phi(s) = -Manhattan(s, goal)
# Gives a small hint toward the goal on every step. Because it is potential-based
# it does NOT change which policy is optimal; it only speeds up learning.
SHAPING_COEF = 1.0
GAMMA = 0.99
LOCAL_VIEW = 7          # egocentric window size (7 x 7) for obs_type="local"

# Actions: 0 = up, 1 = down, 2 = left, 3 = right   (row, col) deltas
ACTIONS = {0: (-1, 0), 1: (1, 0), 2: (0, -1), 3: (0, 1)}
ACTION_NAMES = {0: "up", 1: "down", 2: "left", 3: "right"}

# Base factory layout. '#' = machine / storage shelf, '.' = free aisle.
BASE_LAYOUT_STR = [
    "..........",
    ".##..##...",
    ".##..##.#.",
    "........#.",
    "##.##.....",
    "....#.##..",
    ".#....##..",
    ".#.##....#",
    "......#...",
    "..#.......",
]


def parse_layout(rows: list[str]) -> np.ndarray:
    """Return a bool array, True where there is an obstacle."""
    return np.array([[c == "#" for c in r] for r in rows], dtype=bool)


BASE_LAYOUT = parse_layout(BASE_LAYOUT_STR)


def free_cells(layout: np.ndarray) -> list[tuple[int, int]]:
    return [(int(r), int(c)) for r, c in zip(*np.where(~layout))]


def is_connected(layout: np.ndarray) -> bool:
    """True if every free cell can reach every other free cell."""
    cells = free_cells(layout)
    if not cells:
        return False
    seen = {cells[0]}
    q = deque([cells[0]])
    while q:
        r, c = q.popleft()
        for dr, dc in ACTIONS.values():
            nr, nc = r + dr, c + dc
            if 0 <= nr < GRID and 0 <= nc < GRID and not layout[nr, nc] and (nr, nc) not in seen:
                seen.add((nr, nc))
                q.append((nr, nc))
    return len(seen) == len(cells)


def perturb_layout(base: np.ndarray, rng: np.random.Generator,
                   n_add: tuple[int, int] = (2, 5), n_remove: tuple[int, int] = (1, 3)) -> np.ndarray:
    """Create a 'modified factory layout': move some machines/shelves.

    Adds a few new obstacles and removes a few existing ones, while keeping all
    free aisles connected so every transport task stays solvable.
    """
    for _ in range(200):
        lay = base.copy()
        obs = list(zip(*np.where(lay)))
        free = list(zip(*np.where(~lay)))
        k_rm = int(rng.integers(n_remove[0], n_remove[1] + 1))
        k_add = int(rng.integers(n_add[0], n_add[1] + 1))
        for i in rng.choice(len(obs), size=k_rm, replace=False):
            lay[obs[i]] = False
        for i in rng.choice(len(free), size=k_add, replace=False):
            lay[free[i]] = True
        if is_connected(lay) and not np.array_equal(lay, base):
            return lay
    return base.copy()


def all_task_pairs(layout: np.ndarray, min_dist: int = 4) -> list[tuple[tuple[int, int], tuple[int, int]]]:
    """All (start, goal) pairs on free cells with Manhattan distance >= min_dist."""
    cells = free_cells(layout)
    pairs = []
    for s in cells:
        for g in cells:
            if s != g and abs(s[0] - g[0]) + abs(s[1] - g[1]) >= min_dist:
                pairs.append((s, g))
    return pairs


def split_task_pairs(seed: int = 0, test_frac: float = 0.2):
    """Deterministic train / held-out split of start-goal pairs on the base layout.

    Held-out pairs are never used for training, so evaluating on them measures
    performance on unseen starting positions / tasks.
    """
    pairs = all_task_pairs(BASE_LAYOUT)
    rng = np.random.default_rng(seed)
    idx = rng.permutation(len(pairs))
    n_test = int(len(pairs) * test_frac)
    test = [pairs[i] for i in idx[:n_test]]
    train = [pairs[i] for i in idx[n_test:]]
    return train, test


class FactoryGridEnv(gym.Env):
    """Single-AGV navigation on a 10 x 10 smart-factory grid.

    Parameters
    ----------
    layout_mode : "fixed" | "random"
        "fixed"  - always the base factory layout.
        "random" - with probability p_modified, use a randomly modified layout
                   (layout randomisation, helps adaptability to new layouts).
    task_pairs : optional list of (start, goal) pairs to sample from on the
                 base layout (used to keep held-out test pairs out of training).
    """

    metadata = {"render_modes": ["ansi"]}

    def __init__(self, layout_mode: str = "fixed", task_pairs=None, p_modified: float = 0.5,
                 max_steps: int = MAX_STEPS, shaping: bool = True, obs_type: str = "global",
                 shaping_coef: float = SHAPING_COEF):
        super().__init__()
        self.layout_mode = layout_mode
        self.task_pairs = task_pairs
        self.p_modified = p_modified
        self.max_steps = max_steps
        self.shaping = shaping
        self.shaping_coef = shaping_coef
        self.obs_type = obs_type

        if obs_type == "global":
            # 3 x 10 x 10 map planes (agent, goal, obstacles) + relative goal (2)
            # + "is the neighbouring cell blocked" for each of the 4 directions (4)
            obs_dim = 3 * GRID * GRID + 2 + 4
        else:
            # egocentric 7 x 7 obstacle window around the AGV (49) + full obstacle map (100)
            # + AGV position (2) + destination position (2) + relative goal (2)
            obs_dim = LOCAL_VIEW * LOCAL_VIEW + GRID * GRID + 6
        self.observation_space = spaces.Box(low=-1.0, high=1.0, shape=(obs_dim,), dtype=np.float32)
        self.action_space = spaces.Discrete(4)

        self.layout = BASE_LAYOUT.copy()
        self.pos = (0, 0)
        self.goal = (9, 9)
        self.steps = 0

    # ------------------------------------------------------------------ API
    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        options = options or {}
        rng = self.np_random

        if "layout" in options:
            self.layout = np.asarray(options["layout"], dtype=bool).copy()
        elif self.layout_mode == "random" and rng.random() < self.p_modified:
            self.layout = perturb_layout(BASE_LAYOUT, rng)
        else:
            self.layout = BASE_LAYOUT.copy()

        if "start" in options and "goal" in options:
            self.pos, self.goal = tuple(options["start"]), tuple(options["goal"])
        elif self.task_pairs is not None and np.array_equal(self.layout, BASE_LAYOUT):
            s, g = self.task_pairs[int(rng.integers(len(self.task_pairs)))]
            self.pos, self.goal = tuple(s), tuple(g)
        else:
            cells = free_cells(self.layout)
            while True:
                i, j = rng.choice(len(cells), size=2, replace=False)
                s, g = cells[i], cells[j]
                if abs(s[0] - g[0]) + abs(s[1] - g[1]) >= 4:
                    break
            self.pos, self.goal = s, g

        self.steps = 0
        return self._obs(), self._info()

    def step(self, action: int):
        self.steps += 1
        dr, dc = ACTIONS[int(action)]
        nr, nc = self.pos[0] + dr, self.pos[1] + dc
        collided = not (0 <= nr < GRID and 0 <= nc < GRID) or self.layout[nr, nc]

        old_pos = self.pos
        if collided:
            reward = REWARD_COLLISION          # AGV does not move
        else:
            self.pos = (nr, nc)
            reward = REWARD_STEP

        terminated = self.pos == self.goal
        if terminated:
            reward = REWARD_GOAL
        if self.shaping:
            phi_old = -self._manhattan(old_pos)
            phi_new = 0.0 if terminated else -self._manhattan(self.pos)
            reward += self.shaping_coef * (GAMMA * phi_new - phi_old)
        truncated = (not terminated) and self.steps >= self.max_steps
        info = self._info()
        info["collided"] = bool(collided)
        return self._obs(), reward, terminated, truncated, info

    def render(self):
        rows = []
        for r in range(GRID):
            line = ""
            for c in range(GRID):
                if (r, c) == self.pos:
                    line += "A"
                elif (r, c) == self.goal:
                    line += "G"
                elif self.layout[r, c]:
                    line += "#"
                else:
                    line += "."
            rows.append(line)
        return "\n".join(rows)

    # -------------------------------------------------------------- helpers
    def _blocked(self, r, c) -> bool:
        return not (0 <= r < GRID and 0 <= c < GRID) or bool(self.layout[r, c])

    def _manhattan(self, p) -> int:
        return abs(p[0] - self.goal[0]) + abs(p[1] - self.goal[1])

    def _obs(self) -> np.ndarray:
        if self.obs_type == "local":
            h = LOCAL_VIEW // 2
            win = np.ones((LOCAL_VIEW, LOCAL_VIEW), dtype=np.float32)   # outside map = blocked
            for i in range(LOCAL_VIEW):
                for j in range(LOCAL_VIEW):
                    r, c = self.pos[0] - h + i, self.pos[1] - h + j
                    if 0 <= r < GRID and 0 <= c < GRID:
                        win[i, j] = float(self.layout[r, c])
            s = GRID - 1
            pos = np.array([self.pos[0] / s, self.pos[1] / s, self.goal[0] / s, self.goal[1] / s,
                            (self.goal[0] - self.pos[0]) / s, (self.goal[1] - self.pos[1]) / s],
                           dtype=np.float32)
            return np.concatenate([win.ravel(), self.layout.astype(np.float32).ravel(), pos])

        agent = np.zeros((GRID, GRID), dtype=np.float32)
        goal = np.zeros((GRID, GRID), dtype=np.float32)
        agent[self.pos] = 1.0
        goal[self.goal] = 1.0
        obstacles = self.layout.astype(np.float32)
        rel = np.array([(self.goal[0] - self.pos[0]) / (GRID - 1),
                        (self.goal[1] - self.pos[1]) / (GRID - 1)], dtype=np.float32)
        nb = np.array([float(self._blocked(self.pos[0] + dr, self.pos[1] + dc))
                       for dr, dc in ACTIONS.values()], dtype=np.float32)
        return np.concatenate([agent.ravel(), goal.ravel(), obstacles.ravel(), rel, nb])

    def _info(self):
        return {"pos": self.pos, "goal": self.goal, "steps": self.steps}
