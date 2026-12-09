"""Classical path planners on the 4-connected factory grid: A* and Dijkstra.

Both return an optimal (shortest) path. The difference is how much of the map
they search: Dijkstra expands cells in order of distance from the start in every
direction, while A* adds a Manhattan-distance heuristic that steers the search
toward the goal, so it usually expands fewer cells.
"""
from __future__ import annotations

import heapq
import itertools

import numpy as np

from factory_env import ACTIONS, GRID


def manhattan(a, b) -> int:
    return abs(a[0] - b[0]) + abs(a[1] - b[1])


def _search(layout: np.ndarray, start, goal, use_heuristic: bool):
    """Shared best-first search. Returns (path or None, number of expanded cells)."""
    start, goal = tuple(start), tuple(goal)
    h = (lambda c: manhattan(c, goal)) if use_heuristic else (lambda c: 0)
    counter = itertools.count()                     # tie-breaker for the heap
    open_heap = [(h(start), 0, next(counter), start)]
    came_from = {start: None}
    g_cost = {start: 0}
    closed = set()

    while open_heap:
        _, g, _, cur = heapq.heappop(open_heap)
        if cur in closed:
            continue                                # stale heap entry
        closed.add(cur)
        if cur == goal:
            path = []
            while cur is not None:
                path.append(cur)
                cur = came_from[cur]
            return path[::-1], len(closed)
        for dr, dc in ACTIONS.values():
            nxt = (cur[0] + dr, cur[1] + dc)
            if not (0 <= nxt[0] < GRID and 0 <= nxt[1] < GRID) or layout[nxt] or nxt in closed:
                continue
            ng = g + 1
            if ng < g_cost.get(nxt, 1 << 30):
                g_cost[nxt] = ng
                came_from[nxt] = cur
                heapq.heappush(open_heap, (ng + h(nxt), ng, next(counter), nxt))
    return None, len(closed)


def astar(layout, start, goal):
    """A*: Manhattan heuristic (admissible on a unit-cost 4-connected grid) -> optimal path."""
    return _search(layout, start, goal, use_heuristic=True)[0]


def dijkstra(layout, start, goal):
    """Dijkstra: uniform-cost search without a heuristic -> optimal path."""
    return _search(layout, start, goal, use_heuristic=False)[0]


def astar_with_stats(layout, start, goal):
    return _search(layout, start, goal, use_heuristic=True)


def dijkstra_with_stats(layout, start, goal):
    return _search(layout, start, goal, use_heuristic=False)


def path_to_actions(path):
    """Convert a list of cells into the env's action ids."""
    inv = {v: k for k, v in ACTIONS.items()}
    return [inv[(b[0] - a[0], b[1] - a[1])] for a, b in zip(path, path[1:])]
