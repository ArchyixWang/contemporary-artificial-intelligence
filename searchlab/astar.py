"""A* search on 4-neighbour grids.

Two cost modes are used in the experiment:

``unit``
    Every move costs 1 (Problem 1).
``weighted``
    Entering a cell costs the digit written in that cell.  ``S``, ``A``, ``B``
    and treasure cells cost 1; the exit ``E`` costs 0, as required by the
    statement of Problem 2.
"""

from __future__ import annotations

import heapq
import math
import time
from dataclasses import dataclass, field
from typing import Callable, Sequence

Point = tuple[int, int]
Grid = Sequence[Sequence[object]]
Heuristic = Callable[[Point], float]

BLOCKED = {"X", "#"}
MOVES: tuple[Point, ...] = ((-1, 0), (0, 1), (1, 0), (0, -1))


@dataclass(frozen=True)
class SearchResult:
    """Path plus the instrumentation needed by the report."""

    path: list[Point]
    cost: float
    expanded: int
    generated: int
    max_frontier: int
    elapsed_ms: float
    expansion_order: list[Point] = field(default_factory=list)

    @property
    def found(self) -> bool:
        return bool(self.path)

    @property
    def steps(self) -> int:
        return max(0, len(self.path) - 1)


def _symbol(value: object) -> str:
    return str(value).strip().upper()


def is_blocked(value: object) -> bool:
    return _symbol(value) in BLOCKED


def cell_cost(value: object, mode: str = "unit") -> float:
    """Cost of *entering* a cell."""

    symbol = _symbol(value)
    if symbol in BLOCKED:
        return math.inf
    if mode == "unit":
        return 1.0
    if mode == "weighted":
        if symbol == "E":
            return 0.0
        if symbol.isdigit():
            return float(symbol)
        return 1.0
    raise ValueError(f"unknown cost mode: {mode}")


def format_grid(grid: Grid) -> list[list[str]]:
    return [[_symbol(value) for value in row] for row in grid]


def _positive_cells(grid: Grid, mode: str, goal: Point) -> list[float]:
    values: list[float] = []
    for r, row in enumerate(grid):
        for c, value in enumerate(row):
            if is_blocked(value) or (r, c) == goal:
                continue
            cost = cell_cost(value, mode)
            if cost > 0 and math.isfinite(cost):
                values.append(cost)
    return values


def make_heuristic(
    name: str,
    grid: Grid,
    goal: Point,
    mode: str = "unit",
) -> Heuristic:
    """Build a heuristic closure.

    ``manhattan`` multiplies the Manhattan distance by the cheapest positive
    cell cost, which keeps it admissible in weighted mode.  The non-admissible
    control is built separately by :func:`make_scaled_heuristic`.
    """

    if name == "zero":
        return lambda _: 0.0

    if name == "manhattan":
        costs = _positive_cells(grid, mode, goal)
        min_cost = min(costs) if costs else 1.0
        # Problem 2 lets the final step into E cost 0.  A plain Manhattan
        # distance overestimates the remaining cost of a node adjacent to E by
        # one unit, so subtract that free step to keep h admissible.
        goal_is_free = mode == "weighted" and cell_cost(grid[goal[0]][goal[1]], mode) == 0

        def manhattan(node: Point) -> float:
            distance = abs(node[0] - goal[0]) + abs(node[1] - goal[1])
            if goal_is_free:
                distance = max(0, distance - 1)
            return min_cost * distance

        return manhattan

    raise ValueError(f"unknown heuristic: {name}")


def make_scaled_heuristic(
    goal: Point,
    scale: float,
) -> Heuristic:
    """Manhattan multiplied by ``scale`` (possibly non-admissible)."""

    def heuristic(node: Point) -> float:
        return scale * (abs(node[0] - goal[0]) + abs(node[1] - goal[1]))

    return heuristic


def _neighbours(grid: Grid, node: Point) -> list[Point]:
    rows = len(grid)
    cols = len(grid[0])
    r, c = node
    result: list[Point] = []
    for dr, dc in MOVES:
        nr, nc = r + dr, c + dc
        if 0 <= nr < rows and 0 <= nc < cols and not is_blocked(grid[nr][nc]):
            result.append((nr, nc))
    return result


def a_star(
    grid: Grid,
    start: Point,
    goal: Point,
    *,
    mode: str = "unit",
    heuristic: str | Heuristic = "manhattan",
) -> SearchResult:
    """Run A* and return the optimal path and search statistics."""

    started = time.perf_counter()
    if not grid or not grid[0]:
        return SearchResult([], math.inf, 0, 0, 0, 0.0)

    rows, cols = len(grid), len(grid[0])
    if not (0 <= start[0] < rows and 0 <= start[1] < cols):
        raise ValueError(f"start outside grid: {start}")
    if not (0 <= goal[0] < rows and 0 <= goal[1] < cols):
        raise ValueError(f"goal outside grid: {goal}")
    if is_blocked(grid[start[0]][start[1]]) or is_blocked(grid[goal[0]][goal[1]]):
        return SearchResult([], math.inf, 0, 0, 0, 0.0)

    if callable(heuristic):
        h = heuristic
    else:
        h = make_heuristic(heuristic, grid, goal, mode)

    g_score: dict[Point, float] = {start: 0.0}
    parent: dict[Point, Point] = {}
    counter = 0
    # Larger g wins ties.  This makes the search walk towards the goal instead
    # of expanding an entire f-plateau, and reproduces the path in the handout.
    frontier: list[tuple[float, float, int, Point]] = [
        (h(start), 0.0, counter, start)
    ]
    expanded = 0
    generated = 1
    max_frontier = 1
    expansion_order: list[Point] = []

    while frontier:
        _, neg_g, _, node = heapq.heappop(frontier)
        g = -neg_g
        if g != g_score.get(node):
            continue
        expanded += 1
        expansion_order.append(node)

        if node == goal:
            path = [node]
            while node in parent:
                node = parent[node]
                path.append(node)
            path.reverse()
            elapsed = (time.perf_counter() - started) * 1000.0
            return SearchResult(
                path=path,
                cost=g_score[goal],
                expanded=expanded,
                generated=generated,
                max_frontier=max_frontier,
                elapsed_ms=elapsed,
                expansion_order=expansion_order,
            )

        for nxt in _neighbours(grid, node):
            step = cell_cost(grid[nxt[0]][nxt[1]], mode)
            tentative = g + step
            if tentative < g_score.get(nxt, math.inf):
                g_score[nxt] = tentative
                parent[nxt] = node
                counter += 1
                generated += 1
                heapq.heappush(
                    frontier, (tentative + h(nxt), -tentative, counter, nxt)
                )
                max_frontier = max(max_frontier, len(frontier))

    elapsed = (time.perf_counter() - started) * 1000.0
    return SearchResult(
        [], math.inf, expanded, generated, max_frontier, elapsed, expansion_order
    )


def dijkstra(grid: Grid, start: Point, goal: Point, *, mode: str = "unit") -> SearchResult:
    """Reference implementation used to check admissibility experiments."""

    return a_star(grid, start, goal, mode=mode, heuristic="zero")