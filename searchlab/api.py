"""Assignment-facing API.

The helper functions mirror the input/output contract in the handout so that
the four problems can be tested directly without knowing the internal result
objects.
"""

from __future__ import annotations

from typing import Sequence

from .astar import Point, a_star
from .game_tree import TreeNode, alpha_beta, minimax
from .treasure import TreasureGame


def solve_maze(
    start: Point,
    goal: Point,
    grid: Sequence[Sequence[object]],
) -> list[Point]:
    """Problem 1: shortest path on a unit-cost grid, or ``[]`` if unreachable."""

    return a_star(grid, start, goal, mode="unit", heuristic="manhattan").path


def solve_weighted(
    start: Point,
    goal: Point,
    grid: Sequence[Sequence[object]],
) -> int:
    """Problem 2: minimum terrain cost, or ``-1`` if unreachable."""

    result = a_star(grid, start, goal, mode="weighted", heuristic="manhattan")
    return int(result.cost) if result.found else -1


def solve_game_tree(root: TreeNode) -> float:
    """Problem 3: alpha-beta value for the MAX player."""

    return alpha_beta(root, True)


def solve_game_tree_minimax(root: TreeNode) -> float:
    return minimax(root, True)


def solve_treasure(
    depth: int,
    *,
    algorithm: str = "alpha_beta",
    order: str = "natural",
) -> dict[str, object]:
    """Problem 4: A's best first target and the resulting utility."""

    result = TreasureGame().solve(depth, algorithm=algorithm, order=order)
    return {
        "best_target": result.best_target,
        "best_value": result.best_value,
        "principal_variation": result.principal_variation,
        "nodes": result.stats.nodes,
        "cutoffs": result.stats.cutoffs,
    }