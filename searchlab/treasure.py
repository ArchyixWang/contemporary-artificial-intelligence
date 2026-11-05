"""Problem 4: competitive treasure collection with A* + game search."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Iterable

from .astar import Point, a_star

TREASURE_MAP: tuple[str, ...] = (
    "A11X21T",
    "1X6X1X1",
    "11T1111",
    "X1X8X1X",
    "1111T11",
    "1X9X1X1",
    "T11X11B",
)

TREASURE_POSITIONS: dict[str, Point] = {
    "T1": (0, 6),
    "T2": (2, 2),
    "T3": (4, 4),
    "T4": (6, 0),
}
TREASURE_VALUES: dict[str, int] = {"T1": 9, "T2": 6, "T3": 7, "T4": 7}
PLAYER_POSITIONS: dict[str, Point] = {"A": (0, 0), "B": (6, 6)}
DEFAULT_LABELS: tuple[str, ...] = ("A", "B", "T1", "T2", "T3", "T4")


@dataclass(frozen=True)
class GameState:
    pos_a: Point
    pos_b: Point
    remaining: tuple[str, ...]
    score_a: float = 0.0
    score_b: float = 0.0

    @property
    def utility(self) -> float:
        return self.score_a - self.score_b


@dataclass
class GameStats:
    nodes: int = 0
    leaves: int = 0
    cutoffs: int = 0

    def as_dict(self) -> dict[str, int]:
        return {"nodes": self.nodes, "leaves": self.leaves, "cutoffs": self.cutoffs}


@dataclass
class GameResult:
    best_target: str
    best_value: float
    principal_variation: list[tuple[str, str, float]]
    stats: GameStats
    move_values: dict[str, float]
    algorithm: str = "alpha_beta"
    depth: int = 0

    def as_dict(self) -> dict[str, object]:
        return {
            "best_target": self.best_target,
            "best_value": self.best_value,
            "principal_variation": self.principal_variation,
            "move_values": self.move_values,
            "algorithm": self.algorithm,
            "depth": self.depth,
            **self.stats.as_dict(),
        }


class TreasureGame:
    """Distance matrix and alternating game over four treasures."""

    def __init__(
        self,
        map_rows: Iterable[str] = TREASURE_MAP,
        positions: dict[str, Point] | None = None,
        values: dict[str, int] | None = None,
        player_positions: dict[str, Point] | None = None,
        mode: str = "weighted",
    ) -> None:
        self.grid = [list(row) for row in map_rows]
        self.positions = dict(positions or TREASURE_POSITIONS)
        self.values = dict(values or TREASURE_VALUES)
        self.player_positions = dict(player_positions or PLAYER_POSITIONS)
        self.mode = mode
        self._distances: dict[tuple[Point, Point], float] = {}
        self._paths: dict[tuple[Point, Point], list[Point]] = {}

    def all_points(self) -> dict[str, Point]:
        return {**self.player_positions, **self.positions}

    def distance(self, start: Point, goal: Point) -> float:
        key = (start, goal)
        if key not in self._distances:
            result = a_star(
                self.grid,
                start,
                goal,
                mode=self.mode,
                heuristic="manhattan",
            )
            if not result.found:
                raise ValueError(f"no path from {start} to {goal}")
            self._distances[key] = result.cost
            self._paths[key] = result.path
        return self._distances[key]

    def path(self, start: Point, goal: Point) -> list[Point]:
        self.distance(start, goal)
        return self._paths[(start, goal)]

    def distance_matrix(
        self,
        labels: tuple[str, ...] = DEFAULT_LABELS,
    ) -> list[list[float]]:
        points = self.all_points()
        return [
            [self.distance(points[a], points[b]) for b in labels] for a in labels
        ]

    def matrix_dict(self, labels: tuple[str, ...] = DEFAULT_LABELS) -> dict[str, object]:
        matrix = self.distance_matrix(labels)
        return {
            "labels": list(labels),
            "matrix": matrix,
            "rows": {
                label: dict(zip(labels, row)) for label, row in zip(labels, matrix)
            },
        }

    def initial_state(self) -> GameState:
        return GameState(
            pos_a=self.player_positions["A"],
            pos_b=self.player_positions["B"],
            remaining=tuple(sorted(self.positions)),
        )

    def _gain(self, player: str, target: str, state: GameState) -> float:
        pos = state.pos_a if player == "A" else state.pos_b
        return self.values[target] - self.distance(pos, self.positions[target])

    def _ordered_targets(
        self,
        targets: Iterable[str],
        player: str,
        state: GameState,
        order: str,
    ) -> list[str]:
        ordered = sorted(targets)
        if order == "natural":
            return ordered
        if order == "reversed":
            return list(reversed(ordered))
        if order == "gain":
            # Both players prefer the treasure with the largest immediate net
            # gain: A wants value added to U, B wants it subtracted from U.
            return sorted(
                ordered,
                key=lambda target: self._gain(player, target, state),
                reverse=True,
            )
        raise ValueError(f"unknown target order: {order}")

    def _apply(self, state: GameState, player: str, target: str) -> GameState:
        gain = self._gain(player, target, state)
        remaining = tuple(item for item in state.remaining if item != target)
        if player == "A":
            return GameState(
                self.positions[target],
                state.pos_b,
                remaining,
                state.score_a + gain,
                state.score_b,
            )
        return GameState(
            state.pos_a,
            self.positions[target],
            remaining,
            state.score_a,
            state.score_b + gain,
        )

    def _search(
        self,
        state: GameState,
        plies_left: int,
        is_a_turn: bool,
        alpha: float,
        beta: float,
        use_pruning: bool,
        order: str,
        stats: GameStats,
    ) -> tuple[float, list[tuple[str, str, float]]]:
        stats.nodes += 1
        if plies_left <= 0 or not state.remaining:
            stats.leaves += 1
            return state.utility, []

        player = "A" if is_a_turn else "B"
        targets = self._ordered_targets(state.remaining, player, state, order)
        best_value = -math.inf if is_a_turn else math.inf
        best_line: list[tuple[str, str, float]] = []

        for index, target in enumerate(targets):
            gain = self._gain(player, target, state)
            child = self._apply(state, player, target)
            value, line = self._search(
                child,
                plies_left - 1,
                not is_a_turn,
                alpha,
                beta,
                use_pruning,
                order,
                stats,
            )
            if is_a_turn:
                if value > best_value:
                    best_value = value
                    best_line = [(player, target, gain), *line]
                if use_pruning:
                    alpha = max(alpha, best_value)
            else:
                if value < best_value:
                    best_value = value
                    best_line = [(player, target, gain), *line]
                if use_pruning:
                    beta = min(beta, best_value)

            if use_pruning and alpha >= beta:
                if index < len(targets) - 1:
                    stats.cutoffs += 1
                break

        return best_value, best_line

    def solve(
        self,
        depth: int,
        *,
        algorithm: str = "alpha_beta",
        order: str = "natural",
    ) -> GameResult:
        """Return A's best first move for a horizon of ``depth`` plies."""

        if depth < 1:
            raise ValueError("depth must be at least 1")
        use_pruning = algorithm in {"alpha_beta", "alphabeta", "ab"}
        if algorithm not in {"minimax", "alpha_beta", "alphabeta", "ab"}:
            raise ValueError(f"unknown algorithm: {algorithm}")

        state = self.initial_state()
        best_value = -math.inf
        best_target = ""
        best_line: list[tuple[str, str, float]] = []
        move_values: dict[str, float] = {}
        stats = GameStats()

        for target in self._ordered_targets(state.remaining, "A", state, "natural"):
            gain = self._gain("A", target, state)
            child = self._apply(state, "A", target)
            value, line = self._search(
                child,
                depth - 1,
                False,
                -math.inf,
                math.inf,
                use_pruning,
                order,
                stats,
            )
            move_values[target] = value
            if value > best_value:
                best_value = value
                best_target = target
                best_line = [("A", target, gain), *line]

        return GameResult(
            best_target=best_target,
            best_value=best_value,
            principal_variation=best_line,
            stats=stats,
            move_values=move_values,
            algorithm="alpha_beta" if use_pruning else "minimax",
            depth=depth,
        )

    def distance_table(self, labels: tuple[str, ...] = DEFAULT_LABELS) -> str:
        matrix = self.distance_matrix(labels)
        width = max(len(label) for label in labels) + 2
        header = "".join(f"{label:>{width}}" for label in labels)
        lines = [header]
        for label, row in zip(labels, matrix):
            lines.append(
                f"{label:>{width}}" + "".join(f"{value:>{width}.0f}" for value in row)
            )
        return "\n".join(lines)