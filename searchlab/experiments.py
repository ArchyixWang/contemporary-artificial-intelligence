"""Run all controlled experiments and persist machine-readable results."""

from __future__ import annotations

import json
import random
import time
from pathlib import Path
from typing import Any

from .astar import (
    SearchResult,
    a_star,
    cell_cost,
    make_scaled_heuristic,
)
from .game_tree import evaluate_orders, random_tree, sample_tree
from .treasure import TreasureGame

MAZE = [
    ["S", ".", ".", "X", "."],
    [".", "X", ".", ".", "."],
    [".", "X", ".", "X", "."],
    [".", ".", ".", "X", "E"],
    ["X", "X", ".", ".", "."],
]

WEIGHTED_MAP = [
    ["S", "1", "1", "8", "1"],
    ["1", "8", "3", "1", "1"],
    ["1", "8", "1", "8", "1"],
    ["1", "1", "1", "8", "1"],
    ["8", "8", "1", "1", "E"],
]

WEIGHTED_PATH = [
    (0, 0),
    (1, 0),
    (2, 0),
    (3, 0),
    (3, 1),
    (3, 2),
    (4, 2),
    (4, 3),
    (4, 4),
]


def _round(value: float, digits: int = 3) -> float:
    return round(float(value), digits)


def _bulk_ms(build, repeats: int = 1000) -> float:
    started = time.perf_counter()
    for _ in range(repeats):
        build()
    return (time.perf_counter() - started) * 1000.0 / repeats


def _result_dict(result: SearchResult, include_order: bool = False) -> dict[str, Any]:
    payload = {
        "path": [list(point) for point in result.path],
        "cost": _round(result.cost),
        "expanded": result.expanded,
        "generated": result.generated,
        "max_frontier": result.max_frontier,
        "elapsed_ms": _round(result.elapsed_ms, 4),
        "found": result.found,
    }
    if include_order:
        payload["expansion_order"] = [list(point) for point in result.expansion_order]
    return payload


def _random_maze(size: int, wall_prob: float, rng: random.Random) -> list[list[str]]:
    grid = [
        ["X" if rng.random() < wall_prob else "." for _ in range(size)]
        for _ in range(size)
    ]
    grid[0][0] = "S"
    grid[size - 1][size - 1] = "E"
    return grid


def maze_experiment(seed: int = 2026) -> dict[str, Any]:
    rng = random.Random(seed)
    given_zero = a_star(MAZE, (0, 0), (3, 4), heuristic="zero")
    given_manhattan = a_star(MAZE, (0, 0), (3, 4), heuristic="manhattan")
    given_zero_payload = _result_dict(given_zero, include_order=True)
    given_manhattan_payload = _result_dict(given_manhattan, include_order=True)
    given_zero_payload["elapsed_ms"] = _round(
        _bulk_ms(lambda: a_star(MAZE, (0, 0), (3, 4), heuristic="zero")), 4
    )
    given_manhattan_payload["elapsed_ms"] = _round(
        _bulk_ms(lambda: a_star(MAZE, (0, 0), (3, 4), heuristic="manhattan")), 4
    )

    suite: list[dict[str, Any]] = []
    for size in (21, 31, 41):
        for _ in range(8):
            while True:
                grid = _random_maze(size, 0.24, rng)
                check = a_star(grid, (0, 0), (size - 1, size - 1), heuristic="zero")
                if check.found:
                    break
            baseline = a_star(grid, (0, 0), (size - 1, size - 1), heuristic="zero")
            guided = a_star(
                grid, (0, 0), (size - 1, size - 1), heuristic="manhattan"
            )
            if baseline.cost != guided.cost:
                raise AssertionError("admissible heuristic changed the optimal cost")
            suite.append(
                {
                    "size": size,
                    "baseline": _result_dict(baseline),
                    "manhattan": _result_dict(guided),
                }
            )

    summary: list[dict[str, Any]] = []
    for size in (21, 31, 41):
        rows = [row for row in suite if row["size"] == size]
        summary.append(
            {
                "size": size,
                "mazes": len(rows),
                "baseline_expanded": _round(
                    sum(row["baseline"]["expanded"] for row in rows) / len(rows), 1
                ),
                "manhattan_expanded": _round(
                    sum(row["manhattan"]["expanded"] for row in rows) / len(rows), 1
                ),
                "baseline_generated": _round(
                    sum(row["baseline"]["generated"] for row in rows) / len(rows), 1
                ),
                "manhattan_generated": _round(
                    sum(row["manhattan"]["generated"] for row in rows) / len(rows), 1
                ),
                "baseline_ms": _round(
                    sum(row["baseline"]["elapsed_ms"] for row in rows) / len(rows), 3
                ),
                "manhattan_ms": _round(
                    sum(row["manhattan"]["elapsed_ms"] for row in rows) / len(rows), 3
                ),
            }
        )

    return {
        "given": {
            "baseline": given_zero_payload,
            "manhattan": given_manhattan_payload,
        },
        "suite": suite,
        "summary": summary,
    }


def weighted_experiment(seed: int = 2026) -> dict[str, Any]:
    rng = random.Random(seed)
    start, goal = (0, 0), (4, 4)

    runs: dict[str, Any] = {}
    for name in ("zero", "manhattan"):
        runs[name] = _result_dict(
            a_star(WEIGHTED_MAP, start, goal, mode="weighted", heuristic=name)
        )
    for scale in (2.0, 4.0, 8.0):
        runs[f"scaled_{scale:g}"] = _result_dict(
            a_star(
                WEIGHTED_MAP,
                start,
                goal,
                mode="weighted",
                heuristic=make_scaled_heuristic(goal, scale),
            )
        )

    accumulation: list[dict[str, Any]] = []
    cumulative = 0.0
    for index, point in enumerate(WEIGHTED_PATH):
        value = WEIGHTED_MAP[point[0]][point[1]]
        if index > 0:
            cumulative += cell_cost(value, "weighted")
        accumulation.append(
            {
                "step": index,
                "cell": list(point),
                "symbol": value,
                "enter_cost": 0.0 if index == 0 else cell_cost(value, "weighted"),
                "cumulative": cumulative,
            }
        )

    suite: list[dict[str, Any]] = []
    for _ in range(20):
        size = 18
        while True:
            grid = [
                [
                    "X" if rng.random() < 0.14 else str(rng.randint(1, 9))
                    for _ in range(size)
                ]
                for _ in range(size)
            ]
            grid[0][0] = "S"
            grid[size - 1][size - 1] = "E"
            check = a_star(
                grid,
                (0, 0),
                (size - 1, size - 1),
                mode="weighted",
                heuristic="zero",
            )
            if check.found:
                break
        baseline = a_star(
            grid, (0, 0), (size - 1, size - 1), mode="weighted", heuristic="zero"
        )
        guided = a_star(
            grid,
            (0, 0),
            (size - 1, size - 1),
            mode="weighted",
            heuristic="manhattan",
        )
        if baseline.cost != guided.cost:
            raise AssertionError("weighted heuristic changed the optimal cost")
        suite.append(
            {
                "baseline": _result_dict(baseline),
                "manhattan": _result_dict(guided),
            }
        )

    suite_summary = {
        key: {
            "expanded": _round(
                sum(row[key]["expanded"] for row in suite) / len(suite), 1
            ),
            "generated": _round(
                sum(row[key]["generated"] for row in suite) / len(suite), 1
            ),
            "ms": _round(
                sum(row[key]["elapsed_ms"] for row in suite) / len(suite), 4
            ),
        }
        for key in ("baseline", "manhattan")
    }

    return {
        "given": runs,
        "accumulation": accumulation,
        "suite": suite,
        "summary": suite_summary,
    }


def game_tree_experiment(seed: int = 2026) -> dict[str, Any]:
    sample = evaluate_orders(sample_tree())

    rng = random.Random(seed)
    depth_rows: list[dict[str, Any]] = []
    for depth in (2, 3, 4, 5, 6):
        buckets: dict[str, list[float]] = {
            "minimax": [],
            "alpha_beta_natural": [],
            "alpha_beta_reversed": [],
            "alpha_beta_oracle": [],
        }
        cutoff_rates: list[float] = []
        for _ in range(24):
            root = random_tree(depth, 3, rng, 0, 99)
            result = evaluate_orders(root)
            total = result["minimax"]["visited"]
            for key in buckets:
                buckets[key].append(float(result[key]["visited"]))
            cutoff_rates.append(result["alpha_beta_natural"]["cutoffs"] / max(1, total))
        depth_rows.append(
            {
                "depth": depth,
                "leaves": 3**depth,
                **{
                    key: _round(sum(values) / len(values), 2)
                    for key, values in buckets.items()
                },
                "cutoff_rate": _round(sum(cutoff_rates) / len(cutoff_rates), 3),
            }
        )

    branch_rows: list[dict[str, Any]] = []
    for branching in (2, 3, 4, 5, 6):
        natural: list[float] = []
        oracle: list[float] = []
        rates: list[float] = []
        for _ in range(20):
            root = random_tree(5, branching, rng, 0, 99)
            result = evaluate_orders(root)
            natural.append(float(result["alpha_beta_natural"]["visited"]))
            oracle.append(float(result["alpha_beta_oracle"]["visited"]))
            rates.append(
                result["alpha_beta_natural"]["cutoffs"]
                / max(1, result["minimax"]["visited"])
            )
        branch_rows.append(
            {
                "branching": branching,
                "alpha_beta_natural": _round(sum(natural) / len(natural), 2),
                "alpha_beta_oracle": _round(sum(oracle) / len(oracle), 2),
                "cutoff_rate": _round(sum(rates) / len(rates), 3),
            }
        )

    return {
        "sample": sample,
        "depth": depth_rows,
        "branching": branch_rows,
    }


def treasure_experiment() -> dict[str, Any]:
    game = TreasureGame()
    matrix = game.matrix_dict()
    depth_rows: list[dict[str, Any]] = []
    for depth in (1, 2, 3, 4):
        for algorithm in ("minimax", "alpha_beta"):
            result = game.solve(depth, algorithm=algorithm, order="natural")
            depth_rows.append(
                {
                    "depth": depth,
                    "algorithm": algorithm,
                    **result.as_dict(),
                }
            )

    order_rows: list[dict[str, Any]] = []
    for order in ("natural", "reversed", "gain"):
        result = game.solve(4, algorithm="alpha_beta", order=order)
        order_rows.append(
            {
                "order": order,
                **result.as_dict(),
            }
        )

    paths = {
        "A_to_T2": [list(point) for point in game.path((0, 0), (2, 2))],
        "A_to_T3": [list(point) for point in game.path((0, 0), (4, 4))],
    }

    return {
        "distance_matrix": matrix,
        "paths": paths,
        "depths": depth_rows,
        "orders": order_rows,
        "expected": {"H2": {"best_target": "T2", "best_value": -1}, "H4": {"best_target": "T3", "best_value": 3}},
    }


def run_all(output_dir: Path, seed: int = 2026) -> dict[str, Any]:
    output_dir.mkdir(parents=True, exist_ok=True)
    started = time.perf_counter()
    data = {
        "meta": {
            "seed": seed,
            "python": "3.12",
            "generated_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        },
        "maze": maze_experiment(seed),
        "weighted": weighted_experiment(seed),
        "game_tree": game_tree_experiment(seed),
        "treasure": treasure_experiment(),
    }
    data["meta"]["elapsed_s"] = _round(time.perf_counter() - started, 3)
    (output_dir / "results.json").write_text(
        json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    return data