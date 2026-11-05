"""Entry point: reproduce every experiment and figure in the report."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from searchlab.experiments import MAZE, WEIGHTED_MAP, WEIGHTED_PATH, run_all
from searchlab.figures import make_all_figures
from searchlab.treasure import TreasureGame


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path(__file__).resolve().parent / "outputs",
        help="directory for results.json and figures",
    )
    parser.add_argument("--seed", type=int, default=2026)
    args = parser.parse_args()

    args.output_dir.mkdir(parents=True, exist_ok=True)
    data = run_all(args.output_dir, seed=args.seed)
    make_all_figures(
        data,
        MAZE,
        WEIGHTED_MAP,
        WEIGHTED_PATH,
        args.output_dir,
    )

    game = TreasureGame()
    checks = []
    for depth, expected in ((2, ("T2", -1.0)), (4, ("T3", 3.0))):
        result = game.solve(depth, algorithm="alpha_beta")
        checks.append(
            {
                "depth": depth,
                "expected": {"best_target": expected[0], "best_value": expected[1]},
                "actual": {
                    "best_target": result.best_target,
                    "best_value": result.best_value,
                },
                "pass": result.best_target == expected[0]
                and result.best_value == expected[1],
            }
        )
    (args.output_dir / "checks.json").write_text(
        json.dumps(checks, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(json.dumps(checks, ensure_ascii=False, indent=2))
    print(f"results written to {args.output_dir}")


if __name__ == "__main__":
    main()