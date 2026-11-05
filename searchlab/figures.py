"""Figures used by the report."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import ListedColormap
from matplotlib.patches import Rectangle

NAVY = "#17324d"
BLUE = "#3d6b99"
ORANGE = "#d97706"
TEAL = "#2a9d8f"
GRAY = "#7d8590"
LIGHT = "#e8edf2"

plt.rcParams.update(
    {
        "font.sans-serif": ["SimHei", "Microsoft YaHei", "DejaVu Sans"],
        "axes.unicode_minus": False,
        "font.size": 8,
        "axes.titlesize": 9,
        "axes.labelsize": 8,
        "xtick.labelsize": 7,
        "ytick.labelsize": 7,
        "legend.fontsize": 7,
        "axes.edgecolor": "#555555",
        "axes.linewidth": 0.6,
        "figure.dpi": 160,
    }
)


def _save(fig: plt.Figure, path: Path) -> None:
    fig.savefig(path, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def _draw_maze(
    ax: plt.Axes,
    grid: list[list[Any]],
    result: dict[str, Any],
    title: str,
) -> None:
    rows, cols = len(grid), len(grid[0])
    terrain = np.array(
        [[1 if str(value).upper() == "X" else 0 for value in row] for row in grid]
    )
    ax.imshow(
        terrain,
        cmap=ListedColormap(["#faf8f2", "#3b3b3b"]),
        vmin=0,
        vmax=1,
        interpolation="nearest",
    )

    order = result["expansion_order"]
    if order:
        ys = [point[0] for point in order]
        xs = [point[1] for point in order]
        ax.scatter(
            xs,
            ys,
            c=range(len(order)),
            cmap="Blues",
            vmin=-1,
            vmax=max(3, len(order)),
            s=150,
            marker="s",
            edgecolors="white",
            linewidths=0.4,
            zorder=2,
        )

    path = result["path"]
    ax.plot(
        [point[1] for point in path],
        [point[0] for point in path],
        color=ORANGE,
        linewidth=1.6,
        marker="o",
        markersize=3,
        zorder=3,
    )

    for r, row in enumerate(grid):
        for c, value in enumerate(row):
            symbol = str(value).upper()
            if symbol == "X":
                continue
            if symbol in {"S", "E"}:
                ax.text(
                    c,
                    r,
                    symbol,
                    ha="center",
                    va="center",
                    fontsize=7,
                    fontweight="bold",
                    color=NAVY,
                    zorder=6,
                    bbox=dict(boxstyle="round,pad=0.12", facecolor="white", edgecolor="none", alpha=0.82),
                )

    ax.set_xticks(range(cols))
    ax.set_yticks(range(rows))
    ax.set_xticklabels(range(cols))
    ax.set_yticklabels(range(rows))
    ax.set_xticks(np.arange(-0.5, cols, 1), minor=True)
    ax.set_yticks(np.arange(-0.5, rows, 1), minor=True)
    ax.grid(which="minor", color="#b9b4a8", linewidth=0.4)
    ax.tick_params(which="both", length=0)
    ax.set_title(title, pad=4)
    for spine in ax.spines.values():
        spine.set_visible(False)


def figure_maze(data: dict[str, Any], output: Path) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 3.05))
    baseline = data["maze"]["given"]["baseline"]
    guided = data["maze"]["given"]["manhattan"]
    _draw_maze(
        axes[0],
        data["_maze_grid"],
        baseline,
        f"(a) h=0：扩展 {baseline['expanded']} 个节点",
    )
    _draw_maze(
        axes[1],
        data["_maze_grid"],
        guided,
        f"(b) 曼哈顿 h：扩展 {guided['expanded']} 个节点",
    )
    fig.text(
        0.5,
        -0.015,
        "方块颜色越深表示越晚扩展；橙色为最优路径（代价 7）",
        ha="center",
        fontsize=7,
        color="#444444",
    )
    fig.tight_layout(w_pad=2.0)
    _save(fig, output)


def figure_weighted(data: dict[str, Any], output: Path) -> None:
    grid = data["_weighted_grid"]
    path = data["_weighted_path"]
    accumulation = data["weighted"]["accumulation"]
    fig, axes = plt.subplots(
        1, 2, figsize=(7.2, 3.05), gridspec_kw={"width_ratios": [1.05, 1.2]}
    )

    ax = axes[0]
    numeric = []
    for row in grid:
        values = []
        for value in row:
            symbol = str(value).upper()
            if symbol == "X":
                values.append(np.nan)
            elif symbol.isdigit():
                values.append(int(symbol))
            else:
                values.append(1)
        numeric.append(values)
    array = np.array(numeric, dtype=float)
    cmap = plt.get_cmap("YlOrBr").copy()
    cmap.set_bad("#3b3b3b")
    image = ax.imshow(array, cmap=cmap, vmin=1, vmax=9, interpolation="nearest")
    for r, row in enumerate(grid):
        for c, value in enumerate(row):
            symbol = str(value).upper()
            if symbol == "X":
                continue
            ax.text(
                c,
                r,
                symbol,
                ha="center",
                va="center",
                fontsize=6.5,
                color=NAVY if symbol in {"S", "E"} else "#3a2a14",
                fontweight="bold" if symbol in {"S", "E"} else "normal",
                bbox=dict(boxstyle="round,pad=0.12", facecolor="white", edgecolor="none", alpha=0.78) if symbol in {"S", "E"} else None,
                zorder=5,
            )
    ax.plot(
        [p[1] for p in path],
        [p[0] for p in path],
        color=NAVY,
        linewidth=1.5,
        marker="o",
        markersize=3,
        zorder=3,
    )
    for row in accumulation:
        r, c = row["cell"]
        ax.text(
            c + 0.28,
            r - 0.28,
            f"{row['cumulative']:.0f}",
            fontsize=6,
            color=NAVY,
            fontweight="bold",
            zorder=4,
        )
    ax.set_xticks(range(len(grid[0])))
    ax.set_yticks(range(len(grid)))
    ax.set_xticks(np.arange(-0.5, len(grid[0]), 1), minor=True)
    ax.set_yticks(np.arange(-0.5, len(grid), 1), minor=True)
    ax.grid(which="minor", color="#ffffff", linewidth=0.5)
    ax.tick_params(which="both", length=0)
    ax.set_title("(a) 最优路径与累计代价", pad=4)
    for spine in ax.spines.values():
        spine.set_visible(False)

    ax = axes[1]
    names = ["h=0", "曼哈顿", "2×曼", "4×曼", "8×曼"]
    expanded = [
        data["weighted"]["given"][key]["expanded"]
        for key in ("zero", "manhattan", "scaled_2", "scaled_4", "scaled_8")
    ]
    costs = [
        data["weighted"]["given"][key]["cost"]
        for key in ("zero", "manhattan", "scaled_2", "scaled_4", "scaled_8")
    ]
    colors = [NAVY, NAVY, ORANGE, ORANGE, ORANGE]
    bars = ax.bar(names, expanded, color=colors, width=0.62)
    for bar, cost in zip(bars, costs):
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height() + 0.35,
            f"代价 {cost:g}",
            ha="center",
            va="bottom",
            fontsize=6.5,
            color="#333333",
        )
    ax.set_ylim(0, max(expanded) * 1.25)
    ax.set_ylabel("扩展节点数")
    ax.set_title("(b) 启发函数强度与最优性", pad=4)
    ax.grid(axis="y", color="#d9dde3", linewidth=0.5)
    ax.set_axisbelow(True)
    for spine in ("top", "right"):
        ax.spines[spine].set_visible(False)

    fig.tight_layout(w_pad=2.0)
    _save(fig, output)


def figure_game_tree(data: dict[str, Any], output: Path) -> None:
    depth = data["game_tree"]["depth"]
    branch = data["game_tree"]["branching"]
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 2.95))

    ax = axes[0]
    x = [row["depth"] for row in depth]
    ax.plot(
        x,
        [row["minimax"] for row in depth],
        color=GRAY,
        linestyle="--",
        marker="s",
        markersize=3,
        label="Minimax",
    )
    ax.plot(
        x,
        [row["alpha_beta_natural"] for row in depth],
        color=NAVY,
        marker="o",
        markersize=3,
        label="α-β（自然序）",
    )
    ax.plot(
        x,
        [row["alpha_beta_oracle"] for row in depth],
        color=ORANGE,
        marker="^",
        markersize=3,
        label="α-β（最优序上界）",
    )
    ax.set_yscale("log")
    ax.set_xlabel("树深度")
    ax.set_xticks(x)
    ax.set_ylabel("平均访问节点数（对数）")
    ax.set_title("(a) 分支数 3：深度的影响", pad=4)
    ax.grid(color="#e0e3e8", linewidth=0.5)
    ax.legend(frameon=False, loc="upper left")

    ax = axes[1]
    x = np.arange(len(branch))
    width = 0.36
    ax.bar(
        x - width / 2,
        [row["alpha_beta_natural"] for row in branch],
        width,
        color=NAVY,
        label="自然序",
    )
    ax.bar(
        x + width / 2,
        [row["alpha_beta_oracle"] for row in branch],
        width,
        color=ORANGE,
        label="最优序上界",
    )
    ax.set_xticks(x)
    ax.set_xticklabels([row["branching"] for row in branch])
    ax.set_xlabel("分支数（深度 5）")
    ax.set_ylabel("平均访问节点数")
    ax.set_title("(b) 分支数的影响", pad=4)
    ax.grid(axis="y", color="#e0e3e8", linewidth=0.5)
    ax.set_axisbelow(True)
    ax.legend(frameon=False)
    for spine in ("top", "right"):
        ax.spines[spine].set_visible(False)

    fig.tight_layout(w_pad=2.0)
    _save(fig, output)


def figure_treasure(data: dict[str, Any], output: Path) -> None:
    labels = data["treasure"]["distance_matrix"]["labels"]
    matrix = np.array(data["treasure"]["distance_matrix"]["matrix"])
    depth_rows = data["treasure"]["depths"]
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 2.72))

    ax = axes[0]
    image = ax.imshow(matrix, cmap="Blues", vmin=0, vmax=matrix.max())
    for i in range(len(labels)):
        for j in range(len(labels)):
            value = matrix[i, j]
            ax.text(
                j,
                i,
                f"{value:g}",
                ha="center",
                va="center",
                fontsize=6.5,
                color="white" if value > matrix.max() * 0.55 else "#17324d",
            )
    ax.set_xticks(range(len(labels)))
    ax.set_yticks(range(len(labels)))
    ax.set_xticklabels(labels)
    ax.set_yticklabels(labels)
    ax.set_title("(a) A* 最小移动代价矩阵", pad=4)
    for spine in ax.spines.values():
        spine.set_visible(False)

    ax = axes[1]
    treasures = ["T1", "T2", "T3", "T4"]
    depths = [1, 2, 3, 4]
    width = 0.2
    palette = ["#a8c0d8", BLUE, TEAL, ORANGE]
    for offset, (depth, color) in enumerate(zip(depths, palette)):
        row = next(
            item
            for item in depth_rows
            if item["depth"] == depth and item["algorithm"] == "minimax"
        )
        values = [row["move_values"][treasure] for treasure in treasures]
        positions = np.arange(len(treasures)) + (offset - 1.5) * width
        ax.bar(positions, values, width=width, color=color, label=f"H={depth}")
    ax.axhline(0, color="#333333", linewidth=0.7)
    ax.set_xticks(np.arange(len(treasures)))
    ax.set_xticklabels(treasures)
    ax.set_ylabel("首步后的最优 U")
    ax.set_title("(b) 不同深度的首步估值", pad=4)
    ax.grid(axis="y", color="#e0e3e8", linewidth=0.5)
    ax.set_axisbelow(True)
    ax.legend(frameon=False, ncol=2, loc="upper right")
    for spine in ("top", "right"):
        ax.spines[spine].set_visible(False)

    fig.tight_layout(w_pad=2.0)
    _save(fig, output)


def make_all_figures(
    data: dict[str, Any],
    maze_grid: list[list[Any]],
    weighted_grid: list[list[Any]],
    weighted_path: list[tuple[int, int]],
    output_dir: Path,
) -> dict[str, Path]:
    output_dir.mkdir(parents=True, exist_ok=True)
    enriched = {
        **data,
        "_maze_grid": maze_grid,
        "_weighted_grid": weighted_grid,
        "_weighted_path": weighted_path,
    }
    paths = {
        "maze": output_dir / "fig1_maze.png",
        "weighted": output_dir / "fig2_weighted.png",
        "game_tree": output_dir / "fig3_alphabeta.png",
        "treasure": output_dir / "fig4_treasure.png",
    }
    figure_maze(enriched, paths["maze"])
    figure_weighted(enriched, paths["weighted"])
    figure_game_tree(enriched, paths["game_tree"])
    figure_treasure(enriched, paths["treasure"])
    return paths