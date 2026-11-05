from __future__ import annotations

import random

from searchlab.api import solve_game_tree, solve_maze, solve_treasure, solve_weighted
from searchlab.astar import a_star
from searchlab.game_tree import alpha_beta, minimax, random_tree, sample_tree
from searchlab.treasure import TreasureGame

MAZE = [
    ["S", ".", ".", "X", "."],
    [".", "X", ".", ".", "."],
    [".", "X", ".", "X", "."],
    [".", ".", ".", "X", "E"],
    ["X", "X", ".", ".", "."],
]
WEIGHTED = [
    ["S", "1", "1", "8", "1"],
    ["1", "8", "3", "1", "1"],
    ["1", "8", "1", "8", "1"],
    ["1", "1", "1", "8", "1"],
    ["8", "8", "1", "1", "E"],
]


def test_maze_matches_handout() -> None:
    expected = [
        (0, 0),
        (0, 1),
        (0, 2),
        (1, 2),
        (1, 3),
        (1, 4),
        (2, 4),
        (3, 4),
    ]
    assert solve_maze((0, 0), (3, 4), MAZE) == expected


def test_maze_unreachable_returns_empty() -> None:
    grid = [["S", "X", "E"], [".", "X", "."], [".", "X", "."]]
    assert solve_maze((0, 0), (0, 2), grid) == []


def test_weighted_matches_handout() -> None:
    assert solve_weighted((0, 0), (4, 4), WEIGHTED) == 7
    result = a_star(WEIGHTED, (0, 0), (4, 4), mode="weighted")
    assert result.path == [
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


def test_weighted_unreachable_returns_minus_one() -> None:
    grid = [["S", "X", "E"], [".", "X", "."], [".", "X", "."]]
    assert solve_weighted((0, 0), (0, 2), grid) == -1


def test_game_tree_value() -> None:
    root = sample_tree()
    assert solve_game_tree(root) == 5
    assert minimax(root) == 5


def test_alpha_beta_matches_minimax_on_random_trees() -> None:
    rng = random.Random(42)
    for _ in range(30):
        root = random_tree(4, 3, rng, -20, 20)
        assert alpha_beta(root, True) == minimax(root, True)


def test_treasure_distance_matrix_and_depths() -> None:
    game = TreasureGame()
    labels = ("A", "B", "T1", "T2", "T3", "T4")
    matrix = game.distance_matrix(labels)
    expected = [
        [0, 12, 10, 4, 8, 8],
        [12, 0, 8, 8, 4, 10],
        [10, 8, 0, 6, 6, 12],
        [4, 8, 6, 0, 6, 6],
        [8, 4, 6, 6, 0, 6],
        [8, 10, 12, 6, 6, 0],
    ]
    assert matrix == expected

    h2 = solve_treasure(2)
    h4 = solve_treasure(4)
    assert (h2["best_target"], h2["best_value"]) == ("T2", -1)
    assert (h4["best_target"], h4["best_value"]) == ("T3", 3)


def test_treasure_alpha_beta_matches_minimax() -> None:
    game = TreasureGame()
    for depth in (2, 3, 4):
        left = game.solve(depth, algorithm="minimax")
        right = game.solve(depth, algorithm="alpha_beta")
        assert (left.best_target, left.best_value) == (
            right.best_target,
            right.best_value,
        )