"""Minimax and alpha-beta pruning over an explicit game tree."""

from __future__ import annotations

import math
import random
from dataclasses import dataclass, field
from typing import Iterable


@dataclass
class TreeNode:
    """Node used by Problem 3.

    Internal nodes have ``children``; leaves carry ``value``.  ``label`` is only
    for readable experiment output, not for the algorithm.
    """

    value: float | None = None
    children: list["TreeNode"] = field(default_factory=list)
    label: str = ""

    @property
    def is_leaf(self) -> bool:
        return not self.children


@dataclass
class TreeStats:
    visited: int = 0
    internal: int = 0
    leaves: int = 0
    cutoffs: int = 0

    def as_dict(self) -> dict[str, int]:
        return {
            "visited": self.visited,
            "internal": self.internal,
            "leaves": self.leaves,
            "cutoffs": self.cutoffs,
        }


def _leaf_value(node: TreeNode) -> float:
    if node.value is None:
        raise ValueError("leaf node has no value")
    return float(node.value)


def minimax(
    node: TreeNode,
    is_maximizing: bool = True,
    stats: TreeStats | None = None,
) -> float:
    """Plain minimax; every node is visited exactly once per occurrence."""

    if stats is None:
        stats = TreeStats()
    stats.visited += 1

    if node.is_leaf:
        stats.leaves += 1
        return _leaf_value(node)

    stats.internal += 1
    values = [
        minimax(child, not is_maximizing, stats) for child in node.children
    ]
    return max(values) if is_maximizing else min(values)


def _ordered_children(
    node: TreeNode,
    is_maximizing: bool,
    order: str,
) -> list[TreeNode]:
    children = list(node.children)
    if order == "natural":
        return children
    if order == "reversed":
        return list(reversed(children))
    if order == "oracle":
        # Full minimax values are used only as an ordering key; their cost is
        # not charged to alpha-beta.  This is an upper bound on ordering gains.
        keyed = [
            (minimax(child, not is_maximizing), child) for child in children
        ]
        keyed.sort(key=lambda item: item[0], reverse=is_maximizing)
        return [child for _, child in keyed]
    if order == "shallow":
        def shallow(child: TreeNode) -> float:
            if child.is_leaf:
                return _leaf_value(child)
            values = [
                _leaf_value(grandchild)
                for grandchild in child.children
                if grandchild.is_leaf
            ]
            if not values:
                return 0.0
            return max(values) if not is_maximizing else min(values)

        return sorted(children, key=shallow, reverse=is_maximizing)
    raise ValueError(f"unknown child order: {order}")


def alpha_beta(
    node: TreeNode,
    is_maximizing: bool = True,
    alpha: float = -math.inf,
    beta: float = math.inf,
    stats: TreeStats | None = None,
    order: str = "natural",
) -> float:
    """Alpha-beta pruning with configurable sibling ordering.

    A cutoff is counted when a node can stop examining its remaining children
    because ``alpha >= beta``.
    """

    if stats is None:
        stats = TreeStats()
    stats.visited += 1

    if node.is_leaf:
        stats.leaves += 1
        return _leaf_value(node)

    stats.internal += 1
    children = _ordered_children(node, is_maximizing, order)

    if is_maximizing:
        value = -math.inf
        for index, child in enumerate(children):
            value = max(
                value,
                alpha_beta(child, False, alpha, beta, stats, order),
            )
            alpha = max(alpha, value)
            if alpha >= beta:
                if index < len(children) - 1:
                    stats.cutoffs += 1
                break
        return value

    value = math.inf
    for index, child in enumerate(children):
        value = min(
            value,
            alpha_beta(child, True, alpha, beta, stats, order),
        )
        beta = min(beta, value)
        if alpha >= beta:
            if index < len(children) - 1:
                stats.cutoffs += 1
            break
    return value


def sample_tree() -> TreeNode:
    """The exact tree from the handout (max2 is shared by min1 and min2)."""

    leaf1 = TreeNode(value=3, label="3")
    leaf2 = TreeNode(value=5, label="5")
    leaf3 = TreeNode(value=6, label="6")
    leaf4 = TreeNode(value=9, label="9")
    leaf5 = TreeNode(value=1, label="1")
    leaf6 = TreeNode(value=2, label="2")

    max1 = TreeNode(children=[leaf1, leaf2], label="MAX1")
    max2 = TreeNode(children=[leaf3, leaf4], label="MAX2")
    max3 = TreeNode(children=[leaf5, leaf6], label="MAX3")
    min1 = TreeNode(children=[max1, max2], label="MIN1")
    min2 = TreeNode(children=[max2, max3], label="MIN2")
    return TreeNode(children=[min1, min2], label="ROOT")


def random_tree(
    depth: int,
    branching: int,
    rng: random.Random,
    low: int = 0,
    high: int = 100,
) -> TreeNode:
    """Balanced random tree; ``depth`` counts edges below the root."""

    if depth <= 0:
        return TreeNode(value=rng.randint(low, high))
    return TreeNode(
        children=[random_tree(depth - 1, branching, rng, low, high) for _ in range(branching)]
    )


def count_nodes(node: TreeNode) -> int:
    return 1 + sum(count_nodes(child) for child in node.children)


def leaf_values(node: TreeNode) -> list[float]:
    if node.is_leaf:
        return [_leaf_value(node)]
    result: list[float] = []
    for child in node.children:
        result.extend(leaf_values(child))
    return result


def path_to_leaves(node: TreeNode) -> list[list[TreeNode]]:
    """All root-to-leaf paths, useful for exhaustive small-case checks."""

    if node.is_leaf:
        return [[node]]
    result: list[list[TreeNode]] = []
    for child in node.children:
        for suffix in path_to_leaves(child):
            result.append([node, *suffix])
    return result


def evaluate_orders(
    root: TreeNode,
    orders: Iterable[str] = ("natural", "reversed", "oracle"),
) -> dict[str, dict[str, float | int]]:
    result: dict[str, dict[str, float | int]] = {}
    baseline_stats = TreeStats()
    baseline = minimax(root, True, baseline_stats)
    result["minimax"] = {
        "value": baseline,
        **baseline_stats.as_dict(),
    }
    for order in orders:
        stats = TreeStats()
        value = alpha_beta(root, True, stats=stats, order=order)
        result[f"alpha_beta_{order}"] = {
            "value": value,
            **stats.as_dict(),
        }
    return result