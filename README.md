# 当代人工智能实验二：搜索算法

姓名：王亦昕  学号：10245000462

- 课程仓库：https://github.com/ArchyixWang/contemporary-artificial-intelligence
- 实验二分支：https://github.com/ArchyixWang/contemporary-artificial-intelligence/tree/experiment-2

本目录实现 A*、Minimax 与 Alpha-Beta 剪枝，并完成迷宫寻路、加权地形、博弈树和竞争宝藏四个题目。报告中的全部数字与图片均由 `python run_experiments.py` 生成。

## 目录

```text
searchlab/astar.py        A*、Dijkstra 基线、启发函数与搜索统计
searchlab/game_tree.py    TreeNode、Minimax、Alpha-Beta、随机树生成
searchlab/treasure.py     综合题的距离矩阵与博弈状态
searchlab/experiments.py  全部对照实验
searchlab/figures.py      报告图表
searchlab/api.py          与题目输入输出格式一致的四个接口
run_experiments.py        一键复现入口
tests/test_examples.py    题目样例与一致性测试
outputs/                  results.json、checks.json、四张图
王亦昕_10245000462_实验二报告.pdf
```

## 环境与运行

推荐 Python 3.10+：

```bash
python -m pip install -r requirements.txt
python run_experiments.py
python -m pytest -q
```

默认随机种子为 2026，结果写入 `outputs/`。复现时可用：

```bash
python run_experiments.py --seed 2026 --output-dir outputs
```

## 四个题目接口

```python
from searchlab.api import solve_maze, solve_weighted, solve_game_tree, solve_treasure

solve_maze(start, goal, grid)       # 返回 List[Tuple[int, int]]，无解返回 []
solve_weighted(start, goal, grid)   # 返回 int，无解返回 -1
solve_game_tree(root)               # 返回 MAX 玩家的最佳得分
solve_treasure(depth)               # 返回 {'best_target': ..., 'best_value': ...}
```

### 题目一

```python
grid = [
    ["S", ".", ".", "X", "."],
    [".", "X", ".", ".", "."],
    [".", "X", ".", "X", "."],
    [".", ".", ".", "X", "E"],
    ["X", "X", ".", ".", "."],
]
print(solve_maze((0, 0), (3, 4), grid))
# [(0, 0), (0, 1), (0, 2), (1, 2), (1, 3), (1, 4), (2, 4), (3, 4)]
```

### 题目二

```python
grid = [
    ["S", "1", "1", "8", "1"],
    ["1", "8", "3", "1", "1"],
    ["1", "8", "1", "8", "1"],
    ["1", "1", "1", "8", "1"],
    ["8", "8", "1", "1", "E"],
]
print(solve_weighted((0, 0), (4, 4), grid))  # 7
```

进入普通格子的代价等于格内数字；`S`、`A`、`B` 与宝藏格代价为 1，终点 `E` 的进入代价为 0。

### 题目三

```python
from searchlab.game_tree import sample_tree
print(solve_game_tree(sample_tree()))  # 5
```

### 题目四

```python
print(solve_treasure(2))  # {'best_target': 'T2', 'best_value': -1, ...}
print(solve_treasure(4))  # {'best_target': 'T3', 'best_value': 3, ...}
```

## 复现检查

`outputs/checks.json` 会校验题目四的两个给定预期输出；`tests/test_examples.py` 还覆盖：

- 迷宫与加权地形的给定路径/代价；
- 无解时分别返回 `[]` 与 `-1`；
- Alpha-Beta 与 Minimax 在随机树上结果一致；
- 综合题距离矩阵与 H=2/H=4 的结果；
- 综合题两种算法在 H=2、3、4 上结果一致。

## 实现要点

- A* 使用优先队列；同 `f` 值时优先较大的 `g`，减少在 f 平台上的无意义扩展。
- 单位代价题使用曼哈顿距离；加权题使用“曼哈顿距离 × 最小正进入代价”，保持可采纳性。
- 报告另设 `2×/4×/8×` 曼哈顿对照，用实验展示非可采纳启发式“更快但不再最优”的边界。
- 综合题状态记录双方位置、剩余宝藏、累计收益与当前玩家；每个动作先由 A* 求出移动代价，再进入 Minimax/Alpha-Beta。
- 子节点顺序支持自然序、逆序和按即时收益排序，用于比较剪枝开销。