# Q-learning 收敛性实验

本仓库以 Watkins 和 Dayan（1992）的 Q-learning 收敛定理为背景，在同一个随机 GridWorld 中做三组表格 Q-learning 实验。三个实验依次观察 Q 值能否接近参考最优值、探索策略怎样影响状态–动作覆盖，以及学习率怎样影响误差和后期波动。

## 实验导航

| 实验 | 研究问题 | 文档与图表 |
| --- | --- | --- |
| 一 · 基础收敛实验 | 学到的 Q 表与参考最优 Q 表的差距怎样变化？ | [设置与结果](./Q-learning-实验一/README.md) · [详解](./Q-learning-实验一/实验一详解.md) · [收敛曲线](./Q-learning-实验一/results/01_q_convergence.png) |
| 二 · 探索策略 | 固定、逐渐降低、提前关闭随机探索时，访问覆盖和估计误差有什么差异？ | [设置与结果](./Q-learning-实验二/README.md) · [详解](./Q-learning-实验二/实验二详解.md) · [探索与误差](./Q-learning-实验二/results/01_exploration_and_rmse.png) |
| 三 · 学习率 | 缓慢衰减、固定、较快衰减三种学习率怎样影响最终误差和后期波动？ | [设置与结果](./Q-learning-实验三/README.md) · [详解](./Q-learning-实验三/实验三详解.md) · [误差与波动](./Q-learning-实验三/results/02_final_error_and_fluctuation.png) |

## 共同环境与评估

三个实验沿用同一张 5×5 随机地图。每回合从固定起点出发，最多 200 步。选定动作后，有 80% 的概率按该方向移动，另外两个垂直方向各占 10%。到达终点奖励 +10，其余每步 −1。折扣因子为 0.9，初始 Q 表为 0。每种设置用随机种子 0–9 各训练 5000 回合。

参考 `Q*` 由价值迭代计算。Q 值 RMSE 比较整张表的 80 个状态–动作对与参考值的差距。实验二的固定探索组和实验三的缓慢衰减组都逐回合复现了实验一，可用作两组对照实验的共同基线。

## 主要结果

| 实验 | 观察结果 |
| --- | --- |
| 一 · 基础收敛 | 平均 Q 值 RMSE 从 **3.6247** 降至 **1.3706**，贪心动作最优率从 **25.0%** 升至 **88.0%**。 |
| 二 · 探索策略 | 固定探索、线性衰减、提前停止探索的最终平均 RMSE 分别为 **1.3706、1.7257、2.3440**。三组从固定起点出发的最终贪心策略到达概率都约为 100%。 |
| 三 · 学习率 | 缓慢衰减、固定、较快衰减的最终平均 RMSE 分别为 **1.3706、1.0512、2.9007**。固定学习率组在第 5000 回合平均误差最低，最后 1000 回合的 Q 值波动约为缓慢衰减组的 **2.2 倍**。 |

这些结果描述了这张地图和有限回合预算下的学习表现。论文的收敛定理讨论满足重复访问和学习率条件时，无限次更新的结果。

## 运行实验

三个实验共用一个 Conda 环境和依赖版本。使用 Python 3.11.15、NumPy 2.2.5、Matplotlib 3.10.9。从仓库根目录运行下面的命令创建环境，已有 `qlearning-exp1` 环境时可直接运行实验。

```powershell
conda env create -f "./Q-learning-实验一/environment.yml"
```

在仓库根目录按需要运行其中一条命令。

```powershell
conda run --no-capture-output -n qlearning-exp1 python -B "./Q-learning-实验一/experiment1.py"
conda run --no-capture-output -n qlearning-exp1 python -B "./Q-learning-实验二/experiment2.py"
conda run --no-capture-output -n qlearning-exp1 python -B "./Q-learning-实验三/experiment3.py"
```

每个实验的图表、逐回合数据、最终 Q 表和汇总指标都写入该实验目录的 `results`。

## 参考文献

Watkins, C. J. C. H., & Dayan, P. (1992). *Q-learning*. Machine Learning, 8, 279–292.
