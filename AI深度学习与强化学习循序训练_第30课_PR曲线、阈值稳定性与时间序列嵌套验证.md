# AI量化进阶训练｜第 30 课
## 主题：PR曲线、阈值稳定性与时间序列嵌套验证

目标： 不再把某个验证集上的“最佳阈值”当作真理；使用带 purging 的嵌套 walk-forward，估计阈值稳定性和样本外决策成本。

建议总时间：55–60 分钟

## 前课快速回忆｜4 分钟
1. 加权 BCE 为什么会改变 Sigmoid 输出的概率含义？ 改变权重会让模型更加倾向于去估计权重高的类别， 让权重高的类别概率变高
2. 若 $C_{FP}=1$、$C_{FN}=4$，校准概率对应的理论阈值是多少？  1/（1+ 4） = 0.2
3. 调整阈值和使用类别权重的根本区别是什么？调整阈值不改变模型， 后者会改变模型参数和潜在排序
4. 为什么召回率提高不代表 PR-AUC 一定提高？召回率只是对应一个阈值， PR-AUC衡量排序。
5. 为什么单个验证期的最佳阈值可能不稳定？样本噪声， 分布漂移，和阈值网格搜索都会导致不稳定。

# 2.1 PR曲线衡量什么？
对于阈值 $\tau$：
$$
\text{Precision}(\tau)
=
\frac{TP(\tau)}
{TP(\tau)+FP(\tau)}
$$
$$
\text{Recall}(\tau)
=
\frac{TP(\tau)}
{TP(\tau)+FN(\tau)}
$$
降低阈值通常会：
- 提高 Recall；
- 增加 FP；
- 降低 Precision。

PR 曲线展示不同阈值下 Precision 与 Recall 的权衡。

对于无预测能力的随机排序，PR 曲线的基准水平约为正例比例：
$$
\text{PR baseline}\approx P(Y=1)
$$
所以不同时间段的正例率变化时，PR-AUC也会受到影响，跨时期比较时必须同时报告事件发生率。

# 笔记： Precison 是选出上涨的里面有多少真的上涨。  召回率是真的上涨里面有多少被预测对了
# 模型如果没有预测能力，那么它挑出来的样本中，正例的比例平均和原始数据的正例比例差不多。
Precision 越高越好：预测为正例的样本中，真正例越多。

Recall 越高越好：实际正例中，找出来的越多。

PR-AUC 越大越好：整体表现通常越好。

![image.png](课程配图/第30课_单元4_插图1.png)
![image.png](课程配图/第30课_单元4_插图2.png)

# 2.2 为什么ROC-AUC可能显得过于乐观？
ROC 的假阳性率是：
$$
FPR=\frac{FP}{FP+TN}
$$
当负例极多时，即使产生不少 FP，分母 $FP+TN$ 仍然很大，FPR可能保持较低。

因此对于稀有事件：
- ROC-AUC主要反映全局排序；
- PR-AUC更关注正例识别质量；
- 最终决策仍需成本、收益和风险指标。

# FPR: 实际没上涨的股票中，有多少被误报为上涨？
# ROC-AUC 看正负例能否排对；PR-AUC 看找正例时够不够准。
## 横轴：FPR，假阳性率。实际负例中，有多少被误判为正例。
## 纵轴：TPR，真正例率，也叫 Recall。实际正例中，有多少被正确识别。
曲线越靠左上角，通常越好。

对角线代表随机排序的基准。

![image.png](课程配图/第30课_单元6_插图1.png)

# 2.3 最佳阈值本身是一个估计量
设验证数据为 $D$，阈值通过最小化成本得到：
$$
\hat\tau_D
=
\arg\min_{\tau}
\widehat R_D(\tau)
$$
其中：
$$
\widehat R_D(\tau)
=
\frac{
C_{FP}FP_D(\tau)+C_{FN}FN_D(\tau)
}{|D|}
$$
换一个验证时间段 $D'$，通常会得到不同的 $\hat\tau_{D'}$，原因包括：
- 有限样本噪声；
- 类别比例变化；
- 概率校准漂移；
- 市场状态变化；
- 对密集阈值网格的过拟合。
因此应观察阈值分布：
$$
\hat\tau_1,\hat\tau_2,\ldots,\hat\tau_K
$$
而不是只报告一个“最佳阈值”。

# $\widehat R_D(\tau)$是经验成本
# $FP$ 是指标名称，$FP_D(\tau)$ 是这个指标在特定数据集、特定阈值下的具体数值。
$C_{FP}$：一次假阳性（误报）的成本。

$C_{FN}$：一次假阴性（漏报）的成本。

$FP_D(\tau)$：使用阈值 $\tau$ 时，验证集上的误报数量。

$FN_D(\tau)$：使用阈值 $\tau$时，验证集上的漏报数量。

$|D|$：验证集的样本总数。
# 为什么密集阈值网格容易过拟合？
因为你尝试的阈值越多，就越容易找到一个恰好在当前验证集上表现特别好、但在新数据上不一定好的阈值。

# 2.4 稳健阈值目标
仅最小化平均成本可能选中一个方差很大的阈值。可以加入稳定性惩罚：
$$
J(\tau)
=
\frac{1}{K}
\sum_{k=1}^{K}R_k(\tau)
+
\lambda
\operatorname{Std}
\left(
R_1(\tau),\ldots,R_K(\tau)
\right)
$$
- 第一项：平均成本；
- 第二项：跨时间折的不稳定性；
- $\lambda$：对不稳定性的厌恶程度。
这不是唯一标准，但比“选某一折最低点”更接近真实研究。

# K 是时间折的数量，$R_k(τ)$ 是第 k 折的成本，λ 控制对不稳定性的惩罚力度。
# 惩罚方差不是因为波动本身一定不好，而是为了避免阈值过度依赖某几个特定的历史时间段。

# 4. Python实践：带Purging的嵌套Walk-forward｜28 分钟
本实验使用模拟收益率。目标不是获得高收益，而是实现无前视偏差的评估结构。

## 4.1 生成模拟收益率和重叠标签

```python
import numpy as np
import matplotlib.pyplot as plt

from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (
    average_precision_score,
    roc_auc_score,
    precision_recall_curve
)

rng = np.random.default_rng(42)

n = 3000
horizon = 5

latent = np.zeros(n)
returns = np.zeros(n)

for t in range(1, n):
    latent[t] = (
        0.97 * latent[t - 1]
        + rng.normal(0, 0.15)
    )

    returns[t] = (
        0.10 * returns[t - 1]
        + 0.0015 * latent[t - 1]
        + rng.normal(0, 0.008)
    )

X, y = [], []

for t in range(20, n - horizon):
    past = returns[t - 19:t + 1]

    X.append([
        returns[t],
        returns[t - 1],
        returns[t - 2],
        past.mean(),  ## 最近20期平均收益
        past.std(),  # 最近20期波动大小
        latent[t]   # 模拟当时可观察的状态指标
    ])

    future_return = returns[
        t + 1:t + horizon + 1
    ].sum()

    y.append(
        int(future_return > 0.015)
    )

X = np.asarray(X)
y = np.asarray(y)

print("X shape:", X.shape)
print("positive rate:", y.mean())
```

```text
X shape: (2975, 6)
positive rate: 0.20907563025210085
```

检查点：
- 标签使用未来5期收益；
- 相邻标签的未来窗口高度重叠；
- 后续所有切分必须保持时间顺序。

# 4.2 成本与阈值函数

```python
FP_COST = 1.0
FN_COST = 4.0

threshold_grid = np.linspace(
    0.05,
    0.80,
    151
)


def decision_cost(
    y_true,
    probability,
    threshold
):
    prediction = (
        probability >= threshold
    ).astype(int)

    fp = np.sum(
        (prediction == 1) & (y_true == 0)
    )

    fn = np.sum(
        (prediction == 0) & (y_true == 1)
    )

    return (
        FP_COST * fp
        + FN_COST * fn
    ) / len(y_true)
```

# 4.3 构造带Purging的内层切分
补全 purged_train_indices：

```python
def purged_train_indices(
    validation_start,
    horizon
):
    """
    标签 i 使用区间 [i+1, i+horizon]。

    验证标签从 validation_start 开始，
    删除与其未来窗口发生重叠的训练标签。
    """

    # TODO 1：
    # 训练样本应满足 i <= validation_start - horizon
    train_stop = (
        validation_start - horizon + 1
    )

    return np.arange(train_stop)


def make_inner_folds(   #假设[0, 1000)，也就是第 0～999 行。现在要在其中安排 3 次验证，每次用 150 行。
    outer_train_end,
    n_splits=3,
    validation_size=150,
    min_train_size=500
):
    first_validation_start = (  #先算第一组验证集从哪里开始
        outer_train_end
        - n_splits * validation_size
    )

    folds = []

    for k in range(n_splits):
        validation_start = (
            first_validation_start
            + k * validation_size
        )

        validation_end = (
            validation_start
            + validation_size
        )

        train_indices = purged_train_indices(
            validation_start,
            horizon
        )

        validation_indices = np.arange(
            validation_start,
            validation_end
        )

        if len(train_indices) < min_train_size:
            raise ValueError(
                "内层训练数据不足"
            )

        folds.append(
            (
                train_indices,
                validation_indices
            )
        )

    return folds
```

检查第一组边界：

```python
folds = make_inner_folds(
    outer_train_end=1300
)

for train_idx, val_idx in folds:
    print(
        "train:",
        train_idx[0],
        train_idx[-1],
        "validation:",
        val_idx[0],
        val_idx[-1],
        "gap:",
        val_idx[0] - train_idx[-1] - 1
    )
```

```text
train: 0 845 validation: 850 999 gap: 4
train: 0 995 validation: 1000 1149 gap: 4
train: 0 1145 validation: 1150 1299 gap: 4
```

预期：边界之间有 horizon - 1 个被 purge 的索引。

```python
def new_model():
    return make_pipeline(
        StandardScaler(),
        LogisticRegression(
            C=1.0,
            max_iter=1000
        )
    )


def select_threshold_nested(
    outer_train_end,
    stability_penalty=0.25  #对成本波动的惩罚力度，后面会用到。
):
    folds = make_inner_folds(  #，拿到三组训练和验证的行号：
        outer_train_end
    )

    fold_probabilities = []
    fold_targets = []

    for train_idx, val_idx in folds:
        model = new_model()

        # TODO 2：只使用内层训练数据拟合
        model.fit(
            X[train_idx],
            y[train_idx]
        )

        probability = model.predict_proba(
            X[val_idx]
        )[:, 1]    #取所有行的第 2 列，也就是类别 1 的概率。

        fold_probabilities.append(probability)
        fold_targets.append(y[val_idx])

    mean_costs = []
    std_costs = []

    for threshold in threshold_grid:  #当前阈值下，分别计算三组验证集的成本。
        costs = [
            decision_cost(
                target,
                probability,
                threshold
            )
            for target, probability in zip(
                fold_targets,
                fold_probabilities
            )
        ]

        mean_costs.append(np.mean(costs))
        std_costs.append(np.std(costs))

    mean_costs = np.asarray(mean_costs)
    std_costs = np.asarray(std_costs)

    # TODO 3：平均成本 + 稳定性惩罚
    robust_objective = (  #为每个阈值计算一个综合分数：
        mean_costs + stability_penalty * std_costs
    )

    best_index = np.argmin(
        robust_objective
    )

    # 同时记录每个内层折单独的最优阈值
    fold_best_thresholds = []

    for target, probability in zip(
        fold_targets,
        fold_probabilities
    ):
        costs = [
            decision_cost(
                target,
                probability,
                threshold
            )
            for threshold in threshold_grid
        ]

        fold_best_thresholds.append(
            threshold_grid[np.argmin(costs)]
        )

    return {
        "threshold": threshold_grid[best_index],
        "mean_cost": mean_costs[best_index],
        "cost_std": std_costs[best_index],
        "fold_thresholds": fold_best_thresholds,
        "last_targets": fold_targets[-1],
        "last_probabilities": fold_probabilities[-1]
    }
```

# 4.5 外层Walk-forward评估

```python
outer_test_starts = [
    1300,
    1650,
    2000,
    2350
]

outer_test_size = 250
outer_results = []

for test_start in outer_test_starts:
    test_end = test_start + outer_test_size

    # TODO 4：
    # purge外层测试边界前的重叠训练标签
    outer_train_idx = (purged_train_indices(
        test_start, horizon
    ))

    outer_test_idx = np.arange(
        test_start,
        test_end
    )

    selection = select_threshold_nested(
        outer_train_end=len(outer_train_idx)
    )

    chosen_threshold = selection["threshold"]

    final_model = new_model()
    final_model.fit(
        X[outer_train_idx],
        y[outer_train_idx]
    )

    test_probability = final_model.predict_proba(
        X[outer_test_idx]
    )[:, 1]

    result = {
        "test_start": test_start,
        "threshold": chosen_threshold,
        "inner_mean_cost": selection["mean_cost"],
        "inner_cost_std": selection["cost_std"],
        "test_cost": decision_cost(
            y[outer_test_idx],
            test_probability,
            chosen_threshold
        ),
        "roc_auc": roc_auc_score(
            y[outer_test_idx],
            test_probability
        ),
        "pr_auc": average_precision_score(
            y[outer_test_idx],
            test_probability
        ),
        "positive_rate": y[
            outer_test_idx
        ].mean()
    }

    outer_results.append(result)

for result in outer_results:
    print(result)
```

```text
{'test_start': 1300, 'threshold': np.float64(0.13), 'inner_mean_cost': np.float64(0.5533333333333333), 'inner_cost_std': np.float64(0.15501493356973586), 'test_cost': np.float64(0.772), 'roc_auc': 0.5542982456140352, 'pr_auc': 0.2944516165901525, 'positive_rate': np.float64(0.24)}
{'test_start': 1650, 'threshold': np.float64(0.125), 'inner_mean_cost': np.float64(0.7022222222222222), 'inner_cost_std': np.float64(0.05370242654930919), 'test_cost': np.float64(0.74), 'roc_auc': 0.6773020634487774, 'pr_auc': 0.4818116589874735, 'positive_rate': np.float64(0.228)}
{'test_start': 2000, 'threshold': np.float64(0.13), 'inner_mean_cost': np.float64(0.6488888888888888), 'inner_cost_std': np.float64(0.05820355934981687), 'test_cost': np.float64(0.716), 'roc_auc': 0.6109221466364324, 'pr_auc': 0.3260557514818996, 'positive_rate': np.float64(0.216)}
{'test_start': 2350, 'threshold': np.float64(0.165), 'inner_mean_cost': np.float64(0.5599999999999999), 'inner_cost_std': np.float64(0.06688851974796628), 'test_cost': np.float64(0.644), 'roc_auc': 0.598938223938224, 'pr_auc': 0.19629190188220969, 'positive_rate': np.float64(0.112)}
```

检查点：
- 每个外层折都有独立选择的阈值；
- 阈值只能由该测试期之前的数据决定；
- positive_rate、PR-AUC和最优阈值可能随时间变化。

# 4.6 查看阈值稳定性

```python
selected_thresholds = np.array([
    result["threshold"]
    for result in outer_results
])

test_costs = np.array([
    result["test_cost"]
    for result in outer_results
])

print(
    "threshold mean:",
    selected_thresholds.mean()
)

print(
    "threshold std:",
    selected_thresholds.std()
)

print(
    "test cost mean:",
    test_costs.mean()
)

print(
    "test cost std:",
    test_costs.std()
)
```

```text
threshold mean: 0.1375
threshold std: 0.016007810593582125
test cost mean: 0.718
test cost std: 0.047116875957558986
```

```python
plt.figure(figsize=(8, 4))

plt.plot(
    outer_test_starts,
    selected_thresholds,
    marker="o"
)

plt.axhline(
    FP_COST / (FP_COST + FN_COST),
    linestyle="--",
    color="black",
    label="theoretical threshold"
)

plt.xlabel("Outer test start")
plt.ylabel("Selected threshold")
plt.title("Threshold Stability Across Time")
plt.grid(alpha=0.3)
plt.legend()
plt.show()
```

![Notebook 输出图表](课程配图/第30课_单元27_输出1.png)

```text
<Figure size 800x400 with 1 Axes>
```

# 4.7 绘制一个真正样本外的PR曲线
使用最后一个外层折：

```python
last_test_start = outer_test_starts[-1]
last_test_idx = np.arange(
    last_test_start,
    last_test_start + outer_test_size
)

last_train_idx = purged_train_indices(
    last_test_start,
    horizon
)

last_model = new_model()
last_model.fit(
    X[last_train_idx],
    y[last_train_idx]
)

last_probability = last_model.predict_proba(
    X[last_test_idx]
)[:, 1]

precision, recall, thresholds = (
    precision_recall_curve(
        y[last_test_idx],
        last_probability
    )
)

plt.figure(figsize=(7, 5))
plt.plot(recall, precision)

plt.axhline(
    y[last_test_idx].mean(),
    linestyle="--",
    color="black",
    label="positive-rate baseline"
)

plt.xlabel("Recall")
plt.ylabel("Precision")
plt.title("Out-of-sample Precision–Recall Curve")
plt.grid(alpha=0.3)
plt.legend()
plt.show()
```

![Notebook 输出图表](课程配图/第30课_单元29_输出1.png)

```text
<Figure size 700x500 with 1 Axes>
```
