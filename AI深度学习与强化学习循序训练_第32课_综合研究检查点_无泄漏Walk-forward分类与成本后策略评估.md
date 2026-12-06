# AI量化进阶训练｜第 32 课·综合研究检查点
主题：无泄漏Walk-forward分类与成本后策略评估

目标： 串联第28–31课，完成“训练→校准→阈值选择→成本后外层测试”的完整流水线，并与两个有偏基准对照。

建议总时间：55–60分钟

 前课快速回忆｜4分钟
1. 如何判断特征在决策时刻是否可用？ 看是否有使用未来决策点之后用到的数据。没有用到就可以用
2. 哪些预处理步骤必须只在训练窗口拟合？所有要计算的统计量（标准化，缺失值填充， PC， 特征选择，校准）都只能在训练窗口拟合。
3. 未来 $h$ 期标签为什么需要purging？避免边界附近用到了未来收益的数据
4. 为什么概率校准和阈值选择应使用不同数据？否则同一数据同时参与概率拟合和决策选择。
5. AUC突然达到0.98时，为什么应先审计数据？一般达不到，可能是看到了未来数据才这么好， 大概率是测试集污染

# 2. 核心研究协议｜12分钟
## 2.1 本课的数据角色
每个外层折严格按时间划分：
$$
\text{训练}
<
\text{校准}
<
\text{阈值选择}
<
\text{外层测试}
$$
其中：
- 训练集：拟合标准化参数和分类模型；
- 校准集：拟合温度 $T$；
- 阈值集：选择交易阈值；
- 外层测试集：评价整个研究流程；
- 相邻数据块之间：设置 $h-1$ 个purge样本。

## 2.2 信号与收益对齐
模型使用时刻 $t$ 的信息产生仓位 $w_t$，仓位作用于下一期收益：
$$
r^{gross}_{t+1}=w_t r_{t+1}
$$
加入单边交易成本率 $c$：
$$
r^{net}_{t+1}
=
w_t r_{t+1}
-
c|w_t-w_{t-1}|
$$
从空仓变为多头，换手为1；从多头反转为空头，换手为2。

概率转换为仓位：
$$
w_t=
\begin{cases}
1,&p_t\ge\tau\\
0,&1-\tau<p_t<\tau\\
-1,&p_t\le1-\tau
\end{cases}
$$
其中 $\tau>0.5$，中间部分是空仓区间。

# 2.3 为什么标签和策略收益可以不同？
本课标签为未来5日累计收益是否为正：
$$
y_t=
\mathbb 1
\left(
\sum_{j=1}^{5}r_{t+j}>0
\right)
$$
但策略每天更新仓位，并计算下一日实际收益。

这表示：
- 模型学习中期方向；
- 策略根据中期信号每日调整仓位；
- 每日策略收益没有重复计算；
- 由于标签重叠，模型数据切分仍需purging。

# 2.4 阈值目标
只在阈值集最大化风险调整后的成本后效用：
$$
J(\tau)
=
252\bar r_{\text{net}}
-
\frac{\lambda}{2}
\left(
\sqrt{252}\sigma_{\text{net}}
\right)^2
$$
它相当于：
$$
J(\tau)
=
\text{年化收益代理}
-
\frac{\lambda}{2}
\text{年化方差}
$$
注意：这只是研究目标，不是收益承诺。阈值集较短时，$J(\tau)$仍可能过拟合。


# 3. 挑战思考题｜5分钟
1. 为什么不能在测试期重新选择最佳阈值？那就是直接用测试集选参数了，不行
2. 如果校准集与阈值集的5日标签发生重叠，会产生什么问题？校准参数间接利用了阈值期标签中的部分相同未来收益。

3. 只报告成本前Sharpe会忽略什么？  cost（手续费， 换手， 买卖差价，滑点）
4. 为什么“直接使用下一日收益作为特征”的模型即使按时间切分，仍然泄漏？ 直接看答案了
5. 如果测试期最优阈值与历史选择阈值相差很大，可能有哪些原因？ 数据有系统性变化，


# 4. Python综合实践｜30分钟
本实验全部使用模拟数据。
## 4.1 生成数据

```python
import numpy as np
import pandas as pd

from scipy.optimize import minimize_scalar
from scipy.special import expit

from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

rng = np.random.default_rng(42)

n = 3600
horizon = 5

latent = np.zeros(n)
returns = np.zeros(n)

for t in range(1, n):
    latent[t] = (
        0.975 * latent[t - 1]
        + rng.normal(0, 0.12)
    )

    returns[t] = (
        0.12 * returns[t - 1]
        + 0.0016 * latent[t - 1]
        + rng.normal(0, 0.008)
    )

X_valid = []
X_leaky = []
y = []
next_returns = []

for t in range(20, n - horizon):
    history = returns[t - 19:t + 1]

    valid_features = [
        returns[t],
        returns[t - 1],
        returns[t - 2],
        history.mean(),
        history.std(),
        latent[t] + rng.normal(0, 0.10)
    ]

    future_5d = returns[  #算未来 5 天累计收益、下一天收益
        t + 1:t + horizon + 1
    ].sum()

    next_return = returns[t + 1]

    X_valid.append(valid_features)

    # 故意错误：把下一日收益放进特征
    X_leaky.append(
        valid_features + [next_return]
    )

    y.append(int(future_5d > 0))
    next_returns.append(next_return)

X_valid = np.asarray(X_valid)
X_leaky = np.asarray(X_leaky)
y = np.asarray(y)
next_returns = np.asarray(next_returns)

print("samples:", len(y))
print("positive rate:", y.mean())
```

```text
samples: 3575
positive rate: 0.49538461538461537
```

# 4.2 构造带Purging的数据块

```python
def make_outer_blocks(
    test_start,
    horizon,
    calibration_size=200,
    threshold_size=200,
    test_size=250
):
    gap = horizon - 1

    threshold_end = test_start - gap
    threshold_start = (
        threshold_end - threshold_size
    )

    calibration_end = (
        threshold_start - gap
    )
    calibration_start = (
        calibration_end - calibration_size
    )

    train_end = (
        calibration_start - gap
    )

    blocks = {
        "train": np.arange(0, train_end),
        "calibration": np.arange(
            calibration_start,
            calibration_end
        ),
        "threshold": np.arange(
            threshold_start,
            threshold_end
        ),
        "test": np.arange(
            test_start,
            test_start + test_size
        )
    }

    return blocks
```

验证区间：

```python
blocks = make_outer_blocks(
    test_start=1900,
    horizon=horizon
)

for name, indices in blocks.items():
    print(
        name,
        indices[0],
        indices[-1],
        len(indices)
    )
```

```text
train 0 1487 1488
calibration 1492 1691 200
threshold 1696 1895 200
test 1900 2149 250
```

# 4.3 模型与温度校准

$$
\mathcal L = -\frac{1}{N}\sum_{i=1}^N \Big[ y_i \log(p_i) + (1-y_i)\log(1-p_i) \Big]
$$

$$
\boldsymbol{\text{expit}(z)=\sigma(z)=\frac{1}{1+e^{-z}}}
$$

```python
def new_model():
    return make_pipeline(
        StandardScaler(),
        LogisticRegression(
            C=1.0,
            max_iter=1000
        )
    )


def binary_log_loss(y_true, probability):
    probability = np.clip(
        probability,
        1e-8,
        1 - 1e-8
    )

    return -np.mean(
        y_true * np.log(probability)
        + (1 - y_true)
        * np.log(1 - probability)
    )


def fit_temperature(logits, targets):
    def objective(log_temperature):
        temperature = np.exp(    #先让T大于0
            log_temperature
        )

        probability = expit(
            logits / temperature
        )

        return binary_log_loss(
            targets,
            probability
        )

    result = minimize_scalar(  #【-3 到 3】这个范围里面，找到一个数字 x，让 objective (x) 的输出尽可能小。
        objective,
        bounds=(-3, 3),
        method="bounded"
    )

    return np.exp(result.x) #是优化结果对象 `result` 上的一个属性，代表**"找到的最优参数值"（自变量取值）**。


def calibrated_probability(
    model,
    features,
    temperature
):
    logits = model.decision_function(  # 逻辑回归的原始线性输出（未过sigmoid）
        features
    )

    return expit(
        logits / temperature
    )
```

# 4.4 成本后策略指标
补全仓位与成本：

```python
def probability_to_position(
    probability,
    upper_threshold
):
    lower_threshold = (
        1 - upper_threshold
    )

    # TODO 1：
    # 高于上阈值做多，低于下阈值做空
    position = np.where(
        probability >= upper_threshold, 1.0, 
        np.where(
            probability <= lower_threshold, -1.0,
            0.0
        )
    )

    return position


def strategy_returns(
    probability,
    realized_next_returns,
    threshold,
    cost_rate=0.0005
):
    position = probability_to_position(
        probability,
        threshold
    )

    turnover = np.abs(
        np.diff(
            np.r_[0, position]
        )
    )

    gross_return = (
        position * realized_next_returns
    )

    # TODO 2：扣除换手成本
    net_return = (gross_return - cost_rate * turnover)

    return position, turnover, net_return
```

# 指标函数：

```python
def evaluate_strategy(
    probability,
    realized_next_returns,
    threshold,
    cost_rate=0.0005
):
    position, turnover, net_return = (
        strategy_returns(
            probability,
            realized_next_returns,
            threshold,
            cost_rate
        )
    )

    annual_return = (
        252 * net_return.mean()
    )

    annual_volatility = (
        np.sqrt(252)
        * net_return.std(ddof=1)
    )

    sharpe = (
        annual_return
        / annual_volatility
        if annual_volatility > 0
        else np.nan
    )

    wealth = np.r_[
        1.0,
        np.cumprod(1 + net_return)
    ]

    running_peak = np.maximum.accumulate(
        wealth
    )

    drawdown = (
        wealth / running_peak - 1
    )

    return {
        "threshold": threshold,
        "annual_return": annual_return,
        "annual_volatility": annual_volatility,
        "sharpe": sharpe,
        "cumulative_return": wealth[-1] - 1,
        "max_drawdown": drawdown.min(),
        "turnover": turnover.sum(),
        "coverage": np.mean(position != 0)
    }
```

# 4.5 只在阈值集选择阈值

```python
threshold_grid = np.linspace(
    0.52,
    0.75,
    24
)


def threshold_utility(
    probability,
    realized_returns,
    threshold,
    cost_rate=0.0005,
    risk_aversion=0.5
):
    _, _, net_return = strategy_returns(
        probability,
        realized_returns,
        threshold,
        cost_rate
    )

    annual_mean = (
        252 * net_return.mean()
    )

    annual_variance = (
        252 * net_return.var(ddof=1)
    )

    return (
        annual_mean
        - 0.5 * risk_aversion
        * annual_variance
    )


def select_threshold(
    probability,
    realized_returns,
    cost_rate=0.0005
):
    utilities = [
        threshold_utility(
            probability,
            realized_returns,
            threshold,
            cost_rate
        )
        for threshold in threshold_grid
    ]

    # TODO 3：选择效用最高的阈值
    best_index = int(
        np.argmax(utilities)
    )

    return (
        threshold_grid[best_index],
        np.asarray(utilities)
    )
```

# 4.6 正确的单个外层流程

```python
def run_correct_fold(
    features,
    test_start,
    cost_rate=0.0005
):
    blocks = make_outer_blocks(
        test_start=test_start,
        horizon=horizon
    )

    train_idx = blocks["train"]
    calibration_idx = blocks["calibration"]
    threshold_idx = blocks["threshold"]
    test_idx = blocks["test"]

    model = new_model()

    # TODO 4：只使用训练块拟合
    model.fit(
        features[train_idx], y[train_idx]
    )

    calibration_logits = (
        model.decision_function(
            features[calibration_idx]
        )
    )

    temperature = fit_temperature(
        calibration_logits,
        y[calibration_idx]
    )

    threshold_probability = (
        calibrated_probability(
            model,
            features[threshold_idx],
            temperature
        )
    )

    chosen_threshold, _ = select_threshold(
        threshold_probability,
        next_returns[threshold_idx],
        cost_rate
    )

    test_probability = (
        calibrated_probability(
            model,
            features[test_idx],
            temperature
        )
    )

    metrics = evaluate_strategy(
        test_probability,
        next_returns[test_idx],
        chosen_threshold,
        cost_rate
    )

    metrics.update({
        "temperature": temperature,
        "test_start": test_start
    })

    return metrics, {
        "model": model,
        "blocks": blocks,
        "test_probability": test_probability
    }
```

# 4.7 对照两个有偏基准
偏差一：在测试集上调阈值

```python
def evaluate_test_tuned(
    fold_objects,
    cost_rate=0.0005
):
    blocks = fold_objects["blocks"]
    test_idx = blocks["test"]

    test_probability = (
        fold_objects["test_probability"]
    )

    # 错误：直接用测试收益选择阈值
    best_threshold, _ = select_threshold(
        test_probability,
        next_returns[test_idx],
        cost_rate
    )

    return evaluate_strategy(
        test_probability,
        next_returns[test_idx],
        best_threshold,
        cost_rate
    )
```

# 偏差二：加入下一日收益特征
X_leaky的最后一列是测试时不可能知道的下一日收益。

```python
outer_test_starts = [
    1900,
    2300,
    2700,
    3100
]

all_results = []

for test_start in outer_test_starts:
    correct, objects = run_correct_fold(  #1. 用无泄露特征 `X_valid` 跑 `run_correct_fold`，得到合规策略指标（正常、无未来信息）
        X_valid,
        test_start
    )

    test_tuned = evaluate_test_tuned(  #对照坏版本）在 test 集上直接调参，属于在测试集优化，指标虚高
        objects
    )

    leaky, _ = run_correct_fold(   #用带未来泄露的特征 `X_leaky` 跑同样流程，上帝视角，夏普通常会虚高
        X_leaky,
        test_start
    )

    all_results.append({
        "test_start": test_start,
        "correct_sharpe": correct["sharpe"],
        "correct_drawdown": correct[
            "max_drawdown"
        ],
        "correct_threshold": correct[
            "threshold"
        ],
        "test_tuned_sharpe": test_tuned[
            "sharpe"
        ],
        "leaky_sharpe": leaky["sharpe"]
    })

result_df = pd.DataFrame(all_results)
print(result_df)
print(result_df.mean(numeric_only=True))
```

```text
   test_start  correct_sharpe  correct_drawdown  correct_threshold  \
0        1900        1.536221         -0.056942               0.52   
1        2300        1.445217         -0.075145               0.53   
2        2700        2.582747         -0.090128               0.52   
3        3100        2.728376         -0.049642               0.53   

   test_tuned_sharpe  leaky_sharpe  
0           2.813858     14.605226  
1           1.445217     17.337953  
2           2.582747     15.365359  
3           3.141589     13.776960  
test_start           2500.000000
correct_sharpe          2.073140
correct_drawdown       -0.067964
correct_threshold       0.525000
test_tuned_sharpe       2.495853
leaky_sharpe           15.271375
dtype: float64
```

检查点：
- 测试集调参结果通常优于正确流程；
- 泄漏模型可能表现异常优秀；
- 正确流程不同外层折的Sharpe和阈值会波动；
- 成本后表现应低于忽略成本的结果。

# 4.8 成本压力测试
对同一外层折比较不同成本：

```python
cost_scenarios = [
    0.0000,
    0.0005,
    0.0010,
    0.0020
]

stress_results = []

for cost_rate in cost_scenarios:
    metrics, _ = run_correct_fold(
        X_valid,
        test_start=2700,
        cost_rate=cost_rate
    )

    stress_results.append({
        "cost_rate": cost_rate,
        "threshold": metrics["threshold"],
        "sharpe": metrics["sharpe"],
        "turnover": metrics["turnover"],
        "max_drawdown": metrics[
            "max_drawdown"
        ]
    })

print(pd.DataFrame(stress_results))
```

```text
   cost_rate  threshold    sharpe  turnover  max_drawdown
0     0.0000       0.52  2.744797      43.0     -0.086475
1     0.0005       0.52  2.582747      43.0     -0.090128
2     0.0010       0.52  2.419134      43.0     -0.093769
3     0.0020       0.53  1.960695      41.0     -0.094981
```

最终分析：
1. 测试集调参带来了多大的乐观偏差？ some
2. 泄漏模型是否出现不合理的高Sharpe？ yes
3. 交易成本提高后，最优阈值是否上升？ yes
4. 不同外层时期的阈值是否稳定？ yes
5. 如果仅报告所有折合并后的Sharpe，会隐藏什么？

# 5. 今日复盘重点｜4分钟
完成本课后，应能独立画出以下数据流：
$$
\text{训练}
\rightarrow
\text{校准}
\rightarrow
\text{阈值选择}
\rightarrow
\text{成本后外层测试}
$$
并牢记：
- 每个步骤只能使用时间上已知的数据；
- 多期标签的相邻数据块必须purge；
- 测试集不能参与校准、阈值或成本参数选择；
- 信号必须与下一期可交易收益对齐；
- 策略评价必须包含换手、成本、回撤与跨时期稳定性；
- “更好的回测数字”不等于“更好的研究方法”。
