# AI深度学习与强化学习循序训练

## 第78课：可复现AI量化研究项目——从时间切分到成本压力测试

- **阶段**：AI量化应用专题·课程整合项目
- **建议总用时**：55分钟
- **学习目标**：完成一个可复查的端到端研究流程；严格隔离训练、验证和测试；只用历史信息构造特征；在验证集冻结决策规则；在测试集报告成本、风险与压力情景。
- **研究边界**：本课仅使用人工模拟数据，目的是学习研究方法，不构成收益承诺或个性化投资建议。

## 1. 前课回顾与易错点（5分钟）

快速回忆：

1. 为什么策略毛收益不能直接视为可实现收益？
2. 从仓位 $+1$ 变为 $-1$ 时，为什么换手量是 $2$？
3. 成本压力测试与风险控制各自回答什么问题？

**易错点**：用全样本统计量标准化特征；反复查看测试集后继续改参数；信号使用了目标时刻价格；只保存最终图，不保存随机种子、切分位置、参数和中间指标；只报告最有利成本假设。

## 2. 核心概念与直观解释（15分钟）

### 2.1 可复现研究是一条有边界的数据流水线

本课流程为：模拟原始收益 → 只用滞后数据构造特征 → 按目标发生时间切分 → 训练集拟合标准化器与模型 → 验证集选择交易阈值 → 冻结全部规则 → 测试集一次性评估 → 成本压力测试与审计记录。

标准化参数只能由训练集估计：

$$
z_{t,j}=\frac{x_{t,j}-\mu_j^{\mathrm{train}}}{\sigma_j^{\mathrm{train}}}
$$

$x_{t,j}$ 是时刻 $t$ 的第 $j$ 个特征；$\mu_j^{\mathrm{train}}$ 与 $\sigma_j^{\mathrm{train}}$ 分别是训练集均值和标准差。验证、测试只能复用这些参数，不能重新拟合。

### 2.2 预测概率不是交易动作

使用最小逻辑回归模型输出下一期上涨概率：

$$
\hat p_t=\frac{1}{1+\exp(-w^\top z_t-b)}
$$

$w,b$ 仅由训练集学习；$z_t$ 只含时刻 $t$ 可见信息。策略还需要独立的决策层：当 $\hat p_t>\tau$ 时做多，当 $\hat p_t<1-\tau$ 时做空，否则空仓。阈值 $\tau$ 只在验证集选择，因为它控制交易频率、置信要求和成本暴露。

### 2.3 净收益和压力情景必须进入最终报告

冻结策略后，第 $t+1$ 期净收益写为：

$$
r_{t+1}^{\mathrm{net}}=p_{t+1}R_{t+1}-c|p_{t+1}-p_t|-\eta|p_{t+1}-p_t|^{1.5}
$$

$p_{t+1}$ 是目标仓位，$R_{t+1}$ 是下一期收益，$c$ 是线性成本率，$\eta$ 是非线性滑点强度。测试报告至少同时给出无成本、基准成本和压力成本，避免单点假设制造虚假精确性。

### 2.4 研究审计的四条底线

- **时间一致性**：每个特征的可用时间必须早于其预测目标；标签窗口跨越切分边界时应清除或设置隔离带。
- **角色隔离**：训练拟合模型，验证选择规则，测试只做最终评估。
- **现实约束**：记录换手、成本、滑点、最大回撤和仓位边界。
- **可复查性**：保存随机种子、依赖、配置、切分索引、选中参数、全部候选验证结果与测试报告。

幸存者偏差在单资产模拟数据中无法真实演示；真实股票研究必须使用包含退市证券、历史成分变化和当时可得数据的数据库。

## 3. 三道思考题（5分钟）

1. 为什么即使模型参数只在训练集学习，用全样本均值和标准差做标准化仍然属于泄漏？
2. 验证集选择出的阈值在测试集表现很差，能否查看测试结果后换另一个阈值？为什么？
3. 一个策略基准成本下盈利、压力成本下亏损。研究结论应如何表述？

## 4. 主实验：端到端可复现研究（25分钟）

### 输入与任务

输入是**人工模拟日频收益**，包含逐渐变化的趋势与波动率环境。完成以下 TODO：

1. 用滞后收益构造四个特征，并保证目标是下一期收益方向。
2. 按时间顺序切分训练、验证、测试，并在边界留出一个目标期隔离带。
3. 只在训练集拟合标准化器和逻辑回归。
4. 只在验证集、按基准净收益选择概率阈值。
5. 冻结模型与阈值，在测试集一次性比较无成本、基准成本和压力成本。
6. 输出配置、候选验证分数、测试指标和图形，并用断言检查关键研究边界。

**预期检查点**：三个集合时间有序且不重叠；训练标准化后均值接近0；测试特征没有参与拟合；阈值来自预先声明的候选集合；同一仓位路径下压力成本结果不优于基准成本；仓位只取 $-1,0,+1$。

```python
# TODO骨架：先尝试完成，再查看参考实现
def make_features(returns, max_lag=20):
    # 只用截至t的数据构造X_t，目标为t+1期方向
    pass

def positions_from_probability(prob, threshold):
    # 高于threshold做多，低于1-threshold做空，否则空仓
    pass

def backtest(returns_next, positions, linear_cost, impact_coeff):
    # 逐期扣除换手成本与非线性冲击，返回净收益和风险指标
    pass
```

### 可选扩展

将模拟数据重复生成20次，每次使用不同随机种子但完全相同的研究协议，统计测试净收益、最大回撤和选中阈值的分布。单次成功是否具有稳定性？哪些结果对随机种子或成本假设最敏感？

## 5. 复盘与知识关联（5分钟）

- 预测模型、决策阈值、仓位规则和执行成本是四个不同层次，必须分别审计。
- “没有直接使用未来价格”并不足够；全样本预处理、测试集复用和幸存者样本也会泄漏信息。
- 好研究不是寻找最漂亮曲线，而是说明结论在何种数据、成本和风险假设下成立或失效。
- 可复现性要求保留配置与中间结果，而不仅是最终图。
- 本课完成第75–78课AI量化应用专题，也完成本阶段78课训练路线；推送不代表已经掌握，建议根据答题和实验结果回查薄弱课次。

---

# 参考答案与完整参考实现

## 思考题参考答案

1. 全样本统计量含有验证和测试时期的分布信息，相当于让训练流程提前知道未来数据尺度。应只在训练集拟合，再原样变换后续集合。
2. 不能。测试结果一旦参与阈值选择，测试集就变成新的验证集，最终性能不再是独立样本外估计。应保留规则、记录失败，并用未来新数据或新的滚动样本外区间复核。
3. 应表述为“结论对执行成本敏感，在当前压力假设下不稳健”，同时报告换手、成本分解和盈亏转折条件，不能只展示基准情景。

## 完整参考实现

```python
import json
import platform
import numpy as np
import matplotlib.pyplot as plt

CONFIG = {
    "seed": 78,
    "n_days": 2400,
    "train_fraction": 0.55,
    "validation_fraction": 0.20,
    "threshold_candidates": [0.52, 0.55, 0.58, 0.61],
    "learning_rate": 0.08,
    "epochs": 1200,
    "base_linear_cost": 0.0005,
    "base_impact": 0.0001,
}
print("研究配置:", json.dumps(CONFIG, ensure_ascii=False, indent=2))
print("Python:", platform.python_version(), "NumPy:", np.__version__)

rng = np.random.default_rng(CONFIG["seed"])

def simulate_returns(n, rng):
    """人工模拟收益：仅用于教学，不代表真实市场。"""
    r = np.zeros(n, dtype=float)
    for t in range(1, n):
        progress = t / n
        phi = 0.22 if progress < 0.55 else (0.10 if progress < 0.75 else 0.03)
        sigma = 0.008 if progress < 0.55 else (0.012 if progress < 0.75 else 0.018)
        r[t] = phi * r[t - 1] + rng.normal(0.0, sigma)
    return np.clip(r, -0.12, 0.12)

returns = simulate_returns(CONFIG["n_days"], rng)

def make_features(returns, max_lag=20):
    X, y, next_returns, decision_times, target_times = [], [], [], [], []
    for t in range(max_lag, len(returns) - 1):
        history = returns[:t + 1]
        features = [
            history[-1],
            history[-5:].mean(),
            history[-20:].mean(),
            history[-20:].std(ddof=1),
        ]
        X.append(features)
        next_returns.append(returns[t + 1])
        y.append(float(returns[t + 1] > 0))
        decision_times.append(t)
        target_times.append(t + 1)
    return (np.asarray(X), np.asarray(y), np.asarray(next_returns),
            np.asarray(decision_times), np.asarray(target_times))

X, y, r_next, decision_time, target_time = make_features(returns)
assert np.all(target_time == decision_time + 1)

# 按目标发生时间切分，并在边界跳过一个样本作为隔离带
n = len(X)
train_end = int(n * CONFIG["train_fraction"])
valid_end = int(n * (CONFIG["train_fraction"] + CONFIG["validation_fraction"]))
idx_train = np.arange(0, train_end)
idx_valid = np.arange(train_end + 1, valid_end)
idx_test = np.arange(valid_end + 1, n)
assert target_time[idx_train].max() < target_time[idx_valid].min()
assert target_time[idx_valid].max() < target_time[idx_test].min()

# 标准化器只在训练集拟合
mu = X[idx_train].mean(axis=0)
sigma = X[idx_train].std(axis=0, ddof=1)
sigma = np.where(sigma < 1e-12, 1.0, sigma)
Z = (X - mu) / sigma
assert np.max(np.abs(Z[idx_train].mean(axis=0))) < 1e-10

def sigmoid(x):
    x = np.clip(x, -30, 30)
    return 1.0 / (1.0 + np.exp(-x))

def fit_logistic(X_train, y_train, lr, epochs):
    w = np.zeros(X_train.shape[1])
    b = 0.0
    losses = []
    for _ in range(epochs):
        p = sigmoid(X_train @ w + b)
        error = p - y_train
        w -= lr * (X_train.T @ error / len(X_train))
        b -= lr * error.mean()
        eps = 1e-12
        losses.append(-np.mean(y_train * np.log(p + eps)
                               + (1 - y_train) * np.log(1 - p + eps)))
    return w, b, np.asarray(losses)

w, b, losses = fit_logistic(
    Z[idx_train], y[idx_train], CONFIG["learning_rate"], CONFIG["epochs"])
prob = sigmoid(Z @ w + b)
assert np.all((prob >= 0) & (prob <= 1))

def positions_from_probability(prob, threshold):
    pos = np.zeros_like(prob, dtype=float)
    pos[prob > threshold] = 1.0
    pos[prob < 1.0 - threshold] = -1.0
    return pos

def backtest(returns_next, positions, linear_cost, impact_coeff):
    positions = np.asarray(positions, dtype=float)
    previous = np.r_[0.0, positions[:-1]]
    turnover = np.abs(positions - previous)
    gross = positions * np.asarray(returns_next)
    costs = linear_cost * turnover + impact_coeff * turnover ** 1.5
    net = gross - costs
    wealth = np.cumprod(1.0 + net)
    peak = np.maximum.accumulate(wealth)
    drawdown = 1.0 - wealth / peak
    std = net.std(ddof=1)
    sharpe = np.sqrt(252) * net.mean() / std if std > 0 else np.nan
    return {
        "gross": gross, "costs": costs, "net": net,
        "turnover": turnover, "wealth": wealth, "drawdown": drawdown,
        "total_return": wealth[-1] - 1.0,
        "max_drawdown": drawdown.max(),
        "sharpe_daily_assumption": sharpe,
        "total_turnover": turnover.sum(),
        "total_cost": costs.sum(),
    }

# 阈值只在验证集按基准净收益选择
validation_scores = {}
for threshold in CONFIG["threshold_candidates"]:
    p = positions_from_probability(prob[idx_valid], threshold)
    result = backtest(r_next[idx_valid], p,
                      CONFIG["base_linear_cost"], CONFIG["base_impact"])
    validation_scores[threshold] = result["total_return"]

selected_threshold = max(validation_scores, key=validation_scores.get)
assert selected_threshold in CONFIG["threshold_candidates"]
print("验证集候选净收益:", validation_scores)
print("冻结阈值:", selected_threshold)

# 冻结模型和阈值后，测试集只评估一次；情景共享同一仓位路径
test_position = positions_from_probability(prob[idx_test], selected_threshold)
assert set(np.unique(test_position)).issubset({-1.0, 0.0, 1.0})

scenarios = {
    "无成本（不现实基线）": backtest(r_next[idx_test], test_position, 0.0, 0.0),
    "基准成本": backtest(r_next[idx_test], test_position, 0.0005, 0.0001),
    "压力成本": backtest(r_next[idx_test], test_position, 0.0010, 0.0003),
}

report = {
    name: {
        "总收益": result["total_return"],
        "最大回撤": result["max_drawdown"],
        "年化Sharpe_假设日频": result["sharpe_daily_assumption"],
        "总换手": result["total_turnover"],
        "总成本": result["total_cost"],
    }
    for name, result in scenarios.items()
}
for name, row in report.items():
    print(name, {k: round(float(v), 4) for k, v in row.items()})

assert (report["压力成本"]["总收益"]
        <= report["基准成本"]["总收益"] + 1e-12
        <= report["无成本（不现实基线）"]["总收益"] + 1e-12)
assert all(0.0 <= row["最大回撤"] < 1.0 for row in report.values())
assert np.allclose(scenarios["基准成本"]["net"],
                   scenarios["基准成本"]["gross"] - scenarios["基准成本"]["costs"])

fig, axes = plt.subplots(2, 2, figsize=(12, 8))
axes[0, 0].plot(losses)
axes[0, 0].set_title("训练集逻辑损失")
axes[0, 0].set_xlabel("迭代")

axes[0, 1].bar([str(x) for x in validation_scores], list(validation_scores.values()))
axes[0, 1].set_title("验证集阈值选择")
axes[0, 1].set_xlabel("概率阈值")
axes[0, 1].set_ylabel("基准成本后净收益")

for name, result in scenarios.items():
    axes[1, 0].plot(result["wealth"], label=name)
axes[1, 0].set_title("测试集财富曲线")
axes[1, 0].legend(fontsize=8)

for name in ["基准成本", "压力成本"]:
    axes[1, 1].plot(scenarios[name]["drawdown"], label=name)
axes[1, 1].set_title("测试集回撤路径")
axes[1, 1].legend(fontsize=8)
plt.tight_layout()
plt.show()

audit_record = {
    "config": CONFIG,
    "split_target_time": {
        "train": [int(target_time[idx_train].min()), int(target_time[idx_train].max())],
        "validation": [int(target_time[idx_valid].min()), int(target_time[idx_valid].max())],
        "test": [int(target_time[idx_test].min()), int(target_time[idx_test].max())],
    },
    "selected_threshold": float(selected_threshold),
    "validation_scores": {str(k): float(v) for k, v in validation_scores.items()},
    "test_report": {name: {k: float(v) for k, v in row.items()}
                    for name, row in report.items()},
}
print("审计记录摘要:")
print(json.dumps(audit_record, ensure_ascii=False, indent=2)[:1800])
print("全部检查通过。")

```


## 实验解读

本项目故意使用小模型，因为研究协议比模型复杂度更重要。模型只在训练集拟合，阈值只在验证集选择，测试集只在规则冻结后使用。无成本、基准成本与压力成本共享同一仓位路径，因此成本增加导致结果恶化是可核查的会计关系。若测试结果不佳，正确动作是保留并报告，而不是继续用该测试集调参。

## 课程阶段总结

至此，第1–78课路线已完成推送：从机器学习与深度学习基础，经过表格型和深度强化学习、策略优化，再到量化研究协议。后续若继续进阶，建议以专题形式展开：滚动样本外评估、离线强化学习与策略评估、风险敏感目标、多资产约束，以及真实历史数据库的数据质量审计。
