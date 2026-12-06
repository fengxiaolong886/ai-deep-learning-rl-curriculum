# AI深度学习与强化学习循序训练

## 第61课：DQN训练诊断——Q值尺度、TD误差与稳定性检查

**阶段：** 深度强化学习 DQN（第56—62课）  
**连续课号：** 第61课（第60课已成功交付；交付不代表已经完成学习）  
**建议总用时：** 55分钟  
**核心知识点：** 建立最小DQN训练仪表盘，联合观察TD误差、Q值尺度、梯度范数和固定探针集表现。  
**关联概念：** 训练指标与策略表现不能互相替代。

## 学习目标

1. 解释为什么只看平均TD损失不足以判断DQN是否健康。
2. 计算并记录绝对TD误差、Q值分位数和全局梯度范数。
3. 用固定探针转移集区分“训练批次拟合”与“估计是否稳定泛化”。
4. 识别Q值爆炸、梯度尖峰、NaN/Inf和探针误差恶化等信号。
5. 建立先诊断、再逐项干预的实验习惯。

> 本课使用人工模拟日志与人工转移池，不使用外部数据。报警阈值仅用于教学，不能脱离奖励尺度直接套用。

---

## 1. 前课回忆与易错点｜5分钟

回忆第60课：

1. 在线网络和目标网络分别承担什么职责？
2. 为什么目标网络不能加入在线网络的优化器？
3. 硬同步间隔太小或太大分别有什么风险？

**易错点：** 训练损失下降不等于策略变好。DQN的监督目标本身也在变化；损失很小可能只是网络在拟合陈旧目标，损失振荡也不一定意味着训练完全失败。

---

## 2. 核心概念与直观解释｜15分钟

### 2.1 TD误差：最直接的学习信号

一条转移的TD误差可写成：

$$
\delta_i=r_i+\gamma(1-d_i)\max_{a'}Q_{\theta^-}(s'_i,a')-Q_\theta(s_i,a_i)
$$

$\delta_i$表示当前估计与自举目标的差。训练时常用Huber损失或均方误差处理它。诊断时至少记录批次平均$|\delta|$，因为仅看聚合损失可能掩盖少量极端误差。

### 2.2 Q值尺度：数值是否与任务匹配

若每步奖励绝对值不超过$R_{\max}$，无限时域折扣回报的理论尺度满足：

$$
|Q^*(s,a)|\leq\frac{R_{\max}}{1-\gamma}
$$

这不是精确预测，而是量级参照。例如$R_{\max}=1,\gamma=0.99$时上界为100；若奖励通常只有0.01，Q值突然达到数千就值得排查。

建议记录Q值的均值、绝对最大值或95%分位数。分位数比单个极端值更稳健。

### 2.3 梯度范数：参数更新压力

全局梯度范数为：

$$
\|g\|_2=\sqrt{\sum_k\|\nabla_{\theta_k}L\|_2^2}
$$

持续升高或频繁尖峰可能来自学习率过大、异常奖励、错误的终止掩码、目标未停止梯度或Q值失控。梯度裁剪可以限制单次更新，但它不能修复错误目标。

### 2.4 最小诊断仪表盘

每次或每若干次更新记录：

- TD loss：优化目标是否数值有限；
- mean $|\delta|$：预测与目标的直接差距；
- 95% $|Q|$：价值估计尺度；
- gradient norm：反向传播压力；
- fixed probe TD error：同一批不参与训练的转移上的误差；
- episodic return：最终仍需看策略交互表现，本课只建立训练侧诊断。

指标必须联合解释。单个阈值只能报警，不能自动给出故障原因。

### 2.5 推荐排查顺序

1. 检查是否出现NaN/Inf；
2. 检查奖励、done掩码与张量形状；
3. 检查目标网络是否停止梯度、是否按计划同步；
4. 检查Q值尺度是否符合奖励与$\gamma$；
5. 再尝试降低学习率、使用Huber损失或梯度裁剪；
6. 最后比较多随机种子与策略回报，不凭单条曲线下结论。

---

## 3. 三道思考题｜5分钟

1. 为什么“TD loss持续下降”仍不能证明策略一定更好？
2. 若Q值迅速变大而奖励尺度很小，你会优先检查哪三个实现环节？
3. 为什么固定探针集不能参与梯度更新？它与监督学习验证集有哪些相似与不同？

先独立回答，再查看文末答案。

---

## 4. 主实验：建立DQN诊断仪表盘｜25分钟

### 4.1 实验输入

实验分为两层：

1. **NumPy人工日志：** 构造“受控”与“压力”两组训练曲线，练习摘要、报警和可视化；
2. **PyTorch人工转移池：** 使用在线网络、目标网络和固定探针池执行400次更新，记录真实TD诊断量。

模拟数据仅用于理解诊断流程，不代表真实环境成绩。

### 4.2 TODO

1. 实现滑动平均函数；
2. 汇总最后50步损失、TD误差、Q值尺度和梯度范数；
3. 检测NaN/Inf、Q值尺度过大和梯度尖峰；
4. 在反向传播后、裁剪前计算原始梯度范数；
5. 使用固定探针池计算不参与训练的TD误差；
6. 画出训练与探针指标曲线。

~~~python
def global_grad_norm(model):
    squared_sum = 0.0
    for parameter in model.parameters():
        if parameter.grad is not None:
            # TODO：累加每个参数梯度的平方和
            ...
    return squared_sum ** 0.5

# TODO：反向传播之后、optimizer.step之前记录原始梯度范数
loss.backward()
grad_norm = ...
~~~

### 4.3 检查点

- 所有诊断序列长度一致；
- 受控日志全部为有限数；
- 压力日志能触发Q值与梯度警告；
- PyTorch可用时，网络输出形状为$(B,4)$；
- 目标网络参数没有梯度；
- 固定探针池不进入优化器，也不用于反向传播；
- 可视化至少包含损失、绝对TD误差、Q值尺度和梯度范数。

### 4.4 可选扩展

把`RUN_OPTIONAL=True`，改变Q值与梯度报警阈值。观察同一条训练日志如何产生不同报警，并解释为什么阈值必须结合奖励尺度、$\gamma$和任务时域设定。

---

## 5. 复盘与知识关联｜5分钟

1. TD损失只是训练信号，不是策略质量的完整评价。
2. 平均$|\delta|$比单看聚合损失更直观，但仍依赖移动目标。
3. Q值尺度要结合奖励范围和折扣因子解释。
4. 梯度范数帮助发现更新压力，裁剪是保护措施而不是根因修复。
5. 固定探针集可以提供一致参照，但不能替代真实环境回报。
6. 下一课将把Q网络、经验回放、目标网络与诊断整合进CartPole小项目。

---

# 参考答案与完整可运行实现

## A. 思考题答案

1. TD目标由当前目标网络生成，并不是固定真值；损失下降可能只是更好地拟合当前自举目标。策略质量还取决于动作选择和环境回报。
2. 优先检查奖励尺度与异常奖励、终止掩码是否正确、目标计算是否使用目标网络并停止梯度；随后再看学习率与同步频率。
3. 固定探针集用于提供一致的外部参照，参与训练会让它失去诊断意义。它类似验证集，但RL中的目标仍随目标网络变化，而且探针转移未必代表当前策略访问分布。

## B. 完整参考实现

### 1. NumPy诊断函数与人工日志

~~~python
import random
import numpy as np
import matplotlib.pyplot as plt

SEED = 61
random.seed(SEED)
np.random.seed(SEED)

try:
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    TORCH_AVAILABLE = True
    torch.manual_seed(SEED)
except ImportError:
    TORCH_AVAILABLE = False
    print("当前内核未安装PyTorch；NumPy诊断实验仍可完整运行。")


def rolling_mean(values, window=25):
    values = np.asarray(values, dtype=np.float64)
    if window <= 0 or window > len(values):
        raise ValueError("window必须在1到序列长度之间")
    kernel = np.ones(window, dtype=np.float64) / window
    return np.convolve(values, kernel, mode="valid")


def summarize_run(log):
    required = {"loss", "abs_td", "q_abs_p95", "grad_norm", "probe_td"}
    missing = required.difference(log)
    if missing:
        raise KeyError(f"缺少诊断字段: {sorted(missing)}")

    arrays = {name: np.asarray(log[name], dtype=np.float64) for name in required}
    lengths = {len(values) for values in arrays.values()}
    if len(lengths) != 1:
        raise ValueError("所有诊断序列必须具有相同长度")

    return {
        "steps": lengths.pop(),
        "all_finite": bool(all(np.all(np.isfinite(v)) for v in arrays.values())),
        "last_loss_mean": float(np.mean(arrays["loss"][-50:])),
        "last_abs_td_mean": float(np.mean(arrays["abs_td"][-50:])),
        "max_q_abs_p95": float(np.max(arrays["q_abs_p95"])),
        "max_grad_norm": float(np.max(arrays["grad_norm"])),
        "last_probe_td_mean": float(np.mean(arrays["probe_td"][-50:])),
    }


def detect_warnings(summary, q_scale_limit=20.0, grad_limit=50.0):
    warnings = []
    if not summary["all_finite"]:
        warnings.append("出现NaN或Inf")
    if summary["max_q_abs_p95"] > q_scale_limit:
        warnings.append("Q值尺度异常偏大")
    if summary["max_grad_norm"] > grad_limit:
        warnings.append("梯度范数过大")
    if summary["last_probe_td_mean"] > 3.0:
        warnings.append("固定探针集TD误差仍偏大")
    return warnings


# 人工训练日志：仅用于练习诊断，不代表真实DQN训练结果
rng = np.random.default_rng(SEED)
steps = 400
t = np.arange(steps)

controlled_log = {
    "loss": np.maximum(0.03, 1.2 * np.exp(-t / 110) + rng.normal(0, 0.04, steps)),
    "abs_td": np.maximum(0.02, 0.9 * np.exp(-t / 130) + rng.normal(0, 0.03, steps)),
    "q_abs_p95": 1.0 + 2.0 * (1 - np.exp(-t / 150)) + rng.normal(0, 0.08, steps),
    "grad_norm": np.maximum(0.01, 2.0 * np.exp(-t / 100) + rng.normal(0, 0.12, steps)),
    "probe_td": np.maximum(0.02, 1.0 * np.exp(-t / 140) + rng.normal(0, 0.035, steps)),
}

stress_log = {
    "loss": np.maximum(0.05, 0.6 + 0.003 * t + rng.normal(0, 0.20, steps)),
    "abs_td": np.maximum(0.05, 0.7 + 0.004 * t + rng.normal(0, 0.14, steps)),
    "q_abs_p95": 2.0 + 0.065 * t + rng.normal(0, 0.6, steps),
    "grad_norm": np.maximum(0.02, 2.0 + 0.16 * t + rng.normal(0, 2.5, steps)),
    "probe_td": np.maximum(0.05, 0.8 + 0.008 * t + rng.normal(0, 0.18, steps)),
}

controlled_summary = summarize_run(controlled_log)
stress_summary = summarize_run(stress_log)
controlled_warnings = detect_warnings(controlled_summary)
stress_warnings = detect_warnings(stress_summary)

assert controlled_summary["all_finite"]
assert controlled_summary["steps"] == steps
assert "Q值尺度异常偏大" in stress_warnings
assert "梯度范数过大" in stress_warnings

print("受控日志摘要:", controlled_summary)
print("受控日志警告:", controlled_warnings or "无")
print("压力日志警告:", stress_warnings)

fig, axes = plt.subplots(2, 2, figsize=(11, 7))
for name, label, color in [
    ("loss", "TD loss", "tab:blue"),
    ("abs_td", "mean |TD error|", "tab:orange"),
    ("q_abs_p95", "95% |Q|", "tab:green"),
    ("grad_norm", "gradient norm", "tab:red"),
]:
    ax = axes.flat[["loss", "abs_td", "q_abs_p95", "grad_norm"].index(name)]
    ax.plot(rolling_mean(controlled_log[name]), label="controlled", color=color)
    ax.plot(rolling_mean(stress_log[name]), label="stress", color="black", alpha=0.65)
    ax.set_title(label)
    ax.set_xlabel("update")
    ax.grid(alpha=0.3)
    ax.legend()

plt.tight_layout()
plt.show()

~~~

~~~python
if TORCH_AVAILABLE:
    class QNetwork(nn.Module):
        def __init__(self, state_dim=2, hidden_dim=64, n_actions=4):
            super().__init__()
            self.net = nn.Sequential(
                nn.Linear(state_dim, hidden_dim),
                nn.ReLU(),
                nn.Linear(hidden_dim, hidden_dim),
                nn.ReLU(),
                nn.Linear(hidden_dim, n_actions),
            )

        def forward(self, states):
            return self.net(states)


    def make_transition_pool(seed, size=3000):
        pool_rng = np.random.default_rng(seed)
        states = pool_rng.uniform(-1, 1, (size, 2)).astype(np.float32)
        actions = pool_rng.integers(0, 4, size, dtype=np.int64)
        deltas = np.array(
            [[0.10, 0.00], [-0.10, 0.00], [0.00, 0.10], [0.00, -0.10]],
            dtype=np.float32,
        )
        next_states = np.clip(
            states + deltas[actions]
            + pool_rng.normal(0, 0.01, states.shape).astype(np.float32),
            -1, 1,
        )
        distance = np.linalg.norm(
            next_states - np.array([0.8, 0.8], dtype=np.float32), axis=1
        )
        dones = distance < 0.15
        rewards = (-0.02 - 0.08 * distance + dones.astype(np.float32)).astype(np.float32)
        return states, actions, rewards, next_states, dones


    def global_grad_norm(model):
        squared_sum = 0.0
        for parameter in model.parameters():
            if parameter.grad is not None:
                squared_sum += float(torch.sum(parameter.grad ** 2).item())
        return squared_sum ** 0.5


    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    online_net = QNetwork().to(device)
    target_net = QNetwork().to(device)
    target_net.load_state_dict(online_net.state_dict())
    target_net.eval()
    for parameter in target_net.parameters():
        parameter.requires_grad_(False)

    optimizer = torch.optim.Adam(online_net.parameters(), lr=1e-3)
    train_pool = make_transition_pool(SEED, size=3000)
    probe_pool = make_transition_pool(SEED + 1000, size=256)
    sample_rng = np.random.default_rng(SEED + 1)
    gamma = 0.97
    batch_size = 64
    sync_interval = 40

    actual_log = {
        "loss": [], "abs_td": [], "q_abs_p95": [],
        "grad_norm": [], "probe_td": []
    }

    def to_tensor(array):
        return torch.from_numpy(array).to(device)

    for update in range(1, 401):
        indices = sample_rng.choice(len(train_pool[0]), batch_size, replace=False)
        states = to_tensor(train_pool[0][indices])
        actions = to_tensor(train_pool[1][indices])
        rewards = to_tensor(train_pool[2][indices])
        next_states = to_tensor(train_pool[3][indices])
        dones = to_tensor(train_pool[4][indices])

        chosen_q = online_net(states).gather(1, actions[:, None]).squeeze(1)
        with torch.no_grad():
            next_q = target_net(next_states).max(dim=1).values
            targets = rewards + gamma * (~dones).float() * next_q
        td_error = targets - chosen_q
        loss = F.smooth_l1_loss(chosen_q, targets)

        optimizer.zero_grad()
        loss.backward()
        raw_grad_norm = global_grad_norm(online_net)
        torch.nn.utils.clip_grad_norm_(online_net.parameters(), max_norm=10.0)
        optimizer.step()

        if update % sync_interval == 0:
            target_net.load_state_dict(online_net.state_dict())

        with torch.no_grad():
            probe_states = to_tensor(probe_pool[0])
            probe_actions = to_tensor(probe_pool[1])
            probe_rewards = to_tensor(probe_pool[2])
            probe_next_states = to_tensor(probe_pool[3])
            probe_dones = to_tensor(probe_pool[4])
            probe_q = online_net(probe_states).gather(
                1, probe_actions[:, None]
            ).squeeze(1)
            probe_next_q = target_net(probe_next_states).max(dim=1).values
            probe_targets = (
                probe_rewards + gamma * (~probe_dones).float() * probe_next_q
            )
            probe_td = torch.mean(torch.abs(probe_targets - probe_q))

        actual_log["loss"].append(float(loss.item()))
        actual_log["abs_td"].append(float(torch.mean(torch.abs(td_error)).item()))
        actual_log["q_abs_p95"].append(float(torch.quantile(torch.abs(chosen_q), 0.95).item()))
        actual_log["grad_norm"].append(raw_grad_norm)
        actual_log["probe_td"].append(float(probe_td.item()))

    actual_summary = summarize_run(actual_log)
    actual_warnings = detect_warnings(actual_summary)
    assert actual_summary["all_finite"]
    assert online_net(torch.zeros(5, 2, device=device)).shape == (5, 4)
    assert all(parameter.grad is None for parameter in target_net.parameters())

    fig, axes = plt.subplots(1, 3, figsize=(14, 4))
    axes[0].plot(rolling_mean(actual_log["loss"]), label="train TD loss")
    axes[0].plot(rolling_mean(actual_log["probe_td"]), label="probe |TD error|")
    axes[0].set_title("Training vs fixed probe")
    axes[0].legend()
    axes[1].plot(rolling_mean(actual_log["q_abs_p95"]))
    axes[1].set_title("95% absolute Q value")
    axes[2].plot(rolling_mean(actual_log["grad_norm"]))
    axes[2].set_title("Raw gradient norm")
    for ax in axes:
        ax.set_xlabel("update")
        ax.grid(alpha=0.3)
    plt.tight_layout()
    plt.show()

    print("device:", device)
    print("实际训练摘要:", actual_summary)
    print("诊断警告:", actual_warnings or "无")
else:
    actual_log = None
    print("跳过PyTorch训练：当前内核未安装PyTorch。")

~~~

~~~python
RUN_OPTIONAL = False

if RUN_OPTIONAL:
    q_limits = [10.0, 20.0, 40.0]
    grad_limits = [20.0, 50.0, 100.0]
    print("压力日志在不同阈值下的警告：")
    for q_limit in q_limits:
        for grad_limit in grad_limits:
            alerts = detect_warnings(
                stress_summary,
                q_scale_limit=q_limit,
                grad_limit=grad_limit,
            )
            print(q_limit, grad_limit, alerts)

    print("\n阈值只是报警器，不是通用定律；应结合奖励尺度和gamma解释。")
else:
    print("可选扩展默认关闭。把RUN_OPTIONAL改为True后重新运行。")

~~~


### 2. PyTorch实际诊断记录

### 3. 可选扩展：报警阈值敏感性

> 可选扩展默认关闭。将`RUN_OPTIONAL=True`后重新运行。

## C. 结果解释

- 受控日志的损失、TD误差和梯度压力逐渐降低，Q值尺度进入稳定区间；
- 压力日志的Q值与梯度持续增大，摘要函数应触发相应警告；
- 滑动平均便于看趋势，但也会隐藏短暂尖峰，因此原始值仍应保留；
- 固定探针TD误差若恶化，而训练损失下降，说明模型可能只在适应当前训练批次或移动目标；
- 报警阈值不是跨任务通用常数，应由奖励尺度、折扣因子和经验范围共同决定。

## D. 最终检查清单

- [ ] 能解释为什么不能只看TD loss；
- [ ] 能计算平均绝对TD误差；
- [ ] 能用奖励尺度判断Q值量级；
- [ ] 能计算全局梯度范数；
- [ ] 能构建固定探针集；
- [ ] 能按顺序排查NaN、目标、Q值和梯度问题。

**下一课：第62课《CartPole DQN整合项目：从交互采样到稳定训练》。**
