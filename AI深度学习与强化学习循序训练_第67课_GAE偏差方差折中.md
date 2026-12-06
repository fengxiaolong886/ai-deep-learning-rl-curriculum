# AI深度学习与强化学习循序训练

## 第67课：GAE——在偏差与方差之间组合多步优势

**阶段：** 策略梯度与策略优化（第63—70课）  
**连续课号：** 第67课  
**建议总用时：** 55分钟  
**核心知识点：** 广义优势估计（Generalized Advantage Estimation, GAE）  
**关联概念：** Actor使用优势权重，Critic使用价值目标

## 学习目标

1. 从一步TD残差理解GAE，而不是死记长公式。
2. 解释参数$\lambda$如何调节偏差与方差。
3. 用一次反向递推计算整段rollout的优势。
4. 正确处理终止标记，并区分优势标准化与价值目标。
5. 在一个小型Actor-Critic实验中接入GAE。

> 本课使用人工生成的rollout和模拟任务，不使用金融数据或外部数据。

---

## 1. 前课回忆与易错点｜5分钟

先不看答案，口头回答：

1. 第66课中，$A(s,a)=Q(s,a)-V(s)$的正负分别意味着什么？
2. 为什么Actor loss中的优势通常需要`.detach()`？
3. 一步TD误差可否作为优势估计？它只向前看了多远？

**易错点：** 优势不是奖励本身。它衡量动作结果相对于当前状态基线的“超额部分”；同样的奖励在不同状态下可能对应不同优势。

---

## 2. 核心概念与直观解释｜15分钟

### 2.1 为什么需要多步优势

一步TD估计只看当前奖励和下一个状态的Critic预测，方差通常较小，但会继承Critic的偏差。完整回报使用整段真实奖励，较少依赖自举，却会把后续所有随机性都带进当前估计。

GAE不强迫我们二选一。它把一步、两步、三步等不同视野的信息按指数衰减组合起来。

### 2.2 第一个公式：一步TD残差

$$
\delta_t = r_{t+1} + \gamma(1-d_{t+1})V(s_{t+1}) - V(s_t)
$$

- $\delta_t$：时间$t$的一步TD残差，也是一步优势估计。
- $r_{t+1}$：执行动作后得到的奖励。
- $\gamma$：折扣因子。
- $d_{t+1}$：下一状态是否终止；终止时为1。
- $V(s_t)$：Critic对状态价值的预测。

终止掩码$(1-d_{t+1})$很关键：回合已经结束时，不能继续引入不存在的未来价值。

### 2.3 第二个公式：GAE的加权和

$$
\hat A_t^{\mathrm{GAE}(\gamma,\lambda)}
= \sum_{l=0}^{T-t-1}(\gamma\lambda)^l\delta_{t+l}
$$

- $\lambda\in[0,1]$控制未来TD残差进入当前优势的速度。
- $\lambda=0$时，只剩$\delta_t$，更依赖Critic，通常方差较小。
- $\lambda$接近1时，使用更长的信息链，通常偏差较小但方差更大。
- $T$是rollout或回合边界。

这里的“偏差较小”不是无条件保证；它依赖奖励噪声、Critic误差和截断方式。$\lambda=0.95$只是常见起点，不是普适最优值。

### 2.4 第三个公式：高效反向递推

$$
\hat A_t = \delta_t + \gamma\lambda(1-d_{t+1})\hat A_{t+1}
$$

从rollout末尾向前扫一遍即可，时间复杂度为$O(T)$。得到优势后：

- Actor通常使用标准化后的优势，以改善梯度尺度。
- Critic目标使用未标准化的$\hat A_t + V(s_t)$。
- 不应把标准化优势加回价值，否则会改变Critic要拟合的真实尺度。

---

## 3. 三道思考题｜5分钟

1. 若$\lambda=0$，GAE退化成什么？它最依赖哪一部分估计？
2. 一个回合在$t$时终止，但实现中忘了乘终止掩码，会产生什么概念性错误？
3. 为什么可以标准化Actor使用的优势，却不应拿标准化后的优势构造Critic目标？

---

## 4. 主实验与可选扩展｜25分钟

### 4.1 主实验任务

在Jupyter中完成以下任务：

1. 实现`compute_deltas`，计算每一步TD残差。
2. 实现`compute_gae`中的反向递推。
3. 比较$\lambda\in\{0,0.5,0.95,1\}$时的优势和Critic目标。
4. 用断言验证：$\lambda=0$等于一步TD残差；完整终止回合中$\lambda=1$等于Monte Carlo回报减去$V$。
5. 在人工二动作任务中，把GAE接入Actor-Critic训练。

**TODO骨架：**

```python
def compute_gae(rewards, values, next_values, dones, gamma, lam):
    deltas = ...  # TODO 1
    advantages = np.zeros_like(deltas)
    running = 0.0
    for t in range(len(deltas) - 1, -1, -1):
        mask = 1.0 - float(dones[t])
        running = ...  # TODO 2
        advantages[t] = running
    value_targets = ...  # TODO 3：使用未标准化优势
    return advantages, value_targets, deltas
```

**预期检查点：**

- 所有数组长度一致。
- $\lambda=0$时优势与`deltas`逐元素相等。
- $\lambda=1$时，完整终止回合的价值目标与折扣回报相等。
- PyTorch训练曲线为有限数值；策略准确率应总体高于随机基线，但无需每次单调上升。

### 4.2 可选扩展

重复生成带噪rollout，对不同$\lambda$统计起始优势的偏差、方差和均方误差。观察：减小偏差、减小方差和减小MSE不是同一个目标。

---

## 5. 复盘与知识关联｜5分钟

完成后应能解释：

1. GAE是多个未来TD残差的指数加权组合。
2. $\lambda$控制自举偏差与采样方差之间的折中。
3. 正确的终止掩码会切断跨回合信息传播。
4. Actor可使用标准化优势，但Critic目标必须保留原始回报尺度。
5. GAE本身不替代Critic；它依赖Critic给出的价值基线。

**下一课：第68课《PPO目标函数：重要性比率、裁剪与保守策略更新》。**

---

# 参考答案与完整实现

> 请先完成上面的思考和TODO，再展开本节。

## 思考题答案

1. $\lambda=0$时，GAE就是一步TD残差，最依赖Critic对下一状态价值的估计。
2. 优势会把下一回合的信息错误地传播回上一回合，破坏回合边界并造成目标污染。
3. Actor只关心动作更新的相对方向与尺度，标准化可稳定优化；Critic要拟合真实价值尺度，若使用标准化优势构造目标，目标会随批次均值和方差漂移。

## NumPy参考实现

```python
import random
import numpy as np
import matplotlib.pyplot as plt

SEED = 67
random.seed(SEED)
np.random.seed(SEED)


def discounted_returns(rewards, dones, gamma, last_value=0.0):
    """从后向前计算折扣回报；done之后不再引入未来价值。"""
    rewards = np.asarray(rewards, dtype=np.float64)
    dones = np.asarray(dones, dtype=bool)
    returns = np.zeros_like(rewards)
    running = float(last_value)
    for t in range(len(rewards) - 1, -1, -1):
        running = rewards[t] + gamma * (1.0 - float(dones[t])) * running
        returns[t] = running
    return returns


def compute_deltas(rewards, values, next_values, dones, gamma):
    rewards = np.asarray(rewards, dtype=np.float64)
    values = np.asarray(values, dtype=np.float64)
    next_values = np.asarray(next_values, dtype=np.float64)
    dones = np.asarray(dones, dtype=bool)
    return rewards + gamma * (1.0 - dones.astype(float)) * next_values - values


def compute_gae(rewards, values, next_values, dones, gamma, lam):
    """返回未标准化优势、critic目标和一步TD残差。"""
    deltas = compute_deltas(rewards, values, next_values, dones, gamma)
    advantages = np.zeros_like(deltas)
    running = 0.0
    for t in range(len(deltas) - 1, -1, -1):
        mask = 1.0 - float(dones[t])
        running = deltas[t] + gamma * lam * mask * running
        advantages[t] = running
    value_targets = advantages + np.asarray(values, dtype=np.float64)
    return advantages, value_targets, deltas


# 人工完整回合：四个时间步，最后一步终止
rewards = np.array([0.2, -0.1, 0.4, 1.0])
values = np.array([0.50, 0.45, 0.55, 0.60])
next_values = np.array([0.45, 0.55, 0.60, 0.00])
dones = np.array([False, False, False, True])
gamma = 0.90

results = {}
for lam in [0.0, 0.5, 0.95, 1.0]:
    advantages, targets, deltas = compute_gae(
        rewards, values, next_values, dones, gamma, lam
    )
    results[lam] = (advantages, targets)
    print(f"lambda={lam:>4}: advantage={advantages.round(4)}")

# 检查点1：lambda=0时，GAE就是一步TD残差
assert np.allclose(results[0.0][0], deltas)

# 检查点2：完整终止回合中，lambda=1时等于MC回报减去V
mc_returns = discounted_returns(rewards, dones, gamma)
assert np.allclose(results[1.0][0], mc_returns - values)
assert np.allclose(results[1.0][1], mc_returns)

fig, axes = plt.subplots(1, 2, figsize=(11, 4))
time = np.arange(len(rewards))
for lam, (advantages, targets) in results.items():
    axes[0].plot(time, advantages, marker="o", label=f"lambda={lam}")
    axes[1].plot(time, targets, marker="o", label=f"lambda={lam}")
axes[0].axhline(0.0, color="black", linewidth=0.8)
axes[0].set_title("GAE advantage")
axes[1].plot(time, mc_returns, "k--", label="MC return")
axes[1].set_title("Critic target = V + advantage")
for ax in axes:
    ax.set_xlabel("time step")
    ax.grid(alpha=0.3)
    ax.legend()
plt.tight_layout()
plt.show()

```

## 偏差—方差可选扩展

```python
# 可选扩展：用重复模拟观察lambda的偏差—方差折中
RUN_OPTIONAL = True

if RUN_OPTIONAL:
    rng = np.random.default_rng(SEED)
    horizon = 12
    gamma = 0.95
    lambdas = [0.0, 0.5, 0.8, 0.95, 1.0]
    n_trials = 3000

    expected_rewards = 0.15 + 0.04 * np.sin(np.arange(horizon) / 2.0)
    true_values = discounted_returns(
        expected_rewards,
        np.r_[np.zeros(horizon - 1, dtype=bool), True],
        gamma,
    )
    estimates = {lam: [] for lam in lambdas}

    for _ in range(n_trials):
        noisy_rewards = expected_rewards + rng.normal(0.0, 0.35, horizon)
        # 人为加入一个略有偏差、但噪声不大的critic
        noisy_values = true_values + 0.08 + rng.normal(0.0, 0.06, horizon)
        next_values = np.r_[noisy_values[1:], 0.0]
        dones_trial = np.r_[np.zeros(horizon - 1, dtype=bool), True]
        for lam in lambdas:
            adv, _, _ = compute_gae(
                noisy_rewards,
                noisy_values,
                next_values,
                dones_trial,
                gamma,
                lam,
            )
            estimates[lam].append(adv[0])

    bias = np.array([np.mean(estimates[lam]) for lam in lambdas])
    variance = np.array([np.var(estimates[lam]) for lam in lambdas])
    mse = bias ** 2 + variance  # 真优势的期望为0

    assert np.all(np.isfinite(mse))
    print("lambda:", lambdas)
    print("bias:   ", bias.round(4))
    print("variance:", variance.round(4))
    print("MSE:    ", mse.round(4))

    fig, ax = plt.subplots(figsize=(7, 4))
    ax.plot(lambdas, bias ** 2, "o-", label="bias squared")
    ax.plot(lambdas, variance, "o-", label="variance")
    ax.plot(lambdas, mse, "o-", label="MSE")
    ax.set_xlabel("lambda")
    ax.set_title("Illustrative bias-variance trade-off")
    ax.grid(alpha=0.3)
    ax.legend()
    plt.show()
else:
    print("可选扩展已关闭。")

```

## PyTorch参考实现

```python
# PyTorch主实验：人工二动作rollout上的Actor-Critic + GAE
try:
    import torch
    import torch.nn as nn
    from torch.distributions import Categorical
    TORCH_AVAILABLE = True
    torch.manual_seed(SEED)
except ImportError:
    TORCH_AVAILABLE = False
    print("当前内核未安装PyTorch；前面的NumPy实验仍可完整运行。")


if TORCH_AVAILABLE:
    class Actor(nn.Module):
        def __init__(self):
            super().__init__()
            self.net = nn.Sequential(nn.Linear(2, 32), nn.Tanh(), nn.Linear(32, 2))

        def forward(self, states):
            return self.net(states)


    class Critic(nn.Module):
        def __init__(self):
            super().__init__()
            self.net = nn.Sequential(nn.Linear(2, 32), nn.Tanh(), nn.Linear(32, 1))

        def forward(self, states):
            return self.net(states).squeeze(-1)


    def torch_gae(rewards, values, next_values, dones, gamma=0.95, lam=0.95):
        deltas = rewards + gamma * (1.0 - dones) * next_values - values
        advantages = torch.zeros_like(deltas)
        running = torch.zeros((), device=rewards.device)
        for t in range(len(rewards) - 1, -1, -1):
            running = deltas[t] + gamma * lam * (1.0 - dones[t]) * running
            advantages[t] = running
        return advantages


    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    actor = Actor().to(device)
    critic = Critic().to(device)
    actor_opt = torch.optim.Adam(actor.parameters(), lr=3e-3)
    critic_opt = torch.optim.Adam(critic.parameters(), lr=5e-3)
    rng = np.random.default_rng(SEED)

    actor_losses, critic_losses, accuracies = [], [], []
    rollout_size = 96

    for update in range(350):
        states_np = rng.normal(size=(rollout_size, 2)).astype(np.float32)
        next_states_np = np.vstack([states_np[1:], np.zeros((1, 2), dtype=np.float32)])
        states = torch.tensor(states_np, device=device)
        next_states = torch.tensor(next_states_np, device=device)
        dones = torch.zeros(rollout_size, device=device)
        dones[-1] = 1.0

        logits = actor(states)
        dist = Categorical(logits=logits)
        actions = dist.sample()
        correct = (states[:, 0] > 0).long()
        rewards = torch.where(actions == correct, 1.0, -0.25)
        rewards = rewards + 0.05 * torch.randn_like(rewards)

        values = critic(states)
        with torch.no_grad():
            next_values = critic(next_states)
            advantages = torch_gae(
                rewards, values.detach(), next_values, dones, gamma=0.95, lam=0.95
            )
            value_targets = advantages + values.detach()
            normalized_adv = (
                advantages - advantages.mean()
            ) / (advantages.std(unbiased=False) + 1e-8)

        actor_loss = -(dist.log_prob(actions) * normalized_adv).mean()
        actor_opt.zero_grad()
        actor_loss.backward()
        torch.nn.utils.clip_grad_norm_(actor.parameters(), 1.0)
        actor_opt.step()

        critic_loss = 0.5 * (values - value_targets).pow(2).mean()
        critic_opt.zero_grad()
        critic_loss.backward()
        torch.nn.utils.clip_grad_norm_(critic.parameters(), 1.0)
        critic_opt.step()

        with torch.no_grad():
            probe = torch.tensor(rng.normal(size=(512, 2)), dtype=torch.float32, device=device)
            greedy = actor(probe).argmax(dim=1)
            truth = (probe[:, 0] > 0).long()
            accuracy = (greedy == truth).float().mean().item()

        actor_losses.append(actor_loss.item())
        critic_losses.append(critic_loss.item())
        accuracies.append(accuracy)

    assert actor(torch.zeros(3, 2, device=device)).shape == (3, 2)
    assert critic(torch.zeros(3, 2, device=device)).shape == (3,)
    assert np.all(np.isfinite(actor_losses))
    assert np.all(np.isfinite(critic_losses))

    fig, axes = plt.subplots(1, 3, figsize=(13, 3.8))
    axes[0].plot(actor_losses, alpha=0.7)
    axes[0].set_title("Actor loss")
    axes[1].plot(critic_losses, alpha=0.7)
    axes[1].set_title("Critic loss")
    axes[2].plot(accuracies)
    axes[2].axhline(0.5, color="gray", linestyle="--")
    axes[2].set_title("Greedy policy accuracy")
    for ax in axes:
        ax.set_xlabel("update")
        ax.grid(alpha=0.3)
    plt.tight_layout()
    plt.show()
    print("最后20次平均策略准确率:", round(float(np.mean(accuracies[-20:])), 4))
else:
    print("跳过PyTorch训练；安装PyTorch后可直接重跑此单元。")

```
