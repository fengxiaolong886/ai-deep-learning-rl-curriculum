# 第64课：REINFORCE 基线------用状态价值降低策略梯度方差

**阶段：** 策略梯度与策略优化（第63---70课）\
**课号：** 第64课\
**建议总用时：** 55分钟\
**核心主题：** 在 REINFORCE 中加入与动作无关的状态价值基线，构造
Advantage，降低策略梯度估计的方差。

## 学习目标

1.  解释为什么 REINFORCE 的梯度估计容易出现较大方差。
2.  理解减去状态基线不会改变策略梯度的期望。
3.  用 PyTorch 分别训练策略网络和价值基线网络。
4.  正确使用 `detach()`，避免策略损失反向更新价值网络。
5.  通过模拟实验比较梯度估计方差和策略学习表现。

## 1. 前课回忆与易错点（约5分钟）

第63课的 REINFORCE
使用一条完整轨迹的回报来调整策略：如果某个动作之后得到较高回报，就提高该动作在相似状态下被选择的概率。

典型策略损失可以写成：

``` python
loss = -(log_prob * return_value).mean()
```

问题在于：回报中既包含"这个动作比其他动作好多少"的信息，也包含状态本身带来的整体高低起伏。后者会让梯度估计波动很大，却不一定能帮助判断动作优劣。

**易错点：** - REINFORCE 使用采样回报，因此梯度估计本身具有随机性。 -
基线不是奖励，也不是要从环境奖励中永久扣除的惩罚。 -
基线必须与当前动作无关，常用形式是 $V(s)$。 -
加入基线主要是降低方差，不是改变优化目标或保证每次更新都更好。

## 2. 核心概念与直观解释（约15分钟）

### 2.1 为什么要减去基线？

假设两个状态的奖励水平差异很大：状态 A 的回报通常在正数附近，状态 B
的回报通常在负数附近。我们真正关心的是：在当前状态下，刚才选的动作是否比该状态下的平均水平更好？

如果状态 A 的回报是 5，而该状态的平均水平是 4，那么动作带来的相对优势是
+1。若状态 B 的回报是 -5，而该状态的平均水平是 -6，相对优势也是
+1。两个动作都比各自状态的平均水平好，更新方向应当一致。

### 2.2 带基线的策略梯度

$$
\nabla_\theta J(\theta) \approx \mathbb{E}\left[(G_t-b(S_t))\nabla_\theta\log\pi_\theta(A_t\mid S_t)\right]
$$

其中：

-   $G_t$：从时刻 $t$ 开始得到的回报；
-   $b(S_t)$：只依赖状态、不依赖当前动作的基线；
-   $\pi_\theta(A_t\mid S_t)$：策略网络给出的动作概率；
-   $\nabla_\theta\log\pi_\theta$：动作对策略参数的 log-probability
    梯度。

常见选择是状态价值基线 $b(S_t)=V_\psi(S_t)$。这时：

$$
\hat A_t=G_t-V_\psi(S_t)
$$

$\hat A_t$ 称为
Advantage（优势估计）。它表达的是：实际回报比当前状态的预期回报高多少。

### 2.3 为什么减去基线不会改变梯度期望？

关键性质是：

$$
\mathbb{E}_{A\sim\pi_\theta}\left[\nabla_\theta\log\pi_\theta(A\mid s)\right]=0
$$

直觉上，同一状态下所有动作的概率总和恒等于 1；对这个总和求导结果为
0。因此，只要 $b(s)$
不依赖动作，减去它不会改变策略梯度的期望，却可能显著减少样本之间的波动。

### 2.4 价值基线如何训练？

用一个价值网络 $V_\psi(s)$
预测当前策略下的期望回报。可以用均方误差训练：

$$
L_V(\psi)=\mathbb{E}\left[(V_\psi(S_t)-G_t)^2\right]
$$

策略网络使用优势估计：

``` python
advantage = (returns - values).detach()
actor_loss = -(log_prob * advantage).mean()
```

`detach()` 很重要：策略损失只更新 Actor；价值回归损失单独更新
Critic。否则梯度会沿着基线网络反传，改变原本希望使用的策略梯度估计。

**适用条件与限制：**
基线应当在给定状态后不依赖当前采样动作。状态价值基线通常有帮助，但如果价值网络估计很差，方差未必一定下降。基线不保证每个
batch 的损失更低，也不保证训练曲线每一步都更平滑。

## 3. 三道思考题（约5分钟）

请先独立回答，参考答案在完整代码之后。

1.  如果某状态下两个动作的回报都很高，为什么直接使用回报可能不如使用"回报减去该状态平均水平"稳定？
2.  为什么基线通常写成 $V(s)$，而不是 $V(s,a)$？
3.  为什么代码中要对 `returns - values` 使用 `.detach()`？

## 4. 主实验：比较 Vanilla REINFORCE 与状态价值基线（约25分钟）

### 4.1 实验环境

使用一个人工构造的两状态、两动作、单步情境任务（contextual
bandit）。每个 episode 只做一次动作，因此本实验中回报 $G$
就是这一步的奖励。

模拟奖励均值表：

  状态      动作0   动作1
  ------- ------- -------
  状态0         5       3
  状态1        -5      -7

每次奖励再叠加标准差为 0.5
的高斯噪声。两个状态等概率出现。两个状态下动作0都更好，但状态0和状态1的整体奖励水平相差很大。

**数据说明：**
奖励表和噪声均为本课程人工构造的模拟数据，不代表真实环境或真实业务数据。

### 4.2 TODO（先做练习）

-   [ ] 用 `nn.Linear(2, 2)` 创建策略网络，输入状态
    one-hot，输出两个动作的 logits。
-   [ ] 用 `Categorical(logits=...)` 采样动作，并取得 `log_prob`。
-   [ ] 创建只接收状态的价值基线网络 $V(s)$。
-   [ ] 计算 `advantage = returns - values`，并在 Actor 更新时调用
    `detach()`。
-   [ ] 用 MSE 更新价值网络，用策略梯度损失更新策略网络。
-   [ ] 比较加入基线前后的梯度估计方差。
-   [ ] 使用多个随机种子，比较训练后策略的动作0概率和精确期望回报。

### 4.3 检查点

-   两个状态下，动作0的真实期望奖励都比动作1高。
-   在初始均匀策略下，状态0的精确基线为 4，状态1的精确基线为 -6。
-   使用精确状态基线时，梯度估计方差应低于直接使用原始回报。
-   训练后的策略应在两个状态下都倾向于动作0。
-   价值网络只输入状态，不接收动作。

### 4.4 可选扩展

把奖励噪声标准差从 0.0 改为
0.5、1.5、3.0，观察基线能否继续降低梯度估计方差，以及噪声变大后方差缩小倍数如何变化。

## 5. 复盘与知识关联（约5分钟）

请确认自己能解释：

1.  基线为什么不改变策略梯度的期望？
2.  $G_t-V(s_t)$ 为什么可以理解为优势？
3.  Actor 和 Critic 各自优化什么？
4.  为什么 Actor 使用的优势要 `detach()`？
5.  为什么价值基线只能依赖状态，不能随意依赖当前动作？

**知识路线：**

``` text
第63课 REINFORCE：用回报更新策略
        ↓
第64课 Baseline：减去状态价值，降低方差
        ↓
第65课 Actor-Critic：让 Actor 与 Critic 协同学习
```

------------------------------------------------------------------------

# 参考答案与完整可运行实现

建议先完成前面的思考题和 TODO，再阅读本部分。

## 一、思考题参考答案

**题1：**
回报可能整体受状态难度、状态奖励偏移等因素影响。若同一状态下两个动作的回报都高，原始回报会给两个动作都很大的更新权重；减去状态平均水平后，更突出动作相对该状态预期的好坏，通常可以减少无关波动。

**题2：** 基线要在给定状态后与当前动作无关，才能利用 score-function
的零均值性质，保证策略梯度期望不变。$V(s)$ 符合这一要求；随意使用
$V(s,a)$ 通常会改变梯度期望并引入偏差。

**题3：** `detach()` 把优势当作 Actor 更新时的固定权重。这样 Actor loss
不会通过 `values` 把梯度传入 Critic；Critic 由自己的回归损失训练。

## 二、完整参考实现

### 1. 导入、随机种子与模拟奖励表

``` python
import random
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from torch.distributions import Categorical

torch.set_num_threads(1)
SEED = 64
random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)

# 人工构造的模拟奖励表：行是状态，列是动作。
# 两个状态下动作0都更好，但状态本身带有很大的正/负奖励偏移。
REWARD_MEANS = torch.tensor([
    [5.0, 3.0],
    [-5.0, -7.0],
], dtype=torch.float32)
NOISE_STD = 0.5
STATE_FEATURES = torch.eye(2, dtype=torch.float32)
N_STATES = 2
N_ACTIONS = 2

print("PyTorch:", torch.__version__)
print("模拟奖励表：\n", REWARD_MEANS)
assert REWARD_MEANS.shape == (2, 2)
assert torch.all(REWARD_MEANS[:, 0] > REWARD_MEANS[:, 1])
```

### 2. 梯度估计方差诊断

``` python
def estimate_gradient_variance(noise_std=0.5, n_samples=10000, seed=640):
    """在初始均匀策略下，比较原始回报与精确状态基线的梯度估计方差。"""
    generator = torch.Generator().manual_seed(seed)
    state_ids = torch.randint(0, 2, (n_samples,), generator=generator)
    state_vectors = F.one_hot(state_ids, num_classes=2).float()

    # 初始策略对两个动作各给 0.5 概率。
    probabilities = torch.full((n_samples, 2), 0.5)
    actions = torch.multinomial(probabilities, num_samples=1, generator=generator).squeeze(1)
    rewards = REWARD_MEANS[state_ids, actions]
    noise = torch.randn(n_samples, generator=generator) * noise_std
    returns = rewards + noise

    # 对线性 softmax 策略，单样本 score = one_hot(action) - pi(a|s)。
    score = F.one_hot(actions, num_classes=2).float() - probabilities
    # 线性层参数的梯度是 score 与状态 one-hot 特征的外积。
    score_gradients = torch.einsum("bi,bj->bij", score, state_vectors).reshape(n_samples, -1)

    # 均匀策略下的精确状态价值：状态0为4，状态1为-6。
    exact_state_baseline = REWARD_MEANS.mean(dim=1)[state_ids]
    raw_gradient_samples = returns.unsqueeze(1) * score_gradients
    baseline_gradient_samples = (returns - exact_state_baseline).unsqueeze(1) * score_gradients

    raw_var = raw_gradient_samples.var(dim=0, unbiased=False).mean()
    baseline_var = baseline_gradient_samples.var(dim=0, unbiased=False).mean()
    return raw_var.item(), baseline_var.item()

raw_var, baseline_var = estimate_gradient_variance()
print(f"原始回报梯度估计方差：{raw_var:.4f}")
print(f"减去状态基线后的方差：{baseline_var:.4f}")
print(f"方差缩小倍数：{raw_var / baseline_var:.1f}x")
assert baseline_var < raw_var
```

### 3. Actor、状态价值基线与训练函数

``` python
class PolicyNetwork(nn.Module):
    """输入状态 one-hot，输出每个离散动作的 logits。"""
    def __init__(self):
        super().__init__()
        self.linear = nn.Linear(2, 2)
        nn.init.zeros_(self.linear.weight)
        nn.init.zeros_(self.linear.bias)

    def forward(self, state_vectors):
        return self.linear(state_vectors)


class ValueBaseline(nn.Module):
    """只看状态、不看动作的价值基线 V(s)。"""
    def __init__(self):
        super().__init__()
        self.linear = nn.Linear(2, 1)
        nn.init.zeros_(self.linear.weight)
        nn.init.zeros_(self.linear.bias)

    def forward(self, state_vectors):
        return self.linear(state_vectors).squeeze(-1)


def train_reinforce(use_baseline, seed, steps=300, batch_size=128, noise_std=NOISE_STD):
    torch.manual_seed(seed)
    actor = PolicyNetwork()
    critic = ValueBaseline()
    actor_optimizer = torch.optim.Adam(actor.parameters(), lr=0.03)
    value_optimizer = torch.optim.Adam(critic.parameters(), lr=0.03)

    expected_reward_history = []
    action0_probability_history = []
    value_loss_history = []

    for _ in range(steps):
        # 每批状态从两个情境中均匀抽取；奖励含有明确标注的模拟高斯噪声。
        state_ids = torch.randint(0, N_STATES, (batch_size,))
        state_vectors = F.one_hot(state_ids, num_classes=N_STATES).float()

        distribution = Categorical(logits=actor(state_vectors))
        actions = distribution.sample()
        returns = REWARD_MEANS[state_ids, actions] + noise_std * torch.randn(batch_size)
        log_probabilities = distribution.log_prob(actions)

        if use_baseline:
            values = critic(state_vectors)
            advantages = (returns - values).detach()
            actor_loss = -(log_probabilities * advantages).mean()
            value_loss = F.mse_loss(values, returns)

            value_optimizer.zero_grad()
            value_loss.backward()
            value_optimizer.step()
            value_loss_history.append(value_loss.item())
        else:
            # Vanilla REINFORCE：直接用回报作为策略梯度权重。
            actor_loss = -(log_probabilities * returns).mean()

        actor_optimizer.zero_grad()
        actor_loss.backward()
        actor_optimizer.step()

        with torch.no_grad():
            state_probabilities = actor(STATE_FEATURES).softmax(dim=-1)
            expected_reward = (state_probabilities * REWARD_MEANS).sum(dim=-1).mean()
            expected_reward_history.append(expected_reward.item())
            action0_probability_history.append(state_probabilities[:, 0].mean().item())

    with torch.no_grad():
        learned_values = critic(STATE_FEATURES).cpu().numpy()

    return {
        "actor": actor,
        "critic": critic,
        "expected_reward": np.asarray(expected_reward_history),
        "action0_probability": np.asarray(action0_probability_history),
        "value_loss": np.asarray(value_loss_history),
        "learned_values": learned_values,
    }


def run_multi_seed_comparison(n_seeds=5, steps=300):
    results = {"vanilla": [], "baseline": []}
    for seed in range(n_seeds):
        results["vanilla"].append(
            train_reinforce(False, seed=100 + seed, steps=steps)
        )
        results["baseline"].append(
            train_reinforce(True, seed=100 + seed, steps=steps)
        )
    return results
```

### 4. 多随机种子训练、评估与可视化

``` python
results = run_multi_seed_comparison(n_seeds=5, steps=300)

for name in ["vanilla", "baseline"]:
    final_rewards = [run["expected_reward"][-1] for run in results[name]]
    final_probabilities = [run["action0_probability"][-1] for run in results[name]]
    print(
        f"{name:8s} | 最终期望回报={np.mean(final_rewards):.3f} ± {np.std(final_rewards):.3f} | "
        f"动作0平均概率={np.mean(final_probabilities):.3f}"
    )

baseline_final_prob = np.mean([r["action0_probability"][-1] for r in results["baseline"]])
baseline_final_return = np.mean([r["expected_reward"][-1] for r in results["baseline"]])
assert baseline_final_prob > 0.95
assert baseline_final_return > -0.15

# 比较多随机种子的训练轨迹；纵轴是按当前策略精确计算的期望奖励，不是带噪声的采样回报。
plt.figure(figsize=(9, 4))
for name, label in [("vanilla", "Vanilla REINFORCE"), ("baseline", "REINFORCE + state baseline")]:
    curves = np.stack([r["expected_reward"] for r in results[name]])
    mean = curves.mean(axis=0)
    std = curves.std(axis=0)
    x = np.arange(len(mean))
    plt.plot(x, mean, label=label)
    plt.fill_between(x, mean - std, mean + std, alpha=0.18)
plt.axhline(0.0, linestyle="--", linewidth=1, label="Optimal expected reward")
plt.xlabel("Training update")
plt.ylabel("Exact policy expected reward")
plt.title("REINFORCE with and without a state-value baseline")
plt.grid(alpha=0.25)
plt.legend()
plt.show()

# 检查学到的策略是否倾向于两个状态都选动作0。
example = train_reinforce(True, seed=2026, steps=300)
with torch.no_grad():
    learned_probabilities = example["actor"](STATE_FEATURES).softmax(dim=-1)
print("两个状态下动作0的概率：", learned_probabilities[:, 0].numpy())
print("Critic 学到的 V(s)：", example["learned_values"])
assert torch.all(learned_probabilities[:, 0] > 0.95)
```

### 5. 可选扩展：改变奖励噪声

``` python
# 可选扩展：增加奖励噪声，观察状态基线对梯度方差的影响。
for noise in [0.0, 0.5, 1.5, 3.0]:
    raw, reduced = estimate_gradient_variance(
        noise_std=noise,
        n_samples=10000,
        seed=640 + int(noise * 10)
    )
    print(
        f"noise_std={noise:.1f} | 原始方差={raw:.4f} | "
        f"基线方差={reduced:.4f} | 缩小倍数={raw / reduced:.2f}x"
    )
    assert reduced < raw
```

## 三、结果解释

本实验的主要证据是：在初始均匀策略下，精确状态基线能消除状态层面的整体奖励偏移，因此梯度估计方差明显降低。训练阶段使用的是学习得到的价值网络，它只能近似当前策略下的状态价值，效果会受训练质量影响。

不要把本实验的具体方差缩小倍数当成通用常数。它取决于奖励分布、策略、状态分布、噪声和基线估计质量。基线的理论保证是：在动作无关的条件下不改变策略梯度期望；方差是否降低、降低多少，仍取决于具体问题。

## 四、本课完成检查

-   [ ] 能解释基线降低方差的直觉和零均值性质。
-   [ ] 能区分 Actor 策略网络和 Critic 价值网络。
-   [ ] 能实现优势估计 $G-V(s)$。
-   [ ] 能正确使用 `detach()`。
-   [ ] 能通过实验比较梯度估计方差。
-   [ ] 能解释基线不保证每一步训练都更好。

**下一课：第65课《Actor-Critic：策略网络与价值网络协同学习》。**
