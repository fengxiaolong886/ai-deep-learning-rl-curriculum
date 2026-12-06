# AI深度学习与强化学习循序训练

## 第63课：REINFORCE——从动作概率到策略梯度

**阶段：** 策略梯度与策略优化（第63—70课）  
**连续课号：** 第63课（第62课已成功交付；交付不代表已经完成学习）  
**建议总用时：** 55分钟  
**核心知识点：** 直接学习随机策略，并用回报加权所选动作的对数概率。  
**关联概念：** 训练时采样与评估时argmax的区别。

## 学习目标

1. 区分DQN的动作价值输出与策略网络的动作概率输出。
2. 用softmax把logits转换为离散动作概率。
3. 计算每个时间步的折扣回报$G_t$。
4. 实现REINFORCE损失并解释梯度方向。
5. 在CartPole上训练随机策略，并比较贪心与随机评估。

> 本课使用人工概率实验与Gymnasium CartPole-v1，不涉及金融数据。REINFORCE方差较大，单次训练曲线可能明显波动。

---

## 1. 前课回忆与易错点｜5分钟

回忆第62课：

1. DQN为什么使用`argmax Q(s,a)`选择贪心动作？
2. 训练与评估为什么要分开？
3. CartPole的状态维度和动作数量是多少？

**易错点：** REINFORCE训练时不是对策略概率做`argmax`，而是从`Categorical`分布采样。若训练阶段始终argmax，低概率动作几乎没有机会被探索，策略梯度的随机策略假设也被破坏。

---

## 2. 核心概念与直观解释｜15分钟

### 2.1 从Q值到策略概率

DQN先估计每个动作的价值，再选最大值。策略梯度直接用参数$\theta$描述动作分布。对离散动作，策略网络输出logits $z_a(s)$，softmax给出：

$$
\pi_\theta(a\mid s)=\frac{e^{z_a(s)}}{\sum_b e^{z_b(s)}}
$$

所有动作概率为正且总和为1。训练时按此概率采样动作；评估时可以argmax得到确定性策略。

### 2.2 回报从后向前累计

REINFORCE需要知道某个动作之后获得了多少折扣奖励：

$$
G_t=\sum_{k=t}^{T-1}\gamma^{k-t}r_{k+1}
$$

同一回合越早的动作会受到更多后续奖励影响。代码中通常从回合末尾倒序累积，复杂度为$O(T)$。

### 2.3 REINFORCE损失

一个回合的最小化损失写成：

$$
L(\theta)=-\frac{1}{T}\sum_{t=0}^{T-1}G_t\log\pi_\theta(a_t\mid s_t)
$$

- $G_t$较大：最小化负号后的损失会提高该动作的对数概率；
- $G_t$较小或经标准化后为负：会降低该动作概率；
- `log_prob`只针对实际采样的动作，不需要为每个动作构造监督标签。

### 2.4 为什么使用对数概率

对数把一整条轨迹的概率乘积变成求和，梯度更容易计算。PyTorch的`Categorical(logits=...)`会稳定地处理softmax和log-softmax。

### 2.5 REINFORCE的主要问题

它必须等完整回合结束后才知道$G_t$，而且不同轨迹回报波动很大，梯度方差高。回报标准化能改善数值尺度，但不会消除方差。下一课将加入baseline。

---

## 3. 三道思考题｜5分钟

1. 策略网络输出`[0.1, 0.7, 0.2]`时，训练采样和贪心评估分别如何选动作？
2. 若某个动作后的$G_t$很高，REINFORCE会怎样改变该动作在相似状态下的概率？
3. 为什么不能在动作采样后立即更新，而通常要等到回合结束？

先独立回答，再查看文末答案。

---

## 4. 主实验：在CartPole实现REINFORCE｜25分钟

### 4.1 环境与输入

需要`torch`、`gymnasium[classic-control]`和`matplotlib`。Notebook先用NumPy验证softmax、随机采样频率和折扣回报，再给出完整PyTorch训练。

### 4.2 TODO

1. 实现数值稳定的softmax；
2. 从回合末尾倒序计算$G_t$；
3. 用`Categorical(logits=logits)`采样动作并保存`log_prob`；
4. 把每个时间步的`log_prob`与标准化回报相乘；
5. 反向传播并记录回报、loss、策略熵和梯度范数；
6. 分别执行贪心和随机策略评估。

~~~python
logits = policy(state_tensor)
distribution = Categorical(logits=logits)

# TODO：训练时从分布采样，而不是argmax
action = ...
log_prob = ...

# TODO：REINFORCE损失
loss = -(log_probs_tensor * returns_tensor).mean()
~~~

### 4.3 检查点

- softmax概率和为1；
- 20,000次采样频率接近理论概率；
- $[1,1,1,1]$在$\gamma=0.9$时回报为$[3.439,2.71,1.9,1]$；
- 策略网络输出形状为$(B,2)$；
- loss和梯度范数全部有限；
- 训练时采样，贪心评估时使用`argmax`。

### 4.4 可选扩展

选择两个固定状态，打印策略概率和argmax动作。观察：概率分布保留了不确定性，而argmax只保留一个动作。

---

## 5. 复盘与知识关联｜5分钟

1. 策略梯度直接学习$\pi_\theta(a|s)$，不必先学习完整Q表。
2. 训练时从策略分布采样，评估时可用argmax。
3. REINFORCE用回报加权实际动作的`log_prob`。
4. $G_t$从回合末尾倒序计算。
5. 回报标准化改善尺度，但REINFORCE仍有高方差。
6. 下一课用baseline降低方差，同时保持期望梯度方向不变。

---

# 参考答案与完整可运行实现

## A. 思考题答案

1. 训练时分别以0.1、0.7、0.2的概率采样三个动作；贪心评估固定选择概率最大的第二个动作。
2. 梯度更新会提高该动作的对数概率，使策略今后在相似状态下更倾向于选择它。
3. 立即更新时还不知道动作之后的完整奖励，无法计算该时间步的Monte Carlo回报$G_t$。

## B. 完整参考实现

### 1. softmax、动作采样与折扣回报

~~~python
import random
import numpy as np
import matplotlib.pyplot as plt

SEED = 63
random.seed(SEED)
np.random.seed(SEED)

try:
    import torch
    import torch.nn as nn
    from torch.distributions import Categorical
    TORCH_AVAILABLE = True
    torch.manual_seed(SEED)
except ImportError:
    TORCH_AVAILABLE = False
    print("当前内核未安装PyTorch。")

try:
    import gymnasium as gym
    GYM_AVAILABLE = True
except ImportError:
    GYM_AVAILABLE = False
    print("当前内核未安装Gymnasium。")


def softmax(logits):
    logits = np.asarray(logits, dtype=np.float64)
    shifted = logits - np.max(logits)
    exp_values = np.exp(shifted)
    return exp_values / exp_values.sum()


def discounted_returns(rewards, gamma=0.99):
    returns = np.empty(len(rewards), dtype=np.float32)
    running_return = 0.0
    for index in range(len(rewards) - 1, -1, -1):
        running_return = rewards[index] + gamma * running_return
        returns[index] = running_return
    return returns


# 人工三动作策略：验证“采样”与“argmax”不是同一件事
logits = np.array([0.2, 1.0, -0.4])
probabilities = softmax(logits)
rng = np.random.default_rng(SEED)
samples = rng.choice(3, size=20_000, p=probabilities)
frequencies = np.bincount(samples, minlength=3) / len(samples)

assert np.isclose(probabilities.sum(), 1.0)
assert np.all(probabilities > 0)
assert np.max(np.abs(frequencies - probabilities)) < 0.02
assert int(np.argmax(probabilities)) == 1

rewards_demo = [1.0, 1.0, 1.0, 1.0]
returns_demo = discounted_returns(rewards_demo, gamma=0.9)
expected = np.array([3.439, 2.71, 1.9, 1.0], dtype=np.float32)
assert np.allclose(returns_demo, expected, atol=1e-4)

fig, axes = plt.subplots(1, 2, figsize=(10, 3.8))
axes[0].bar(np.arange(3) - 0.18, probabilities, width=0.36, label="policy")
axes[0].bar(np.arange(3) + 0.18, frequencies, width=0.36, label="samples")
axes[0].set_xticks(range(3))
axes[0].set_xlabel("action")
axes[0].set_ylabel("probability")
axes[0].set_title("Stochastic action sampling")
axes[0].legend()

axes[1].plot(returns_demo, marker="o")
axes[1].set_xlabel("time step")
axes[1].set_ylabel("return-to-go")
axes[1].set_title("Discounted returns")
axes[1].grid(alpha=0.3)
plt.tight_layout()
plt.show()

print("policy probabilities:", probabilities.round(4))
print("sample frequencies:", frequencies.round(4))
print("discounted returns:", returns_demo.round(4))

~~~

~~~python
TRAIN_MODEL = True

if TRAIN_MODEL and TORCH_AVAILABLE and GYM_AVAILABLE:
    class PolicyNetwork(nn.Module):
        def __init__(self, state_dim, n_actions, hidden_dim=128):
            super().__init__()
            self.net = nn.Sequential(
                nn.Linear(state_dim, hidden_dim),
                nn.ReLU(),
                nn.Linear(hidden_dim, n_actions),
            )

        def forward(self, states):
            return self.net(states)


    def collect_episode(env, policy, device, seed=None):
        state, _ = env.reset(seed=seed)
        log_probs = []
        rewards = []
        entropies = []
        terminated = truncated = False

        while not (terminated or truncated):
            state_tensor = torch.as_tensor(
                state, dtype=torch.float32, device=device
            ).unsqueeze(0)
            logits = policy(state_tensor)
            distribution = Categorical(logits=logits)
            action = distribution.sample()

            next_state, reward, terminated, truncated, _ = env.step(
                int(action.item())
            )
            log_probs.append(distribution.log_prob(action).squeeze(0))
            entropies.append(distribution.entropy().squeeze(0))
            rewards.append(float(reward))
            state = next_state

        return log_probs, rewards, entropies


    def normalize_returns(returns, eps=1e-8):
        tensor = torch.as_tensor(returns, dtype=torch.float32)
        if len(tensor) > 1:
            tensor = (tensor - tensor.mean()) / (tensor.std(unbiased=False) + eps)
        return tensor


    def evaluate_policy(policy, episodes, seed, device, greedy=True):
        eval_env = gym.make("CartPole-v1")
        episode_returns = []
        policy.eval()
        for episode in range(episodes):
            state, _ = eval_env.reset(seed=seed + episode)
            total_reward = 0.0
            terminated = truncated = False
            while not (terminated or truncated):
                state_tensor = torch.as_tensor(
                    state, dtype=torch.float32, device=device
                ).unsqueeze(0)
                with torch.no_grad():
                    logits = policy(state_tensor)
                    if greedy:
                        action = int(logits.argmax(dim=1).item())
                    else:
                        action = int(Categorical(logits=logits).sample().item())
                state, reward, terminated, truncated, _ = eval_env.step(action)
                total_reward += reward
            episode_returns.append(total_reward)
        eval_env.close()
        policy.train()
        return np.asarray(episode_returns, dtype=np.float32)


    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    env = gym.make("CartPole-v1")
    initial_state, _ = env.reset(seed=SEED)
    env.action_space.seed(SEED)
    state_dim = env.observation_space.shape[0]
    n_actions = env.action_space.n

    policy = PolicyNetwork(state_dim, n_actions).to(device)
    optimizer = torch.optim.Adam(policy.parameters(), lr=2e-3)
    gamma = 0.99
    max_episodes = 500

    episode_returns = []
    policy_losses = []
    entropy_history = []
    grad_norms = []

    for episode in range(max_episodes):
        log_probs, rewards, entropies = collect_episode(
            env, policy, device, seed=SEED + episode
        )
        returns = discounted_returns(rewards, gamma=gamma)
        returns_tensor = normalize_returns(returns).to(device)
        log_probs_tensor = torch.stack(log_probs)
        entropy_tensor = torch.stack(entropies)

        # REINFORCE: 高回报动作提高log概率，低回报动作降低log概率
        loss = -(log_probs_tensor * returns_tensor).mean()
        optimizer.zero_grad()
        loss.backward()
        grad_norm = torch.nn.utils.clip_grad_norm_(
            policy.parameters(), max_norm=10.0
        )
        optimizer.step()

        episode_returns.append(float(sum(rewards)))
        policy_losses.append(float(loss.item()))
        entropy_history.append(float(entropy_tensor.mean().item()))
        grad_norms.append(float(grad_norm))

    env.close()
    greedy_returns = evaluate_policy(
        policy, episodes=20, seed=SEED + 10_000, device=device, greedy=True
    )
    stochastic_returns = evaluate_policy(
        policy, episodes=20, seed=SEED + 20_000, device=device, greedy=False
    )

    assert policy(torch.zeros(3, state_dim, device=device)).shape == (3, n_actions)
    assert len(episode_returns) == max_episodes
    assert np.all(np.isfinite(policy_losses))
    assert np.all(np.isfinite(grad_norms))

    window = 25
    return_ma = np.convolve(
        episode_returns, np.ones(window) / window, mode="valid"
    )
    fig, axes = plt.subplots(2, 2, figsize=(11, 7))
    axes[0, 0].plot(episode_returns, alpha=0.3)
    axes[0, 0].plot(np.arange(window - 1, max_episodes), return_ma)
    axes[0, 0].set_title("Episode return")
    axes[0, 1].plot(policy_losses, alpha=0.65)
    axes[0, 1].set_title("Policy loss")
    axes[1, 0].plot(entropy_history)
    axes[1, 0].set_title("Mean policy entropy")
    axes[1, 1].plot(grad_norms, alpha=0.65)
    axes[1, 1].set_title("Gradient norm")
    for ax in axes.flat:
        ax.grid(alpha=0.3)
        ax.set_xlabel("episode")
    plt.tight_layout()
    plt.show()

    print("device:", device)
    print("greedy evaluation mean/std:", round(float(greedy_returns.mean()), 2), round(float(greedy_returns.std()), 2))
    print("stochastic evaluation mean/std:", round(float(stochastic_returns.mean()), 2), round(float(stochastic_returns.std()), 2))
elif TRAIN_MODEL:
    episode_returns = []
    missing = []
    if not TORCH_AVAILABLE:
        missing.append("torch")
    if not GYM_AVAILABLE:
        missing.append("gymnasium[classic-control]")
    print("跳过REINFORCE训练；请在Jupyter环境安装:", ", ".join(missing))
else:
    episode_returns = []
    print("TRAIN_MODEL=False，已跳过训练。")

~~~

~~~python
RUN_OPTIONAL = False

if RUN_OPTIONAL and TORCH_AVAILABLE and GYM_AVAILABLE:
    # 查看同一状态下策略概率与贪心动作
    probe_states = torch.tensor(
        [[0.0, 0.0, 0.0, 0.0], [0.0, 0.0, 0.12, 0.0]],
        dtype=torch.float32,
        device=device,
    )
    with torch.no_grad():
        probe_logits = policy(probe_states)
        probe_probs = torch.softmax(probe_logits, dim=1)
        greedy_actions = probe_logits.argmax(dim=1)
    print("probe probabilities:\n", probe_probs.cpu().numpy())
    print("greedy actions:", greedy_actions.cpu().numpy())
    print("训练时从分布采样；贪心评估时才固定选择argmax。")
else:
    print("可选扩展默认关闭，或依赖尚未安装。")

~~~


### 2. PyTorch CartPole REINFORCE

### 3. 可选扩展：概率与argmax

> 可选扩展默认关闭。将`RUN_OPTIONAL=True`后重新运行。

## C. 结果解释

- 采样频率随样本数增大逐渐接近策略概率，但不会完全相等；
- REINFORCE的loss不要求单调下降，因为每个回合的轨迹和回报都不同；
- 策略熵下降表示分布变得更确定，但过早下降可能造成探索不足；
- 贪心评估与随机评估回答不同问题，应明确报告使用哪一种；
- 单个随机种子的成功不能证明算法稳定，后续应进行多种子评估。

## D. 最终检查清单

- [ ] 能区分Q值与动作概率；
- [ ] 能解释训练采样与评估argmax；
- [ ] 能计算折扣回报；
- [ ] 能写出REINFORCE损失；
- [ ] 能记录策略熵与梯度范数；
- [ ] 知道REINFORCE的主要问题是高方差。

**下一课：第64课《Baseline与方差降低：为什么减去基线不改变期望梯度》。**
