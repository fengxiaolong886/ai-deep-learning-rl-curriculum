# AI深度学习与强化学习循序训练

## 第70课：DQN与PPO比较实验——价值方法和策略方法如何选择

**阶段：** 策略梯度与策略优化阶段整合检查点  
**连续课号：** 第70课  
**建议总用时：** 55分钟  
**核心知识点：** 在公平实验协议下比较DQN与PPO  
**关联概念：** off-policy/on-policy与样本利用方式

## 学习目标

1. 从输出、采样和更新目标三个角度区分DQN与PPO。
2. 解释经验回放与rollout多epoch复用的本质区别。
3. 设计相同环境交互预算下的公平对照实验。
4. 用统一评估策略比较学习速度和最终表现。
5. 避免根据单一随机种子得出过强结论。

> 本课使用人工LineWorld环境，不使用金融或外部数据。

---

## 1. 前课回忆与易错点｜5分钟

1. PPO为什么要保存旧策略的log概率？
2. GAE产生的优势和价值目标分别供哪个网络使用？
3. 为什么PPO对同一rollout只能进行有限轮更新？

**易错点：** 比较“训练更新次数”并不公平。DQN一次更新可能只消耗一条新转移，PPO一次更新可能来自整段rollout并包含多个epoch；更可比的横轴是环境交互步数。

---

## 2. 核心概念与直观解释｜15分钟

### 2.1 两种方法在学什么

| 维度 | DQN | PPO |
|---|---|---|
| 网络输出 | 每个离散动作的$Q(s,a)$ | 动作分布$\pi(a\mid s)$与状态价值$V(s)$ |
| 行为方式 | 常用$\epsilon$-greedy | 从随机策略分布采样 |
| 数据属性 | off-policy，可用经验回放 | on-policy，只有限复用近期rollout |
| 主要目标 | 减小TD目标与当前Q值的误差 | 提高裁剪策略目标并拟合价值基线 |
| 动作空间 | 典型DQN要求离散动作 | 可扩展到离散或连续动作 |

### 2.2 第一个公式：DQN的TD目标

$$
y_t=r_{t+1}+\gamma(1-d_{t+1})\max_{a'}Q_{\mathrm{target}}(s_{t+1},a')
$$

DQN学习动作价值，再用最大Q值选择动作。经验回放允许反复抽取过去转移，目标网络降低自举目标快速移动造成的不稳定。

### 2.3 第二个公式：PPO裁剪目标

$$
L^{\mathrm{CLIP}}=\mathbb{E}_t\left[\min\left(r_t\hat A_t,\operatorname{clip}(r_t,1-\epsilon,1+\epsilon)\hat A_t\right)\right]
$$

PPO直接优化策略概率，同时用Critic估计价值、用GAE估计优势。近期rollout可以做少量epoch，但策略变化过大后就应重新采样。

### 2.4 公平比较必须统一什么

1. 相同环境、状态表示、动作集合和奖励。
2. 相同环境交互总步数与评估间隔。
3. 相同评估回合数，并关闭训练探索：DQN取贪心动作，PPO也取最大概率动作。
4. 多个随机种子，报告均值与波动，而不是只展示最好结果。
5. 同时报告样本效率、稳定性、计算成本和实现复杂度。

本课单次运行用于理解流程，不足以宣布某算法“更好”。不同任务、网络、超参数与随机种子都会改变结果。

### 2.5 如何选择

- 离散动作、希望充分利用旧数据：DQN及其变体通常是自然起点。
- 连续动作或希望直接学习随机策略：PPO更自然。
- 环境交互昂贵：需特别关注样本效率，基础PPO可能并非最佳。
- 训练稳定与工程成熟度重要：PPO常作为可靠基线，但仍需要诊断。

---

## 3. 三道思考题｜5分钟

1. 为什么按“梯度更新次数”比较DQN与PPO容易误导？
2. DQN可以长期使用经验回放，而PPO为何不能把很久以前的rollout无限复用？
3. 若一条DQN曲线优于一条PPO曲线，为什么仍不能断言DQN总体更好？

---

## 4. 主实验与可选扩展｜25分钟

### 4.1 主实验

在同一个七位置LineWorld中：

1. 实现DQN：Q网络、经验回放、目标网络和$\epsilon$衰减。
2. 实现PPO：Actor-Critic、rollout、GAE和多epoch小批量更新。
3. 两者使用相同的12,000个环境交互步数。
4. 每600步进行独立贪心评估，统一回合数。
5. 绘制评估回报；另画DQN的$\epsilon$与PPO的策略熵，注意二者量纲不同，只用于观察各自探索变化。

**TODO检查清单：**

```python
# TODO 1：DQN目标必须使用target网络且处理done掩码
# TODO 2：PPO的old_log_probs必须在多epoch更新中固定
# TODO 3：横轴统一为environment interactions
# TODO 4：评估时两个算法都关闭训练探索
# TODO 5：不要用训练回报代替统一评估回报
```

**预期检查点：**

- 两条评估曲线从0步开始，最后都到相同总步数。
- DQN回放缓冲区存储过去转移；PPO每轮更新后丢弃旧rollout。
- 所有损失与评估回报为有限值。
- 简单环境中两者都可能学会向右，但曲线不必单调，也不保证同一方法每次领先。

### 4.2 可选扩展

用5个随机种子重复实验，绘制均值与标准误带。固定环境预算、评估设置和超参数搜索预算，避免只为某一算法精调。

---

## 5. 复盘与知识关联｜5分钟

1. DQN学习动作价值，PPO直接学习策略并配合价值基线。
2. DQN的off-policy回放提高旧数据利用率；PPO只有限复用近期数据。
3. 公平比较要统一环境交互预算，而不是更新次数。
4. 单随机种子只适合调试，不适合下总体结论。
5. 算法选择取决于动作空间、交互成本、稳定性和工程约束。

**下一课：第71课《奖励设计与探索：让智能体学对目标而不是钻空子》。**

---

# 参考答案与完整实现

> 请先完成思考题与TODO检查，再运行参考实现。

## 思考题答案

1. 两种算法每次更新消耗和复用的数据量不同；同样的更新次数不代表同样的环境成本或信息量。
2. DQN用TD目标进行off-policy学习；PPO依赖新旧策略概率比率，策略差异过大后旧数据会产生严重分布偏移。
3. 单条曲线混合了随机种子、超参数和偶然性。还需多随机种子、公平搜索预算及不确定性报告。

## NumPy公平协议检查

```python
import random
import numpy as np
import matplotlib.pyplot as plt

SEED = 70
random.seed(SEED)
np.random.seed(SEED)


def moving_average(values, window=3):
    values = np.asarray(values, dtype=float)
    if len(values) < window:
        return values.copy()
    kernel = np.ones(window) / window
    return np.convolve(values, kernel, mode="valid")


# 公平比较协议的最小检查：横轴必须使用环境交互步数，而不是update次数
evaluation_steps = np.arange(0, 12_001, 600)
assert evaluation_steps[0] == 0
assert np.all(np.diff(evaluation_steps) == 600)

# 以下曲线只是“模拟诊断示例”，不是训练结果；用于练习均值和不确定性带
rng = np.random.default_rng(SEED)
n_seeds = 5
progress = evaluation_steps / evaluation_steps[-1]
dqn_runs = np.clip(
    -0.3 + 1.25 * (1.0 - np.exp(-4.5 * progress))[None, :]
    + rng.normal(0.0, 0.10, size=(n_seeds, len(progress))),
    -1.0,
    1.0,
)
ppo_runs = np.clip(
    -0.2 + 1.15 * (1.0 - np.exp(-3.2 * progress))[None, :]
    + rng.normal(0.0, 0.07, size=(n_seeds, len(progress))),
    -1.0,
    1.0,
)

def mean_and_se(runs):
    mean = runs.mean(axis=0)
    se = runs.std(axis=0, ddof=1) / np.sqrt(runs.shape[0])
    return mean, se

dqn_mean, dqn_se = mean_and_se(dqn_runs)
ppo_mean, ppo_se = mean_and_se(ppo_runs)
assert dqn_mean.shape == evaluation_steps.shape
assert ppo_mean.shape == evaluation_steps.shape

fig, ax = plt.subplots(figsize=(8, 4))
for mean, se, label, color in [
    (dqn_mean, dqn_se, "DQN simulated example", "tab:blue"),
    (ppo_mean, ppo_se, "PPO simulated example", "tab:orange"),
]:
    ax.plot(evaluation_steps, mean, label=label, color=color)
    ax.fill_between(evaluation_steps, mean - se, mean + se, color=color, alpha=0.2)
ax.set_xlabel("environment interactions")
ax.set_ylabel("greedy evaluation return")
ax.set_title("Compare algorithms on the same x-axis and across seeds")
ax.grid(alpha=0.3)
ax.legend()
plt.show()

print("协议检查通过：相同环境步数、相同评估间隔、跨随机种子汇总。")
print("注意：本单元曲线仅为模拟示例；真实训练结果由后续PyTorch单元产生。")

```

## PyTorch完整比较实现

```python
# PyTorch主实验：在相同LineWorld、相同交互预算下比较DQN与PPO
try:
    import copy
    from collections import deque
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    from torch.distributions import Categorical
    TORCH_AVAILABLE = True
    torch.manual_seed(SEED)
except ImportError:
    TORCH_AVAILABLE = False
    print("当前内核未安装PyTorch；NumPy协议检查仍可完整运行。")


if TORCH_AVAILABLE:
    class LineWorld:
        def __init__(self, size=7, max_steps=16, seed=0):
            self.size = size
            self.max_steps = max_steps
            self.rng = np.random.default_rng(seed)
            self.reset()

        def observation(self):
            center = (self.size - 1) / 2.0
            return np.array([(self.position - center) / center], dtype=np.float32)

        def reset(self):
            self.position = self.size // 2
            self.steps = 0
            return self.observation()

        def step(self, action):
            self.position += 1 if int(action) == 1 else -1
            self.position = int(np.clip(self.position, 0, self.size - 1))
            self.steps += 1
            terminated = self.position in (0, self.size - 1)
            truncated = self.steps >= self.max_steps and not terminated
            done = terminated or truncated
            reward = 1.0 if self.position == self.size - 1 else (
                -1.0 if self.position == 0 else -0.02
            )
            return self.observation(), reward, done


    def evaluate_policy(action_fn, seed, episodes=30):
        env = LineWorld(seed=seed)
        returns = []
        for _ in range(episodes):
            state = env.reset()
            total = 0.0
            done = False
            while not done:
                action = action_fn(state)
                state, reward, done = env.step(action)
                total += reward
            returns.append(total)
        return float(np.mean(returns))


    class QNet(nn.Module):
        def __init__(self):
            super().__init__()
            self.net = nn.Sequential(nn.Linear(1, 32), nn.ReLU(), nn.Linear(32, 2))

        def forward(self, states):
            return self.net(states)


    class ActorCritic(nn.Module):
        def __init__(self):
            super().__init__()
            self.trunk = nn.Sequential(nn.Linear(1, 32), nn.Tanh())
            self.actor = nn.Linear(32, 2)
            self.critic = nn.Linear(32, 1)

        def forward(self, states):
            features = self.trunk(states)
            return self.actor(features), self.critic(features).squeeze(-1)


    class ReplayBuffer:
        def __init__(self, capacity=5000):
            self.data = deque(maxlen=capacity)

        def add(self, transition):
            self.data.append(transition)

        def sample(self, batch_size, rng):
            indices = rng.choice(len(self.data), batch_size, replace=False)
            columns = list(zip(*(self.data[index] for index in indices)))
            return columns

        def __len__(self):
            return len(self.data)


    def train_dqn(total_steps, eval_interval, seed, device):
        rng = np.random.default_rng(seed)
        env = LineWorld(seed=seed)
        online = QNet().to(device)
        target = copy.deepcopy(online).to(device)
        optimizer = torch.optim.Adam(online.parameters(), lr=2e-3)
        replay = ReplayBuffer()
        state = env.reset()
        eval_steps, eval_returns, epsilons = [0], [], []

        def greedy_action(observation):
            with torch.no_grad():
                tensor = torch.tensor(observation, dtype=torch.float32, device=device).unsqueeze(0)
                return int(online(tensor).argmax(dim=1).item())

        eval_returns.append(evaluate_policy(greedy_action, seed + 1000))
        epsilons.append(1.0)

        for step in range(1, total_steps + 1):
            epsilon = max(0.05, 1.0 - step / (0.6 * total_steps))
            action = int(rng.integers(2)) if rng.random() < epsilon else greedy_action(state)
            next_state, reward, done = env.step(action)
            replay.add((state.copy(), action, reward, next_state.copy(), float(done)))
            state = env.reset() if done else next_state

            if len(replay) >= 128:
                states, actions, rewards, next_states, dones = replay.sample(64, rng)
                states = torch.tensor(np.asarray(states), dtype=torch.float32, device=device)
                actions = torch.tensor(actions, dtype=torch.long, device=device)
                rewards = torch.tensor(rewards, dtype=torch.float32, device=device)
                next_states = torch.tensor(np.asarray(next_states), dtype=torch.float32, device=device)
                dones = torch.tensor(dones, dtype=torch.float32, device=device)
                chosen_q = online(states).gather(1, actions[:, None]).squeeze(1)
                with torch.no_grad():
                    target_q = rewards + 0.97 * (1.0 - dones) * target(next_states).max(1).values
                loss = F.smooth_l1_loss(chosen_q, target_q)
                optimizer.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(online.parameters(), 1.0)
                optimizer.step()

            if step % 200 == 0:
                target.load_state_dict(online.state_dict())
            if step % eval_interval == 0:
                eval_steps.append(step)
                eval_returns.append(evaluate_policy(greedy_action, seed + 1000))
                epsilons.append(epsilon)
        return np.array(eval_steps), np.array(eval_returns), np.array(epsilons)


    def compute_gae(batch, gamma=0.97, lam=0.95):
        with torch.no_grad():
            deltas = batch["rewards"] + gamma * (1.0 - batch["dones"]) * batch["next_values"] - batch["values"]
            advantages = torch.zeros_like(deltas)
            running = torch.zeros((), device=deltas.device)
            for t in range(len(deltas) - 1, -1, -1):
                running = deltas[t] + gamma * lam * (1.0 - batch["dones"][t]) * running
                advantages[t] = running
            returns = advantages + batch["values"]
        return advantages, returns


    def train_ppo(total_steps, eval_interval, seed, device):
        env = LineWorld(seed=seed)
        model = ActorCritic().to(device)
        optimizer = torch.optim.Adam(model.parameters(), lr=3e-3)
        # 200整除600，使PPO与DQN在完全相同的环境步数上评估
        rollout_size = 200
        state = env.reset()
        env_steps = 0
        eval_steps, eval_returns, entropies = [0], [], []

        def greedy_action(observation):
            with torch.no_grad():
                tensor = torch.tensor(observation, dtype=torch.float32, device=device).unsqueeze(0)
                logits, _ = model(tensor)
                return int(logits.argmax(dim=1).item())

        eval_returns.append(evaluate_policy(greedy_action, seed + 1000))
        entropies.append(np.log(2.0))

        while env_steps < total_steps:
            length = min(rollout_size, total_steps - env_steps)
            storage = {key: [] for key in ["states", "actions", "rewards", "dones", "old_log_probs", "values", "next_values"]}
            for _ in range(length):
                state_tensor = torch.tensor(state, dtype=torch.float32, device=device).unsqueeze(0)
                with torch.no_grad():
                    logits, value = model(state_tensor)
                    distribution = Categorical(logits=logits)
                    action = distribution.sample()
                    old_log_prob = distribution.log_prob(action)
                next_state, reward, done = env.step(action.item())
                with torch.no_grad():
                    if done:
                        next_value = torch.zeros((), device=device)
                    else:
                        next_tensor = torch.tensor(next_state, dtype=torch.float32, device=device).unsqueeze(0)
                        _, next_value_batch = model(next_tensor)
                        next_value = next_value_batch.squeeze(0)
                for key, item in [
                    ("states", state_tensor.squeeze(0)), ("actions", action.squeeze(0)),
                    ("rewards", float(reward)), ("dones", float(done)),
                    ("old_log_probs", old_log_prob.squeeze(0)), ("values", value.squeeze(0)),
                    ("next_values", next_value),
                ]:
                    storage[key].append(item)
                state = env.reset() if done else next_state
                env_steps += 1

            batch = {
                "states": torch.stack(storage["states"]),
                "actions": torch.stack(storage["actions"]),
                "rewards": torch.tensor(storage["rewards"], dtype=torch.float32, device=device),
                "dones": torch.tensor(storage["dones"], dtype=torch.float32, device=device),
                "old_log_probs": torch.stack(storage["old_log_probs"]),
                "values": torch.stack(storage["values"]),
                "next_values": torch.stack(storage["next_values"]),
            }
            advantages, returns = compute_gae(batch)
            advantages = (advantages - advantages.mean()) / (advantages.std(unbiased=False) + 1e-8)

            recent_entropy = 0.0
            for _ in range(4):
                indices = torch.randperm(length, device=device)
                for start in range(0, length, 50):
                    mb = indices[start:start + 50]
                    logits, values = model(batch["states"][mb])
                    distribution = Categorical(logits=logits)
                    new_log_probs = distribution.log_prob(batch["actions"][mb])
                    ratios = torch.exp(new_log_probs - batch["old_log_probs"][mb])
                    unclipped = ratios * advantages[mb]
                    clipped = torch.clamp(ratios, 0.8, 1.2) * advantages[mb]
                    actor_loss = -torch.minimum(unclipped, clipped).mean()
                    critic_loss = 0.5 * (values - returns[mb]).pow(2).mean()
                    entropy = distribution.entropy().mean()
                    loss = actor_loss + 0.5 * critic_loss - 0.01 * entropy
                    optimizer.zero_grad()
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(model.parameters(), 0.5)
                    optimizer.step()
                    recent_entropy = float(entropy.item())

            if env_steps // eval_interval > eval_steps[-1] // eval_interval:
                eval_steps.append(env_steps)
                eval_returns.append(evaluate_policy(greedy_action, seed + 1000))
                entropies.append(recent_entropy)
        return np.array(eval_steps), np.array(eval_returns), np.array(entropies)


    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    TOTAL_STEPS = 12_000
    EVAL_INTERVAL = 600

    torch.manual_seed(SEED)
    dqn_steps, dqn_returns, dqn_epsilon = train_dqn(TOTAL_STEPS, EVAL_INTERVAL, SEED, device)
    torch.manual_seed(SEED)
    ppo_steps, ppo_returns, ppo_entropy = train_ppo(TOTAL_STEPS, EVAL_INTERVAL, SEED, device)

    assert dqn_steps[0] == 0 and ppo_steps[0] == 0
    assert dqn_steps[-1] == TOTAL_STEPS and ppo_steps[-1] == TOTAL_STEPS
    assert np.all(np.isfinite(dqn_returns)) and np.all(np.isfinite(ppo_returns))

    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    axes[0].plot(dqn_steps, dqn_returns, "o-", label="DQN")
    axes[0].plot(ppo_steps, ppo_returns, "o-", label="PPO")
    axes[0].set_xlabel("environment interactions")
    axes[0].set_ylabel("greedy evaluation return")
    axes[0].set_title("Same environment-step budget")
    axes[0].legend()
    axes[1].plot(dqn_steps, dqn_epsilon, label="DQN epsilon")
    axes[1].plot(ppo_steps, ppo_entropy, label="PPO entropy")
    axes[1].set_xlabel("environment interactions")
    axes[1].set_title("Exploration diagnostics")
    axes[1].legend()
    for ax in axes:
        ax.grid(alpha=0.3)
    plt.tight_layout()
    plt.show()

    print("DQN final evaluation return:", round(float(dqn_returns[-1]), 4))
    print("PPO final evaluation return:", round(float(ppo_returns[-1]), 4))
else:
    print("跳过PyTorch对比训练；安装PyTorch后可直接重跑本单元。")

```

## 可选扩展

```python
# 可选扩展：多随机种子公平比较
RUN_OPTIONAL = False

if RUN_OPTIONAL and TORCH_AVAILABLE:
    print("建议用seeds=[70, 71, 72, 73, 74]重复完整实验。")
    print("汇总每个评估点的均值与标准误，不要只挑最好的一条曲线。")
else:
    print("可选扩展默认关闭，或当前内核未安装PyTorch。")

```
