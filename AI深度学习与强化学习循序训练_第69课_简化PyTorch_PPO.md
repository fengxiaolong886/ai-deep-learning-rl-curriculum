# AI深度学习与强化学习循序训练

## 第69课：简化PyTorch PPO——rollout、GAE与多轮小批量更新

**阶段：** 策略梯度与策略优化（第63—70课）  
**连续课号：** 第69课  
**建议总用时：** 55分钟  
**核心知识点：** 把PPO的采样、优势估计和参数更新连成完整训练循环  
**关联概念：** 小批量复用与KL提前停止

## 学习目标

1. 说清PPO一次迭代中“先采样、后更新”的数据流。
2. 理解旧策略log概率为何必须随rollout一起保存并保持固定。
3. 用GAE得到Actor优势和Critic价值目标。
4. 对同一rollout执行多轮随机小批量更新。
5. 用评估回报、近似KL、裁剪比例和熵诊断训练。

> 本课使用人工LineWorld环境，不使用外部或金融数据。

---

## 1. 前课回忆与易错点｜5分钟

1. 概率比率$r_t>1$表示新策略怎样改变了已采样动作的概率？
2. 正优势与负优势分别在哪一侧触发PPO的保守裁剪？
3. 为什么PPO裁剪后仍要监控近似KL？

**易错点：** `old_log_probs`不是每个小批量更新后重新计算。它属于生成本轮rollout的旧策略，是这一轮PPO优化的固定参照物。

---

## 2. 核心概念与直观解释｜15分钟

### 2.1 PPO的一次完整迭代

可以把一次迭代理解成五步：

1. 用当前策略与环境交互，收集固定长度rollout。
2. 保存状态、动作、奖励、终止标记、旧log概率和价值预测。
3. 反向计算GAE与价值目标。
4. 打乱rollout，对多个小批量执行若干epoch更新。
5. 丢弃这批数据，用更新后的策略重新采样。

PPO属于on-policy方法。允许多轮复用同一批数据，不代表可以无限期保存旧经验；策略变化越大，这批数据越“过期”。

### 2.2 第一个公式：TD残差

$$
\delta_t=r_{t+1}+\gamma(1-d_{t+1})V(s_{t+1})-V(s_t)
$$

$d_{t+1}=1$表示回合终止，未来价值必须清零。截断与真正终止在更复杂环境中可能需要区别处理；本课LineWorld把达到步数上限也作为本次rollout边界处理。

### 2.3 第二个公式：GAE反向递推

$$
\hat A_t=\delta_t+\gamma\lambda(1-d_{t+1})\hat A_{t+1}
$$

Actor使用标准化后的$\hat A_t$改善梯度尺度；Critic目标使用未标准化的$\hat A_t+V(s_t)$，保持真实价值尺度。

### 2.4 第三个公式：联合损失

$$
\mathcal{L}_{\mathrm{total}}
=-L^{\mathrm{CLIP}}+c_V\mathcal{L}_V-c_H\mathcal{H}(\pi)
$$

- $L^{\mathrm{CLIP}}$：上一课的PPO裁剪代理目标，前面的负号把最大化目标转成最小化损失。
- $\mathcal{L}_V$：Critic的均方误差。
- $\mathcal{H}(\pi)$：策略熵，鼓励保留一定探索。
- $c_V$与$c_H$：平衡三部分尺度的系数。

熵奖励、梯度裁剪和KL提前停止都是稳定训练的辅助手段，但它们解决的问题不同。

### 2.5 为什么要多轮小批量更新

一次rollout的采样成本可能较高，只更新一步会浪费数据；多轮小批量提高样本利用率。但epoch过多会使新策略离旧策略太远。常用折中是：固定较小epoch数，同时监控KL和裁剪比例，必要时提前停止本轮更新。

---

## 3. 三道思考题｜5分钟

1. 为什么每完成一轮PPO更新后，通常要重新与环境交互，而不是把旧rollout永久放入经验回放？
2. 若优势已经标准化，为什么价值目标不能也改成“标准化优势加当前价值”？
3. 增加`update_epochs`可能带来什么收益和风险？哪些指标可帮助判断更新过度？

---

## 4. 主实验与可选扩展｜25分钟

### 4.1 主实验

在七位置LineWorld中实现简化PPO：

1. `collect_rollout`保存旧log概率、价值、奖励和终止标记。
2. `compute_gae_torch`反向计算优势与价值目标。
3. `ppo_update`对每个epoch重新打乱索引，并按小批量更新。
4. 联合优化Actor、Critic和熵奖励，记录KL与裁剪比例。
5. 每次迭代用独立贪心评估回合检查策略，而不是用训练rollout直接报成绩。

**TODO骨架：**

```python
def ppo_update(model, optimizer, batch, advantages, returns):
    advantages = ...  # TODO 1：只标准化Actor使用的优势
    for epoch in range(update_epochs):
        indices = ...  # TODO 2：每个epoch重新打乱
        for mb in minibatches(indices):
            ratios = ...       # TODO 3：用固定old_log_probs
            actor_loss = ...   # TODO 4：PPO裁剪目标
            critic_loss = ...  # TODO 5：拟合未标准化returns
            total_loss = ...   # TODO 6：加入熵奖励
```

**预期检查点：**

- 每个epoch中每条rollout样本恰好被访问一次。
- `old_log_probs`、优势和价值目标在本轮多epoch更新中保持固定。
- GAE在`done=1`处切断递推。
- 训练损失、KL和裁剪比例均为有限值。
- 独立评估回报总体改善，但不要求每次迭代单调上升。

### 4.2 可选扩展

用相同随机种子分别设置`update_epochs=1、4、10`。比较学习速度、近似KL和裁剪比例；每组必须重新初始化模型，才是公平对照。

---

## 5. 复盘与知识关联｜5分钟

1. PPO的旧策略数据只在有限更新周期内复用。
2. rollout必须保存旧log概率，不能在更新过程中重算参照物。
3. GAE产生Actor优势与Critic目标，但两者的标准化规则不同。
4. 小批量多epoch提高样本利用率，也会增加策略漂移风险。
5. 评估回报、KL、裁剪比例和熵需要联合观察。

**下一课：第70课《DQN与PPO比较实验：价值方法和策略方法如何选择》。**

---

# 参考答案与完整实现

> 请先完成上面的思考题和TODO，再阅读本节。

## 思考题答案

1. PPO的比率修正和裁剪只允许有限程度的数据复用；策略持续变化后，旧rollout与当前策略差异过大，会带来明显分布偏移。
2. 标准化优势适合稳定Actor的梯度尺度，但Critic必须拟合环境回报的原始尺度；批次标准化会让价值目标随批次漂移。
3. 更多epoch可提高样本利用率，但也会增大新旧策略差异并过拟合同一批rollout。近似KL、裁剪比例、熵和独立评估回报可用于判断。

## NumPy管线检查

```python
import random
import numpy as np
import matplotlib.pyplot as plt

SEED = 69
random.seed(SEED)
np.random.seed(SEED)


def compute_gae_numpy(rewards, values, next_values, dones, gamma=0.97, lam=0.95):
    rewards = np.asarray(rewards, dtype=np.float64)
    values = np.asarray(values, dtype=np.float64)
    next_values = np.asarray(next_values, dtype=np.float64)
    dones = np.asarray(dones, dtype=np.float64)
    deltas = rewards + gamma * (1.0 - dones) * next_values - values
    advantages = np.zeros_like(deltas)
    running = 0.0
    for t in range(len(deltas) - 1, -1, -1):
        running = deltas[t] + gamma * lam * (1.0 - dones[t]) * running
        advantages[t] = running
    returns = advantages + values
    return advantages, returns, deltas


# 人工rollout：用于检查GAE、终止掩码和小批量索引，不使用外部数据
rewards = np.array([-0.02, -0.02, 1.00, -0.02, -1.00, -0.02])
values = np.array([0.20, 0.25, 0.45, 0.10, -0.30, 0.05])
next_values = np.array([0.25, 0.45, 0.00, -0.30, 0.00, 0.10])
dones = np.array([0, 0, 1, 0, 1, 0], dtype=float)

advantages, returns, deltas = compute_gae_numpy(
    rewards, values, next_values, dones
)
normalized_advantages = (
    advantages - advantages.mean()
) / (advantages.std() + 1e-8)

assert advantages.shape == rewards.shape
assert np.allclose(returns, advantages + values)
assert np.isclose(normalized_advantages.mean(), 0.0, atol=1e-7)
assert np.isclose(normalized_advantages.std(), 1.0, atol=1e-7)

print("TD residuals:", deltas.round(4))
print("GAE advantages:", advantages.round(4))
print("Value targets:", returns.round(4))

# 检查每个epoch都覆盖全部样本，且每个样本恰好出现一次
rng = np.random.default_rng(SEED)
batch_size = len(rewards)
minibatch_size = 2
permutation = rng.permutation(batch_size)
minibatches = [
    permutation[start:start + minibatch_size]
    for start in range(0, batch_size, minibatch_size)
]
recovered = np.concatenate(minibatches)
assert set(recovered.tolist()) == set(range(batch_size))
assert len(recovered) == len(set(recovered.tolist()))
print("One epoch minibatches:", minibatches)

fig, ax = plt.subplots(figsize=(8, 3.8))
ax.plot(advantages, "o-", label="raw advantage")
ax.plot(normalized_advantages, "o-", label="normalized advantage")
ax.axhline(0.0, color="black", linewidth=0.8)
ax.set_xlabel("rollout index")
ax.set_title("GAE before PPO minibatch updates")
ax.grid(alpha=0.3)
ax.legend()
plt.show()

```

## PyTorch完整参考实现

```python
# PyTorch主实验：在人工LineWorld中完成rollout、GAE和多轮小批量PPO更新
try:
    import torch
    import torch.nn as nn
    from torch.distributions import Categorical
    TORCH_AVAILABLE = True
    torch.manual_seed(SEED)
except ImportError:
    TORCH_AVAILABLE = False
    print("当前内核未安装PyTorch；NumPy管线检查仍可完整运行。")


if TORCH_AVAILABLE:
    class LineWorld:
        """七个位置的人工环境；到右端得+1，到左端得-1。"""
        def __init__(self, size=7, max_steps=16):
            self.size = size
            self.max_steps = max_steps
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


    class ActorCritic(nn.Module):
        def __init__(self):
            super().__init__()
            self.trunk = nn.Sequential(nn.Linear(1, 32), nn.Tanh())
            self.actor_head = nn.Linear(32, 2)
            self.critic_head = nn.Linear(32, 1)

        def forward(self, states):
            features = self.trunk(states)
            return self.actor_head(features), self.critic_head(features).squeeze(-1)


    def collect_rollout(env, model, rollout_size, device):
        storage = {key: [] for key in [
            "states", "actions", "rewards", "dones",
            "old_log_probs", "values", "next_values",
        ]}
        state = env.reset()
        for _ in range(rollout_size):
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
                    _, next_value_batch = model(
                        torch.tensor(next_state, dtype=torch.float32, device=device).unsqueeze(0)
                    )
                    next_value = next_value_batch.squeeze(0)

            storage["states"].append(state_tensor.squeeze(0))
            storage["actions"].append(action.squeeze(0))
            storage["rewards"].append(float(reward))
            storage["dones"].append(float(done))
            storage["old_log_probs"].append(old_log_prob.squeeze(0))
            storage["values"].append(value.squeeze(0))
            storage["next_values"].append(next_value)
            state = env.reset() if done else next_state

        return {
            "states": torch.stack(storage["states"]),
            "actions": torch.stack(storage["actions"]),
            "rewards": torch.tensor(storage["rewards"], dtype=torch.float32, device=device),
            "dones": torch.tensor(storage["dones"], dtype=torch.float32, device=device),
            "old_log_probs": torch.stack(storage["old_log_probs"]),
            "values": torch.stack(storage["values"]),
            "next_values": torch.stack(storage["next_values"]),
        }


    def compute_gae_torch(batch, gamma=0.97, lam=0.95):
        with torch.no_grad():
            deltas = (
                batch["rewards"]
                + gamma * (1.0 - batch["dones"]) * batch["next_values"]
                - batch["values"]
            )
            advantages = torch.zeros_like(deltas)
            running = torch.zeros((), device=deltas.device)
            for t in range(len(deltas) - 1, -1, -1):
                running = deltas[t] + gamma * lam * (1.0 - batch["dones"][t]) * running
                advantages[t] = running
            returns = advantages + batch["values"]
        return advantages, returns


    def ppo_update(
        model, optimizer, batch, advantages, returns,
        update_epochs=4, minibatch_size=32, clip_eps=0.2,
        value_coef=0.5, entropy_coef=0.01, target_kl=0.04,
    ):
        advantages = (advantages - advantages.mean()) / (
            advantages.std(unbiased=False) + 1e-8
        )
        batch_size = len(batch["states"])
        metrics = {"loss": [], "kl": [], "clip_fraction": [], "entropy": []}
        early_stop = False

        for _ in range(update_epochs):
            indices = torch.randperm(batch_size, device=batch["states"].device)
            for start in range(0, batch_size, minibatch_size):
                mb = indices[start:start + minibatch_size]
                logits, new_values = model(batch["states"][mb])
                distribution = Categorical(logits=logits)
                new_log_probs = distribution.log_prob(batch["actions"][mb])
                entropy = distribution.entropy().mean()

                ratios = torch.exp(new_log_probs - batch["old_log_probs"][mb])
                unclipped = ratios * advantages[mb]
                clipped = torch.clamp(
                    ratios, 1.0 - clip_eps, 1.0 + clip_eps
                ) * advantages[mb]
                actor_loss = -torch.minimum(unclipped, clipped).mean()
                critic_loss = 0.5 * (new_values - returns[mb]).pow(2).mean()
                total_loss = actor_loss + value_coef * critic_loss - entropy_coef * entropy

                optimizer.zero_grad()
                total_loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 0.5)
                optimizer.step()

                with torch.no_grad():
                    approx_kl = (batch["old_log_probs"][mb] - new_log_probs).mean()
                    clip_fraction = ((ratios - 1.0).abs() > clip_eps).float().mean()
                metrics["loss"].append(float(total_loss.item()))
                metrics["kl"].append(float(approx_kl.item()))
                metrics["clip_fraction"].append(float(clip_fraction.item()))
                metrics["entropy"].append(float(entropy.item()))

                if approx_kl.item() > target_kl:
                    early_stop = True
                    break
            if early_stop:
                break
        return {key: float(np.mean(value)) for key, value in metrics.items()}


    def evaluate(model, episodes, device):
        returns = []
        for _ in range(episodes):
            env = LineWorld()
            state = env.reset()
            total_reward = 0.0
            done = False
            while not done:
                with torch.no_grad():
                    state_tensor = torch.tensor(
                        state, dtype=torch.float32, device=device
                    ).unsqueeze(0)
                    logits, _ = model(state_tensor)
                    action = logits.argmax(dim=-1).item()
                state, reward, done = env.step(action)
                total_reward += reward
            returns.append(total_reward)
        return float(np.mean(returns))


    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = ActorCritic().to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=3e-3)
    env = LineWorld()

    evaluation_returns = []
    mean_kls = []
    clip_fractions = []
    entropies = []

    for iteration in range(90):
        batch = collect_rollout(env, model, rollout_size=192, device=device)
        advantages, returns = compute_gae_torch(batch)
        metrics = ppo_update(model, optimizer, batch, advantages, returns)
        evaluation_returns.append(evaluate(model, episodes=20, device=device))
        mean_kls.append(metrics["kl"])
        clip_fractions.append(metrics["clip_fraction"])
        entropies.append(metrics["entropy"])

    assert model(torch.zeros(3, 1, device=device))[0].shape == (3, 2)
    assert np.all(np.isfinite(evaluation_returns))
    assert np.all(np.isfinite(mean_kls))

    fig, axes = plt.subplots(1, 3, figsize=(13, 3.8))
    axes[0].plot(evaluation_returns)
    axes[0].set_title("Greedy evaluation return")
    axes[1].plot(mean_kls, label="approx KL")
    axes[1].plot(clip_fractions, label="clip fraction")
    axes[1].set_title("Update diagnostics")
    axes[1].legend()
    axes[2].plot(entropies)
    axes[2].set_title("Policy entropy")
    for ax in axes:
        ax.set_xlabel("iteration")
        ax.grid(alpha=0.3)
    plt.tight_layout()
    plt.show()

    print("最后10次平均评估回报:", round(float(np.mean(evaluation_returns[-10:])), 4))
    print("最终平均KL:", round(mean_kls[-1], 5))
    print("最终裁剪比例:", round(clip_fractions[-1], 4))
else:
    print("跳过PyTorch训练；安装PyTorch后可直接重跑本单元。")

```

## 可选扩展

```python
# 可选扩展：检查每轮更新的epoch数如何影响同一批数据的复用程度
RUN_OPTIONAL = False

if RUN_OPTIONAL and TORCH_AVAILABLE:
    print("分别把update_epochs改为1、4、10，并比较评估回报、近似KL和裁剪比例。")
    print("请为每组实验重新初始化模型并保持随机种子一致，避免把前一组训练结果带入后一组。")
else:
    print("可选扩展默认关闭，或当前内核未安装PyTorch。")

```
