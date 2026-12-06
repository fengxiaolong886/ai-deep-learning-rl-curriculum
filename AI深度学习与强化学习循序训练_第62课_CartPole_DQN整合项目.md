# AI深度学习与强化学习循序训练

## 第62课：CartPole DQN整合项目——从交互采样到稳定训练

**阶段：** 深度强化学习 DQN（第56—62课）  
**连续课号：** 第62课（第61课已成功交付；交付不代表已经完成学习）  
**建议总用时：** 55分钟  
**核心知识点：** 将Q网络、经验回放、目标网络、$\epsilon$-greedy和训练诊断整合成完整DQN循环。  
**关联概念：** 训练表现与独立评估。

## 学习目标

1. 读懂CartPole的四维状态、两个动作及终止条件。
2. 把环境交互、经验存储、小批量TD更新和目标网络同步串成完整流程。
3. 正确处理Gymnasium的`terminated`与`truncated`。
4. 记录回报、TD损失、绝对TD误差、梯度范数和探索率。
5. 用独立种子的贪心策略回合评估训练结果，而不是只看训练曲线。

> 本课使用Gymnasium的CartPole-v1模拟环境，不涉及金融数据。训练结果受随机种子和依赖版本影响，不要求一次达到固定分数。

---

## 1. 前课回忆与易错点｜5分钟

回忆第61课：

1. 为什么TD loss下降不能单独证明策略变好？
2. Q值尺度为什么要结合奖励范围和$\gamma$解释？
3. 梯度裁剪解决的是根因还是单次更新风险？

**易错点：** CartPole每步奖励通常为1，训练回报增长很直观，但训练回报包含探索动作；正式评估应关闭探索，并使用未参与训练的种子。

---

## 2. 核心概念与直观解释｜15分钟

### 2.1 CartPole任务

状态包含小车位置、小车速度、杆角度和杆角速度；动作只有向左或向右施力。目标是尽可能长时间保持杆不倒。`CartPole-v1`单回合最多500步。

### 2.2 DQN更新

从经验回放采样转移，目标为：

$$
y_i=r_i+\gamma(1-d_i)\max_{a'}Q_{\theta^-}(s'_i,a')
$$

在线网络预测$Q_\theta(s_i,a_i)$，用Huber损失拟合$y_i$；目标网络每隔固定步数从在线网络复制参数。

### 2.3 探索率衰减

本实验使用指数衰减：

$$
\epsilon_t=\epsilon_{\min}+(\epsilon_{\max}-\epsilon_{\min})e^{-t/\lambda}
$$

$t$是环境步数，$\lambda$控制衰减速度。训练时以概率$\epsilon_t$随机行动，否则选择Q值最大的动作。评估时使用$\epsilon=0$。

### 2.4 一次环境步的顺序

1. 根据当前状态和$\epsilon$选动作；
2. 调用`env.step(action)`得到下一状态与奖励；
3. 把转移存入回放缓冲区；
4. warm-up结束后随机采样并更新在线网络；
5. 到达同步间隔时复制到目标网络；
6. 回合结束后记录回报并重新`reset`。

### 2.5 `terminated`与`truncated`

- `terminated`：任务本身达到终止条件，例如杆倒下；
- `truncated`：外部时间限制等原因结束。

本课为了保持实现简洁，将两者都视为回合结束，并在TD目标中屏蔽下一状态价值。更严格的研究实现可以区分时间限制截断是否仍应自举。

---

## 3. 三道思考题｜5分钟

1. 为什么不能从训练开始的第一条经验就立即做大批量更新？
2. 评估阶段为什么应关闭$\epsilon$-greedy探索，并使用不同随机种子？
3. 若训练回报上升但独立评估回报波动很大，你会增加训练轮数、增加评估回合，还是直接修改网络？说明顺序。

先独立回答，再查看文末答案。

---

## 4. 主实验：训练并评估CartPole DQN｜25分钟

### 4.1 环境依赖

在自己的Jupyter环境中需要：

~~~bash
pip install torch "gymnasium[classic-control]" matplotlib
~~~

### 4.2 TODO

1. 完成`ReplayBuffer.add`和`sample`；
2. 实现$\epsilon$衰减与动作选择；
3. 用`gather`取得实际动作Q值；
4. 用目标网络和`no_grad()`构造TD目标；
5. 加入warm-up、梯度裁剪和目标网络同步；
6. 训练结束后执行20个无探索评估回合。

~~~python
# TODO：实际动作对应的Q值
chosen_q = online_net(states).gather(...)

with torch.no_grad():
    # TODO：由目标网络生成下一状态最大Q值
    next_q = ...
    targets = rewards + gamma * (~dones).float() * next_q

# TODO：按固定环境步数同步目标网络
if total_steps % target_sync_interval == 0:
    ...
~~~

### 4.3 检查点

- 状态维度为4，动作数为2；
- 回放批次状态形状为$(B,4)$，动作为$(B,)$；
- Q网络输出形状为$(B,2)$；
- 训练开始前两张网络参数完全一致；
- 目标网络没有梯度；
- loss与梯度范数全部为有限数；
- 训练与评估使用不同种子，评估阶段不随机探索。

### 4.4 可选扩展

用另一组评估种子再运行20个回合，只比较两组评估均值和标准差，不回头修改模型。观察策略评估对种子的敏感性。

---

## 5. 复盘与知识关联｜5分钟

1. DQN由多个简单组件组成，稳定性来自它们共同正确工作。
2. warm-up保证更新前缓冲区具有一定覆盖。
3. 经验回放打乱样本，目标网络减缓移动目标。
4. $\epsilon$-greedy只用于训练探索，评估使用贪心动作。
5. 训练曲线、诊断指标和独立评估必须联合判断。
6. 下一阶段将转向策略梯度，直接优化动作概率而不是先学习Q值。

---

# 参考答案与完整可运行实现

## A. 思考题答案

1. 初期经验数量太少且高度相似，大批量采样无法提供足够多样性；warm-up让回放缓冲区先积累一段交互数据。
2. 关闭探索才能评估当前贪心策略本身；不同种子减少只在训练初始条件上表现好的偶然性。
3. 先增加评估回合和随机种子，确认波动是否只是评估噪声；再检查训练诊断与学习曲线；最后才基于证据修改训练长度或模型。

## B. 完整参考实现

### 1. 依赖、探索率与经验回放

~~~python
import random
from collections import deque

import numpy as np
import matplotlib.pyplot as plt

SEED = 62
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
    print("当前内核未安装PyTorch。")

try:
    import gymnasium as gym
    GYM_AVAILABLE = True
except ImportError:
    GYM_AVAILABLE = False
    print("当前内核未安装Gymnasium。")


def epsilon_by_step(step, start=1.0, end=0.05, decay=18_000):
    return end + (start - end) * np.exp(-step / decay)


class ReplayBuffer:
    def __init__(self, capacity, state_dim, seed=SEED):
        self.capacity = int(capacity)
        self.state_dim = int(state_dim)
        self.rng = np.random.default_rng(seed)
        self.states = np.empty((capacity, state_dim), dtype=np.float32)
        self.actions = np.empty(capacity, dtype=np.int64)
        self.rewards = np.empty(capacity, dtype=np.float32)
        self.next_states = np.empty((capacity, state_dim), dtype=np.float32)
        self.dones = np.empty(capacity, dtype=np.bool_)
        self.position = 0
        self.size = 0

    def __len__(self):
        return self.size

    def add(self, state, action, reward, next_state, done):
        index = self.position
        self.states[index] = state
        self.actions[index] = action
        self.rewards[index] = reward
        self.next_states[index] = next_state
        self.dones[index] = done
        self.position = (self.position + 1) % self.capacity
        self.size = min(self.size + 1, self.capacity)

    def sample(self, batch_size):
        if self.size < batch_size:
            raise ValueError("经验数量少于batch_size")
        indices = self.rng.choice(self.size, batch_size, replace=False)
        return (
            self.states[indices].copy(),
            self.actions[indices].copy(),
            self.rewards[indices].copy(),
            self.next_states[indices].copy(),
            self.dones[indices].copy(),
        )


# 不依赖Gym或PyTorch的基础检查
eps_values = np.array([epsilon_by_step(step) for step in range(40_001)])
assert np.all(np.diff(eps_values) <= 1e-12)
assert 0.05 <= eps_values[-1] < eps_values[0] <= 1.0

buffer_check = ReplayBuffer(capacity=10, state_dim=4)
for index in range(12):
    state = np.full(4, index, dtype=np.float32)
    buffer_check.add(state, index % 2, 1.0, state + 1, index == 11)
assert len(buffer_check) == 10
batch_check = buffer_check.sample(4)
assert batch_check[0].shape == (4, 4)
assert batch_check[1].shape == (4,)

plt.figure(figsize=(7, 3.5))
plt.plot(eps_values)
plt.xlabel("environment step")
plt.ylabel("epsilon")
plt.title("Exponential exploration schedule")
plt.grid(alpha=0.3)
plt.show()

print("基础组件检查通过")
print("torch available:", TORCH_AVAILABLE)
print("gymnasium available:", GYM_AVAILABLE)

~~~

~~~python
TRAIN_MODEL = True

if TRAIN_MODEL and TORCH_AVAILABLE and GYM_AVAILABLE:
    class QNetwork(nn.Module):
        def __init__(self, state_dim, n_actions, hidden_dim=128):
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


    def select_action(network, state, epsilon, n_actions, rng, device):
        if rng.random() < epsilon:
            return int(rng.integers(n_actions))
        state_tensor = torch.as_tensor(
            state, dtype=torch.float32, device=device
        ).unsqueeze(0)
        with torch.no_grad():
            return int(network(state_tensor).argmax(dim=1).item())


    def optimize_dqn(
        online_net, target_net, optimizer, replay_buffer,
        batch_size, gamma, device
    ):
        states, actions, rewards, next_states, dones = replay_buffer.sample(
            batch_size
        )
        states = torch.as_tensor(states, device=device)
        actions = torch.as_tensor(actions, device=device)
        rewards = torch.as_tensor(rewards, device=device)
        next_states = torch.as_tensor(next_states, device=device)
        dones = torch.as_tensor(dones, device=device)

        chosen_q = online_net(states).gather(1, actions[:, None]).squeeze(1)
        with torch.no_grad():
            next_q = target_net(next_states).max(dim=1).values
            targets = rewards + gamma * (~dones).float() * next_q

        td_error = targets - chosen_q
        loss = F.smooth_l1_loss(chosen_q, targets)
        optimizer.zero_grad()
        loss.backward()
        grad_norm = torch.nn.utils.clip_grad_norm_(
            online_net.parameters(), max_norm=10.0
        )
        optimizer.step()
        return float(loss.item()), float(torch.mean(torch.abs(td_error)).item()), float(grad_norm)


    def evaluate_policy(network, episodes, seed, device):
        eval_env = gym.make("CartPole-v1")
        returns = []
        network.eval()
        for episode in range(episodes):
            state, _ = eval_env.reset(seed=seed + episode)
            total_reward = 0.0
            terminated = truncated = False
            while not (terminated or truncated):
                state_tensor = torch.as_tensor(
                    state, dtype=torch.float32, device=device
                ).unsqueeze(0)
                with torch.no_grad():
                    action = int(network(state_tensor).argmax(dim=1).item())
                state, reward, terminated, truncated, _ = eval_env.step(action)
                total_reward += reward
            returns.append(total_reward)
        eval_env.close()
        network.train()
        return np.asarray(returns, dtype=np.float32)


    env = gym.make("CartPole-v1")
    state, _ = env.reset(seed=SEED)
    env.action_space.seed(SEED)
    state_dim = env.observation_space.shape[0]
    n_actions = env.action_space.n
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    online_net = QNetwork(state_dim, n_actions).to(device)
    target_net = QNetwork(state_dim, n_actions).to(device)
    target_net.load_state_dict(online_net.state_dict())
    target_net.eval()
    for parameter in target_net.parameters():
        parameter.requires_grad_(False)

    optimizer = torch.optim.Adam(online_net.parameters(), lr=1e-3)
    replay_buffer = ReplayBuffer(capacity=50_000, state_dim=state_dim, seed=SEED)
    rng = np.random.default_rng(SEED)

    gamma = 0.99
    batch_size = 64
    warmup_steps = 1_000
    target_sync_interval = 250
    max_episodes = 250
    total_steps = 0

    episode_returns = []
    losses = []
    abs_td_errors = []
    grad_norms = []
    epsilon_history = []

    for episode in range(max_episodes):
        state, _ = env.reset(seed=SEED + episode)
        episode_return = 0.0
        terminated = truncated = False

        while not (terminated or truncated):
            epsilon = epsilon_by_step(total_steps)
            action = select_action(
                online_net, state, epsilon, n_actions, rng, device
            )
            next_state, reward, terminated, truncated, _ = env.step(action)
            done = terminated or truncated
            replay_buffer.add(state, action, reward, next_state, done)
            state = next_state
            episode_return += reward
            total_steps += 1

            if len(replay_buffer) >= warmup_steps:
                loss, abs_td, grad_norm = optimize_dqn(
                    online_net, target_net, optimizer, replay_buffer,
                    batch_size, gamma, device
                )
                losses.append(loss)
                abs_td_errors.append(abs_td)
                grad_norms.append(grad_norm)

                if total_steps % target_sync_interval == 0:
                    target_net.load_state_dict(online_net.state_dict())

            epsilon_history.append(epsilon)

        episode_returns.append(episode_return)

    env.close()
    evaluation_returns = evaluate_policy(
        online_net, episodes=20, seed=SEED + 10_000, device=device
    )

    assert online_net(torch.zeros(3, state_dim, device=device)).shape == (3, n_actions)
    assert len(episode_returns) == max_episodes
    assert np.all(np.isfinite(losses))
    assert np.all(np.isfinite(grad_norms))
    assert all(parameter.grad is None for parameter in target_net.parameters())

    return_window = 20
    return_ma = np.convolve(
        episode_returns, np.ones(return_window) / return_window, mode="valid"
    )
    fig, axes = plt.subplots(2, 2, figsize=(11, 7))
    axes[0, 0].plot(episode_returns, alpha=0.35, label="episode return")
    axes[0, 0].plot(
        np.arange(return_window - 1, len(episode_returns)), return_ma,
        label="20-episode mean"
    )
    axes[0, 0].set_title("Training return")
    axes[0, 0].legend()
    axes[0, 1].plot(losses, alpha=0.65)
    axes[0, 1].set_title("Huber TD loss")
    axes[1, 0].plot(abs_td_errors, alpha=0.65)
    axes[1, 0].set_title("Mean absolute TD error")
    axes[1, 1].plot(epsilon_history)
    axes[1, 1].set_title("Exploration epsilon")
    for ax in axes.flat:
        ax.grid(alpha=0.3)
        ax.set_xlabel("update / episode")
    plt.tight_layout()
    plt.show()

    print("device:", device)
    print("total environment steps:", total_steps)
    print("evaluation returns:", evaluation_returns.tolist())
    print("evaluation mean:", round(float(evaluation_returns.mean()), 2))
    print("evaluation std:", round(float(evaluation_returns.std()), 2))
elif TRAIN_MODEL:
    episode_returns = []
    losses = []
    missing = []
    if not TORCH_AVAILABLE:
        missing.append("torch")
    if not GYM_AVAILABLE:
        missing.append("gymnasium[classic-control]")
    print("跳过CartPole训练；请在Jupyter环境安装:", ", ".join(missing))
else:
    episode_returns = []
    losses = []
    print("TRAIN_MODEL=False，已跳过训练。")

~~~

~~~python
RUN_OPTIONAL = False

if RUN_OPTIONAL and TORCH_AVAILABLE and GYM_AVAILABLE:
    # 不重新调参，只用不同评估种子检查策略结果的随机性
    second_evaluation = evaluate_policy(
        online_net, episodes=20, seed=SEED + 20_000, device=device
    )
    print("第二组评估均值:", round(float(second_evaluation.mean()), 2))
    print("第二组评估标准差:", round(float(second_evaluation.std()), 2))
    print("两组评估均值差:", round(float(
        second_evaluation.mean() - evaluation_returns.mean()
    ), 2))
else:
    print("可选扩展默认关闭，或依赖尚未安装。")

~~~


### 2. 完整DQN训练与评估

### 3. 可选扩展：第二组评估种子

> 可选扩展默认关闭。将`RUN_OPTIONAL=True`后重新运行。

## C. 结果解释

- 不同随机种子下训练速度会有明显差异，不要用一次运行判断算法优劣；
- 训练回报包含探索噪声，通常比无探索评估回报更不稳定；
- TD损失可能随策略访问到新状态而上升，不能要求单调下降；
- 如果回报长期不改善，先检查done掩码、目标网络同步、探索衰减和回放采样，再调整模型规模；
- 本项目的目标是串通完整研究流程，不是追求特定榜单分数。

## D. 最终检查清单

- [ ] 能描述DQN每个环境步的处理顺序；
- [ ] 能实现经验回放与warm-up；
- [ ] 能实现在线网络和目标网络；
- [ ] 能正确处理Gymnasium结束信号；
- [ ] 能画出训练与诊断曲线；
- [ ] 能执行独立无探索评估。

**下一课：第63课《REINFORCE：从动作概率到策略梯度》。**
