# 第65课｜Actor-Critic：策略网络与价值网络协同学习

**阶段**：策略梯度与策略优化（第63—70课）  
**连续课号**：65  
**建议总用时**：55分钟  
**学习目标**：① 区分 Actor 与 Critic 的职责；② 理解一步 TD 误差为什么可充当策略更新信号；③ 用 PyTorch 实现可运行的最小 Actor-Critic；④ 分离训练探索与独立评估。

## 1. 前课回忆与易错点｜5分钟

第63课 REINFORCE：按一条轨迹的回报 $G_t$ 来增强或削弱已选动作的概率。第64课 baseline：用 $G_t-b(S_t)$ 替代原始回报，在 baseline 不依赖于当前动作等条件下，通常可以减少梯度估计方差而不改变其期望。

先回答：

1. 为什么 REINFORCE 通常要等回合结束才能计算 $G_t$？
2. 减去状态价值 baseline 后，为何回报为正仍可能得到负的策略更新信号？
3. 上一课 baseline 若只是预设数值，是否能根据交互自动改进？

**本课衔接**：把 baseline 变成一个需要学习的价值网络 **Critic**；它的预测用于指导另一个网络 **Actor**。两者协同优化，而不是用价值网络直接替代策略网络。

**易错点**：Critic 的输出不是“哪个动作最好”的概率；Actor 输出动作概率。Actor 的梯度不应穿过用于构造 TD 目标的 Critic 误差向 Critic 反向传播。

## 2. 核心概念与直觉｜15分钟

### 2.1 一个简单例子：到达右端终点

人工模拟环境只有5个状态：`0—1—2—3—4`，从状态2出发。动作只有“左”和“右”，两端是终止状态。到状态4获得 `+1`，到状态0获得 `-1`，其他每一步奖励 `-0.02`。策略若善于右移，成功率会提高。

Actor 与 Critic 的分工：

- **Actor**：输入当前状态，输出“左、右”两个动作的概率 $\pi_\theta(a\mid s)$；再从该分布中采样动作。
- **Critic**：输入当前状态，输出该状态的估计价值 $V_\phi(s)$；它负责评价刚才的转移是否比预期好。

本课用 **两个独立的小型 PyTorch 网络**，以便观察梯度边界；共享网络也可实现，但不作为本课重点。

### 2.2 Critic 的一步 TD 误差

对非终止转移：

$$
\delta_t=r_{t+1}+\gamma V_\phi(s_{t+1})-V_\phi(s_t)
$$

- $r_{t+1}$ 是刚获得的即时奖励；
- $\gamma$ 是折扣因子，本课取 $0.95$；
- $V_\phi(s_{t+1})$ 是下一状态的估计价值；
- $V_\phi(s_t)$ 是当前状态的估计价值。

$\delta_t>0$ 意味着“结果比当前估计好”，$\delta_t<0$ 反之。到达终点时，没有未来价值：$\delta_t=r_{t+1}-V_\phi(s_t)$。

### 2.3 两个网络如何更新

本课最小实现使用：

$$
L_{\rm actor}=-\log\pi_\theta(a_t\mid s_t)\;\mathrm{stopgrad}(\delta_t)
$$

$$
L_{\rm critic}=\left(V_\phi(s_t)-\mathrm{stopgrad}[r_{t+1}+\gamma V_\phi(s_{t+1})]\right)^2
$$

- Actor：若 $\delta_t>0$，更倾向于提高本次动作概率；若 $\delta_t<0$，降低该动作概率。
- Critic：把当前价值预测拉向一步 TD 目标。
- `stopgrad` 在 PyTorch 中对应 `.detach()` 或 `torch.no_grad()`；它表示当前更新不应沿对应目标继续传梯度。

这里的 TD 误差是**一步优势信号的估计**，不是精确优势函数；后续第66课将系统讨论 Advantage。两份 loss 要用各自的优化器更新。Critic 每步都可能学习，Actor 也每步更新，不需要等待完整回合，这与 REINFORCE 不同。

### 2.4 为什么要分开训练与评估

训练时 Actor 按概率采样，保留探索。评估时可选每个状态概率最大的动作，衡量当前确定性贪心策略的成功率。不能只看训练期平均奖励就断定策略进步。

## 3. 三道思考题｜5分钟

请先独立思考，下面的答案区暂时不要看。

1. 已知 $V(s)=0.4$、$r=0.1$、$V(s')=0.6$、$\gamma=0.9$，求 $\delta$。Actor 应提高还是降低刚选动作的概率？
2. 如果下一状态是终点，为什么 Critic 目标不能再加 $\gamma V(s')$？如果 TD 误差为正，Critic 与 Actor 的更新方向分别是什么？
3. 为什么 Actor loss 中要对 $\delta$ 使用 `.detach()`，而 Critic loss 中又要对 TD target 使用 `.detach()`？

## 4. 主实验：PyTorch 一步 Actor-Critic｜25分钟

### 4.1 环境与实验任务

**数据来源：全部是人工构造的模拟环境**，没有真实业务数据或外部数据集。

```text
失败终点                           成功终点
  0 —— 1 —— 2 —— 3 —— 4
             ↑
           初始状态
```

- 动作：`0=左`，`1=右`；
- 到状态0：奖励 `-1.0` 并终止；到状态4：奖励 `+1.0` 并终止；
- 非终止移动奖励 `-0.02`；每回合最多15步；
- 每回合从状态2开始；用 one-hot 状态输入两个 PyTorch 网络；
- 使用 `gamma=0.95`，两个 Adam 优化器，每个训练回合结束后记录回报；
- 训练500回合，绘制回报移动平均；并用100回合独立评估贪心策略。

### 4.2 TODO（先做练习，不剧透）

请在查看下面参考实现前补全伪代码：

```python
# TODO 1: actor(state) -> 两个动作的 logits
# TODO 2: critic(state) -> 一个标量 V(state)
# TODO 3: 用 Categorical(logits=...) 采样动作
# TODO 4: 每步计算 TD target；真正终止时 bootstrap=0
# TODO 5: delta = target - current_value
# TODO 6: actor_loss = -log_prob * delta.detach()
# TODO 7: critic_loss = (current_value - target.detach()).pow(2)
# TODO 8: 用两个优化器分别更新网络
# TODO 9: 训练结束后关闭采样，做独立贪心评估
```

### 4.3 检查点及预期输出

- Actor 输出形状 `(2,)`，概率之和约为1；Critic 输出一个标量。
- 终止转移的 TD target 只能等于即时奖励。
- Actor 的 loss 不应更新 Critic 参数，Critic 的 loss 不应更新 Actor 参数。
- 曲线应整体趋于更高回报；使用固定随机种子时，最终独立贪心评估通常接近100%成功，单次训练结果仍受随机性影响。
- `assert` 验证概率有效、终止遮罩、训练参数有限和最终评估结果。

### 4.4 可选扩展

改变 Critic 学习率 `critic_lr` 为 `0.005` 和 `0.02`，比较最后100回合平均回报、贪心成功率和 Critic 最后预测值。思考：Critic 学得更快，是否永远会让 Actor 更稳定？不同学习率的实验应在相同随机种子下比较，并适当进行多种子重复。

## 5. 复盘与知识关联｜5分钟

- **Actor 是策略**：学习 $\pi_\theta(a\mid s)$，决定做什么。
- **Critic 是评价器**：学习 $V_\phi(s)$，估计状态有多好。
- **TD 误差是桥梁**：一步奖励与下一状态价值共同告诉 Actor，刚才的动作相对预期是好还是坏。
- **梯度边界至关重要**：Actor 使用 `delta.detach()`，Critic 使用 `target.detach()`。
- **评估与训练分开**：训练时探索，评估时可以贪心。

**与前后课程联系**：第63课 REINFORCE 使用完整回报；第64课学习 baseline；第65课让 baseline 变成在线学习的 Critic；**第66课《Advantage：为什么要衡量动作比预期好多少》**将进一步解释优势估计。

---

# 参考答案与完整可运行参考实现

> 以下内容与练习区域明确分隔，建议完成 TODO 后再阅读。

## 思考题参考答案

1. $\delta=0.1+0.9\times0.6-0.4=0.24$。信号为正，Actor 倾向于提高当前动作概率。
2. 终点后没有剩余回报，因此 target 是即时奖励。正 TD 误差意味着 Critic 当前预测偏低，向目标上调；Actor 增大此次动作被选择的概率。
3. Actor 更新只应作用在策略参数上，不应借助 Critic 的计算图反向修改 Critic；Critic 的 TD target 应被当成固定监督目标，避免网络一边追赶目标、一边又通过目标项改变自身参数。

## 完整实现：环境、网络、优化、绘图与检查

下面的代码可复制到 Jupyter 独立运行。Notebook 已拆成适合交互的代码单元。


```python
import numpy as np
import torch
from torch import nn
from torch.distributions import Categorical
import matplotlib.pyplot as plt

SEED = 65
np.random.seed(SEED)
torch.manual_seed(SEED)
torch.set_num_threads(1)

N_STATES, N_ACTIONS = 5, 2
START = 2
GAMMA = 0.95


def reset_env():
    return START


def step_env(state, action):
    """人工模拟环境：0/4为终止状态，左右各移动一步。"""
    assert state not in (0, 4)
    assert action in (0, 1)
    next_state = state + (-1 if action == 0 else 1)
    done = next_state in (0, 4)
    reward = -1.0 if next_state == 0 else (1.0 if next_state == 4 else -0.02)
    return next_state, reward, done


def one_hot(state):
    state_tensor = torch.tensor(state, dtype=torch.long)
    return torch.nn.functional.one_hot(state_tensor, N_STATES).float()


class Actor(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(N_STATES, 16), nn.Tanh(), nn.Linear(16, N_ACTIONS))

    def forward(self, x):
        return self.net(x)  # logits, shape (2,)


class Critic(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(N_STATES, 16), nn.Tanh(), nn.Linear(16, 1))

    def forward(self, x):
        return self.net(x).squeeze(-1)  # scalar


actor = Actor()
critic = Critic()
actor_optimizer = torch.optim.Adam(actor.parameters(), lr=0.01)
critic_optimizer = torch.optim.Adam(critic.parameters(), lr=0.01)

logits = actor(one_hot(2))
probs = torch.softmax(logits, dim=-1)
assert logits.shape == (N_ACTIONS,)
assert critic(one_hot(2)).ndim == 0
assert torch.all(probs >= 0)
assert torch.isclose(probs.sum(), torch.tensor(1.0), atol=1e-6)
assert step_env(1, 0) == (0, -1.0, True)
assert step_env(3, 1) == (4, 1.0, True)
print('环境与网络检查通过；初始动作概率：', probs.detach().numpy().round(3))
```

```python
def train_actor_critic(n_episodes=500, actor_lr=0.01, critic_lr=0.01, seed=SEED):
    torch.manual_seed(seed)
    policy = Actor()
    value_net = Critic()
    opt_actor = torch.optim.Adam(policy.parameters(), lr=actor_lr)
    opt_critic = torch.optim.Adam(value_net.parameters(), lr=critic_lr)

    returns, lengths, td_errors = [], [], []

    for _ in range(n_episodes):
        state = reset_env()
        total_reward = 0.0

        for t in range(15):
            x = one_hot(state)
            distribution = Categorical(logits=policy(x))
            action = distribution.sample()
            next_state, reward, done = step_env(state, int(action.item()))
            total_reward += reward

            current_value = value_net(x)
            with torch.no_grad():
                # done=True 时不估计终止状态后的未来价值
                bootstrap = torch.tensor(0.0) if done else value_net(one_hot(next_state))
                target = torch.tensor(reward) + GAMMA * bootstrap

            delta = target - current_value
            loss_actor = -distribution.log_prob(action) * delta.detach()
            loss_critic = (current_value - target.detach()).pow(2)

            # 网络独立，梯度分开更新
            opt_actor.zero_grad()
            loss_actor.backward()
            opt_actor.step()

            opt_critic.zero_grad()
            loss_critic.backward()
            opt_critic.step()

            td_errors.append(abs(float(delta.detach().item())))
            state = next_state
            if done:
                break

        returns.append(total_reward)
        lengths.append(t + 1)

    return policy, value_net, np.array(returns), np.array(lengths), np.array(td_errors)


actor, critic, returns, lengths, td_errors = train_actor_critic()
assert len(returns) == 500
assert np.all(np.isfinite(returns))
assert all(torch.isfinite(p).all() for p in actor.parameters())
assert all(torch.isfinite(p).all() for p in critic.parameters())

print('前100回合平均回报：', round(float(returns[:100].mean()), 3))
print('后100回合平均回报：', round(float(returns[-100:].mean()), 3))
print('状态2两个动作概率：', torch.softmax(actor(one_hot(2)), -1).detach().numpy().round(3))

```

```python
def evaluate_greedy(policy, n_episodes=100):
    scores, steps, success = [], [], 0
    for _ in range(n_episodes):
        state = reset_env()
        score = 0.0
        for t in range(15):
            with torch.no_grad():
                action = int(policy(one_hot(state)).argmax().item())
            state, reward, done = step_env(state, action)
            score += reward
            if done:
                success += int(state == 4)
                break
        scores.append(score)
        steps.append(t + 1)
    return float(np.mean(scores)), float(np.mean(steps)), success / n_episodes


eval_return, eval_steps, eval_success = evaluate_greedy(actor)
print(f'独立贪心评估：平均回报={eval_return:.3f}，平均步数={eval_steps:.2f}，成功率={eval_success:.1%}')
assert eval_success >= 0.95, '训练未达到预期，可尝试延长回合或改变随机种子'

# 终止 TD 目标的定点检查
terminal_target = torch.tensor(1.0) + GAMMA * torch.tensor(0.0)
assert float(terminal_target) == 1.0

window = 30
moving = np.convolve(returns, np.ones(window) / window, mode='valid')
plt.figure(figsize=(8, 4))
plt.plot(np.arange(window, len(returns) + 1), moving)
plt.xlabel('Episode')
plt.ylabel('Average return (last 30 episodes)')
plt.title('One-step Actor-Critic: training progress')
plt.grid(alpha=0.3)
plt.show()

states = [1, 2, 3]
right_probs = [torch.softmax(actor(one_hot(s)), dim=-1)[1].item() for s in states]
plt.figure(figsize=(6, 3))
plt.bar([str(s) for s in states], right_probs)
plt.ylim(0, 1)
plt.xlabel('State')
plt.ylabel('P(move right)')
plt.title('Learned Actor policy')
plt.show()
```

### 可选扩展参考代码

```python
# 可选扩展：改变 Critic 学习率，其他参数不变
for lr in [0.005, 0.02]:
    actor_test, critic_test, rewards_test, _, _ = train_actor_critic(critic_lr=lr)
    avg_score, avg_steps, success_rate = evaluate_greedy(actor_test)
    print(
        f'critic_lr={lr:.3f}: '
        f'后100回合平均回报={rewards_test[-100:].mean():.3f}, '
        f'贪心成功率={success_rate:.1%}, '
        f'V(state=2)={critic_test(one_hot(2)).item():.3f}'
    )
```
