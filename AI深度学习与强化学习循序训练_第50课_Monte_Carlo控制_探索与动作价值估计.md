# 第50课：Monte Carlo控制——探索与动作价值估计

**阶段：** 经典强化学习（第49—55课）  
**连续课号：** 第50课  
**建议总用时：** 55分钟  
**核心目标：** 不知道环境转移模型时，通过完整回合采样估计动作价值，并逐步改进策略。

## 学习目标

1. 理解 Monte Carlo Prediction 与 Monte Carlo Control 的区别。
2. 掌握动作价值函数 $Q(s,a)$ 的采样估计。
3. 理解探索（Exploration）与利用（Exploitation）。
4. 掌握 $\epsilon$-greedy 策略。
5. 使用 Python 实现 First-Visit Monte Carlo Control。

---

## 一、前课回忆与易错点（5分钟）

第49课学习了 First-Visit Monte Carlo Prediction。给定固定策略 $\pi$，通过完整回合的回报估计：

$$
V^\pi(s)=\mathbb{E}_\pi[G_t\mid S_t=s]
$$

但第49课有一个限制：策略事先给定，Agent 只评价策略，并不会主动改进自己的行为。

例如，机器人有两个动作：

| 动作 | 实际长期回报 |
|---|---:|
| LEFT | 0.2 |
| RIGHT | 0.8 |

如果始终以50%的概率向左、50%的概率向右，它只是在评价这套固定策略。

请回忆：

1. 第49课为什么不需要知道状态转移概率？
2. 为什么 Monte Carlo 通常要等完整回合结束？
3. 状态价值 $V(s)$ 和动作价值 $Q(s,a)$ 有什么区别？

**易错点：** Monte Carlo Control 不只是估计价值。它还会根据动作价值改进策略。动作价值必须与“当前状态下先采取哪个动作”正确对应。

## 二、核心概念与直观解释（15分钟）

### 2.1 从状态价值到动作价值

状态价值：

$$
V^\pi(s)=\mathbb{E}_\pi[G_t\mid S_t=s]
$$

动作价值：

$$
Q^\pi(s,a)=\mathbb{E}_\pi[G_t\mid S_t=s,A_t=a]
$$

区别：

- $V^\pi(s)$：处于状态 $s$，随后按策略行动，未来能得到多少回报？
- $Q^\pi(s,a)$：处于状态 $s$，先执行指定动作 $a$，之后按策略行动，未来能得到多少回报？

例如：

```text
状态 S：
LEFT  -> Q(S, LEFT)  = 0.2
RIGHT -> Q(S, RIGHT) = 0.8
```

有了动作价值，Agent 就可以比较当前状态下的不同动作。

### 2.2 Monte Carlo Control 的基本循环

1. 初始化动作价值表 $Q(s,a)$ 和探索策略。
2. 按照当前策略运行一个完整回合。
3. 从回合末尾反向计算每个时刻的完整回报 $G_t$。
4. 对每个状态—动作对进行 First-Visit 更新。
5. 根据更新后的 $Q(s,a)$，改进策略。
6. 重复以上过程。

这将第49课的价值估计与策略改进结合起来。

### 2.3 探索与利用

假设当前估计为：

| 动作 | 当前估计价值 |
|---|---:|
| LEFT | 0.5 |
| RIGHT | 0.7 |

如果始终选择 RIGHT，可能错过尚未充分尝试的 LEFT。反过来，如果总是随机选择，又无法充分利用已经学到的信息。

- **探索（Exploration）：** 尝试不同动作，收集新经验。
- **利用（Exploitation）：** 选择当前估计价值较高的动作。

强化学习需要在两者之间取得平衡。

### 2.4 $\epsilon$-greedy：简单的探索策略

$\epsilon$-greedy 以较高概率选择当前价值最高的动作，同时保留随机探索机会。

例如有两个动作，当前 RIGHT 的价值更高，设置：

$$
\epsilon=0.2
$$

则：

$$
P(\text{RIGHT})=1-\epsilon+\frac{\epsilon}{2}=0.9
$$

$$
P(\text{LEFT})=\frac{\epsilon}{2}=0.1
$$

| 动作 | 选择概率 |
|---|---:|
| RIGHT（当前贪心动作） | 90% |
| LEFT（非贪心动作） | 10% |

注意：20% 是“随机探索部分”的概率，不是最终选择非贪心动作的概率。

若有 $m$ 个动作且只有一个贪心动作：

$$
\pi(a\mid s)=
\begin{cases}
1-\epsilon+\epsilon/m,&a=a^*\\
\epsilon/m,&a\ne a^*
\end{cases}
$$

其中 $a^*$ 是当前动作价值最大的动作。若多个动作并列最高，应在这些动作之间平均分配贪心部分；本课代码会处理并列情况。

### 2.5 First-Visit 动作价值的增量均值

当一个新的完整回报 $G$ 到来：

$$
N(s,a)\leftarrow N(s,a)+1
$$

$$
Q(s,a)\leftarrow Q(s,a)+
\frac{G-Q(s,a)}{N(s,a)}
$$

- $N(s,a)$：该状态—动作对累计使用的回报样本数；
- $G$：本次实际完整回报；
- $Q(s,a)$：当前估计的动作价值。

本课采用 **First-Visit Monte Carlo Control**：每个回合中，每个状态—动作对只使用第一次出现时对应的回报。

### 2.6 一个重要边界：我们评价的是哪套策略？

本课保持固定的 $\epsilon$，每个回合后根据 $Q$ 改进 $\epsilon$-greedy 策略。因此学习期间策略会变化；当贪心动作逐渐稳定后，$Q$ 会逐渐反映当前 $\epsilon$-soft 策略的回报。

固定 $\epsilon$ 能持续探索，但最终执行时，我们可以单独提取纯贪心策略进行评估。后续还会学习逐渐减小探索率等策略。

---

## 三、三道由浅入深的思考题（5分钟）

1. **基础：** 当前 $Q(s,\text{LEFT})=0.2$，$Q(s,\text{RIGHT})=0.8$，$\epsilon=0.2$。两个动作各自的最终选择概率是多少？
2. **理解：** 为什么只估计 $V(s)$ 不足以直接判断当前应该选择哪个动作？为什么 $Q(s,a)$ 更适合控制任务？
3. **深入：** 如果 Agent 每次都选择当前估计价值最高的动作，不再探索，可能出现什么问题？

请先独立回答，参考答案放在课程后半部分。

---

## 四、主实验：用 Monte Carlo Control 学习走廊任务（25分钟）

### 4.1 人工构造的模拟环境

以下环境是**人工构造的模拟数据与规则**，不是现实数据，也不依赖外部环境。

```text
左终点       1      2      3      4      5       右终点
 -1          ·      ·      ·      ·      ·        +1
状态0       状态1  状态2  状态3  状态4  状态5     状态6
```

规则：

- 状态0和状态6是终止状态；
- 非终止状态有两个动作：LEFT（向左一步）和 RIGHT（向右一步）；
- 每个回合的起点从状态1到状态5中均匀随机抽取；
- 进入状态0，奖励为 $-1$；
- 进入状态6，奖励为 $+1$；
- 其他每一步奖励为 $-0.04$；
- 折扣因子 $\gamma=0.95$；
- 探索率 $\epsilon=0.2$。

环境由模拟器执行动作并返回 `(next_state, reward, done)`。学习算法只使用这些实际经历，不读取转移概率表。

**为什么每回合随机选择起点？** 为了让五个非终止状态都能较充分地获得经验，便于在一节教学实验中观察每个状态的动作价值。真实任务可能只有固定起点，那时需要依靠持续探索来覆盖其他状态。

### 4.2 练习任务与 TODO

请先完成练习，不要直接复制后面的答案。

- **TODO 1：** 实现环境 `step_env(state, action)`。
- **TODO 2：** 实现 `epsilon_greedy_probs(q_row, epsilon)`，注意处理并列最高价值的动作。
- **TODO 3：** 实现 `generate_episode` 或在训练循环中采集状态、动作和奖励。
- **TODO 4：** 从回合末尾反向计算 $G_t$。
- **TODO 5：** 用字典记录每个状态—动作对在本回合第一次出现的位置。
- **TODO 6：** 用增量均值更新 $Q(s,a)$，然后改进 $\epsilon$-greedy 策略。
- **TODO 7：** 绘制动作价值，并用独立评估回合比较学习策略与随机策略。

练习骨架：

```python
def epsilon_greedy_probs(q_row, epsilon):
    # TODO：找出价值最高的动作
    # TODO：随机探索概率平均分配
    # TODO：处理多个并列最高动作
    ...

def train_mc_control(n_episodes, epsilon, gamma):
    Q = np.zeros((7, 2))
    counts = np.zeros((7, 2), dtype=int)

    for episode in range(n_episodes):
        # TODO：采样一个完整回合
        # TODO：反向计算每个时刻的回报
        # TODO：First-Visit 状态—动作更新
        # TODO：根据 Q 改进 epsilon-greedy 策略
        ...

    return Q, counts
```

### 4.3 检查点

使用固定随机种子和30,000个训练回合，检查：

- 每个非终止状态的 LEFT 和 RIGHT 都至少被采样一次；
- 终止状态不需要选择动作；
- 动作价值表没有 `NaN` 或无穷值；
- 本例中学到的贪心动作应倾向 RIGHT；
- 独立评估回合中，学习后的贪心策略平均折扣回报应明显高于均匀随机策略。

训练回合用于更新 $Q$；评估回合不更新 $Q$，避免把评估数据混入学习过程。这里不是监督学习的数据集切分，而是独立的策略表现测试。

### 4.4 可选扩展：探索率对学习的影响

分别设置 $\epsilon=0.05$、$0.2$、$0.4$，比较：

1. 各状态—动作对的访问次数；
2. 最终贪心策略的评估回报；
3. 训练过程中探索程度的差异。

不要只凭单次实验下结论；可以更换随机种子重复几次，观察波动。

---

## 五、复盘与知识关联（5分钟）

请用自己的话回答：

1. $V(s)$ 与 $Q(s,a)$ 的区别是什么？
2. Monte Carlo Control 如何把价值估计与策略改进结合起来？
3. $\epsilon$-greedy 为什么既能利用已有知识，又能保留探索？
4. First-Visit 更新中的计数器 $N(s,a)$ 有什么作用？
5. 为什么本课要使用独立评估回合？

**知识关联：**

- 第49课：Monte Carlo Prediction，评价固定策略；
- 第50课：Monte Carlo Control，估计动作价值并改进策略；
- 第51课：进一步研究 TD(0)，不必等待完整回合结束，就能更新价值。

---

# 参考答案与完整可运行实现

> 建议先完成思考题与 TODO，再阅读本部分。

## A. 思考题参考答案

### 第1题

有两个动作，$\epsilon=0.2$，RIGHT 是唯一贪心动作：

$$
P(\text{RIGHT})=1-0.2+0.2/2=0.9
$$

$$
P(\text{LEFT})=0.2/2=0.1
$$

### 第2题

$V(s)$ 把当前策略下可能选择的动作综合在一起，无法直接告诉我们某个指定动作的价值。$Q(s,a)$ 保留了动作条件，因此可以在同一状态下比较不同动作。

### 第3题

可能过早锁定一个实际上并不好的动作。由于其他动作没有获得足够样本，Agent 可能一直缺少发现更好选择的机会。这叫作探索不足。

## B. TODO 解题思路

1. 环境函数只返回下一状态、即时奖励和是否终止。
2. 策略函数先找出最大 $Q$ 值的动作，再把 $1-\epsilon$ 平分给贪心动作，把 $\epsilon$ 平分给全部动作。
3. 回合结束后从后往前递推 $G_t=R_{t+1}+\gamma G_{t+1}$。
4. 用 `(state, action)` 作为字典键，保存该键第一次出现的时间步。
5. 每个首次出现的状态—动作对只更新一次。
6. 每个回合结束后，根据最新 $Q$ 更新各状态的 $\epsilon$-greedy 策略。
7. 独立评估时使用纯贪心策略，并与均匀随机策略比较。

## C. 完整可运行参考实现

```python
import numpy as np
import matplotlib.pyplot as plt

SEED = 50
np.random.seed(SEED)

N_STATES = 7
NON_TERMINALS = np.arange(1, 6)
ACTIONS = [-1, 1]  # -1=LEFT，+1=RIGHT

GAMMA = 0.95
EPSILON = 0.2


# 人工构造的模拟环境
def step_env(state, action):
    next_state = state + action

    if next_state == 0:
        return next_state, -1.0, True

    if next_state == 6:
        return next_state, 1.0, True

    return next_state, -0.04, False


def epsilon_greedy_probs(q_row, epsilon):
    """返回 epsilon-greedy 动作概率；并列最高动作平分贪心概率。"""
    n_actions = len(q_row)
    max_q = np.max(q_row)

    greedy_actions = np.flatnonzero(
        np.isclose(q_row, max_q)
    )

    probs = np.full(
        n_actions,
        epsilon / n_actions,
        dtype=float
    )

    probs[greedy_actions] += (
        (1.0 - epsilon) / len(greedy_actions)
    )

    assert np.isclose(probs.sum(), 1.0)
    return probs


def train_mc_control(
    n_episodes=30000,
    epsilon=0.2,
    gamma=0.95,
    seed=50
):
    rng = np.random.default_rng(seed)

    # Q[state, action_index]
    # action_index 0=LEFT，1=RIGHT
    Q = np.zeros((N_STATES, 2), dtype=float)
    counts = np.zeros((N_STATES, 2), dtype=int)

    # 初始策略：两个动作均匀随机
    policy = np.full((N_STATES, 2), 0.5)

    episode_returns = []
    episode_lengths = []

    for episode in range(n_episodes):

        # 随机起点，让不同状态都有较充分的经验
        state = int(rng.integers(1, 6))

        states = []
        actions = []
        rewards = []

        done = False

        # 采集一个完整回合
        while not done:
            action_index = int(
                rng.choice(2, p=policy[state])
            )
            action = ACTIONS[action_index]

            next_state, reward, done = step_env(
                state,
                action
            )

            states.append(state)
            actions.append(action_index)
            rewards.append(reward)

            state = next_state

            if len(states) > 10000:
                raise RuntimeError("回合长度异常，请检查终止条件")

        # 从回合末尾反向计算每个时间步的完整回报
        returns = np.zeros(len(rewards), dtype=float)
        G = 0.0

        for t in range(len(rewards) - 1, -1, -1):
            G = rewards[t] + gamma * G
            returns[t] = G

        # 记录每个状态—动作对第一次出现的位置
        first_visit = {}

        for t, (s, a) in enumerate(zip(states, actions)):
            first_visit.setdefault((s, a), t)

        # First-Visit Monte Carlo 增量均值更新
        for (s, a), t in first_visit.items():
            counts[s, a] += 1

            Q[s, a] += (
                returns[t] - Q[s, a]
            ) / counts[s, a]

        # 策略改进：每个状态变为 epsilon-greedy
        for s in NON_TERMINALS:
            policy[s] = epsilon_greedy_probs(
                Q[s],
                epsilon
            )

        episode_returns.append(sum(rewards))
        episode_lengths.append(len(rewards))

    return (
        Q,
        counts,
        policy,
        np.asarray(episode_returns),
        np.asarray(episode_lengths)
    )


# 训练
Q, counts, policy, train_returns, train_lengths = (
    train_mc_control(
        n_episodes=30000,
        epsilon=EPSILON,
        gamma=GAMMA,
        seed=SEED
    )
)

print("动作价值 Q(s,a)：")
for s in NON_TERMINALS:
    print(
        f"状态{s}: "
        f"LEFT={Q[s, 0]:.3f}, "
        f"RIGHT={Q[s, 1]:.3f}, "
        f"贪心动作={ACTIONS[np.argmax(Q[s])]}"
    )

print("\n状态—动作访问次数：")
print(counts[1:6])

# 基础检查
assert np.all(np.isfinite(Q))
assert np.all(counts[1:6] > 0)
assert np.all(
    np.argmax(Q[1:6], axis=1) == 1
)


# 可视化动作价值
x = NON_TERMINALS

plt.figure(figsize=(8, 4))
plt.plot(x, Q[1:6, 0], marker="o", label="Q(s, LEFT)")
plt.plot(x, Q[1:6, 1], marker="o", label="Q(s, RIGHT)")
plt.xlabel("State")
plt.ylabel("Estimated action value")
plt.title("First-Visit Monte Carlo Control")
plt.xticks(x)
plt.grid(alpha=0.3)
plt.legend()
plt.show()


# 独立评估：不更新 Q
def evaluate_policy(
    Q=None,
    mode="greedy",
    n_episodes=5000,
    gamma=0.95,
    seed=123
):
    rng = np.random.default_rng(seed)

    returns = []
    successes = 0

    for _ in range(n_episodes):
        state = int(rng.integers(1, 6))
        rewards = []
        done = False

        while not done:
            if mode == "random":
                action_index = int(rng.integers(0, 2))

            elif mode == "greedy":
                action_index = int(np.argmax(Q[state]))

            elif mode == "epsilon_greedy":
                probs = epsilon_greedy_probs(
                    Q[state],
                    EPSILON
                )
                action_index = int(
                    rng.choice(2, p=probs)
                )

            else:
                raise ValueError("未知评估模式")

            action = ACTIONS[action_index]

            next_state, reward, done = step_env(
                state,
                action
            )

            rewards.append(reward)
            state = next_state

        # 折扣回报
        G = 0.0
        for reward in reversed(rewards):
            G = reward + gamma * G

        returns.append(G)

        if state == 6:
            successes += 1

    return (
        float(np.mean(returns)),
        successes / n_episodes
    )


greedy_return, greedy_success = evaluate_policy(
    Q,
    mode="greedy",
    seed=123
)

random_return, random_success = evaluate_policy(
    mode="random",
    seed=456
)

print("\n独立评估结果：")
print(
    f"学习后的贪心策略："
    f"平均折扣回报={greedy_return:.3f}, "
    f"成功率={greedy_success:.3f}"
)
print(
    f"均匀随机策略："
    f"平均折扣回报={random_return:.3f}, "
    f"成功率={random_success:.3f}"
)

assert greedy_return > random_return + 0.5
assert greedy_success > random_success


# 训练回报的移动平均
window = 500
moving_average = np.convolve(
    train_returns,
    np.ones(window) / window,
    mode="valid"
)

plt.figure(figsize=(8, 4))
plt.plot(moving_average)
plt.xlabel("Episode")
plt.ylabel("Moving average of episode reward")
plt.title("Monte Carlo Control Learning Curve")
plt.grid(alpha=0.3)
plt.show()
```

## D. 固定种子的预期结果

参考运行结果（不同环境或库版本可能有轻微数值差异）：

```text
状态1: LEFT=-1.000, RIGHT=0.583
状态2: LEFT=0.382, RIGHT=0.688
状态3: LEFT=0.577, RIGHT=0.786
状态4: LEFT=0.686, RIGHT=0.890
状态5: LEFT=0.786, RIGHT=1.000

独立评估结果：
学习后的贪心策略：
平均折扣回报约 0.827
成功率约 1.000

均匀随机策略：
平均折扣回报约 -0.188
成功率约 0.496
```

这里的核心不是记住这些具体数字，而是观察：

- 每个状态的两个动作都得到了采样；
- 学习后的动作价值能够区分不同动作；
- 贪心策略在独立评估中优于均匀随机策略。

---

## 六、下一课预告

**第51课：TD(0)——不等完整回合结束，也能学习状态价值**

第49、50课的 Monte Carlo 方法都需要完整回合。

下一课我们会研究一个关键变化：

$$
V(S_t)\leftarrow V(S_t)+
\alpha[
R_{t+1}+\gamma V(S_{t+1})-V(S_t)
]
$$

这是 TD(0) 的核心更新。

我们将重点理解为什么它能够在回合尚未结束时就更新价值，以及它和 Monte Carlo 的区别。

---

## 第50课附件

本课提供两份对应的教学文件：

- Markdown：完整课程、公式、思考题、TODO、参考答案和完整代码。
- Jupyter Notebook：按教学顺序组织的 Markdown 与可运行代码单元，包含模拟环境、随机种子、训练、可视化、独立评估和断言。

**当前进度：第49课已完成学习；第50课已生成课程材料，等待学习。**
