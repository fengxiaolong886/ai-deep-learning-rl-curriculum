# AI深度学习与强化学习循序训练

## 第53课：Q-learning——离策略 TD 控制与最大化目标

**阶段：** 经典强化学习（第49—55课）  
**连续课号：** 第53课（第52课 SARSA 已交付；课程交付不代表已经完成学习）  
**核心目标：** 在 SARSA 的基础上理解 Q-learning；掌握最大化 TD 目标；区分行为策略与目标策略；在同一个人工 GridWorld 中实现表格型 Q-learning。  
**建议总用时：** 55分钟

### 学习目标

1. 写出 Q-learning 的一步 TD target、TD error 和更新公式。
2. 解释 `max` 为什么替代 SARSA 中实际选出的下一动作。
3. 区分行为策略（behavior policy）与目标策略（target policy）。
4. 解释 Q-learning 为什么是 off-policy 方法。
5. 在人工构造的 GridWorld 中训练并评估 Q-learning。

> 本课继续使用第52课的人工构造4×5 GridWorld，保持环境、动作、奖励和主要超参数不变，以便把差异集中在算法更新目标上。

---

## 1. 前课回忆与易错点｜5分钟

第52课 SARSA 使用五元组：

$$
(S_t,A_t,R_{t+1},S_{t+1},A_{t+1})
$$

其一步目标为：

$$
Y_t^{\mathrm{SARSA}}
=R_{t+1}+\gamma Q(S_{t+1},A_{t+1})
$$

请先回忆：

1. SARSA 为什么必须在下一状态先选出 $A_{t+1}$，才能计算非终止转移的 target？
2. SARSA 为什么属于 on-policy 方法？
3. 如果下一状态已经终止，SARSA 的 target 应如何处理？

**本课的关键变化：** Q-learning 不再把“行为策略这一次实际选出的下一动作”放进 target，而是直接使用下一状态所有动作价值中的最大值。

**易错点：** Q-learning 仍然需要实际执行一个动作来与环境交互；只是更新目标不使用这次探索策略实际选出的下一动作。

---

## 2. 核心概念与直观解释｜15分钟

### 2.1 从 SARSA 的实际下一动作，到 Q-learning 的最大值

假设当前执行了动作 $A_t$，环境返回奖励 $R_{t+1}$ 和下一状态 $S_{t+1}$。

在下一状态，当前动作价值估计如下：

| 下一状态的动作 | LEFT | RIGHT | UP | DOWN |
|---|---:|---:|---:|---:|
| 动作价值 | -4.0 | -1.0 | -2.0 | -3.0 |

SARSA 会先按当前 $\epsilon$-greedy 行为策略真正选出一个下一动作。如果这次探索选中了 LEFT，SARSA 就使用 $-4.0$。

Q-learning 则问：

> 如果从下一状态开始，之后总是选择当前估计中价值最高的动作，价值目标是多少？

所以它直接取最大值 $-1.0$，不需要先抽取下一动作。

### 2.2 Q-learning 的一步 TD 目标

非终止转移：

$$
Y_t^{\mathrm{Q}}
=
R_{t+1}
+
\gamma\max_{a'}Q(S_{t+1},a')
$$

TD error：

$$
\delta_t
=
R_{t+1}
+
\gamma\max_{a'}Q(S_{t+1},a')
-
Q(S_t,A_t)
$$

更新：

$$
Q(S_t,A_t)
\leftarrow
Q(S_t,A_t)+\alpha\delta_t
$$

其中：

- $\alpha$：学习率，控制本次更新幅度；
- $\gamma$：折扣因子，控制未来价值的重要程度；
- $\max_{a'}Q(S_{t+1},a')$：下一状态当前估计中最好的动作价值；
- $A_t$：当前真实执行过的动作，更新的是这个状态—动作对。

若下一状态是终止状态，则没有未来动作：

$$
Y_t^{\mathrm{Q}}=R_{t+1}
$$

终止转移不能再加上一个虚构的下一状态价值。

### 2.3 为什么 Q-learning 是 off-policy？

理解两个策略就够了：

| 名称 | 它负责什么 | 本课中的具体做法 |
|---|---|---|
| 行为策略（behavior policy） | 决定实际执行什么动作、收集什么经验 | $\epsilon$-greedy，偶尔探索 |
| 目标策略（target policy） | 定义更新目标中假设未来如何行动 | 贪心策略，取 $\max_{a'}Q(s',a')$ |

例如：

- 行为策略可能因为探索而在下一状态选择 LEFT；
- Q-learning 的 target 仍然使用下一状态动作价值的最大值；
- 因此，产生经验的策略与更新所针对的策略并不相同。

这就是 **off-policy（离策略）**。

Q-learning 并不是“训练时从不探索”。恰恰相反，它可以使用 $\epsilon$-greedy 收集经验；离策略指的是：**行为策略与目标策略可以不同**。

### 2.4 SARSA 与 Q-learning 的并排比较

| 比较点 | SARSA | Q-learning |
|---|---|---|
| 更新对象 | $Q(S_t,A_t)$ | $Q(S_t,A_t)$ |
| 非终止 target | $r+\gamma Q(s',a')$ | $r+\gamma\max_{a'}Q(s',a')$ |
| 下一动作是否要先采样 | 要 | 不需要 |
| target 依据 | 行为策略实际选出的下一动作 | 下一状态的贪心动作价值 |
| 策略类型 | on-policy | off-policy |

两者都可以使用 $\epsilon$-greedy 进行探索。区别不在于是否探索，而在于更新目标如何评价下一状态。

### 2.5 用 Bellman 最优方程理解 max

最优动作价值函数满足：

$$
Q^*(s,a)=
\mathbb{E}\left[
R_{t+1}+
\gamma\max_{a'}Q^*(S_{t+1},a')
\mid S_t=s,A_t=a
\right]
$$

Q-learning 用采样到的一步奖励和下一状态当前的最大动作价值，逐步逼近这个最优性关系。

注意：

- `max` 返回最大动作价值；
- `argmax` 返回取得最大值的动作编号；
- Q-learning 的 target 使用 `max`，不是 `argmax`；
- 实际行为动作仍由行为策略选择。

### 2.6 一次手算

已知：

$$
Q(S_t,A_t)=-2,\quad R_{t+1}=-1
$$

$$
\max_{a'}Q(S_{t+1},a')=-3,\quad
\gamma=0.9,\quad \alpha=0.1
$$

先计算 target：

$$
Y_t=-1+0.9\times(-3)=-3.7
$$

TD error：

$$
\delta_t=-3.7-(-2)=-1.7
$$

更新后：

$$
Q(S_t,A_t)=-2+0.1\times(-1.7)=-2.17
$$

### 2.7 Q-learning 的交互顺序

1. 在当前状态 $S_t$，由行为策略选择 $A_t$；
2. 执行动作，观察奖励 $R_{t+1}$ 和下一状态 $S_{t+1}$；
3. 若转移终止，target 直接等于即时奖励；
4. 若未终止，计算 $R_{t+1}+\gamma\max_{a'}Q(S_{t+1},a')$；
5. 更新 $Q(S_t,A_t)$，再进入下一状态。

与 SARSA 相比，步骤3—4不需要先选择 $A_{t+1}$。

---

## 3. 三道由浅入深的思考题｜5分钟

**题1｜计算：**  
已知 $Q(S_t,A_t)=-2$、奖励 $R_{t+1}=-1$、$\max_{a'}Q(S_{t+1},a')=-3$、$\gamma=0.9$、$\alpha=0.1$。求 TD target、TD error 和更新后的动作价值。

**题2｜比较：**  
下一状态的动作价值分别为 LEFT=-4、RIGHT=-1、UP=-2、DOWN=-3。如果行为策略这一次探索选中了 LEFT，SARSA 与 Q-learning 分别使用哪个下一状态价值？为什么？

**题3｜理解：**  
Q-learning 训练时使用 $\epsilon$-greedy，目标却使用最大动作价值。为什么这仍然是 off-policy？请用“行为策略”和“目标策略”两个词解释。

请先独立完成，再查看文末答案。

---

## 4. 主实验：Q-learning 学习 GridWorld 最短路径｜25分钟

### 4.1 人工构造的模拟环境

```text
行0   .   .   .   .   G
行1   .   .   .   .   .
行2   .   .   .   .   .
行3   S   .   .   .   .
```

- 地图为4行5列；起点 `S=(3,0)`，终点 `G=(0,4)`；
- 动作为上、右、下、左；
- 越界时留在原地；
- 每一步奖励为 $-1$，到达终点后结束；
- $\gamma=0.95$、$\alpha=0.2$、$\epsilon=0.1$；
- 从起点到终点的最短路径为7步。

这是**人工构造的模拟环境**，不包含外部数据。训练通过与环境交互获得经验，不读取转移概率表。

### 4.2 TODO（先练习）

请先尝试独立完成：

1. **TODO A：** 实现 `step_env(state, action)`，处理边界、奖励和终止条件；
2. **TODO B：** 实现 $\epsilon$-greedy；并列最大动作需随机打破平局；
3. **TODO C：** 实现 Q-learning 的非终止 target：`reward + gamma * np.max(Q[next_state])`；
4. **TODO D：** 终止时 target 只等于即时奖励；
5. **TODO E：** 更新当前执行过的 `Q[state, action]`；
6. **TODO F：** 输出训练曲线、贪心策略地图，并用纯贪心 rollout 验证路径。

训练循环的核心骨架：

```python
action = epsilon_greedy(Q, state, epsilon, rng)
next_state, reward, done = step_env(state, action)

if done:
    td_target = reward
else:
    td_target = reward + gamma * np.max(Q[next_state])

td_error = td_target - Q[state, action]
Q[state, action] += alpha * td_error
```

请特别注意：这里没有 `next_action = epsilon_greedy(...)`。这正是 Q-learning 与 SARSA 的关键区别。

### 4.3 完整可运行参考实现

下面的代码可以直接运行。Notebook 中也提供了对应代码单元。

```python
import numpy as np
import matplotlib.pyplot as plt

SEED = 53
ROWS, COLS = 4, 5
START = (3, 0)
GOAL = (0, 4)

# 动作顺序：上、右、下、左
DELTAS = [(-1, 0), (0, 1), (1, 0), (0, -1)]
ARROWS = ["↑", "→", "↓", "←"]
N_ACTIONS = 4


def step_env(state, action):
    dr, dc = DELTAS[action]
    row = min(max(state[0] + dr, 0), ROWS - 1)
    col = min(max(state[1] + dc, 0), COLS - 1)
    next_state = (row, col)
    reward = -1.0
    done = next_state == GOAL
    return next_state, reward, done


def epsilon_greedy(Q, state, epsilon, rng):
    if rng.random() < epsilon:
        return int(rng.integers(N_ACTIONS))

    action_values = Q[state]
    best_actions = np.flatnonzero(
        np.isclose(action_values, np.max(action_values))
    )
    return int(rng.choice(best_actions))


def train_q_learning(
    n_episodes=5000,
    alpha=0.2,
    gamma=0.95,
    epsilon=0.1,
    seed=SEED,
    max_steps=200
):
    rng = np.random.default_rng(seed)
    Q = np.zeros((ROWS, COLS, N_ACTIONS), dtype=float)
    lengths = []
    episode_returns = []

    for _ in range(n_episodes):
        state = START
        total_reward = 0.0

        for step_index in range(max_steps):
            action = epsilon_greedy(Q, state, epsilon, rng)
            next_state, reward, done = step_env(state, action)
            total_reward += reward

            if done:
                td_target = reward
            else:
                td_target = reward + gamma * np.max(Q[next_state])

            td_error = td_target - Q[state][action]
            Q[state][action] += alpha * td_error

            if done:
                lengths.append(step_index + 1)
                episode_returns.append(total_reward)
                break

            state = next_state
        else:
            lengths.append(max_steps)
            episode_returns.append(total_reward)

    return Q, np.asarray(lengths), np.asarray(episode_returns)


def greedy_rollout(Q, max_steps=50):
    state = START
    path = [state]

    for _ in range(max_steps):
        action = int(np.argmax(Q[state]))
        state, _, done = step_env(state, action)
        path.append(state)
        if done:
            return path

    raise RuntimeError("贪心策略未能在限制步数内到达终点")


Q, lengths, episode_returns = train_q_learning()
path = greedy_rollout(Q)

print("Q 表形状：", Q.shape)
print("最后100回合平均步数：", round(lengths[-100:].mean(), 2))
print("贪心路径：", path)
print("贪心路径长度：", len(path) - 1)

assert Q.shape == (ROWS, COLS, N_ACTIONS)
assert np.all(np.isfinite(Q))
assert lengths[-100:].mean() < 15
assert path[-1] == GOAL
assert len(path) - 1 == 7

print("\\n学到的贪心策略（↑→↓←）：")
for row in range(ROWS):
    labels = []
    for col in range(COLS):
        state = (row, col)
        if state == GOAL:
            labels.append("G")
        else:
            labels.append(ARROWS[int(np.argmax(Q[state]))])
    print("  ".join(labels))

window = 100
smooth_lengths = np.convolve(
    lengths,
    np.ones(window) / window,
    mode="valid"
)

plt.figure(figsize=(8, 4))
plt.plot(
    np.arange(window, len(lengths) + 1),
    smooth_lengths,
    label="Q-learning"
)
plt.axhline(7, linestyle="--", label="最短路径 = 7步")
plt.xlabel("Episode")
plt.ylabel("100回合移动平均步数")
plt.title("Q-learning 在 GridWorld 中的学习曲线")
plt.grid(alpha=0.3)
plt.legend()
plt.show()
```

### 4.4 预期检查点

- `Q.shape == (4, 5, 4)`；
- 每回合最多允许200步，避免错误实现导致死循环；
- 训练后所有 Q 值均为有限数；
- 最后100回合平均步数应明显下降，默认参数下应小于15；
- 纯贪心 rollout 应到达终点；
- 固定随机种子和上述实现下，贪心路径长度应为最短的7步。

训练期间使用 $\epsilon=0.1$，因此仍会发生探索，训练回合的平均步数可能略大于7。评估时使用纯贪心策略，不再进行随机探索。

### 4.5 可选扩展：与 SARSA 做一次公平对照

使用相同的 GridWorld、$\alpha=0.2$、$\gamma=0.95$、$\epsilon=0.1$ 和训练回合数，分别运行 SARSA 与 Q-learning，比较：

- 最后100回合平均步数；
- 训练后的纯贪心路径长度；
- 两种算法 target 的不同。

不要只凭一次随机实验就断言某种算法永远更好。随机种子、探索过程和环境结构都会影响观测结果。比较时要保持环境与超参数一致。

---

## 5. 复盘与知识关联｜5分钟

1. Q-learning 学习的是动作价值 $Q(s,a)$。
2. 非终止 target 使用 $r+\gamma\max_{a'}Q(s',a')$。
3. Q-learning 更新当前实际执行过的状态—动作对。
4. 行为策略可以使用 $\epsilon$-greedy 探索。
5. target 使用贪心最大值，因此行为策略与目标策略可以不同。
6. 这使 Q-learning 成为 off-policy 方法。
7. 终止转移的 target 只有即时奖励，不再 bootstrap。

**口头测验：** 如果下一状态的贪心动作价值是 $-1$，但行为策略因为探索实际选择了价值为 $-4$ 的动作，Q-learning 的 target 使用哪个值？为什么？

---

# 参考答案与完整可运行实现

> 建议先完成思考题和 TODO，再查看答案。

## A. 思考题答案

**题1：**

$$
Y_t=-1+0.9\times(-3)=-3.7
$$

$$
\delta_t=-3.7-(-2)=-1.7
$$

$$
Q(S_t,A_t)\leftarrow-2+0.1\times(-1.7)=-2.17
$$

**题2：**

SARSA 使用行为策略实际选出的下一动作。如果探索选择 LEFT，它使用 $Q(S',LEFT)=-4$。Q-learning 使用下一状态所有动作价值中的最大值，即 $-1$。这正是两者更新目标的差异。

**题3：**

$\epsilon$-greedy 是行为策略，负责实际收集经验；最大化目标对应贪心目标策略，负责定义更新目标。两者不同，因此 Q-learning 是 off-policy。探索并不会改变 target 中使用最大值这一点。

## B. 易错点检查

- 不要把 `max` 和 `argmax` 混淆：target 需要最大价值，不需要最大动作编号；
- 不要误以为 Q-learning 训练时不能探索；
- 不要把行为策略选择的下一动作价值放进 Q-learning target；
- 不要在终止状态继续 bootstrap；
- 不要把一次随机种子的结果当成所有环境中的普遍结论。

---

## 本课交付说明

本课已提供完整 Markdown 与 Jupyter Notebook 两种格式。课程推送只表示学习材料已交付，不代表学习已经完成。
