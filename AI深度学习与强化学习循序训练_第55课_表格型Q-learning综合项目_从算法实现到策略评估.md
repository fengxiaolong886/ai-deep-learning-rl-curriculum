# 第55课：表格型 Q-learning 综合项目——从算法实现到策略评估

**阶段：** 经典强化学习（第49—55课）  
**课号：** 第55课  
**建议总用时：** 55分钟  
**核心主题：** 用表格型 Q-learning 完成可复现的 GridWorld 项目，并与 SARSA 比较。

## 学习目标

1. 独立写出表格型 Q-learning 训练循环。
2. 区分行为策略（实际如何选动作）和目标策略（更新时假设采用什么动作）。
3. 正确处理终止状态、环境重置和训练步数截断。
4. 用独立的贪心评估回合检查策略，而不只看训练回报。
5. 解释 Q-learning 与 SARSA 在 Cliff Walking 中可能学出不同路线的原因。

## 1. 前课回忆与易错点（约5分钟）

第53课学习 Q-learning：行为时可以使用 ε-greedy 探索；更新目标使用下一状态所有动作价值的最大值，因此行为策略与目标策略可以不同。第54课进一步讨论了 ε-greedy 的探索率。

先回忆：
1. ε-greedy 中，ε 控制什么？
2. Q-learning 的下一状态目标为什么使用 `max(Q[next_state])`？
3. SARSA 与 Q-learning 的更新目标，最关键的差别是什么？

**易错点：**
- Q-learning 不是“下一步一定选择最大 Q 的动作”；训练时仍可能探索。
- `max(Q[next_state])` 是更新目标，不是行为动作的必然选择。
- 终止状态没有未来价值；终止转移不能再加 bootstrap 项。
- 训练回报包含探索行为，不等于最终贪心策略的表现。

## 2. 核心概念与直观解释（约15分钟）

### 2.1 Q 表

本课使用4行、12列的网格，每格有上、右、下、左四个动作。因此：

```python
Q.shape == (4, 12, 4)
```

`Q[2, 3, 1]` 表示第3行第4列（从0开始计数）向右动作的估计价值。表格型方法适合状态和动作数量较小的任务；状态空间很大时，可用神经网络近似 Q 值。

### 2.2 Q-learning 更新公式

对非终止转移：

$$
Q(S_t,A_t) \leftarrow Q(S_t,A_t)
+\alpha\left[
R_{t+1}+\gamma\max_{a'}Q(S_{t+1},a')
-Q(S_t,A_t)
\right]
$$

$S_t$ 是当前状态，$A_t$ 是实际执行动作，$R_{t+1}$ 是即时奖励，$S_{t+1}$ 是下一状态，$\alpha$ 是学习率，$\gamma$ 是折扣因子。方括号中是 TD error。

若下一状态是真正终止状态，则目标只使用即时奖励：

$$
Q(S_t,A_t) \leftarrow Q(S_t,A_t)
+\alpha\left[R_{t+1}-Q(S_t,A_t)\right]
$$

### 2.3 行为策略与目标策略

- **行为策略：** 训练时实际如何选择动作，本课使用 ε-greedy。
- **目标策略：** 更新 Q 值时假设下一状态会选择哪个动作，Q-learning 使用贪心目标。

这就是 off-policy 的直觉：数据可以由带探索的行为策略产生，更新目标却朝向贪心策略。

### 2.4 Cliff Walking 环境

```text
上方
  .  .  .  .  .  .  .  .  .  .  .  .
  .  .  .  .  .  .  .  .  .  .  .  .
  .  .  .  .  .  .  .  .  .  .  .  .
  S  C  C  C  C  C  C  C  C  C  C  G
下方
```

`S` 是左下角起点，`G` 是右下角终点，`C` 是悬崖。每走一步奖励 -1；踏入悬崖奖励 -100 并回到起点，但回合继续；到达终点后回合结束。

Q-learning 的贪心目标可能偏向较短路线；SARSA 会把探索时可能踩入悬崖的风险反映到动作价值中，因此可能偏向更安全的路线。结论依赖环境、探索率、训练时间和参数。

## 3. 三道思考题（约5分钟）

请先独立回答，不要马上看答案。

1. Q-learning 训练时使用 ε-greedy 选动作，为什么更新公式仍使用 `max(Q[next_state])`，而不是实际采样到的下一动作价值？
2. 踩到悬崖后得到 -100 并回到起点，为什么通常不应视为终止状态？到达 G 时更新目标有什么不同？
3. 为什么不能只看训练期间平均回报，就断定最终贪心策略表现如何？

## 4. 主实验：训练并评估表格型 Q-learning（约25分钟）

### 4.1 任务

实现完整 Q-learning 智能体：创建 Q 表、使用 ε-greedy、与环境交互、更新动作价值、记录回报/步数/踩悬崖次数、关闭探索进行独立评估，并与 SARSA 比较。

**数据说明：** 本实验使用人工构造的模拟环境，不使用真实世界数据。

### 4.2 TODO

- [ ] 实现 `step_env(state, action)`，包括边界、悬崖和终点。
- [ ] 实现 ε-greedy，并随机打破最大值并列。
- [ ] 创建形状为 `(ROWS, COLS, N_ACTIONS)` 的 Q 表。
- [ ] 非终止转移使用 `reward + gamma * np.max(Q[next_state])`。
- [ ] 真正终止的转移只使用即时奖励。
- [ ] 记录训练回报、回合长度和踩悬崖次数。
- [ ] 使用独立回合、ε=0 的贪心策略评估。
- [ ] 检查 Q 表没有 NaN 或无穷值。

### 4.3 检查点

固定随机种子、1500个训练回合：Q 表形状为 `(4, 12, 4)`；Q 表所有值为有限数；Q-learning 和 SARSA 的贪心策略都能到达终点；训练回报与贪心评估回报分开报告；踩悬崖后回到起点不能误当成 episode 结束。

最大步数是防止无限循环的保护措施。达到上限时，本实现将该回合视为截断，并在最后一步不再 bootstrap。

### 4.4 可选扩展

比较 `epsilon_values = [0.02, 0.1, 0.3]`，观察训练期踩悬崖次数、最后100回合平均回报、贪心评估路径长度和成功率。

## 5. 复盘与知识关联（约5分钟）

1. Q 表的每个维度分别代表什么？
2. Q-learning 的 TD target 为什么包含最大动作价值？
3. 行为策略和目标策略有什么区别？
4. 为什么悬崖转移不是终止状态？
5. 为什么需要独立贪心评估？
6. Q-learning 与 SARSA 在本环境中可能产生什么不同？

```text
第49课 Monte Carlo Prediction
        ↓
第50课 Monte Carlo Control
        ↓
第51课 TD(0)
        ↓
第52课 SARSA（on-policy）
        ↓
第53课 Q-learning（off-policy）
        ↓
第54课 ε-greedy 探索策略
        ↓
第55课 表格型控制综合实验
        ↓
第56课 从表格 Q 值走向神经网络函数近似
```

---

# 参考答案与完整可运行实现

建议完成前面的思考题和 TODO 后再阅读。

## 一、思考题参考答案

**题1：** ε-greedy 是行为策略，用于产生训练数据；Q-learning 的目标策略是贪心策略。因此下一状态目标价值使用所有动作 Q 值的最大值。这是 off-policy 的核心。

**题2：** 踩悬崖后环境把智能体送回起点，但任务仍继续，所以它是带有 -100 奖励的非终止转移。到达 G 才是真正终止，此时目标只包含进入终点的即时奖励。

**题3：** 训练回报包含探索动作和偶然踩悬崖等噪声；最终部署通常使用贪心策略。应在独立评估回合中关闭探索，单独测量成功率、回报、步数和风险事件。

## 二、完整参考实现

以下代码可直接复制到 Jupyter Notebook 运行。

```python

import numpy as np
import matplotlib.pyplot as plt

SEED = 55
ROWS, COLS = 4, 12
START = (3, 0)
GOAL = (3, 11)
CLIFF = {(3, c) for c in range(1, 11)}
DELTAS = [(-1, 0), (0, 1), (1, 0), (0, -1)]  # 上、右、下、左
ARROWS = ["↑", "→", "↓", "←"]
N_ACTIONS = 4


def step_env(state, action):
    dr, dc = DELTAS[action]
    next_state = (
        min(max(state[0] + dr, 0), ROWS - 1),
        min(max(state[1] + dc, 0), COLS - 1)
    )
    # 踩悬崖：惩罚 -100，回到起点，但回合继续
    if next_state in CLIFF:
        return START, -100.0, False
    # 到达目标：真正终止
    if next_state == GOAL:
        return next_state, -1.0, True
    return next_state, -1.0, False


def epsilon_greedy(q_values, epsilon, rng):
    if rng.random() < epsilon:
        return int(rng.integers(N_ACTIONS))
    best_actions = np.flatnonzero(
        np.isclose(q_values, np.max(q_values))
    )
    return int(rng.choice(best_actions))


def train_agent(
    algorithm="q_learning",
    n_episodes=1500,
    alpha=0.5,
    gamma=1.0,
    epsilon=0.1,
    seed=SEED,
    max_steps=300
):
    if algorithm not in ("q_learning", "sarsa"):
        raise ValueError("algorithm 必须是 q_learning 或 sarsa")

    rng = np.random.default_rng(seed)
    Q = np.zeros((ROWS, COLS, N_ACTIONS), dtype=float)
    episode_returns, episode_lengths, cliff_falls = [], [], []

    for _ in range(n_episodes):
        state = START
        action = epsilon_greedy(Q[state], epsilon, rng)
        total_reward, falls = 0.0, 0

        for step_index in range(max_steps):
            next_state, reward, terminated = step_env(state, action)
            total_reward += reward
            if reward == -100.0:
                falls += 1

            # 达到步数上限时作为时间截断，不再 bootstrap
            truncated = (step_index == max_steps - 1 and not terminated)
            done = terminated or truncated

            if algorithm == "q_learning":
                td_target = (
                    reward if done
                    else reward + gamma * np.max(Q[next_state])
                )
                next_action = None
            else:
                if done:
                    td_target, next_action = reward, None
                else:
                    next_action = epsilon_greedy(
                        Q[next_state], epsilon, rng
                    )
                    td_target = reward + gamma * Q[next_state][next_action]

            td_error = td_target - Q[state][action]
            Q[state][action] += alpha * td_error

            if done:
                episode_returns.append(total_reward)
                episode_lengths.append(step_index + 1)
                cliff_falls.append(falls)
                break

            state = next_state
            if algorithm == "sarsa":
                action = next_action
            else:
                action = epsilon_greedy(Q[state], epsilon, rng)

    return (
        Q,
        np.asarray(episode_returns),
        np.asarray(episode_lengths),
        np.asarray(cliff_falls)
    )


def evaluate_greedy(Q, n_episodes=100, seed=999, max_steps=100):
    rng = np.random.default_rng(seed)
    eval_returns, eval_lengths, eval_falls = [], [], []
    successes = 0

    for _ in range(n_episodes):
        state = START
        total_reward, falls = 0.0, 0

        for step_index in range(max_steps):
            action = epsilon_greedy(Q[state], 0.0, rng)
            next_state, reward, terminated = step_env(state, action)
            total_reward += reward
            if reward == -100.0:
                falls += 1
            state = next_state

            if terminated:
                successes += 1
                eval_returns.append(total_reward)
                eval_lengths.append(step_index + 1)
                eval_falls.append(falls)
                break
        else:
            eval_returns.append(total_reward)
            eval_lengths.append(max_steps)
            eval_falls.append(falls)

    return {
        "mean_return": float(np.mean(eval_returns)),
        "mean_length": float(np.mean(eval_lengths)),
        "mean_falls": float(np.mean(eval_falls)),
        "success_rate": successes / n_episodes
    }


def moving_average(values, window=100):
    return np.convolve(values, np.ones(window) / window, mode="valid")


def print_policy(Q):
    for row in range(ROWS):
        symbols = []
        for col in range(COLS):
            state = (row, col)
            if state == START:
                symbols.append("S")
            elif state == GOAL:
                symbols.append("G")
            elif state in CLIFF:
                symbols.append("C")
            else:
                symbols.append(ARROWS[int(np.argmax(Q[state]))])
        print(" ".join(symbols))


# 训练两个智能体
Q_q, returns_q, lengths_q, falls_q = train_agent(
    algorithm="q_learning", seed=SEED
)
Q_sarsa, returns_sarsa, lengths_sarsa, falls_sarsa = train_agent(
    algorithm="sarsa", seed=SEED
)

# 基本检查
assert Q_q.shape == (ROWS, COLS, N_ACTIONS)
assert Q_sarsa.shape == (ROWS, COLS, N_ACTIONS)
assert np.all(np.isfinite(Q_q))
assert np.all(np.isfinite(Q_sarsa))

# 独立贪心评估：不更新 Q 表，epsilon=0
eval_q = evaluate_greedy(Q_q)
eval_sarsa = evaluate_greedy(Q_sarsa)
print("Q-learning 贪心评估:", eval_q)
print("SARSA 贪心评估:", eval_sarsa)

assert eval_q["success_rate"] > 0.9
assert eval_sarsa["success_rate"] > 0.9

print("Q-learning 最后100回合平均回报:", round(returns_q[-100:].mean(), 2))
print("SARSA 最后100回合平均回报:", round(returns_sarsa[-100:].mean(), 2))
print("Q-learning 最后100回合平均踩悬崖次数:", round(falls_q[-100:].mean(), 3))
print("SARSA 最后100回合平均踩悬崖次数:", round(falls_sarsa[-100:].mean(), 3))

# 学习曲线
plt.figure(figsize=(10, 4))
plt.plot(moving_average(returns_q), label="Q-learning")
plt.plot(moving_average(returns_sarsa), label="SARSA")
plt.xlabel("Episode")
plt.ylabel("Moving-average return")
plt.title("Q-learning vs SARSA")
plt.grid(alpha=0.3)
plt.legend()
plt.show()

plt.figure(figsize=(10, 4))
plt.plot(moving_average(falls_q), label="Q-learning cliff falls")
plt.plot(moving_average(falls_sarsa), label="SARSA cliff falls")
plt.xlabel("Episode")
plt.ylabel("Moving-average cliff falls")
plt.title("Exploration risk during training")
plt.grid(alpha=0.3)
plt.legend()
plt.show()

print("Q-learning 贪心策略：")
print_policy(Q_q)
print("\nSARSA 贪心策略：")
print_policy(Q_sarsa)

```

### 可选扩展代码

```python

# 可选扩展：比较不同探索率
for eps in [0.02, 0.1, 0.3]:
    Q_test, ret_test, len_test, falls_test = train_agent(
        algorithm="q_learning",
        n_episodes=1000,
        epsilon=eps,
        seed=SEED
    )
    eval_test = evaluate_greedy(Q_test)
    print(
        f"epsilon={eps:.2f} | "
        f"训练期最后100回合平均踩悬崖次数={falls_test[-100:].mean():.3f} | "
        f"贪心评估成功率={eval_test['success_rate']:.2f} | "
        f"贪心评估平均步数={eval_test['mean_length']:.2f}"
    )

```

## 三、结果解释

Q-learning 的贪心目标倾向于学习较短路线；SARSA 使用实际采样的下一动作，因此会把探索行为可能踩入悬崖的风险反映进价值。训练时 SARSA 可能更谨慎；最终贪心评估关闭探索，两者差异可能缩小。

不要把一次固定随机种子的实验当成普遍定律。更可靠的比较应使用多个随机种子，并报告平均值和标准差。

## 四、本课最终检查清单

- [ ] 能解释 Q-learning 更新公式。
- [ ] 能区分行为策略和目标策略。
- [ ] 能解释为什么 Q-learning 是 off-policy。
- [ ] 能正确处理悬崖重置和真正终止状态。
- [ ] 能独立运行训练和贪心评估。
- [ ] 能解释训练回报与评估回报为什么不同。
- [ ] 能描述 SARSA 与 Q-learning 的行为差异。

**下一课：第56课《从表格 Q-learning 到函数近似：为什么需要 DQN》。**
