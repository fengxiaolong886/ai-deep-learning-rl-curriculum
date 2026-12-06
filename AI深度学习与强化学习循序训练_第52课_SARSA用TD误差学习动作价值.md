# AI深度学习与强化学习循序训练

## 第52课：SARSA——用TD误差学习动作价值

**阶段：** 经典强化学习（第49—55课）  
**连续课号：** 第52课（第51课已交付，但不据此假定已经完成学习）  
**核心目标：** 将TD(0)从状态价值 $V(s)$ 扩展到动作价值 $Q(s,a)$，实现能够边交互、边学习、边改进策略的 SARSA。  
**建议总用时：** 55分钟

### 学习目标

1. 解释 SARSA 名称中五个量的含义。
2. 掌握 SARSA 的一步 TD 目标和更新公式。
3. 理解 SARSA 为什么是 on-policy 方法。
4. 用 $\epsilon$-greedy SARSA 在人工 GridWorld 中学到到达目标的策略。

---

## 1. 前课回忆与易错点｜5分钟

第51课 TD(0) 使用：

$$
\delta_t=R_{t+1}+\gamma V(S_{t+1})-V(S_t)
$$

$$
V(S_t)\leftarrow V(S_t)+\alpha\delta_t
$$

先口头回答：

1. TD(0) 为什么不必等完整回合结束？
2. “自举”具体指目标中的哪一部分？
3. 下一状态是终止状态时，TD target 怎样变化？

**易错点：** TD(0) 评价的是固定策略的状态价值。若要在状态中比较动作并改进策略，需要学习 $Q(s,a)$，而不是只学习 $V(s)$。

---

## 2. 核心概念与直观解释｜15分钟

### 2.1 SARSA这个名字从哪里来？

一次交互包含：

```text
State → Action → Reward → next State → next Action
 S_t      A_t      R_{t+1}     S_{t+1}       A_{t+1}
```

把五个英文首字母连起来就是 SARSA。

TD(0) 更新 $V(S_t)$；SARSA 更新当前执行过的状态—动作对 $Q(S_t,A_t)$。

### 2.2 SARSA的一步目标

SARSA 的目标是：

$$
Y_t^{\mathrm{SARSA}}
=
R_{t+1}+\gamma Q(S_{t+1},A_{t+1})
$$

TD error 为：

$$
\delta_t=
R_{t+1}
+\gamma Q(S_{t+1},A_{t+1})
-Q(S_t,A_t)
$$

更新公式：

$$
Q(S_t,A_t)
\leftarrow
Q(S_t,A_t)+\alpha\delta_t
$$

与第51课相比，只发生了一个结构性变化：

- TD(0) 用下一状态价值 $V(S_{t+1})$；
- SARSA 用下一状态下**实际选出的下一动作**的价值 $Q(S_{t+1},A_{t+1})$。

### 2.3 为什么必须先选出下一动作？

假设到达下一状态后：

```text
Q(S', LEFT)  = -4
Q(S', RIGHT) = -1
```

当前策略是 $\epsilon$-greedy。大多数时候会选 RIGHT，但探索时仍可能选 LEFT。

SARSA 的目标取决于这次真正选出的 $A_{t+1}$：

- 如果选 RIGHT，目标使用 $Q(S',\mathrm{RIGHT})$；
- 如果探索选 LEFT，目标使用 $Q(S',\mathrm{LEFT})$。

因此训练循环的顺序必须是：

1. 在 $S_t$ 选择 $A_t$；
2. 执行动作，观察 $R_{t+1},S_{t+1}$；
3. 若未结束，在 $S_{t+1}$ 按当前策略选择 $A_{t+1}$；
4. 使用 $Q(S_{t+1},A_{t+1})$ 更新；
5. 令 $(S_t,A_t)\leftarrow(S_{t+1},A_{t+1})$。

### 2.4 为什么SARSA是on-policy？

行为策略是实际收集数据的策略。本课使用 $\epsilon$-greedy 行动。

SARSA 的更新目标也使用该策略实际选出的 $A_{t+1}$，所以：

> 它用当前正在执行的策略产生数据，也学习这套策略的动作价值。

这称为 on-policy。后续 Q-learning 会把目标中的下一动作换成 `max`，从而形成不同的方法。

### 2.5 终止状态

若 $S_{t+1}$ 是终止状态，没有 $A_{t+1}$，目标直接为：

$$
Y_t^{\mathrm{SARSA}}=R_{t+1}
$$

不能为了代码统一而从终止状态继续选择一个虚假的动作。

---

## 3. 三道由浅入深的思考题｜5分钟

**题1｜计算：** $Q(S_t,A_t)=-2$、奖励 $R_{t+1}=-1$、$Q(S_{t+1},A_{t+1})=-3$、$\gamma=0.9$、$\alpha=0.1$。求 TD error 和更新后的动作价值。

**题2｜顺序：** 为什么 SARSA 必须先在下一状态选出 $A_{t+1}$，再计算非终止转移的 TD target？

**题3｜理解：** 如果 $\epsilon>0$，SARSA 为什么会把探索动作可能带来的结果也反映到价值中？这和只假设未来永远选最优动作有什么差别？

请先独立完成，再查看文末答案。

---

## 4. 主实验：SARSA学习GridWorld最短路径｜25分钟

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
- 最短路径长度为7步。

这是**人工构造的模拟环境**，不包含外部数据。训练过程通过与环境交互获得经验，不读取转移概率表。

### 4.2 TODO（先练习）

1. **TODO A：** 实现 `step_env(state, action)`，处理边界和终止条件。
2. **TODO B：** 实现 $\epsilon$-greedy；并列最大动作需随机打破平局。
3. **TODO C：** 每回合开始先选 $A_0$。
4. **TODO D：** 非终止时先选 $A_{t+1}$，再计算 SARSA target。
5. **TODO E：** 终止时令 target 等于即时奖励，不选择下一动作。
6. **TODO F：** 输出贪心策略地图、回合长度曲线，并用纯贪心 rollout 验证路径。

练习骨架：

```python
state = START
action = epsilon_greedy(Q, state)

while not done:
    next_state, reward, done = step_env(state, action)

    if done:
        target = reward
    else:
        next_action = epsilon_greedy(Q, next_state)
        # TODO：使用 Q[next_state, next_action] 构造target

    # TODO：更新 Q[state, action]

    if not done:
        state, action = next_state, next_action
```

### 4.3 预期检查点

- `Q` 的形状为 `(4, 5, 4)`；
- 每个回合最多允许200步，防止实现错误造成死循环；
- 训练后所有 $Q$ 值有限；
- 最后100个训练回合的平均长度应小于15；
- 纯贪心 rollout 应到达终点；
- 默认固定随机种子下，贪心路径长度应等于最短距离7。

### 4.4 可选扩展：探索率压力测试

分别运行 $\epsilon=0$、$0.1$、$0.3$，比较：

- 前500回合平均路径长度；
- 最后100回合平均路径长度；
- 训练后的纯贪心路径。

$\epsilon=0$ 并不保证失败，但它可能过早依赖初始价值和平局选择；较大的 $\epsilon$ 能增加探索，也会让训练期间的路线更曲折。

---

## 5. 复盘与知识关联｜5分钟

1. SARSA 学习的是动作价值 $Q(s,a)$。
2. 名称来自 $(S_t,A_t,R_{t+1},S_{t+1},A_{t+1})$。
3. 非终止 target 使用当前策略实际选出的下一动作。
4. 这使 SARSA 成为 on-policy 方法。
5. 终止转移不选择下一动作，target 仅为即时奖励。
6. $\epsilon$-greedy 同时负责收集经验和定义 SARSA 正在学习的行为。

**口头测验：** 为什么 SARSA target 不能在选出 $A_{t+1}$ 之前计算？

---

# 参考答案与完整可运行实现

> 建议先完成思考题和 TODO。

## A. 思考题答案

**题1：**

$$
\delta_t=-1+0.9\times(-3)-(-2)=-1.7
$$

$$
Q(S_t,A_t)\leftarrow-2+0.1\times(-1.7)=-2.17
$$

**题2：** SARSA 的 target 明确包含 $Q(S_{t+1},A_{t+1})$。如果尚未按当前策略选出下一动作，就不知道应使用哪一个动作价值。

**题3：** $\epsilon$-greedy 偶尔选择非贪心动作。SARSA 使用实际选出的动作构造目标，因此学到的价值包含这套探索行为的后果；它不是假设未来每一步都完美贪心。

## B. 完整可运行参考实现

```python
import numpy as np
import matplotlib.pyplot as plt

SEED = 52
ROWS, COLS = 4, 5
START = (3, 0)
GOAL = (0, 4)

# 上、右、下、左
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

    q_row = Q[state]
    best_actions = np.flatnonzero(
        np.isclose(q_row, np.max(q_row))
    )
    return int(rng.choice(best_actions))


def train_sarsa(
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
    returns = []

    for _ in range(n_episodes):
        state = START
        action = epsilon_greedy(Q, state, epsilon, rng)
        total_reward = 0.0

        for step_index in range(max_steps):
            next_state, reward, done = step_env(state, action)
            total_reward += reward

            if done:
                td_target = reward
                next_action = None
            else:
                next_action = epsilon_greedy(
                    Q, next_state, epsilon, rng
                )
                td_target = (
                    reward
                    + gamma * Q[next_state][next_action]
                )

            td_error = td_target - Q[state][action]
            Q[state][action] += alpha * td_error

            if done:
                lengths.append(step_index + 1)
                returns.append(total_reward)
                break

            state, action = next_state, next_action
        else:
            lengths.append(max_steps)
            returns.append(total_reward)

    return Q, np.asarray(lengths), np.asarray(returns)


def greedy_rollout(Q, max_steps=50):
    state = START
    path = [state]

    for _ in range(max_steps):
        action = int(np.argmax(Q[state]))
        state, _, done = step_env(state, action)
        path.append(state)
        if done:
            return path

    raise RuntimeError("贪心策略未在限制步数内到达终点")


Q, lengths, episode_returns = train_sarsa()
path = greedy_rollout(Q)

print("最后100回合平均长度:", round(lengths[-100:].mean(), 2))
print("贪心路径:", path)
print("贪心路径长度:", len(path) - 1)

assert Q.shape == (ROWS, COLS, N_ACTIONS)
assert np.all(np.isfinite(Q))
assert lengths[-100:].mean() < 15
assert path[-1] == GOAL
assert len(path) - 1 == 7


# 打印贪心策略地图
print("\n贪心策略：")
for row in range(ROWS):
    labels = []
    for col in range(COLS):
        state = (row, col)
        if state == GOAL:
            labels.append("G")
        else:
            labels.append(ARROWS[int(np.argmax(Q[state]))])
    print("  ".join(labels))


# 训练长度的移动平均
window = 100
smooth_lengths = np.convolve(
    lengths,
    np.ones(window) / window,
    mode="valid"
)

plt.figure(figsize=(8, 4))
plt.plot(
    np.arange(window, len(lengths) + 1),
    smooth_lengths
)
plt.axhline(7, linestyle="--", label="Shortest path = 7")
plt.xlabel("Episode")
plt.ylabel("Moving-average episode length")
plt.title("SARSA learning curve")
plt.grid(alpha=0.3)
plt.legend()
plt.show()


# 可选扩展：探索率压力测试
for eps in [0.0, 0.1, 0.3]:
    q_eps, lens_eps, _ = train_sarsa(
        n_episodes=5000,
        epsilon=eps,
        seed=SEED
    )
    path_eps = greedy_rollout(q_eps)
    print(
        f"epsilon={eps:.1f}: "
        f"first-500 mean={lens_eps[:500].mean():.2f}, "
        f"last-100 mean={lens_eps[-100:].mean():.2f}, "
        f"greedy path length={len(path_eps)-1}"
    )
```

### 预期结果

默认参数下应接近：

```text
最后100回合平均长度: 7.57
贪心路径长度: 7
```

训练时仍有 $\epsilon=0.1$ 的探索，因此平均回合长度略高于最短路径；评估时使用纯贪心策略，可以得到7步路径。

---

## 下一课

**第53课《Q-learning：离策略TD控制与最大化目标》**。下一课会把 SARSA 的实际下一动作 $A_{t+1}$ 换成下一状态动作价值的最大值，并比较 on-policy 与 off-policy 的差别。

