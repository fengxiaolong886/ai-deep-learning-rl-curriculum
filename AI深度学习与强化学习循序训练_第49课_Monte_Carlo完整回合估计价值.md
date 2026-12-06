# AI深度学习与强化学习循序训练

## 第49课：Monte Carlo方法——从完整回合采样估计价值

**阶段：** 经典强化学习（第49—55课）  
**连续课号：** 第49课（第48课已交付，但不据此假定已经完成学习）  
**核心目标：** 在不知道环境转移概率的情况下，用完整回合的采样回报估计固定策略的状态价值。  
**建议总用时：** 55分钟

### 本课学习目标

1. 解释 Monte Carlo（MC）为什么不需要环境模型 $P(s'\mid s,a)$。
2. 从一条完整轨迹计算每个时刻的回报 $G_t$。
3. 掌握 First-Visit MC 的增量均值更新。
4. 在人工构造的随机游走环境中估计 $V^\pi$，并观察误差随回合数下降。

> 第48课通过已知转移模型做动态规划；本课开始进入无模型学习：Agent只观察实际发生的状态、动作和奖励。

---

## 1. 前课回忆与易错点｜5分钟

第48课价值迭代的核心更新是：

$$
V_{k+1}(s)=\max_a\sum_{s'}P(s'\mid s,a)
\left[R(s,a,s')+\gamma V_k(s')\right]
$$

先口头回答：

1. 为什么这个更新需要知道 $P(s'\mid s,a)$？
2. `max` 与 `argmax` 分别返回什么？
3. 价值迭代是在评价固定策略，还是在寻找最优策略？

**易错点：** 第48课的值来自“枚举全部可能转移并按概率求期望”。现实环境中，我们往往只能看到一次实际结果，无法直接枚举所有下一状态。本课将用许多条真实采样轨迹的平均回报近似期望。

---

## 2. 核心概念与直观解释｜15分钟

### 2.1 从“知道模型”到“观察经历”

假设机器人从走廊中央出发，每一步随机向左或向右，直到到达某个终点。我们不知道精确转移概率，但可以反复让机器人走完整个回合，记录：

```text
S0, A0, R1, S1, A1, R2, ..., ST
```

一条这样的记录叫作 episode（回合）。Monte Carlo 方法不尝试写出环境模型，而是直接问：

> 每次访问状态 $s$ 后，最终实际得到多少折扣回报？把多次结果平均起来是多少？

它估计的是固定策略 $pi$ 下的状态价值：

$$
V^\pi(s)=\mathbb{E}_\pi[G_t\mid S_t=s]
$$

期望无法直接计算时，可以用样本均值逼近。

### 2.2 从完整回合计算回报

从时刻 $t$ 开始的折扣回报为：

$$
G_t=R_{t+1}+\gamma R_{t+2}+\gamma^2R_{t+3}+\cdots
$$

- $R_{t+1}$：执行 $A_t$ 后得到的奖励；
- $gamma\in[0,1]$：折扣因子；
- $G_t$：从状态 $S_t$ 开始，整段未来奖励的折扣和。

MC 必须等回合结束后，才能得到完整的 $G_t$。实现时通常从最后一个奖励向前递推：

$$
G_t=R_{t+1}+\gamma G_{t+1}
$$

这和 Bellman 递推形式相似，但用途不同：MC 使用一条轨迹中**实际发生的完整未来**作为样本，不需要下一状态的价值估计，也不需要转移概率。

### 2.3 First-Visit Monte Carlo

一个状态在同一回合里可能出现多次。First-Visit MC 只使用该状态在该回合的第一次访问回报。

假设状态 $s$ 已经累计了 $N(s)$ 个回报样本，当前估计为 $V(s)$。得到新样本 $G$ 后，可以增量更新：

$$
N(s)\leftarrow N(s)+1
$$

$$
V(s)\leftarrow V(s)+\frac{G-V(s)}{N(s)}
$$

这个式子就是在线样本均值：

- $G-V(s)$ 是新样本与旧均值的差；
- $1/N(s)$ 是随样本增加而缩小的步长；
- 不必保存所有历史回报。

**适用条件：** 回合必须能够结束；被估计的状态需要在策略下被充分访问。若某些状态从不出现，MC 无法凭空学到它们的价值。

### 2.4 与动态规划的关键区别

| 方法 | 需要环境模型 | 是否等待回合结束 | 更新目标 |
|---|---|---|---|
| 动态规划 | 需要 $P,R$ | 不需要采样回合 | 对所有可能转移求期望 |
| Monte Carlo | 不需要 | 需要 | 用实际完整回报 $G_t$ |

今天只做**预测**：策略固定为左右各50%，估计该策略的价值；暂时不改变策略，也不寻找最优动作。

---

## 3. 三道由浅入深的思考题｜5分钟

**题1｜计算：** 某时刻之后的奖励依次为 $0,0,1$，$gamma=0.9$。该时刻的回报 $G_t$ 是多少？

**题2｜理解：** MC 为什么通常要等回合结束后才更新？如果任务永不终止，会遇到什么困难？

**题3｜辨析：** 一条轨迹的状态序列是 `C → B → C → D → 终点`。First-Visit MC 和 Every-Visit MC 在这一回合中分别会用几次状态 `C` 的回报？它们是否一定得到完全相同的有限样本估计？

请先独立作答，再看文末参考答案。

---

## 4. 主实验：First-Visit MC估计随机游走价值｜25分钟

### 4.1 人工构造的模拟环境

```text
左终点   A   B   C   D   E   右终点
  0      1   2   3   4   5      6
```

- 每个回合从 `C`（状态3）开始；
- 固定策略 $pi$：向左、向右各50%；
- 进入右终点得到奖励1，其余转移奖励0；
- 到任一终点后回合结束；
- 使用 $gamma=1$。

这是**人工模拟数据**。学习算法只能读取采样到的 episode，不读取转移概率。由于该简单环境可解析求解，中间状态的真实价值为：

$$
V^\pi(1..5)=\left[\frac16,\frac26,\frac36,\frac46,\frac56\right]
$$

### 4.2 TODO（先练习）

1. **TODO A：** 实现 `generate_episode`，从状态3出发，按固定随机策略采样，直到终点。
2. **TODO B：** 从奖励序列末尾向前计算每个时刻的 $G_t$。
3. **TODO C：** 实现 First-Visit 判断：同一回合中每个状态只在第一次出现时更新一次。
4. **TODO D：** 使用增量均值更新 $V(s)$。
5. **TODO E：** 记录10、100、1000、10000个回合后的估计，并绘制价值曲线和 RMSE 曲线。

练习骨架（含 TODO，不要求直接执行）：

```python
def generate_episode(rng):
    # TODO：返回 states, actions, rewards
    ...

def first_visit_mc(n_episodes, gamma=1.0):
    values = np.zeros(7)
    counts = np.zeros(7, dtype=int)

    for _ in range(n_episodes):
        states, actions, rewards = generate_episode(rng)
        # TODO：反向计算 returns[t]
        # TODO：只对 states[t] 的第一次出现执行增量均值更新
        ...

    return values, counts
```

### 4.3 预期检查点

- 每个 episode 的 `len(states) == len(actions) == len(rewards)`；这里 `states[t]` 是执行动作前的非终止状态，`rewards[t]` 是该动作后的奖励。
- 每条轨迹的最后一步一定进入状态0或6。
- 终止状态不作为待估计访问状态，保持价值0。
- 随着回合数增加，估计值通常越来越接近 `[1/6, 2/6, ..., 5/6]`，但不会单调逼近。
- 固定随机种子并运行20000回合后，中间状态 RMSE 应小于0.03。

### 4.4 可选扩展

实现 Every-Visit MC：同一回合每次出现某状态都更新。使用相同随机种子分别运行2000回合，比较两者估计值和 RMSE。不要只比较某一次运行的输赢；重复不同随机种子后再判断稳定性。

---

## 5. 复盘与知识关联｜5分钟

1. MC 用完整回合的实际回报估计期望，不需要环境转移模型。
2. $G_t$ 必须与访问状态 $S_t$ 对齐，最常见错误是奖励索引错一位。
3. First-Visit MC 每个回合只使用某状态的第一次访问；Every-Visit 使用全部访问。
4. 增量均值公式不需要保存全部历史样本。
5. MC 的缺点是必须等回合结束、回报方差可能较大；下一阶段的 TD 方法会在回合结束前更新。

**口头测验：** 第48课为什么可以枚举下一状态，第49课为什么只能平均采样回报？

---

# 参考答案与完整参考实现

> 建议先完成思考题和 TODO，再阅读以下内容。

## A. 思考题答案

**题1：**

$$
G_t=0+0.9\times0+0.9^2\times1=0.81
$$

**题2：** MC 的目标是完整回报，必须看到后续所有奖励才能精确构造这个样本。永不终止的任务没有天然的完整回合，需要截断、设计有限片段，或改用能够自举的 TD 方法。

**题3：** First-Visit 对 `C` 使用1次回报；Every-Visit 使用2次。有限样本下两者不一定相同，因为两次访问后的未来不同；在适当条件和充分采样下，两者都可估计同一个价值。

## B. 完整可运行参考实现

```python
import numpy as np
import matplotlib.pyplot as plt

SEED = 49
N_STATES = 7
LEFT_TERMINAL = 0
RIGHT_TERMINAL = 6
START_STATE = 3
NON_TERMINALS = np.arange(1, 6)
TRUE_VALUES = np.arange(1, 6) / 6.0


def generate_episode(rng):
    """人工随机游走；返回动作前状态、动作和动作后奖励。"""
    state = START_STATE
    states, actions, rewards = [], [], []

    while state not in (LEFT_TERMINAL, RIGHT_TERMINAL):
        action = rng.choice([-1, 1])  # 固定策略：左右各50%
        next_state = state + action
        reward = 1.0 if next_state == RIGHT_TERMINAL else 0.0

        states.append(state)
        actions.append(action)
        rewards.append(reward)
        state = next_state

    assert len(states) == len(actions) == len(rewards)
    assert state in (LEFT_TERMINAL, RIGHT_TERMINAL)
    return states, actions, rewards


def discounted_returns(rewards, gamma=1.0):
    """从后向前计算与每个动作前状态对齐的回报。"""
    returns = np.zeros(len(rewards), dtype=float)
    G = 0.0
    for t in range(len(rewards) - 1, -1, -1):
        G = rewards[t] + gamma * G
        returns[t] = G
    return returns


def first_visit_mc(n_episodes=20000, gamma=1.0, seed=SEED,
                   checkpoints=(10, 100, 1000, 10000, 20000)):
    rng = np.random.default_rng(seed)
    values = np.zeros(N_STATES, dtype=float)
    counts = np.zeros(N_STATES, dtype=int)
    snapshots = {}
    rmse_history = []

    for episode_index in range(1, n_episodes + 1):
        states, actions, rewards = generate_episode(rng)
        returns = discounted_returns(rewards, gamma)

        first_time = {}
        for t, state in enumerate(states):
            first_time.setdefault(state, t)

        for state, t in first_time.items():
            counts[state] += 1
            values[state] += (returns[t] - values[state]) / counts[state]

        error = np.sqrt(np.mean((values[NON_TERMINALS] - TRUE_VALUES) ** 2))
        rmse_history.append(error)

        if episode_index in checkpoints:
            snapshots[episode_index] = values.copy()

    values[LEFT_TERMINAL] = values[RIGHT_TERMINAL] = 0.0
    return values, counts, snapshots, np.asarray(rmse_history)


# 单条轨迹检查
rng_check = np.random.default_rng(SEED)
states, actions, rewards = generate_episode(rng_check)
returns = discounted_returns(rewards)
print("示例状态:", states)
print("示例动作:", actions)
print("示例奖励:", rewards)
print("对应回报:", returns.tolist())
assert len(states) == len(returns)


values, counts, snapshots, rmse_history = first_visit_mc()
final_rmse = rmse_history[-1]

print("\n真实价值:", np.round(TRUE_VALUES, 4))
print("MC估计值:", np.round(values[NON_TERMINALS], 4))
print("访问回合数:", counts[NON_TERMINALS])
print("最终RMSE:", round(float(final_rmse), 5))

assert values[0] == values[6] == 0.0
assert np.all(counts[NON_TERMINALS] > 0)
assert final_rmse < 0.03


# 价值估计随样本量变化
plt.figure(figsize=(8, 5))
x = NON_TERMINALS
plt.plot(x, TRUE_VALUES, "k--", marker="o", label="True value")
for episode_count, snapshot in snapshots.items():
    plt.plot(x, snapshot[NON_TERMINALS], marker="o",
             label=f"{episode_count} episodes")
plt.xticks(x, list("ABCDE"))
plt.xlabel("State")
plt.ylabel("Estimated value")
plt.title("First-Visit Monte Carlo prediction")
plt.grid(alpha=0.3)
plt.legend()
plt.show()


# RMSE曲线不是单调的，用移动平均让长期趋势更清楚
window = 200
kernel = np.ones(window) / window
smooth_rmse = np.convolve(rmse_history, kernel, mode="valid")
plt.figure(figsize=(8, 4))
plt.plot(np.arange(window, len(rmse_history) + 1), smooth_rmse)
plt.xlabel("Episode")
plt.ylabel("Moving-average RMSE")
plt.title("MC estimation error over episodes")
plt.grid(alpha=0.3)
plt.show()
```

### 预期结果

不同机器上的浮点输出应一致或非常接近。关键检查是：

```text
真实价值: [0.1667 0.3333 0.5    0.6667 0.8333]
MC估计值: 与真实价值接近
最终RMSE: 小于 0.03
```

不要期待估计误差逐回合单调下降。新的随机轨迹可能让短期误差暂时变大；Monte Carlo 的收敛是长期统计性质。

---

## 下一课

**第50课《Monte Carlo控制：探索与动作价值估计》**。下一课会从“评价固定策略”推进到“在不知道环境模型时改进策略”，并引入探索为何不可缺少。

