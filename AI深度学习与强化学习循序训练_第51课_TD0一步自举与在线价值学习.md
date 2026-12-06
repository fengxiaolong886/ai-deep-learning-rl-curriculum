# AI深度学习与强化学习循序训练

## 第51课：TD(0)——一步自举与在线价值学习

**阶段：** 经典强化学习（第49—55课）  
**连续课号：** 第51课（第50课已交付，但不据此假定已经完成学习）  
**核心目标：** 理解 Temporal-Difference 学习如何不等待完整回合，使用“一步奖励＋下一状态当前估计”在线更新状态价值。  
**建议总用时：** 55分钟

### 学习目标

1. 区分 Monte Carlo 回报目标和 TD(0) 一步目标。
2. 理解自举（bootstrapping）与 TD error。
3. 正确处理终止状态的 TD 目标。
4. 在人工随机游走环境中实现 TD(0)，观察价值传播与学习率影响。

---

## 1. 前课回忆与易错点｜5分钟

第50课把 Monte Carlo 从“预测”推进到“控制”：通过完整回合估计 $Q(s,a)$，再用 $\epsilon$-greedy 在探索与利用之间折中。

先口头回答：

1. 为什么只知道 $V(s)$，通常不足以直接比较当前状态的多个动作？
2. 两个动作、唯一贪心动作且 $\epsilon=0.2$ 时，非贪心动作最终概率为什么是0.1而不是0.2？
3. Monte Carlo 为什么需要等回合结束后才获得 $G_t$？

**易错点：** 第50课已交付并不表示已经完成。本课只需要抓住一条衔接：MC 使用完整未来回报作为目标；TD(0) 将目标替换成一步实际奖励和下一状态的当前价值估计。

---

## 2. 核心概念与直观解释｜15分钟

### 2.1 为什么不想等到回合结束？

设机器人走了100步才到终点。Monte Carlo 必须等终点出现后，才能计算前面每个状态的完整回报。TD(0) 每观察到一次转移：

```text
S_t --A_t / R_{t+1}--> S_{t+1}
```

就立即更新 $V(S_t)$。它使用的一步目标是：

$$
Y_t^{\mathrm{TD}}=R_{t+1}+\gamma V(S_{t+1})
$$

其中：

- $R_{t+1}$ 是刚刚观察到的真实奖励；
- $V(S_{t+1})$ 是当前价值表对下一状态的估计；
- $\gamma$ 控制未来价值的权重。

TD(0) 不需要知道转移概率，也不需要等整条轨迹结束。

### 2.2 TD error与更新

一步目标和当前估计之间的差叫作 TD error：

$$
\delta_t=
R_{t+1}+\gamma V(S_{t+1})-V(S_t)
$$

更新公式是：

$$
V(S_t)\leftarrow V(S_t)+\alpha\delta_t
$$

- $\alpha\in(0,1]$ 是学习率；
- $\delta_t>0$ 时提高当前状态价值；
- $\delta_t<0$ 时降低当前状态价值。

例如：$V(S_t)=0.40$、奖励为0、$\gamma=0.9$、$V(S_{t+1})=0.70$，则：

$$
\delta_t=0+0.9\times0.70-0.40=0.23
$$

若 $\alpha=0.1$：

$$
V(S_t)\leftarrow0.40+0.1\times0.23=0.423
$$

### 2.3 什么是自举？

TD 的目标中含有自己的估计 $V(S_{t+1})$。这叫作自举：

> 使用另一个尚未完全准确的价值估计，帮助更新当前价值。

MC 的目标 $G_t$ 来自整条实际轨迹，不使用 $V(S_{t+1})$；TD 只看一步，但借用了下一状态估计。

| 方法 | 更新目标 | 等回合结束 | 自举 |
|---|---|---|---|
| Monte Carlo | 完整回报 $G_t$ | 是 | 否 |
| TD(0) | $R_{t+1}+\gamma V(S_{t+1})$ | 否 | 是 |

直觉上，MC 目标通常方差较大；TD 目标通常方差较小，但会受到当前估计误差影响。今天先理解这种权衡，不展开严格证明。

### 2.4 终止状态如何处理？

若 $S_{t+1}$ 是终止状态，终止之后没有未来回报，因此定义：

$$
V(S_{t+1})=0
$$

此时目标退化为：

$$
Y_t^{\mathrm{TD}}=R_{t+1}
$$

注意：进入终止状态的奖励仍然存在；置零的是终止之后的未来价值，不能把最终奖励也删掉。

---

## 3. 三道由浅入深的思考题｜5分钟

**题1｜计算：** 已知 $V(S_t)=0.3$、$R_{t+1}=0$、$V(S_{t+1})=0.8$、$\gamma=0.9$、$\alpha=0.1$。计算 TD error 和更新后的 $V(S_t)$。

**题2｜终止状态：** Agent 进入终点时获得奖励1。为什么目标应为1，而不是 $1+\gamma V(\mathrm{terminal})$ 中再加入额外终点收益？

**题3｜理解：** TD 可以每一步更新，是否说明单次 TD 更新比完整回报更“真实”？为什么自举既带来效率，也可能传播错误估计？

请先独立作答，再查看文末答案。

---

## 4. 主实验：TD(0)估计随机游走状态价值｜25分钟

### 4.1 人工构造的模拟环境

沿用第49课的随机游走，便于把差异集中在学习算法上：

```text
左终点   A   B   C   D   E   右终点
  0      1   2   3   4   5      6
```

- 每回合从状态3开始；
- 固定策略左右各50%；
- 进入右终点奖励1，其余奖励0；
- 到任一终点结束；
- $\gamma=1$；
- TD 学习率默认 $\alpha=0.05$。

这是**人工构造的模拟环境**。学习器只观察 `(state, reward, next_state, done)`，不读取环境转移概率。解析价值仍为：

$$
V^\pi(1..5)=
\left[\frac16,\frac26,\frac36,\frac46,\frac56\right]
$$

### 4.2 TODO（先练习）

1. **TODO A：** 实现一步环境函数，返回 `next_state, reward, done`。
2. **TODO B：** 计算 TD target；若 `done=True`，下一状态价值按0处理。
3. **TODO C：** 计算 TD error 并立即更新当前状态。
4. **TODO D：** 保存10、100、1000、10000个回合后的价值快照。
5. **TODO E：** 绘制价值估计和 RMSE，观察它不一定单调下降。

练习骨架：

```python
def td0_prediction(n_episodes, alpha, gamma):
    values = np.zeros(7)

    for episode in range(n_episodes):
        state = 3
        done = False

        while not done:
            # TODO：按固定策略选左右动作
            # TODO：得到 next_state, reward, done
            # TODO：target = reward + gamma * next_value
            # TODO：values[state] += alpha * (target - values[state])
            # TODO：state = next_state
            ...

    return values
```

### 4.3 预期检查点

- 每一步转移后立即更新一次，不等待完整回合结束；
- 终止状态价值始终为0；
- 不能在计算 target 前覆盖当前 `state`；
- 固定随机种子、$\alpha=0.05$、10000回合后，RMSE 应小于0.08；
- 中间状态估计总体呈从左到右递增；
- 价值曲线和 RMSE 可能因恒定学习率而持续波动。

### 4.4 可选扩展：学习率压力测试

分别运行 $\alpha=0.01$、$0.05$、$0.2$，比较：

- 前500个回合的学习速度；
- 最后1000个回合的平均 RMSE；
- 曲线波动程度。

不要预设“学习率越大越好”：较大的 $\alpha$ 反应更快，但也可能带来更强噪声和持续波动。

---

## 5. 复盘与知识关联｜5分钟

1. TD(0) 的目标是 $R_{t+1}+\gamma V(S_{t+1})$。
2. TD error 衡量一步目标与当前估计之间的差。
3. 自举让 TD 无需等待回合结束，但目标依赖尚不完美的价值估计。
4. 终止转移保留最终奖励，只把终止后的未来价值设为0。
5. 学习率控制更新速度与波动程度。
6. 第49课 MC Prediction 与本课 TD(0) 都评价固定策略；第50课 MC Control 则会改进策略。

**口头测验：** 用一句话解释 MC target 和 TD target 的区别。

---

# 参考答案与完整可运行实现

> 建议完成思考题与 TODO 后再阅读。

## A. 思考题答案

**题1：**

$$
\delta_t=0+0.9\times0.8-0.3=0.42
$$

$$
V(S_t)\leftarrow0.3+0.1\times0.42=0.342
$$

**题2：** 进入终点的奖励1属于这次转移。终止后没有下一步，因此 $V(\mathrm{terminal})=0$，目标是 $1+\gamma\times0=1$。不能把终点奖励既放在 $R_{t+1}$ 中，又重复放进终止状态价值。

**题3：** 单次 TD 目标并不比完整回报更“真实”，因为它包含估计值 $V(S_{t+1})$。优点是每步都能更新、通常方差较小；缺点是下一状态估计错误时，错误会通过自举传给当前状态。

## B. 完整可运行参考实现

```python
import numpy as np
import matplotlib.pyplot as plt

SEED = 51
LEFT_TERMINAL = 0
RIGHT_TERMINAL = 6
START_STATE = 3
NON_TERMINALS = np.arange(1, 6)
TRUE_VALUES = np.arange(1, 6) / 6.0


def step_random_walk(state, action):
    """人工随机游走环境；action为-1或+1。"""
    next_state = state + action
    reward = 1.0 if next_state == RIGHT_TERMINAL else 0.0
    done = next_state in (LEFT_TERMINAL, RIGHT_TERMINAL)
    return next_state, reward, done


def td0_prediction(
    n_episodes=10000,
    alpha=0.05,
    gamma=1.0,
    seed=SEED,
    checkpoints=(10, 100, 1000, 10000)
):
    rng = np.random.default_rng(seed)
    values = np.zeros(7, dtype=float)
    snapshots = {}
    rmse_history = []

    for episode_index in range(1, n_episodes + 1):
        state = START_STATE
        done = False

        while not done:
            action = int(rng.choice([-1, 1]))
            next_state, reward, done = step_random_walk(state, action)

            next_value = 0.0 if done else values[next_state]
            td_target = reward + gamma * next_value
            td_error = td_target - values[state]
            values[state] += alpha * td_error

            state = next_state

        values[LEFT_TERMINAL] = 0.0
        values[RIGHT_TERMINAL] = 0.0

        rmse = np.sqrt(
            np.mean((values[NON_TERMINALS] - TRUE_VALUES) ** 2)
        )
        rmse_history.append(rmse)

        if episode_index in checkpoints:
            snapshots[episode_index] = values.copy()

    return values, snapshots, np.asarray(rmse_history)


values, snapshots, rmse_history = td0_prediction()
final_rmse = float(rmse_history[-1])

print("真实价值:", np.round(TRUE_VALUES, 4))
print("TD估计值:", np.round(values[NON_TERMINALS], 4))
print("最终RMSE:", round(final_rmse, 5))

assert values[LEFT_TERMINAL] == 0.0
assert values[RIGHT_TERMINAL] == 0.0
assert np.all(np.isfinite(values))
assert final_rmse < 0.08
assert np.all(np.diff(values[NON_TERMINALS]) > 0)


# 不同训练阶段的价值曲线
plt.figure(figsize=(8, 5))
x = NON_TERMINALS
plt.plot(x, TRUE_VALUES, "k--", marker="o", label="True value")

for episode_count, snapshot in snapshots.items():
    plt.plot(
        x,
        snapshot[NON_TERMINALS],
        marker="o",
        label=f"{episode_count} episodes"
    )

plt.xticks(x, list("ABCDE"))
plt.xlabel("State")
plt.ylabel("Estimated value")
plt.title("TD(0) prediction")
plt.grid(alpha=0.3)
plt.legend()
plt.show()


# RMSE移动平均
window = 200
smooth_rmse = np.convolve(
    rmse_history,
    np.ones(window) / window,
    mode="valid"
)

plt.figure(figsize=(8, 4))
plt.plot(
    np.arange(window, len(rmse_history) + 1),
    smooth_rmse
)
plt.xlabel("Episode")
plt.ylabel("Moving-average RMSE")
plt.title("TD(0) estimation error")
plt.grid(alpha=0.3)
plt.show()


# 可选扩展：学习率压力测试
for alpha in [0.01, 0.05, 0.2]:
    vals, _, errors = td0_prediction(
        n_episodes=10000,
        alpha=alpha,
        seed=SEED
    )
    print(
        f"alpha={alpha:.2f}: "
        f"final RMSE={errors[-1]:.4f}, "
        f"last-1000 mean RMSE={errors[-1000:].mean():.4f}"
    )
```

### 预期结果

默认参数与固定随机种子下，结果应接近：

```text
真实价值: [0.1667 0.3333 0.5000 0.6667 0.8333]
TD估计值: [0.1462 0.3133 0.4565 0.6151 0.7988]
最终RMSE: 0.03625
```

恒定学习率使估计对新经验持续响应，因此不会像纯样本均值那样完全停止波动。不要只看最后一个回合；比较学习率时，最后一段时间的平均 RMSE 更可靠。

---

## 下一课

**第52课《SARSA：用TD误差学习动作价值》**。下一课将从状态价值 $V(s)$ 进入动作价值 $Q(s,a)$，并把 TD 更新用于在线策略控制。

