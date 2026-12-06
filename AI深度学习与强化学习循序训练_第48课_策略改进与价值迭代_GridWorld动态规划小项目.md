# 第48课｜策略改进与价值迭代：GridWorld 动态规划小项目

**阶段：** 强化学习基础（第42—48课）  
**连续课号：** 第48课（上一课第47课已由学习者确认完成）  
**核心主题：** 从“评估一个固定策略”到“寻找更好的策略”  
**学习目标：** ①区分策略评估、策略改进与价值迭代；②读懂 Bellman 最优更新；③在带随机打滑的 3×4 GridWorld 中求解状态价值并提取策略；④用独立的线性方程求解验证结果。  
**建议总用时：** 55分钟

> 今天是强化学习基础阶段的一个小型整合实验。重点是价值迭代，不引入神经网络或复杂公式。**课程推送不等于已经完成学习。**


## 1. 前课回忆与易错点｜5分钟

第47课已经能够**评价一个固定策略**：给定动作概率、环境转移概率和奖励规则，反复做 Bellman 期望更新，求出 $V^\pi(s)$。

先口头回答：①上课计算的价值属于当前固定策略，还是全部可能策略？②同步更新为什么读取上一轮的旧价值？③数值变化 $\Delta$ 很小，是否必然代表环境模型写对了？

**易错点：** 策略评估计算“照现在这样行动会怎样”，并没有自动改变 Agent 的行为。**策略改进**才涉及根据价值重新选择动作。另一个易错点是终点价值：本课规定**进入**终点那一步领取 $+1/-1$，终点之后 $V(T)=0$，不要重复计算终点奖励。


## 2. 核心概念与直观解释｜15分钟

### 2.1 从评估到改进

想象机器人处在一个岔路口。现有策略一半向左、一半向右。第47课只能告诉你“按这个策略，未来的平均回报是多少”；今天我们进一步比较**此刻选左和选右**，把更好的动作设为新策略。

如果已经有一张价值表 $V$，就可以计算“先做动作 $a$，再接着利用未来价值”的一步动作评分：

$$
Q_V(s,a)=\sum_{s'}P(s'\mid s,a)\left[R(s,a,s')+\gamma V(s')\right]
$$

这里 $s$ 是当前位置，$a$ 是候选动作，$s'$ 是可能的下一位置；$P$ 是环境转移概率，$R$ 是**这一步**奖励，$\gamma$ 是折扣因子，$V(s')$ 是下一状态的价值估计。这个公式适用于**已知有限状态转移模型**的情况。

当 $V=V^\pi$ 时，$Q_V(s,a)$ 就是“先选 $a$，之后遵循旧策略 $\pi$”的动作价值。挑选动作价值最大的动作得到一个改进候选策略：

$$
\pi_{\mathrm{new}}(s)=\underset{a}{\arg\max}\; Q_{V^\pi}(s,a)
$$

在有限折扣 MDP 中，对所有非终止状态这样贪心改进得到的新策略不会比旧策略更差（策略改进思想）。注意这里要比较的是**长期动作价值**，不能只比较即时奖励。

### 2.2 价值迭代：把“改进”直接放进每次更新

前一课是对动作按**固定策略概率加权**；今天直接选择评分最大的动作：

$$
\boxed{V_{k+1}(s)=\max_a Q_{V_k}(s,a)}
$$

- $V_k$：上一次迭代保存的状态价值；
- $Q_{V_k}$：基于旧价值对每个动作进行的一步预估；
- $\max_a$：只保留最优候选动作的评分；
- $V_{k+1}$：新一轮状态价值。

我们从全零价值开始反复同步更新。当 $0\leq\gamma<1$、奖励有界且状态动作有限时，这个过程收敛到最优状态价值 $V^*$。再选择每个状态中得分最高的动作，就得到一套最优的确定性策略（平局时选任意一个最大值动作即可）。

**区分两个动作：** `argmax` 返回“哪个动作”；`max` 返回“这个动作的价值”。

### 2.3 今天的小地图

```text
        列0   列1   列2   列3
行0     .     .     .     +1 终点
行1     .    ###    .     -1 终点
行2     S     .     .      .
```

- `S=(2,0)` 是起点；`###=(1,1)` 是墙；右上和右中是终点。
- 每次可选 ↑→↓← 四个命令；80%按命令执行，10%向命令左侧偏移，10%向右侧偏移。
- 撞墙或越界会停留原地；每次未进入终点的移动奖励为 $-0.04$。
- 进入右上终点得到 $+1$，进入右中终点得到 $-1$，之后回合终止。
- 折扣因子默认 $\gamma=0.9$。

**直觉：** 从起点看，“向右走是捷径”不一定总是正确；靠近负奖励终点时，还必须考虑动作打滑的风险。这就是长期价值与只看眼前奖励的差异。


## 3. 三道由浅入深的思考题｜5分钟

**题1｜基础：** 某状态的两个动作评分分别是 `LEFT: 0.25` 与 `RIGHT: 0.63`。贪心策略选哪个动作？新状态价值应该写成多少？

**题2｜理解：** 第47课按当前策略概率对动作价值求平均；第48课的价值迭代对动作价值取最大值。两者到底分别在解决什么问题？

**题3｜深入：** 一个动作80%按计划执行、20%会偏移。如果向右可能直接到达 `+1` 终点，也可能滑向 `-1` 终点，能否只看“成功时拿到+1”就认为向右最好？应该比较什么？

**先写下答案，参考答案放在课程末尾。**


## 4. 主实验：GridWorld 价值迭代｜25分钟

**模拟数据标注：** 以下地图、转移概率、奖励都由我们人工设计。它是一个小型已知模型的 MDP，**不是金融行情、真实机器人数据，也不涉及神经网络训练**。因此无需划分训练/验证/测试集；我们改用 Bellman 残差和独立的线性方程作为验证。

### 4.1 任务与 TODO（先做练习，后看答案）

请使用 Python（推荐 Jupyter）完成：

1. **TODO A — 模型：** 定义地图、墙壁、终点、动作和打滑概率；把一次动作表示为若干 `(概率, 下一状态, 即时奖励)`。
2. **TODO B — 一步评分：** 依照 $Q_V(s,a)$ 计算某动作的期望“一步奖励＋折扣未来价值”。
3. **TODO C — 价值迭代：** 从 $V_0=0$ 开始，对非终止状态按动作评分取 `max`，同步更新，直到最大变化小于 `1e-10`。
4. **TODO D — 提取策略：** 在收敛的价值表上逐状态调用 `argmax`，用箭头输出策略地图。
5. **TODO E — 验证：** 用线性方程精确评估最终确定性策略，同时评估均匀随机策略（每个方向25%）。比较起点价值，并绘制收敛曲线。

以下是**练习伪代码**，只供你自己填写，不需要直接执行：

```python
# TODO：transitions(state, action) -> [(p, next_state, reward), ...]
# TODO：q_from_v(state, action, old_v, gamma) -> float
# TODO：for state in nonterminal_states:
#             next_v[state] = max(q_from_v(state, a, old_v, gamma)
#                                 for a in actions)
# TODO：delta = max(abs(next_v[s] - old_v[s]) for s in states)
# TODO：greedy_action = max(actions, key=lambda a: q_from_v(s, a, values, gamma))
```

### 4.2 检查点

- 每个状态—动作的三个转移分支概率和应为1；撞墙时可能有多个分支到达同一状态，这是正常的。
- 两个终止状态的**未来价值**必须为0。
- 默认 `0.8 / 0.1 / 0.1` 的打滑规则下，收敛后起点 `(2,0)` 的最优价值应约为 **0.37385**。
- 独立评估的最优策略价值应与价值迭代结果相近（最大绝对差小于 `1e-7`）。
- 最优起点价值应高于均匀随机策略的起点价值。

### 4.3 可选扩展

保持奖励与打滑规则不变，只修改折扣因子为 `0.5`、`0.9`、`0.99`，重新运行价值迭代并比较起点的最优价值及最优动作。想一想：更重视远期奖励时，价值和行动是否会发生变化？


## 5. 复盘与知识关联｜5分钟

1. **固定策略评估**：已知 $\pi$，计算 $V^\pi$；不会自动改变行为。
2. **策略改进**：根据旧策略的动作价值选更优动作，形成新策略。
3. **价值迭代**：每轮 Bellman 更新直接对动作取最大值，逐步逼近 $V^*$。
4. **两个不同的检查**：最大迭代变化小不代表模型必然正确；还应验证概率、奖励和最优策略的一致性。
5. **与Q-learning、DQN的联系**：价值迭代使用已知的 $P,R$；之后的无模型方法会通过采样经验学习动作价值。

**请停下来做一个口头测验：** 为什么第47课要“加权平均”，第48课却要“选择最大值”？如果你能解释这个区别，就掌握了本课最关键的变化。

---

# 参考答案（完成练习后阅读）

### 三道思考题

1. `RIGHT`；新价值为 `0.63`。`argmax` 返回动作RIGHT，`max` 返回数值0.63。
2. 第47课在评价“目前的固定策略能有多好”；第48课在寻找“每个状态选择最优动作会有多好”。
3. 不能。应将所有可能结果（包括滑向坏终点的风险）按转移概率加权，再加上折扣后的未来价值，比较各动作的**期望长期回报**。

### TODO 关键提示

- **A：** `transition_model` 返回每种打滑结果，越界/撞墙原地不动，进入终点那一步给奖励。
- **B：** 把所有结果的 `p * (reward + gamma * values[next_state])` 相加。
- **C：** 新一轮所有状态都读取同一个旧价值字典，不要中途覆盖。
- **D：** 先求每个动作的分数，再调用 `max(..., key=...)` 取动作。
- **E：** 对最终固定策略建立方程 `V = r + gamma * P @ V`，用 `np.linalg.solve` 得到独立解（仅对非终止状态求解）。

## 完整可运行参考实现

下面的代码可在 Jupyter 从上到下直接运行。为保持练习区独立，完整实现仅在此处出现。


```python
import numpy as np
import matplotlib.pyplot as plt

SEED = 48
rng = np.random.default_rng(SEED)  # 可选的采样扩展可复用种子
GAMMA = 0.9
ROWS, COLS = 3, 4
WALL = (1, 1)
START = (2, 0)
TERMINALS = {(0, 3): 1.0, (1, 3): -1.0}
# 方向顺序：上、右、下、左
DIRECTIONS = [(-1, 0), (0, 1), (1, 0), (0, -1)]
ARROWS = ["↑", "→", "↓", "←"]
ACTIONS = range(4)
STATES = [(r, c) for r in range(ROWS) for c in range(COLS)
          if (r, c) != WALL]
ACTIVE = [s for s in STATES if s not in TERMINALS]

def transition_model(state, action):
    """模拟MDP：返回(概率, 下一状态, 即时奖励)的列表。"""
    if state in TERMINALS:
        return []
    outcomes = []
    # 原命令方向80%；相对于命令左/右各10%。
    for direction, probability in [(action, 0.8),
                                   ((action - 1) % 4, 0.1),
                                   ((action + 1) % 4, 0.1)]:
        dr, dc = DIRECTIONS[direction]
        next_state = (state[0] + dr, state[1] + dc)
        if (not (0 <= next_state[0] < ROWS and
                 0 <= next_state[1] < COLS)
                or next_state == WALL):
            next_state = state
        reward = TERMINALS.get(next_state, -0.04)
        outcomes.append((probability, next_state, reward))
    return outcomes

# 检验所有可行动状态的模型概率
for s in ACTIVE:
    for a in ACTIONS:
        assert np.isclose(sum(p for p, _, _ in transition_model(s, a)), 1.0)
assert (0, 3) in TERMINALS and (1, 3) in TERMINALS
print("环境/概率检查：通过")

def q_from_v(state, action, values, gamma=GAMMA):
    """一步动作评分：期望的即时奖励加折扣未来价值。"""
    return sum(
        p * (reward + gamma * values[next_state])
        for p, next_state, reward in transition_model(state, action)
    )

def value_iteration(gamma=GAMMA, tol=1e-10, max_iter=10000):
    values = {s: 0.0 for s in STATES}
    changes = []
    for _ in range(max_iter):
        new_values = values.copy()  # 同步更新：所有新值用上一轮values
        for s in ACTIVE:
            new_values[s] = max(q_from_v(s, a, values, gamma)
                                for a in ACTIONS)
        for terminal in TERMINALS:
            new_values[terminal] = 0.0
        delta = max(abs(new_values[s] - values[s]) for s in STATES)
        changes.append(delta)
        values = new_values
        if delta < tol:
            return values, changes
    raise RuntimeError("达到最大迭代次数，尚未收敛")

def extract_greedy_policy(values, gamma=GAMMA):
    return {s: max(ACTIONS, key=lambda a: q_from_v(s, a, values, gamma))
            for s in ACTIVE}

optimal_v, changes = value_iteration()
greedy_actions = extract_greedy_policy(optimal_v)
print("迭代次数:", len(changes), "最终最大变化:", f"{changes[-1]:.2e}")
print("最优起点价值:", f"{optimal_v[START]:.5f}")
print("最优策略地图：")
for r in range(ROWS):
    print("  ".join(
        "###" if (r, c) == WALL else
        "+1 " if (r, c) == (0, 3) else
        "-1 " if (r, c) == (1, 3) else
        f" {ARROWS[greedy_actions[(r, c)]]} "
        for c in range(COLS)
    ))
assert changes[-1] < 1e-10
assert optimal_v[(0, 3)] == optimal_v[(1, 3)] == 0.0
assert abs(optimal_v[START] - 0.3738517123) < 1e-6

def evaluate_policy_exact(policy, gamma=GAMMA):
    """独立验证：对固定策略建立线性方程，求非终止状态价值。"""
    index = {s: i for i, s in enumerate(ACTIVE)}
    matrix = np.eye(len(ACTIVE))
    rewards = np.zeros(len(ACTIVE))
    for s, i in index.items():
        for action, action_probability in policy[s].items():
            for p, next_state, reward in transition_model(s, action):
                weight = action_probability * p
                rewards[i] += weight * reward
                if next_state in index:
                    matrix[i, index[next_state]] -= gamma * weight
    exact_vector = np.linalg.solve(matrix, rewards)
    result = {s: 0.0 for s in STATES}
    result.update({s: float(exact_vector[i]) for s, i in index.items()})
    return result

# 将贪心动作转成确定性策略：选中动作的概率为1
optimal_policy = {s: {greedy_actions[s]: 1.0} for s in ACTIVE}
uniform_policy = {s: {a: 0.25 for a in ACTIONS} for s in ACTIVE}

checked_v = evaluate_policy_exact(optimal_policy)
random_v = evaluate_policy_exact(uniform_policy)
max_difference = max(abs(checked_v[s] - optimal_v[s]) for s in STATES)

print("最优策略起点价值（线性方程）:", f"{checked_v[START]:.5f}")
print("均匀随机策略起点价值:", f"{random_v[START]:.5f}")
print("两种求解方法最大差异:", f"{max_difference:.2e}")
assert max_difference < 1e-7
assert checked_v[START] > random_v[START]
assert all(checked_v[s] + 1e-8 >= random_v[s] for s in ACTIVE)

# 可视化：价值表与最优动作
heatmap = np.full((ROWS, COLS), np.nan)
for s, val in optimal_v.items():
    heatmap[s] = val
plt.figure(figsize=(7.5, 4.8))
plt.imshow(heatmap)
plt.colorbar(label="Optimal V(s)")
for r in range(ROWS):
    for c in range(COLS):
        s = (r, c)
        if s == WALL:
            label = "WALL"
        elif s in TERMINALS:
            label = "+1 end" if s == (0, 3) else "-1 end"
        else:
            label = f"{ARROWS[greedy_actions[s]]}\n{optimal_v[s]:.2f}"
        plt.text(c, r, label, ha="center", va="center")
plt.xticks(range(COLS))
plt.yticks(range(ROWS))
plt.title("GridWorld: greedy actions and optimal values")
plt.tight_layout()
plt.show()

# 可视化：Bellman最大变化收敛曲线
plt.figure(figsize=(7.5, 4))
plt.semilogy(range(1, len(changes) + 1), changes, marker=".")
plt.axhline(1e-10, linestyle="--", label="Tolerance")
plt.xlabel("Iteration")
plt.ylabel("Maximum absolute change")
plt.title("Value iteration convergence")
plt.grid(alpha=0.3)
plt.legend()
plt.show()

# 可选扩展：只改变 gamma，观察起点价值与贪心首动作
for g in [0.5, 0.9, 0.99]:
    vals, _ = value_iteration(gamma=g)
    best_action = extract_greedy_policy(vals, gamma=g)[START]
    print(f"gamma={g:.2f}: V*(start)={vals[START]:.5f}, "
          f"start action={ARROWS[best_action]}")
```

### 运行结果解读

默认参数下，预期看到：

```text
环境/概率检查：通过
迭代次数: 32
最优起点价值: 0.37385
最优策略起点价值（线性方程）: 0.37385
均匀随机策略起点价值: -0.40327
```

最优策略地图的一个可能显示是：

```text
 →    →    →   +1
 ↑   ###   ↑   -1
 ↑    →    ↑    ←
```

这表明：只看“当前朝目标走”是不够的，最优策略还考虑了打滑、墙壁、失败终点和移动步数的影响。

### 可选扩展的理解

改变折扣因子后，不仅价值数值会改变，某些状态下的贪心动作也可能改变。但不要预设“一定改变”；应以实际运行结果为准。

---

## 下一课

**第49课《Monte Carlo方法：从完整回合采样估计价值》**。进入经典强化学习阶段：下一课开始研究**不知道完整状态转移概率**时，怎样用实际运行的轨迹估计价值。第48课已交付不等于学习者已完成。
