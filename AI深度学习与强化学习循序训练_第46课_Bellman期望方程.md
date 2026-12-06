# 第46课：Bellman期望方程——把长期价值拆成即时奖励与未来价值

**阶段：** 强化学习基础  
**连续课号：** 第46课  
**学习目标：**
1. 从折扣回报递推理解 Bellman 期望方程。
2. 区分策略选择概率与环境状态转移概率。
3. 对给定策略计算状态价值和动作价值。
4. 用同步迭代求解小型 MDP，并用解析结果验证数值结果。

**建议总用时：** 55分钟

> 本课是动态规划与强化学习算法之间的重要桥梁。今天只研究“给定策略如何计算价值”，暂时不做最优动作搜索。

---

## 1. 前课回忆与易错点（5分钟）

第45课学习了状态价值与动作价值：

\[
V^\pi(s)=\mathbb{E}_\pi[G_t\mid S_t=s]
\]

\[
Q^\pi(s,a)=\mathbb{E}_\pi[G_t\mid S_t=s,A_t=a]
\]

两者关系：

\[
V^\pi(s)=\sum_a\pi(a\mid s)Q^\pi(s,a)
\]

请先回忆：
1. \(V^\pi(s)\) 固定了什么条件？
2. \(Q^\pi(s,a)\) 比 \(V^\pi(s)\) 多固定了什么？
3. 为什么价值不是当前一步的奖励？

**易错点：** 一个状态当前奖励为0，不代表它没有价值。它可能通向未来奖励很高的状态。价值衡量的是从当前开始的未来折扣回报期望。

## 2. 核心概念与直观解释（15分钟）

### 2.1 先看一个小型 MDP

我们构造三个状态：A、B、T。T 是终止状态。

- 在 B，执行唯一动作后获得奖励 +4，进入 T。
- 在 A，有两个动作：
  - `safe`：必定获得奖励 +1，进入 T。
  - `risky`：50% 概率获得奖励 0 并进入 B；50% 概率获得奖励 +2 并直接进入 T。
- 固定策略在 A 以25%概率选择 `safe`，以75%概率选择 `risky`。
- 在 B，策略选择唯一动作 `finish`。
- 折扣因子 \(\gamma=0.9\)，终止状态价值设为0。

先从 B 开始：

\[
V^\pi(B)=4
\]

在 A，如果先选 `safe`：

\[
Q^\pi(A,\text{safe})=1
\]

如果先选 `risky`：

\[
Q^\pi(A,\text{risky})
=0.5(0+0.9\times4)+0.5(2+0)
=2.8
\]

策略在 A 的状态价值是动作价值的加权平均：

\[
V^\pi(A)=0.25\times1+0.75\times2.8=2.35
\]

这个例子说明：当前价值同时受即时奖励、未来状态价值、策略动作概率和环境转移概率影响。

### 2.2 从回报递推到 Bellman 期望方程

第44课的折扣回报满足：

\[
G_t=R_{t+1}+\gamma G_{t+1}
\]

给定当前状态 \(S_t=s\)，并继续遵循固定策略 \(\pi\)，对未来回报取期望：

\[
V^\pi(s)=
\mathbb{E}_\pi[
R_{t+1}+\gamma V^\pi(S_{t+1})
\mid S_t=s]
\]

如果动作和下一状态都是离散的，可以展开为：

\[
\boxed{
V^\pi(s)=
\sum_a\pi(a\mid s)
\sum_{s'}P(s'\mid s,a)
\left[
R(s,a,s')+\gamma V^\pi(s')
\right]
}
\]

逐个理解：

- \(V^\pi(s)\)：当前状态在策略 \(\pi\) 下的价值。
- \(\pi(a\mid s)\)：Agent 在状态 \(s\) 选择动作 \(a\) 的概率。
- \(P(s'\mid s,a)\)：执行动作后，环境转移到 \(s'\) 的概率。
- \(R(s,a,s')\)：这次转移得到的即时奖励。
- \(\gamma\)：折扣因子。
- \(V^\pi(s')\)：下一状态的价值。

公式有两层平均：
1. 按策略概率，对 Agent 可能选择的动作求平均。
2. 按环境转移概率，对动作之后可能到达的状态求平均。

### 2.3 终止状态与递归

终止状态不再产生未来奖励，因此在本课定义：

\[
V^\pi(T)=0
\]

当前状态的价值依赖下一状态的价值，下一状态的价值又依赖它之后的状态。这种递归结构就是 Bellman 方程的核心。

### 2.4 期望方程不是最优性方程

今天的策略 \(\pi\) 是给定的。我们只是计算它有多好，所以要按 \(\pi(a\mid s)\) 加权。

如果把动作概率加权改成对动作取最大值，问题就变成寻找最优行为，而不再是评估当前固定策略。那是后续策略改进和价值迭代的内容。

## 3. 三道由浅入深的思考题（5分钟）

请先独立作答，再看文末答案。

1. **基础计算：** 即时奖励为0，确定性转移到状态 B，已知 \(V^\pi(B)=10\)，\(\gamma=0.9\)。当前状态价值是多少？
2. **理解公式：** Bellman 期望方程为什么既要对动作概率求和，也要对下一状态转移概率求和？两层概率分别来自哪里？
3. **深入判断：** 如果把固定策略的动作概率加权改成“选择价值最大的动作”，我们还在计算同一个 Bellman 期望方程吗？为什么？

## 4. 主实验：同步迭代求解固定策略的状态价值（25分钟）

### 4.1 实验说明

**模拟数据：** 以下是人工构造的三个状态小型 MDP，不是真实环境数据，也不连接外部数据。

| 当前状态 | 动作 | 下一状态 | 概率 | 即时奖励 |
|---|---|---|---:|---:|
| A | safe | T | 1.0 | +1 |
| A | risky | B | 0.5 | 0 |
| A | risky | T | 0.5 | +2 |
| B | finish | T | 1.0 | +4 |

固定策略：

| 状态 | 动作 | 策略概率 |
|---|---|---:|
| A | safe | 0.25 |
| A | risky | 0.75 |
| B | finish | 1.00 |

### 4.2 练习任务与 TODO（先独立完成）

请按顺序完成：

- **TODO 1：** 用字典表示状态、动作、转移概率和奖励。
- **TODO 2：** 实现 `action_value`，计算给定状态和动作的期望回报。
- **TODO 3：** 实现 `bellman_update`，按固定策略概率汇总动作价值。
- **TODO 4：** 从所有状态价值为0开始，同步迭代，直到最大变化小于容差。
- **TODO 5：** 画出各状态价值随迭代变化的曲线，并检查最终结果。

练习骨架：

```python
# TODO 1：定义 transitions 和 policy

def action_value(state, action, values, gamma):
    # TODO 2：对可能的下一状态求期望
    ...

def bellman_update(values, gamma):
    # TODO 3：对策略可能选择的动作求期望
    ...

def policy_evaluation(gamma=0.9, tol=1e-10):
    # TODO 4：同步更新所有状态，直到收敛
    ...
```

**同步更新要求：** 本轮所有新状态价值都必须根据上一轮旧的 `values` 计算。不要在遍历状态时一边计算一边覆盖旧值。

### 4.3 检查点

正确结果应接近：

```text
V(A) = 2.3500
V(B) = 4.0000
V(T) = 0.0000
Q(A, safe) = 1.0000
Q(A, risky) = 2.8000
```

同时检查：
- 每个状态下策略动作概率之和为1；
- 每个状态—动作对的转移概率之和为1；
- 终止状态价值始终为0；
- 迭代结束时最大变化小于容差。

### 4.4 可选扩展：折扣因子敏感性

保持环境和策略不变，分别设置 \(\gamma=0.5,0.9,1.0\)，观察 \(V(A)\)。

思考：为什么未来奖励的折扣程度变化，会改变当前状态价值？

### 4.5 求解过程与验证说明

本实验是**基于已知环境模型的动态规划**，不是神经网络训练，因此没有训练集/验证集划分。我们用每轮 Bellman 更新记录求解过程，并用手算得到的解析值独立验证程序结果。这是本任务更合适的验证方式。

## 5. 复盘与知识关联（5分钟）

请用自己的话复述：

1. Bellman 方程从 \(G_t=R_{t+1}+\gamma G_{t+1}\) 得来。
2. 当前价值由即时奖励和折扣后的下一状态价值共同决定。
3. 策略概率描述 Agent 如何选动作；转移概率描述环境如何响应动作。
4. 固定策略的期望方程使用概率加权，不使用动作最大化。
5. 下一课将把这个更新扩展到更多状态，系统学习策略评估和收敛判断。

**与后续课程的联系：** 动态规划在已知模型时使用 Bellman 更新；TD、Q-learning 和 DQN 则会在模型未知或不直接使用完整模型时，利用经验近似这些价值关系。

---

# 参考答案

## A. 思考题答案

1. 当前状态价值为：

\[
V(s)=0+0.9\times10=9
\]

2. 第一层概率来自 Agent 的策略：Agent 可能选择不同动作。第二层概率来自环境：执行同一个动作也可能到达不同下一状态。两种随机性都必须纳入期望。
3. 不是。取最大值改变了问题：原来是在评价固定策略，现在是在寻找价值最高的动作，属于最优性方程的思路。

## B. TODO 解题思路

1. 每条转移记录为 `(probability, next_state, reward)`。
2. 一个动作的价值为所有可能结果的 `probability * (reward + gamma * next_state_value)` 之和。
3. 一个状态的价值为所有动作价值按 `policy[state][action]` 加权后的和。
4. 每轮先生成完整的 `new_values`，再整体替换旧 `values`。
5. 用 `max(abs(new_values[s] - values[s]))` 判断本轮最大变化是否小于容差。

## C. 完整可运行参考实现

```python
import numpy as np
import matplotlib.pyplot as plt

# 固定随机种子，方便未来扩展实验复现。
# 本课的 MDP 是确定性表格模型，求解过程本身不使用随机采样。
SEED = 46
np.random.seed(SEED)

# 人工构造的模拟 MDP
states = ["A", "B", "T"]
terminal_states = {"T"}
gamma = 0.9

# 格式：(转移概率, 下一状态, 即时奖励)
transitions = {
    "A": {
        "safe": [(1.0, "T", 1.0)],
        "risky": [(0.5, "B", 0.0), (0.5, "T", 2.0)]
    },
    "B": {
        "finish": [(1.0, "T", 4.0)]
    },
    "T": {}
}

# 固定策略
policy = {
    "A": {"safe": 0.25, "risky": 0.75},
    "B": {"finish": 1.0},
    "T": {}
}

# 概率分布检查
for state in states:
    if state in terminal_states:
        continue

    assert np.isclose(sum(policy[state].values()), 1.0)

    for action, outcomes in transitions[state].items():
        assert np.isclose(sum(item[0] for item in outcomes), 1.0)


def action_value(state, action, values, gamma):
    """给定状态和首个动作，之后按当前固定策略行动时的动作价值。"""
    total = 0.0

    for probability, next_state, reward in transitions[state][action]:
        total += probability * (
            reward + gamma * values[next_state]
        )

    return total


def bellman_update(values, gamma):
    """同步执行一次固定策略的 Bellman 期望更新。"""
    new_values = {}

    for state in states:
        if state in terminal_states:
            new_values[state] = 0.0
            continue

        state_value = 0.0

        for action, action_probability in policy[state].items():
            q_value = action_value(
                state, action, values, gamma
            )
            state_value += action_probability * q_value

        new_values[state] = state_value

    return new_values


def policy_evaluation(gamma=0.9, tol=1e-12, max_iterations=1000):
    """从零价值开始迭代，直到最大变化小于 tol。"""
    values = {state: 0.0 for state in states}
    history = {state: [values[state]] for state in states}

    for iteration in range(max_iterations):
        # 同步更新：所有新值都只读取上一轮 values
        new_values = bellman_update(values, gamma)

        delta = max(
            abs(new_values[state] - values[state])
            for state in states
        )

        values = new_values

        for state in states:
            history[state].append(values[state])

        if delta < tol:
            return values, history, iteration + 1, delta

    raise RuntimeError("价值评估在 max_iterations 内未收敛")


# 运行固定策略评估
values, history, n_iterations, final_delta = policy_evaluation(
    gamma=gamma
)

print("迭代次数:", n_iterations)
print("最终最大变化:", final_delta)

for state in states:
    print(f"V({state}) = {values[state]:.4f}")

# 用解析结果进行独立验证
expected_values = {"A": 2.35, "B": 4.0, "T": 0.0}

for state in states:
    assert abs(values[state] - expected_values[state]) < 1e-8

assert values["T"] == 0.0
assert final_delta < 1e-12

# 检查动作价值
q_safe = action_value("A", "safe", values, gamma)
q_risky = action_value("A", "risky", values, gamma)

print("Q(A, safe) =", round(q_safe, 4))
print("Q(A, risky) =", round(q_risky, 4))

assert abs(q_safe - 1.0) < 1e-8
assert abs(q_risky - 2.8) < 1e-8

# 可视化：Bellman 迭代过程中各状态价值的变化
plt.figure(figsize=(7, 4))

for state in states:
    plt.plot(
        history[state],
        marker="o",
        label=f"V({state})"
    )

plt.xlabel("Iteration")
plt.ylabel("State value")
plt.title("Bellman expectation updates")
plt.grid(alpha=0.3)
plt.legend()
plt.show()

# 可选扩展：改变折扣因子
for g in [0.5, 0.9, 1.0]:
    result, _, _, _ = policy_evaluation(gamma=g)
    print(f"gamma={g:.1f}: V(A)={result['A']:.3f}")
```

## D. 预期输出

```text
V(A) = 2.3500
V(B) = 4.0000
V(T) = 0.0000
Q(A, safe) = 1.0000
Q(A, risky) = 2.8000
```

折扣因子实验：

| Gamma | V(A) |
|---:|---:|
| 0.5 | 1.750 |
| 0.9 | 2.350 |
| 1.0 | 2.500 |

## 下一课

**第47课《策略评估：使用 Bellman 方程迭代求解整个状态空间》**

下一课将进一步研究多状态策略评估、同步迭代、收敛阈值和结果可靠性检查。
