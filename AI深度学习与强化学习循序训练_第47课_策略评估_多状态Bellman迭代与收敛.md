# 第47课｜策略评估：多状态 Bellman 迭代与收敛

**阶段：** 强化学习基础（第42–48课）  
**连续课号：** 第47课  
**建议总用时：** 55分钟  
**学习目标：** 能把第46课的 Bellman 更新推广到整个状态空间；理解同步迭代与收敛阈值；用独立线性方程解检验数值结果。

> 进度说明：第46课已经学习完成。本课只评价**给定策略**，不优化策略，也不把课程推送视为本课已学会。

## 1. 前课回忆与易错点（5分钟）

第46课讨论了 Bellman **期望**方程：

$$V^\pi(s)=\sum_a\pi(a\mid s)\sum_{s'}P(s'\mid s,a)[R(s,a,s')+\gamma V^\pi(s')]$$

先口头回答：为什么固定策略要按动作概率加权，而不是对动作取最大值？为什么终点值为0不代表“进入终点”的奖励为0？

**易错点：** 第46课的 A→B→T 最多两次动作便终止，因此几轮更新就能算准。若状态之间能来回转移，未来奖励会经过许多步才影响前面的状态，迭代收敛就需要更多轮。本课研究这种情况。

## 2. 核心概念与直观解释（15分钟）

### 2.1 一条可能来回打滑的走廊

构造7个格子 `0—1—2—3—4—5—6`：0和6是终点，奖励分别为−1和+1；其余移动奖励为0。Agent 的**固定策略**在任何中间格都以0.7概率选右、0.3概率选左。环境以0.8概率执行命令，0.2概率反向执行。所有概率均为人工设定，**不是外部真实数据**。

即便 Agent 倾向向右，也可能连续打滑或反复走动。因此在状态3，未来回报会经过很多步才能传回来。仅计算一轮 Bellman 更新是不够的。

### 2.2 多状态上的同步策略评估

用上一轮全部状态价值 $V_k$，更新出下一轮 $V_{k+1}$：

$$V_{k+1}(s)=\sum_a\pi(a\mid s)\sum_{s'}P(s'\mid s,a)\left[r(s,a,s')+\gamma V_k(s')\right]$$

$k$ 是迭代次数，$r(s,a,s')$ 是当前转移奖励，$\gamma=0.9$ 是折扣因子。**同步**意味着所有新值只能读取本轮开始时的旧 $V_k$，不能边更新边覆盖。终止状态固定为0。

### 2.3 什么叫“收敛”？

把新旧价值中变化最大的一个记作：

$$\Delta_k=\max_s\left|V_{k+1}(s)-V_k(s)\right|$$

当 $\Delta_k<\text{tol}$ 时，我们说相邻两轮变化足够小，可以停止；$\text{tol}$ 是人为指定的精度阈值。

**注意：** 小变化不是“与真值的误差完全为零”。在有限状态、折扣 $0\le\gamma<1$ 且转移模型固定时，Bellman 期望算子具有压缩性质；同步迭代会逼近唯一价值函数，并且可用 $\gamma\Delta_k/(1-\gamma)$ 给出停止时的一个保守误差上界（从下一轮与当前轮变化推得）。本课不要求证明，只需要认识“残差阈值”与“真实误差”是不同概念。

### 2.4 与第46课的区别

第46课：少量状态，回报路径很短。第47课：存在回路，价值通过多次更新逐步传播。我们不会训练模型：**这是已知转移概率的动态规划评估**，因此不设置机器学习训练集/验证集，而用独立的线性方程计算结果来验证。

## 3. 三道思考题（5分钟）

1. **基础：** 如果某轮 `V_old[3]=0.2`、`V_new[3]=0.26`，另一个状态变化为0.03，那么本轮 $\Delta$ 至少是多少？
2. **进阶：** 为什么同步更新不能在计算状态4时直接用已经刚刚更新过的状态3的新值？如果这样做，算法一定错误吗？
3. **深入：** 当 `tol` 从 `1e-3` 减小到 `1e-8`，一般会对迭代次数与数值精度产生什么影响？为什么单看 `delta < tol` 还不算独立验证？

请先作答再看参考答案。

## 4. 主实验（25分钟）｜七格随机走廊的迭代策略评估

### 4.1 任务与 TODO（先练习）

模拟环境：状态0–6，0/6为终止状态；固定策略选右概率0.7；动作按预期执行概率0.8；到达0奖励−1、到达6奖励+1；其余奖励0，$\gamma=0.9$。策略与模型均已知。

- **TODO 1：** 写出策略概率与状态转移模型。思考在中间状态时，实际向右的合成概率是多少？
- **TODO 2：** 实现一次同步 Bellman 更新，注意终点价值保持0。
- **TODO 3：** 保存每轮最大变化 `delta`，直到小于阈值 `tol=1e-8`。
- **TODO 4：** 画出 `delta` 随迭代次数下降的曲线，并打印每个状态的最终价值。
- **TODO 5：** 用 `numpy.linalg.solve` 求一个**独立**的线性方程解，并断言二者接近。

练习骨架（这是说明代码，不影响整份 Notebook 从上到下运行）：

```python
# TODO 1: policy / transitions
# TODO 2: new_value[s] = sum_a pi(a|s) * sum_outcome p * (r + gamma * old[next_s])
# TODO 3: delta = max(abs(new[s] - old[s]) for s in states)
# TODO 4: 保存 delta_history 并画收敛曲线
# TODO 5: 解 (I - gamma * P_pi) V = r_pi，与迭代值比较
```

### 4.2 运行检查点

- 对每个中间状态，策略概率和转移概率分别加起来等于1。
- 在本环境，实际向右概率应为 $0.7\times0.8+0.3\times0.2=0.62$。
- `V[0]==V[6]==0`（终止状态本身的未来价值为0）。
- `delta_history[-1] < 1e-8`，且迭代值与独立线性方程解的最大差小于 `1e-6`。
- 靠右的状态价值一般更高，但中间状态的具体值由随机转移和折扣共同决定。

### 4.3 可选扩展

只修改固定策略向右概率为0.5，再运行评估并对比各状态价值，观察“**评价不同策略**”与“**改进策略**”的区别：这里你是手动指定不同策略并重新评价，程序本身还没有学会选择更好的动作。

## 5. 复盘与知识关联（5分钟）

- 在已知 MDP 下，一次 Bellman 更新把下一步价值“向前传播”。
- 有状态回路时通常需要反复迭代，而不仅仅是一轮计算。
- 同步更新采用“整轮旧值→整轮新值”，易于理解和检查。
- $\Delta$ 衡量两轮变化；小 $\Delta$ 不是无需验证的万能保证。
- 固定策略评估不选最优动作；下一阶段将研究策略改进与价值迭代。

---
# 参考答案（完成练习后再看）

**思考题1：** 至少0.06，若这两个状态是最大变化来源则 $\Delta=0.06$。

**思考题2：** 因为那变成了“原地更新”（异步/Gauss–Seidel风格），已不再是这里指定的同步算法。它不一定错误，某些条件下也能收敛，但不同状态遍历顺序会影响各轮的中间结果；本课先采用容易复现的同步版本。

**思考题3：** 阈值越小一般需要更多轮，数值结果通常更接近固定点。`delta` 仅反映迭代的变化量；独立线性方程解能直接交叉检查结果是否正确。

以下代码为完整参考实现。按照顺序执行即可，不需要安装强化学习第三方库；仅需 `numpy`、`matplotlib`。

```python
import numpy as np
import matplotlib.pyplot as plt

SEED = 47
np.random.seed(SEED)
N_STATES = 7
STATES = list(range(N_STATES))
TERMINALS = {0, 6}
LEFT, RIGHT = 0, 1
GAMMA = 0.9

def build_mdp(right_prob=0.7, intended_prob=0.8):
    """人工构造的模拟 MDP 与固定策略。"""
    assert 0 <= right_prob <= 1 and 0 <= intended_prob <= 1
    policy = {}
    transitions = {}
    for s in STATES:
        if s in TERMINALS:
            policy[s] = {}
            transitions[s] = {}
            continue
        policy[s] = {LEFT: 1 - right_prob, RIGHT: right_prob}
        transitions[s] = {}
        for a in [LEFT, RIGHT]:
            outcomes = []
            for actual_action, p in [(a, intended_prob), (1 - a, 1 - intended_prob)]:
                nxt = int(np.clip(s + (-1 if actual_action == LEFT else 1), 0, N_STATES - 1))
                reward = -1.0 if nxt == 0 else (1.0 if nxt == 6 else 0.0)
                outcomes.append((p, nxt, reward))
            transitions[s][a] = outcomes
    return policy, transitions

policy, transitions = build_mdp()
for s in STATES:
    if s in TERMINALS: continue
    assert np.isclose(sum(policy[s].values()), 1.0)
    for a in [LEFT, RIGHT]:
        assert np.isclose(sum(p for p, _, _ in transitions[s][a]), 1.0)
p_right_actual = policy[3][RIGHT] * 0.8 + policy[3][LEFT] * 0.2
assert np.isclose(p_right_actual, 0.62)
print('实际向右概率:', p_right_actual)
```

### 参考实现：一次同步更新与迭代到收敛

先复制旧价值再计算全部新价值；每轮保存最大差，便于诊断。

```python
def bellman_sweep(old_values, policy, transitions, gamma=GAMMA):
    new_values = old_values.copy()
    for s in STATES:
        if s in TERMINALS:
            new_values[s] = 0.0
            continue
        total = 0.0
        for a, pi_a in policy[s].items():
            action_value = sum(
                p * (reward + gamma * old_values[nxt])
                for p, nxt, reward in transitions[s][a]
            )
            total += pi_a * action_value
        new_values[s] = total
    return new_values

def evaluate_policy(policy, transitions, gamma=GAMMA, tol=1e-8, max_iter=10000):
    values = np.zeros(N_STATES, dtype=float)
    delta_history = []
    values_history = [values.copy()]
    for k in range(max_iter):
        updated = bellman_sweep(values, policy, transitions, gamma)
        delta = float(np.max(np.abs(updated - values)))
        delta_history.append(delta)
        values_history.append(updated.copy())
        values = updated
        if delta < tol:
            return values, np.array(delta_history), np.array(values_history)
    raise RuntimeError('未在最大迭代次数内达到收敛阈值')

values, deltas, value_history = evaluate_policy(policy, transitions)
print('迭代轮数:', len(deltas))
print('最终 delta:', f'{deltas[-1]:.3e}')
print('状态价值:', np.round(values, 5))
assert deltas[-1] < 1e-8
assert values[0] == 0 and values[6] == 0
```

### 独立验证：矩阵解

从同一环境模型构造固定策略下的期望即时奖励向量 $r_\pi$ 和状态转移矩阵 $P_\pi$，求解 $(I-\gamma P_\pi)V=r_\pi$。终止状态对应行保持零奖励、零转移，得到0价值。

```python
def exact_policy_values(policy, transitions, gamma=GAMMA):
    p_pi = np.zeros((N_STATES, N_STATES), dtype=float)
    r_pi = np.zeros(N_STATES, dtype=float)
    for s in STATES:
        if s in TERMINALS:
            continue
        for a, action_prob in policy[s].items():
            for p, nxt, reward in transitions[s][a]:
                p_pi[s, nxt] += action_prob * p
                r_pi[s] += action_prob * p * reward
    exact = np.linalg.solve(np.eye(N_STATES) - gamma * p_pi, r_pi)
    return exact

exact = exact_policy_values(policy, transitions)
max_error = float(np.max(np.abs(values - exact)))
print('独立线性方程解:', np.round(exact, 5))
print('最大绝对误差:', f'{max_error:.3e}')
assert max_error < 1e-6
assert np.all(np.diff(values[1:-1]) > 0)  # 价值从左向右严格增加
```

### 可视化：收敛曲线与状态价值

画两张独立的图：一张展示最大更新变化的衰减，另一张对比迭代结果与线性方程解。

```python
plt.figure(figsize=(7, 4))
plt.semilogy(np.arange(1, len(deltas) + 1), deltas)
plt.axhline(1e-8, linestyle='--', label='tol = 1e-8')
plt.xlabel('Iteration')
plt.ylabel('Max value change (log scale)')
plt.title('Policy evaluation convergence')
plt.legend()
plt.grid(alpha=0.3)
plt.show()

plt.figure(figsize=(7, 4))
plt.plot(STATES, exact, marker='o', label='Exact linear solve')
plt.plot(STATES, values, marker='x', linestyle='--', label='Bellman iteration')
plt.xlabel('State')
plt.ylabel('Value')
plt.title('State values under fixed policy')
plt.legend()
plt.grid(alpha=0.3)
plt.show()
```

### 可选扩展：仅改变策略

比较向右概率0.7和0.5的价值曲线。以下是在手动指定策略后重新评价，不是算法自动改进策略。

```python
policy_half, trans_half = build_mdp(right_prob=0.5)
values_half, _, _ = evaluate_policy(policy_half, trans_half)
print('偏右策略 V(3):', round(float(values[3]), 4))
print('均衡策略 V(3):', round(float(values_half[3]), 4))
assert values[3] > values_half[3]
```

## 下一课

**第48课《策略改进与价值迭代：从评估走向优化》**。将使用当前计算出的动作价值改善策略，并完成一个小型 GridWorld 动态规划练习。
