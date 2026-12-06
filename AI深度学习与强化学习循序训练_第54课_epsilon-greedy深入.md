# AI深度学习与强化学习循序训练

## 第54课：$\epsilon$-greedy深入——探索率、衰减与学习稳定性

**阶段：** 经典强化学习（第49—55课）  
**课号：** 第54课（第53课Q-learning已交付；交付不等于完成）  
**目标：** 理解探索—利用权衡，比较固定与衰减探索率，并分离训练策略和评估策略。  
**建议总用时：** 55分钟

> 实验使用人工构造的模拟环境，不使用外部数据。

---

## 1. 前课回忆与易错点｜5分钟

Q-learning的非终止目标为：

$$
Y_t=R_{t+1}+\gamma\max_{a'}Q(S_{t+1},a')
$$

请回忆：行为策略与目标策略各负责什么？为什么Q-learning是off-policy？终止转移为何不能继续bootstrap？

**易错点：** TD目标取最大值，不等于训练时实际动作永远贪心。没有探索，智能体只能更新碰巧访问过的状态—动作对。

---

## 2. 核心概念与直觉｜15分钟

利用是选择当前估值最高的动作；探索是尝试信息不足的动作。只利用可能锁定“当前看起来最好”但实际次优的动作。

$\epsilon$-greedy以概率$1-\epsilon$选择贪心动作，以概率$\epsilon$在$m$个动作中均匀随机选择。若贪心动作唯一：

$$
P(A=a\mid S=s)=
\begin{cases}
1-\epsilon+\frac{\epsilon}{m}, & a=\arg\max_b Q(s,b)\\
\frac{\epsilon}{m}, & \text{其他动作}
\end{cases}
$$

随机分支也可能抽中贪心动作，所以它的总概率包含$\epsilon/m$。

固定探索率简单稳健，但训练后期仍会随机行动。常见的指数衰减为：

$$
\epsilon_e=\max(\epsilon_{\min},\epsilon_0\lambda^e)
$$

$e$是回合编号，$\epsilon_0$是初始值，$\lambda$是衰减系数，$\epsilon_{\min}$是下限。

- 衰减过快：高价值路径尚未被发现，策略就锁定；
- 衰减过慢：后期随机动作仍多，训练回报持续波动；
- 完全不探索：结果依赖初值、平局规则和早期经验。

训练时使用$\epsilon>0$是为了收集信息。最终评估通常使用纯贪心策略：

$$
a=\arg\max_b Q(s,b)
$$

因此要分别报告训练曲线、纯贪心评估，以及多个随机种子的分布。

---

## 3. 思考题｜5分钟

1. 4个动作、唯一贪心动作、$\epsilon=0.2$时，贪心动作和每个非贪心动作的概率分别是多少？
2. 若前10回合就把$\epsilon$从1降到0，训练很快稳定但不同随机种子结果差异很大，最可能的问题是什么？
3. 方案A后期仍使用$\epsilon=0.1$，方案B已衰减到0.01。只比较最后100个训练回合回报是否公平？还应补充什么？

先作答，再查看文末答案。

---

## 4. 主实验：探索率如何影响Q-learning｜25分钟

### 人工分叉走廊

- 起点动作0：得到安全奖励0.20并终止；
- 起点动作1：奖励-0.02，进入走廊；
- 走廊中动作0原地停留，动作1继续前进；
- 连续前进到尽头可得1.00并终止；
- 每回合最多30步。

安全动作容易发现但价值较低；目标奖励更高，却需要连续探索。

### TODO

1. 实现$\epsilon$-greedy；
2. 实现指数衰减与探索下限；
3. 正确处理终止和非终止TD目标；
4. 比较零探索、固定0.10、从1.0衰减到0.02；
5. 每种方案运行10个随机种子并做纯贪心评估；
6. 画训练回报移动平均与探索率曲线。

~~~python
def epsilon_greedy(Q, state, epsilon, rng):
    # TODO 1
    ...

def decayed_epsilon(episode, start=1.0, minimum=0.02, decay=0.995):
    # TODO 2
    ...
~~~

### 检查点

- Q表形状为(5, 2)，数值均有限；
- 探索率始终在$[0,1]$；
- 衰减方案首值为1.0，末值不低于0.02；
- 评估过程不注入随机探索；
- 默认参数下，零探索锁定安全动作，合理探索能发现高奖励目标；
- 结论基于多个随机种子，而非单次幸运结果。

### 可选扩展

比较衰减系数0.98、0.995、0.999的首次发现目标回合、末期训练回报和纯贪心目标到达率。

---

## 5. 复盘｜5分钟

1. $\epsilon$-greedy在探索与利用间折中。
2. 完全不探索可能永久错过更优路径。
3. 探索率衰减不是越快越好。
4. 训练策略可以探索，评估策略应纯贪心。
5. 探索实验需要多个随机种子。

---

# 参考答案与完整实现

## 思考题答案

1. 每个动作从随机分支得到$0.2/4=0.05$。贪心动作总概率为$0.8+0.05=0.85$，每个非贪心动作是0.05。
2. 探索率衰减过快，关键动作尚未访问就停止探索，结果依赖早期经验。
3. 不公平。A的训练回报包含更多主动探索损失。应对最终Q表做相同的纯贪心评估，并汇总多个随机种子的均值与标准差。

## 完整可运行参考实现

~~~python
import numpy as np
import matplotlib.pyplot as plt

# 人工模拟环境
N_STATES, N_ACTIONS, MAX_STEPS = 5, 2, 30
GAMMA, ALPHA, N_EPISODES = 0.95, 0.20, 3000

def step_env(state, action):
    if state == 0 and action == 0:
        return 0, 0.20, True, "safe"
    if state == 0 and action == 1:
        return 1, -0.02, False, None
    if action == 0:
        return state, -0.02, False, None
    if state == N_STATES - 1:
        return state, 1.00, True, "goal"
    return state + 1, -0.02, False, None

def epsilon_greedy(Q, state, epsilon, rng):
    if rng.random() < epsilon:
        return int(rng.integers(N_ACTIONS))
    return int(np.argmax(Q[state]))  # 确定性平局规则

def decayed_epsilon(episode, start=1.0, minimum=0.02, decay=0.995):
    return float(max(minimum, start * decay ** episode))

def train_q_learning(schedule, seed, n_episodes=N_EPISODES):
    rng = np.random.default_rng(seed)
    Q = np.zeros((N_STATES, N_ACTIONS))
    returns = np.empty(n_episodes)
    epsilons = np.empty(n_episodes)
    outcomes = []

    for episode in range(n_episodes):
        epsilon = float(schedule(episode))
        assert 0 <= epsilon <= 1
        epsilons[episode] = epsilon
        state, total_return, outcome = 0, 0.0, "timeout"

        for _ in range(MAX_STEPS):
            action = epsilon_greedy(Q, state, epsilon, rng)
            next_state, reward, done, observed = step_env(state, action)
            total_return += reward
            target = reward if done else reward + GAMMA * np.max(Q[next_state])
            Q[state, action] += ALPHA * (target - Q[state, action])
            state = next_state
            if done:
                outcome = observed
                break

        returns[episode] = total_return
        outcomes.append(outcome)

    assert Q.shape == (5, 2)
    assert np.all(np.isfinite(Q)) and np.all(np.isfinite(returns))
    return Q, returns, epsilons, np.asarray(outcomes)

def evaluate_greedy(Q, n_episodes=500):
    returns, outcomes = [], []
    for _ in range(n_episodes):
        state, total_return, outcome = 0, 0.0, "timeout"
        for _ in range(MAX_STEPS):
            action = int(np.argmax(Q[state]))
            state, reward, done, observed = step_env(state, action)
            total_return += reward
            if done:
                outcome = observed
                break
        returns.append(total_return)
        outcomes.append(outcome)
    returns, outcomes = np.asarray(returns), np.asarray(outcomes)
    return float(returns.mean()), float(np.mean(outcomes == "goal"))

schedules = {
    "zero": lambda episode: 0.0,
    "constant_0.10": lambda episode: 0.10,
    "decay_1.0_to_0.02": lambda episode: decayed_epsilon(episode),
}

all_runs, summary = {}, {}
for name, schedule in schedules.items():
    all_runs[name], metrics = [], []
    for seed in range(10):
        Q, returns, epsilons, outcomes = train_q_learning(schedule, seed)
        metrics.append(evaluate_greedy(Q))
        all_runs[name].append((Q, returns, epsilons, outcomes))
    greedy_returns = np.array([x[0] for x in metrics])
    goal_rates = np.array([x[1] for x in metrics])
    summary[name] = (
        greedy_returns.mean(), greedy_returns.std(), goal_rates.mean()
    )

for name, values in summary.items():
    print(name, {
        "return_mean": round(float(values[0]), 3),
        "return_std": round(float(values[1]), 3),
        "goal_rate": round(float(values[2]), 3),
    })

assert np.isclose(all_runs["decay_1.0_to_0.02"][0][2][0], 1.0)
assert all_runs["decay_1.0_to_0.02"][0][2][-1] >= 0.02
assert summary["zero"][2] == 0.0
assert summary["decay_1.0_to_0.02"][2] > 0.8

def moving_average(values, window=100):
    return np.convolve(values, np.ones(window) / window, mode="valid")

fig, axes = plt.subplots(1, 2, figsize=(12, 4))
window = 100
for name, runs in all_runs.items():
    mean_returns = np.stack([run[1] for run in runs]).mean(axis=0)
    axes[0].plot(
        np.arange(window, N_EPISODES + 1),
        moving_average(mean_returns, window),
        label=name,
    )
    axes[1].plot(runs[0][2], label=name)

axes[0].set(title="Training return: mean of 10 seeds",
            xlabel="Episode", ylabel="100-episode moving average")
axes[1].set(title="Epsilon schedules", xlabel="Episode", ylabel="epsilon")
for ax in axes:
    ax.grid(alpha=0.3)
    ax.legend()
plt.tight_layout()
plt.show()
~~~

## 可选扩展参考实现

~~~python
for decay in [0.98, 0.995, 0.999]:
    first_goals, late_returns, goal_rates = [], [], []
    for seed in range(10):
        schedule = lambda episode, d=decay: decayed_epsilon(
            episode, start=1.0, minimum=0.02, decay=d
        )
        Q, returns, epsilons, outcomes = train_q_learning(schedule, seed)
        found = np.flatnonzero(outcomes == "goal")
        first_goals.append(int(found[0]) if len(found) else N_EPISODES)
        late_returns.append(float(returns[-100:].mean()))
        goal_rates.append(evaluate_greedy(Q)[1])
    print(decay, {
        "first_goal": round(float(np.mean(first_goals)), 2),
        "late_return": round(float(np.mean(late_returns)), 3),
        "goal_rate": round(float(np.mean(goal_rates)), 3),
    })
~~~

## 下一课

**第55课：表格型Q-learning综合项目——训练、探索、诊断与评估。**
