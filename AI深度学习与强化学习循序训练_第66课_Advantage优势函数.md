# AI深度学习与强化学习循序训练

## 第66课：Advantage——动作比状态平均水平好多少

**阶段：** 策略梯度与策略优化（第63—70课）  
**连续课号：** 第66课（第65课已成功交付；交付不代表已经完成学习）  
**建议总用时：** 55分钟  
**核心知识点：** 用优势函数比较某个动作与当前状态平均水平，并作为Actor更新权重。  
**关联概念：** 状态baseline与`.detach()`。

## 学习目标

1. 区分$Q(s,a)$、$V(s)$和$A(s,a)$。
2. 解释优势为正、为负和接近零时Actor的更新方向。
3. 理解减去只依赖状态的baseline为何不改变期望策略梯度。
4. 用TD误差构造一步优势估计。
5. 在PyTorch中正确分离Actor与Critic的梯度路径。

> 本课使用人工两状态两动作任务，便于精确计算优势与梯度方差；不使用外部数据。

---

## 1. 前课回忆与易错点｜5分钟

回忆第65课：

1. Actor和Critic分别输出什么？
2. TD误差为正时，Actor如何调整刚选择动作的概率？
3. 为什么终点的TD目标不再加$\gamma V(s')$？

**易错点：** 优势为负不表示动作必然获得负奖励。它只表示该动作比当前状态下的平均预期更差。例如两个动作都能获得正奖励，奖励较低的动作仍可能具有负优势。

---

## 2. 核心概念与直观解释｜15分钟

### 2.1 从绝对价值到相对价值

动作价值$Q^\pi(s,a)$回答“在状态$s$选择动作$a$后，未来总回报是多少”；状态价值$V^\pi(s)$回答“按当前策略行动时，该状态平均能获得多少回报”。优势函数定义为：

$$
A^\pi(s,a)=Q^\pi(s,a)-V^\pi(s)
$$

- $A>0$：动作优于当前策略在该状态的平均水平；
- $A<0$：动作差于平均水平；
- $A\approx0$：动作表现接近预期，策略不必大幅改变。

### 2.2 为什么减去baseline

Actor只需要知道动作相对好坏，而不是回报的绝对水平。对只依赖状态的baseline $b(s)$：

$$
\mathbb E_{a\sim\pi}\left[b(s)\nabla_\theta\log\pi_\theta(a|s)\right]=0
$$

因此用$G_t-b(s_t)$替代$G_t$，不会系统性改变期望梯度方向，却通常能降低梯度估计方差。最佳baseline并不一定精确等于$V(s)$，但状态价值是自然且可学习的选择。

### 2.3 一步TD优势

Actor-Critic通常不等完整回合结束，而用Critic给出一步估计：

$$
\hat A_t=\delta_t=r_{t+1}+\gamma(1-d_{t+1})V_\phi(s_{t+1})-V_\phi(s_t)
$$

它同时是Critic的TD误差和Actor的优势估计。它比Monte Carlo回报方差低，但因为依赖Critic估计，会引入自举偏差。

### 2.4 Actor与Critic的损失

- Actor：`-(log_prob * advantage.detach()).mean()`；
- Critic：拟合TD目标，或最小化$\frac12\hat A_t^2$；
- `.detach()`让Actor把优势当作固定权重，避免Actor损失顺便改变Critic。

Critic仍通过自己的损失学习。两个网络协同，但梯度职责必须清楚。

---

## 3. 三道思考题｜5分钟

1. 某状态下两个动作的$Q$分别为5和3，当前策略概率分别为0.75和0.25。求$V$与两个优势。
2. 一个动作奖励为正但优势为负，是否矛盾？请给出直观解释。
3. Actor loss里不对优势使用`.detach()`，可能导致什么错误的梯度路径？

先独立回答，再查看文末答案。

---

## 4. 主实验：优势、方差与Actor-Critic更新｜25分钟

### 4.1 人工任务

构造两个状态、两个动作：

- 状态0中动作0平均奖励更高；
- 状态1中动作1平均奖励更高；
- 奖励带高斯噪声；
- Actor学习动作概率，Critic学习状态平均奖励。

### 4.2 TODO

1. 用策略概率对$Q$加权，计算$V(s)$；
2. 计算$A(s,a)=Q(s,a)-V(s)$；
3. 验证每个状态下策略加权优势均值为0；
4. 比较原始回报梯度估计与优势梯度估计的方差；
5. 实现Actor和Critic的独立损失；
6. 检查Actor loss不会给Critic参数产生梯度。

~~~python
values = critic(states)
advantages = rewards - values

# TODO：优势只作为Actor的权重
actor_loss = -(log_probs * ...).mean()

# TODO：Critic通过自己的损失拟合平均回报
critic_loss = 0.5 * ...
~~~

### 4.3 检查点

- 每行策略概率之和为1；
- 每个状态下$\sum_a\pi(a|s)A(s,a)=0$；
- 使用状态baseline后的梯度估计方差更低；
- Actor输出形状为$(B,2)$，Critic输出为$(B,)$；
- 训练后两个状态的最优动作平均概率大于0.85；
- 单独反传Actor loss时Critic梯度为`None`。

### 4.4 可选扩展

打开`RUN_OPTIONAL`，单独反传Actor loss并检查Critic参数梯度。然后去掉`.detach()`再次观察，但不要执行优化器更新；思考为什么出现梯度并不代表这种更新就是正确的。

---

## 5. 复盘与知识关联｜5分钟

1. 优势是动作价值相对状态价值的差。
2. 优势为负不等于奖励为负，只表示低于当前状态平均水平。
3. 状态baseline不改变期望策略梯度，却可降低方差。
4. 一步TD误差可以作为低方差、有偏的优势估计。
5. Actor使用`advantage.detach()`，Critic通过自己的价值损失学习。
6. 下一课将把多个时间步的TD误差组合成GAE，在偏差与方差之间连续调节。

---

# 参考答案与完整可运行实现

## A. 思考题答案

1. $V=0.75\times5+0.25\times3=4.5$；两个优势分别为$0.5$与$-1.5$。按策略加权后均值为0。
2. 不矛盾。例如平均预期奖励为5，某动作奖励为3，奖励仍为正，但相对平均水平的优势为$-2$。
3. Actor loss的梯度会沿优势表达式进入Critic，使Critic为了让Actor loss变小而改变价值预测，混淆两种学习目标。

## B. 完整参考实现

### 1. 精确优势与梯度方差

~~~python
import random
import numpy as np
import matplotlib.pyplot as plt

SEED = 66
random.seed(SEED)
np.random.seed(SEED)

try:
    import torch
    import torch.nn as nn
    from torch.distributions import Categorical
    TORCH_AVAILABLE = True
    torch.manual_seed(SEED)
except ImportError:
    TORCH_AVAILABLE = False
    print("当前内核未安装PyTorch；NumPy优势函数实验仍可完整运行。")


# 人工两状态、两动作任务：每行是一个状态，每列是一个动作
Q_TRUE = np.array([
    [1.0, 0.0],   # 状态0更适合动作0
    [0.0, 1.5],   # 状态1更适合动作1
], dtype=np.float64)

POLICY = np.array([
    [0.70, 0.30],
    [0.40, 0.60],
], dtype=np.float64)

# V(s)是当前策略下动作价值的加权平均
V_TRUE = np.sum(POLICY * Q_TRUE, axis=1)
ADVANTAGE_TRUE = Q_TRUE - V_TRUE[:, None]

assert np.allclose(POLICY.sum(axis=1), 1.0)
assert np.allclose(
    np.sum(POLICY * ADVANTAGE_TRUE, axis=1),
    np.zeros(2),
    atol=1e-12,
)

print("V(s):", V_TRUE)
print("A(s,a):\n", ADVANTAGE_TRUE)
print("策略加权优势均值:", np.sum(POLICY * ADVANTAGE_TRUE, axis=1))


# Monte Carlo验证：减去只依赖状态的baseline不改变期望梯度，但可降低方差
rng = np.random.default_rng(SEED)
n_samples = 80_000
state_ids = rng.integers(0, 2, size=n_samples)
uniforms = rng.random(n_samples)
actions = (uniforms >= POLICY[state_ids, 0]).astype(np.int64)
rewards = Q_TRUE[state_ids, actions] + rng.normal(0.0, 1.0, n_samples)

# softmax线性策略的score：one_hot(action)-policy
one_hot = np.eye(2)[actions]
scores = one_hot - POLICY[state_ids]

raw_estimates = rewards[:, None] * scores
adv_estimates = (rewards - V_TRUE[state_ids])[:, None] * scores

raw_mean = raw_estimates.mean(axis=0)
adv_mean = adv_estimates.mean(axis=0)
raw_variance = raw_estimates.var(axis=0).mean()
adv_variance = adv_estimates.var(axis=0).mean()

assert np.allclose(raw_mean, adv_mean, atol=0.015)
assert adv_variance < raw_variance

print("未减baseline的梯度均值:", raw_mean.round(4))
print("使用Advantage的梯度均值:", adv_mean.round(4))
print("平均方差：raw=", round(raw_variance, 4), "advantage=", round(adv_variance, 4))

fig, axes = plt.subplots(1, 2, figsize=(10, 3.8))
im = axes[0].imshow(ADVANTAGE_TRUE, cmap="coolwarm", vmin=-1.0, vmax=1.0)
axes[0].set_xticks([0, 1])
axes[0].set_yticks([0, 1])
axes[0].set_xlabel("action")
axes[0].set_ylabel("state")
axes[0].set_title("Exact advantage A(s,a)")
plt.colorbar(im, ax=axes[0], fraction=0.046)

axes[1].bar(["raw return", "advantage"], [raw_variance, adv_variance])
axes[1].set_ylabel("mean estimator variance")
axes[1].set_title("State baseline reduces variance")
axes[1].grid(axis="y", alpha=0.3)
plt.tight_layout()
plt.show()

~~~

~~~python
TRAIN_MODEL = True

if TRAIN_MODEL and TORCH_AVAILABLE:
    class Actor(nn.Module):
        def __init__(self):
            super().__init__()
            self.net = nn.Linear(2, 2)

        def forward(self, states):
            return self.net(states)


    class Critic(nn.Module):
        def __init__(self):
            super().__init__()
            self.net = nn.Linear(2, 1)

        def forward(self, states):
            return self.net(states).squeeze(-1)


    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    actor = Actor().to(device)
    critic = Critic().to(device)
    actor_optimizer = torch.optim.Adam(actor.parameters(), lr=2e-2)
    critic_optimizer = torch.optim.Adam(critic.parameters(), lr=2e-2)
    generator = torch.Generator(device="cpu").manual_seed(SEED)

    reward_means = torch.tensor(Q_TRUE, dtype=torch.float32, device=device)
    actor_losses = []
    critic_losses = []
    advantage_means = []
    optimal_probabilities = []

    for update in range(500):
        state_ids = torch.randint(0, 2, (256,), generator=generator)
        states = torch.nn.functional.one_hot(state_ids, num_classes=2).float().to(device)

        logits = actor(states)
        distribution = Categorical(logits=logits)
        actions = distribution.sample()
        log_probs = distribution.log_prob(actions)

        means = reward_means[state_ids.to(device), actions]
        rewards = means + 0.7 * torch.randn(256, generator=generator).to(device)
        values = critic(states)
        advantages = rewards - values

        # Actor只能把advantage当作权重，不能借actor loss训练critic
        actor_loss = -(log_probs * advantages.detach()).mean()
        actor_optimizer.zero_grad()
        actor_loss.backward()
        torch.nn.utils.clip_grad_norm_(actor.parameters(), 5.0)
        actor_optimizer.step()

        # Critic拟合当前状态的平均回报
        critic_loss = 0.5 * advantages.pow(2).mean()
        critic_optimizer.zero_grad()
        critic_loss.backward()
        critic_optimizer.step()

        with torch.no_grad():
            probe_states = torch.eye(2, device=device)
            probe_probs = torch.softmax(actor(probe_states), dim=1)
            optimal_prob = 0.5 * (probe_probs[0, 0] + probe_probs[1, 1])

        actor_losses.append(float(actor_loss.item()))
        critic_losses.append(float(critic_loss.item()))
        advantage_means.append(float(advantages.mean().item()))
        optimal_probabilities.append(float(optimal_prob.item()))

    assert actor(torch.eye(2, device=device)).shape == (2, 2)
    assert critic(torch.eye(2, device=device)).shape == (2,)
    assert np.all(np.isfinite(actor_losses))
    assert np.all(np.isfinite(critic_losses))
    assert optimal_probabilities[-1] > 0.85

    fig, axes = plt.subplots(1, 3, figsize=(13, 3.8))
    axes[0].plot(actor_losses, alpha=0.65)
    axes[0].set_title("Actor loss")
    axes[1].plot(critic_losses, alpha=0.65)
    axes[1].set_title("Critic loss")
    axes[2].plot(optimal_probabilities)
    axes[2].axhline(0.5, color="gray", linestyle="--")
    axes[2].set_title("Probability of optimal action")
    for ax in axes:
        ax.set_xlabel("update")
        ax.grid(alpha=0.3)
    plt.tight_layout()
    plt.show()

    with torch.no_grad():
        learned_probs = torch.softmax(actor(torch.eye(2, device=device)), dim=1)
        learned_values = critic(torch.eye(2, device=device))
    print("learned policy:\n", learned_probs.cpu().numpy().round(4))
    print("learned values:", learned_values.cpu().numpy().round(4))
else:
    actor_losses = []
    critic_losses = []
    print("跳过PyTorch训练：当前内核未安装PyTorch。")

~~~

~~~python
RUN_OPTIONAL = False

if RUN_OPTIONAL and TORCH_AVAILABLE:
    # 检查detach：只反传actor loss时，critic参数不应得到梯度
    test_states = torch.eye(2, device=device)
    test_logits = actor(test_states)
    test_dist = Categorical(logits=test_logits)
    test_actions = test_dist.sample()
    test_rewards = reward_means[torch.arange(2, device=device), test_actions]
    test_advantages = test_rewards - critic(test_states)
    test_actor_loss = -(
        test_dist.log_prob(test_actions) * test_advantages.detach()
    ).mean()

    actor_optimizer.zero_grad()
    critic_optimizer.zero_grad()
    test_actor_loss.backward()
    critic_gradients = [parameter.grad for parameter in critic.parameters()]
    assert all(gradient is None for gradient in critic_gradients)
    print("detach检查通过：actor loss没有向critic传播梯度。")
else:
    print("可选扩展默认关闭，或当前环境没有PyTorch。")

~~~


### 2. PyTorch人工Actor-Critic

### 3. 可选扩展：检查detach

> 可选扩展默认关闭。将`RUN_OPTIONAL=True`后重新运行。

## C. 结果解释

- 状态0中动作0优势为正，动作1优势为负；状态1则相反；
- baseline使梯度估计围绕相对表现波动，通常比原始回报权重更稳定；
- Critic初期不准确时，优势也会带偏差，因此应同时观察Actor与Critic训练；
- Actor loss可以为负，它不是误差平方，符号本身不表示训练失败；
- 最终策略概率应倾向最优动作，但不要求精确等于1。

## D. 最终检查清单

- [ ] 能区分$Q$、$V$与$A$；
- [ ] 能解释优势正负；
- [ ] 能证明策略加权优势均值为0；
- [ ] 能解释baseline为什么不改变期望梯度；
- [ ] 能实现Actor与Critic损失；
- [ ] 能正确使用`.detach()`。

**下一课：第67课《GAE：在偏差与方差之间组合多步优势》。**
