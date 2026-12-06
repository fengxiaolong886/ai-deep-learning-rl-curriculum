# AI深度学习与强化学习循序训练

## 第68课：PPO目标函数——重要性比率、裁剪与保守策略更新

**阶段：** 策略梯度与策略优化（第63—70课）  
**连续课号：** 第68课  
**建议总用时：** 55分钟  
**核心知识点：** PPO的裁剪代理目标  
**关联概念：** 重要性比率与策略更新诊断

## 学习目标

1. 解释为什么同一批旧策略数据可以用于若干轮新策略更新。
2. 理解概率比率大于1、小于1和接近1的含义。
3. 结合优势正负解释PPO裁剪的方向。
4. 区分裁剪目标、KL诊断和梯度裁剪。
5. 在NumPy和PyTorch中实现PPO actor目标的核心部分。

> 本课使用人工生成的状态和固定rollout，不使用外部或金融数据。

---

## 1. 前课回忆与易错点｜5分钟

先独立回答：

1. GAE中的$\lambda$控制什么折中？
2. 为什么终止状态必须切断GAE递推？
3. Actor使用标准化优势时，Critic目标为什么仍应保留原始尺度？

**易错点：** PPO并不是把动作概率简单限制在固定区间。它限制的是新旧策略对已采样动作给出的概率比率，并且裁剪效果与优势的正负有关。

---

## 2. 核心概念与直观解释｜15分钟

### 2.1 从“旧策略采样”到“新策略学习”

rollout由旧策略产生。开始更新后，当前策略参数已经变化；若仍直接把旧数据当作当前策略数据使用，梯度解释会逐渐失真。PPO用重要性比率修正新旧策略对同一动作的概率差异。

### 2.2 第一个公式：重要性比率

$$
r_t(\theta)=\frac{\pi_\theta(a_t\mid s_t)}{\pi_{\mathrm{old}}(a_t\mid s_t)}
$$

- $\pi_{\mathrm{old}}$：采集rollout的旧策略，更新期间保持固定。
- $\pi_\theta$：正在优化的新策略。
- $r_t>1$：新策略提高了已采样动作的概率。
- $r_t<1$：新策略降低了该动作的概率。
- $r_t=1$：新旧策略对此动作给出相同概率。

若优势为正，提高动作概率通常有利；若优势为负，降低动作概率通常有利。因此未经约束的代理目标会推动$r_t$远离1，可能造成一次更新过大。

### 2.3 第二个公式：PPO裁剪代理目标

$$
L^{\mathrm{CLIP}}(\theta)
=\mathbb{E}_t\left[
\min\left(
r_t(\theta)\hat A_t,
\operatorname{clip}(r_t(\theta),1-\epsilon,1+\epsilon)\hat A_t
\right)
\right]
$$

- $\hat A_t$：更新前已计算并固定的优势估计。
- $\epsilon$：裁剪宽度，常用起点为0.1或0.2，但需要实验判断。
- `min`选择更保守的收益估计，避免从过大的概率变化中继续获得优化奖励。

关键是符号：

- 当$\hat A_t>0$时，$r_t$超过$1+\epsilon$后，继续提高动作概率不再增加目标。
- 当$\hat A_t<0$时，$r_t$低于$1-\epsilon$后，继续降低动作概率不再改善目标。

裁剪不是硬约束。参数共享会让一个样本的更新影响其他状态，策略仍可能移动较多。因此实践中还会监控近似KL、裁剪比例和熵。

### 2.4 三个容易混淆的“裁剪”

1. **PPO比率裁剪：** 改变优化目标，限制过度策略改进的激励。
2. **梯度裁剪：** 限制梯度范数，防止数值爆炸。
3. **动作裁剪：** 把连续动作截到合法范围，与本课目标不同。

---

## 3. 三道思考题｜5分钟

1. 某样本优势为正，概率比率从1.15升到1.50；当$\epsilon=0.2$时，裁剪目标如何变化？
2. 某样本优势为负，为什么危险方向是概率比率过小，而不是过大？
3. PPO已经裁剪了概率比率，为什么还要监控近似KL和裁剪比例？

---

## 4. 主实验与可选扩展｜25分钟

### 4.1 主实验

1. 实现新旧策略对已采样动作的概率比率。
2. 实现未裁剪目标、裁剪目标及逐样本的保守最小值。
3. 分别绘制正优势与负优势下，样本目标随概率比率变化的曲线。
4. 增大一次logit更新的幅度，观察目标、裁剪比例和近似KL。
5. 在PyTorch中固定旧策略的`old_log_probs`，对同一rollout执行多轮PPO更新，并用独立探针评估策略。

**TODO骨架：**

```python
def ppo_statistics(old_logits, new_logits, actions, advantages, clip_eps=0.2):
    old_probs = selected_probabilities(old_logits, actions)
    new_probs = selected_probabilities(new_logits, actions)
    ratios = ...                 # TODO 1
    unclipped = ...              # TODO 2
    clipped_ratios = ...         # TODO 3
    clipped = clipped_ratios * advantages
    surrogate = ...              # TODO 4：逐样本选择更保守者
    return ratios, surrogate
```

**预期检查点：**

- 新旧logit相同时，所有比率为1，裁剪比例为0。
- 正优势曲线在$r_t>1+\epsilon$后进入平台。
- 负优势曲线在$r_t<1-\epsilon$后进入平台。
- 更新幅度增大时，裁剪比例和近似KL通常会上升。
- PyTorch损失与诊断量均为有限值；评估探针与训练rollout分离。

### 4.2 可选扩展

固定同一次策略变化，比较$\epsilon\in\{0.05,0.1,0.2,0.4\}$。思考：更小的$\epsilon$为何更保守，却不一定带来更好的最终策略？

---

## 5. 复盘与知识关联｜5分钟

完成后应能解释：

1. 重要性比率比较新旧策略对同一已采样动作的概率。
2. PPO裁剪的方向取决于优势的正负。
3. 裁剪削弱过度更新的激励，但不是严格的策略距离约束。
4. 旧策略概率和优势在一轮PPO更新周期中应保持固定。
5. 近似KL与裁剪比例是重要诊断，而不是额外训练目标的同义词。

**下一课：第69课《简化PyTorch PPO：rollout、GAE与多轮小批量更新》。**

---

# 参考答案与完整实现

> 请先完成上面的思考题和TODO，再阅读本节。

## 思考题答案

1. 正优势样本在$r_t=1.2$后进入裁剪平台；从1.15升至1.20仍能改善目标，但继续升到1.50不再增加裁剪目标。
2. 负优势意味着应降低该动作概率。若$r_t$过小，未经约束的目标会持续奖励这种大幅降低；下界裁剪阻止继续获得额外改进。
3. 比率裁剪不是硬约束，参数共享会让未直接观察的动作概率也变化。近似KL衡量整体移动规模，裁剪比例反映有多少样本已触及裁剪区。

## NumPy参考实现

```python
import random
import numpy as np
import matplotlib.pyplot as plt

SEED = 68
random.seed(SEED)
np.random.seed(SEED)


def softmax(logits):
    shifted = logits - np.max(logits, axis=-1, keepdims=True)
    exp_logits = np.exp(shifted)
    return exp_logits / exp_logits.sum(axis=-1, keepdims=True)


def selected_probabilities(logits, actions):
    probabilities = softmax(logits)
    return probabilities[np.arange(len(actions)), actions]


def ppo_statistics(old_logits, new_logits, actions, advantages, clip_eps=0.2):
    old_probs = selected_probabilities(old_logits, actions)
    new_probs = selected_probabilities(new_logits, actions)
    ratios = new_probs / np.clip(old_probs, 1e-12, None)
    unclipped = ratios * advantages
    clipped_ratios = np.clip(ratios, 1.0 - clip_eps, 1.0 + clip_eps)
    clipped = clipped_ratios * advantages
    surrogate = np.minimum(unclipped, clipped)
    approx_kl = np.mean(np.log(np.clip(old_probs, 1e-12, None)) -
                        np.log(np.clip(new_probs, 1e-12, None)))
    clip_fraction = np.mean(np.abs(ratios - 1.0) > clip_eps)
    return {
        "ratios": ratios,
        "unclipped": unclipped,
        "clipped": clipped,
        "surrogate": surrogate,
        "objective": surrogate.mean(),
        "approx_kl": approx_kl,
        "clip_fraction": clip_fraction,
    }


# 模拟一批由旧策略采样的数据，不使用外部数据
rng = np.random.default_rng(SEED)
n = 600
old_logits = rng.normal(0.0, 0.55, size=(n, 2))
old_probs_all = softmax(old_logits)
actions = np.array([
    rng.choice(2, p=probabilities) for probabilities in old_probs_all
])
advantages = rng.normal(0.0, 1.0, size=n)
advantages = (advantages - advantages.mean()) / (advantages.std() + 1e-8)

# 让正优势动作更可能、负优势动作更不可能，模拟一次策略更新方向
signed_update = np.zeros_like(old_logits)
signed_update[np.arange(n), actions] = np.sign(advantages)
signed_update[np.arange(n), 1 - actions] = -np.sign(advantages)

step_sizes = [0.0, 0.1, 0.3, 0.6, 1.0]
records = []
for step in step_sizes:
    new_logits = old_logits + step * signed_update
    stats = ppo_statistics(
        old_logits, new_logits, actions, advantages, clip_eps=0.2
    )
    records.append(stats)
    print(
        f"step={step:>3.1f}  objective={stats['objective']:+.4f}  "
        f"clip_fraction={stats['clip_fraction']:.3f}  "
        f"approx_kl={stats['approx_kl']:.4f}"
    )

assert np.allclose(records[0]["ratios"], 1.0)
assert records[0]["clip_fraction"] == 0.0
assert all(np.all(np.isfinite(record["surrogate"])) for record in records)


# 单样本曲线：正负优势的裁剪方向并不对称
ratio_grid = np.linspace(0.4, 1.6, 400)
clip_eps = 0.2

def sample_objective(ratios, advantage, eps):
    return np.minimum(
        ratios * advantage,
        np.clip(ratios, 1.0 - eps, 1.0 + eps) * advantage,
    )

fig, axes = plt.subplots(1, 2, figsize=(11, 4))
for advantage, color in [(1.0, "tab:blue"), (-1.0, "tab:orange")]:
    axes[0].plot(
        ratio_grid,
        sample_objective(ratio_grid, advantage, clip_eps),
        color=color,
        label=f"advantage={advantage:+.0f}",
    )
axes[0].axvspan(0.8, 1.2, color="gray", alpha=0.15)
axes[0].axvline(1.0, color="black", linewidth=0.8)
axes[0].set_xlabel("probability ratio")
axes[0].set_ylabel("clipped sample objective")
axes[0].set_title("PPO clipping is sign-aware")
axes[0].legend()
axes[0].grid(alpha=0.3)

axes[1].plot(step_sizes, [r["objective"] for r in records], "o-", label="objective")
axes[1].plot(step_sizes, [r["clip_fraction"] for r in records], "o-", label="clip fraction")
axes[1].plot(step_sizes, [r["approx_kl"] for r in records], "o-", label="approx KL")
axes[1].set_xlabel("logit update size")
axes[1].set_title("Diagnostics as update grows")
axes[1].legend()
axes[1].grid(alpha=0.3)
plt.tight_layout()
plt.show()

```

## 可选扩展参考实现

```python
# 可选扩展：比较不同裁剪宽度
RUN_OPTIONAL = True

if RUN_OPTIONAL:
    chosen_step = 0.6
    new_logits = old_logits + chosen_step * signed_update
    eps_values = [0.05, 0.1, 0.2, 0.4]
    rows = []
    for eps in eps_values:
        stats = ppo_statistics(
            old_logits, new_logits, actions, advantages, clip_eps=eps
        )
        rows.append((eps, stats["objective"], stats["clip_fraction"], stats["approx_kl"]))

    print(" eps | objective | clip_fraction | approx_kl")
    for eps, objective, clip_fraction, approx_kl in rows:
        print(f"{eps:>4.2f} | {objective:+.4f}   | {clip_fraction:.3f}         | {approx_kl:.4f}")

    assert all(np.isfinite(value) for row in rows for value in row)
else:
    print("可选扩展已关闭。")

```

## PyTorch参考实现

```python
# PyTorch主实验：固定一批旧策略数据，执行多轮PPO actor更新
try:
    import torch
    import torch.nn as nn
    from torch.distributions import Categorical
    TORCH_AVAILABLE = True
    torch.manual_seed(SEED)
except ImportError:
    TORCH_AVAILABLE = False
    print("当前内核未安装PyTorch；NumPy实验仍可完整运行。")


if TORCH_AVAILABLE:
    class Actor(nn.Module):
        def __init__(self):
            super().__init__()
            self.net = nn.Sequential(
                nn.Linear(2, 32),
                nn.Tanh(),
                nn.Linear(32, 2),
            )

        def forward(self, states):
            return self.net(states)


    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    actor = Actor().to(device)
    optimizer = torch.optim.Adam(actor.parameters(), lr=8e-3)
    generator = torch.Generator().manual_seed(SEED)

    # 训练rollout与独立评估探针均为人工模拟数据
    train_states = torch.randn(1024, 2, generator=generator).to(device)
    eval_states = torch.randn(1024, 2, generator=generator).to(device)

    # 旧策略快照：本课只演示actor目标，因此用当前随机策略采样一次固定batch
    with torch.no_grad():
        old_distribution = Categorical(logits=actor(train_states))
        train_actions = old_distribution.sample()
        old_log_probs = old_distribution.log_prob(train_actions)

        optimal_actions = (train_states[:, 0] > 0).long()
        advantages = torch.where(
            train_actions == optimal_actions,
            torch.ones_like(old_log_probs),
            -torch.ones_like(old_log_probs),
        )
        advantages = (advantages - advantages.mean()) / (
            advantages.std(unbiased=False) + 1e-8
        )

    clip_eps = 0.2
    losses, clip_fractions, approx_kls, eval_accuracies = [], [], [], []

    for epoch in range(80):
        new_distribution = Categorical(logits=actor(train_states))
        new_log_probs = new_distribution.log_prob(train_actions)
        ratios = torch.exp(new_log_probs - old_log_probs)

        unclipped = ratios * advantages
        clipped = torch.clamp(ratios, 1.0 - clip_eps, 1.0 + clip_eps) * advantages
        actor_loss = -torch.minimum(unclipped, clipped).mean()

        optimizer.zero_grad()
        actor_loss.backward()
        torch.nn.utils.clip_grad_norm_(actor.parameters(), 1.0)
        optimizer.step()

        with torch.no_grad():
            clip_fraction = ((ratios - 1.0).abs() > clip_eps).float().mean()
            approx_kl = (old_log_probs - new_log_probs).mean()
            greedy_actions = actor(eval_states).argmax(dim=1)
            eval_truth = (eval_states[:, 0] > 0).long()
            eval_accuracy = (greedy_actions == eval_truth).float().mean()

        losses.append(float(actor_loss.item()))
        clip_fractions.append(float(clip_fraction.item()))
        approx_kls.append(float(approx_kl.item()))
        eval_accuracies.append(float(eval_accuracy.item()))

    assert actor(torch.zeros(3, 2, device=device)).shape == (3, 2)
    assert np.all(np.isfinite(losses))
    assert np.all(np.isfinite(approx_kls))

    fig, axes = plt.subplots(1, 3, figsize=(13, 3.8))
    axes[0].plot(losses)
    axes[0].set_title("PPO actor loss")
    axes[1].plot(clip_fractions, label="clip fraction")
    axes[1].plot(approx_kls, label="approx KL")
    axes[1].set_title("Update diagnostics")
    axes[1].legend()
    axes[2].plot(eval_accuracies)
    axes[2].axhline(0.5, color="gray", linestyle="--")
    axes[2].set_title("Independent probe accuracy")
    for ax in axes:
        ax.set_xlabel("epoch on fixed rollout")
        ax.grid(alpha=0.3)
    plt.tight_layout()
    plt.show()

    print("最后10轮平均评估准确率:", round(float(np.mean(eval_accuracies[-10:])), 4))
    print("最终clip fraction:", round(clip_fractions[-1], 4))
    print("最终approx KL:", round(approx_kls[-1], 4))
else:
    print("跳过PyTorch训练；安装PyTorch后可直接重跑此单元。")

```
