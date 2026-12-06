# AI深度学习与强化学习循序训练

## 第58课：DQN的TD损失——用转移样本训练Q网络

**阶段：** 深度强化学习 DQN（第56—62课）  
**连续课号：** 第58课（第57课已成功交付；交付不代表已经完成学习）  
**建议总用时：** 55分钟  
**核心知识点：** 从转移样本构造TD目标，用 gather 取实际动作的Q值，并通过停止梯度训练Q网络。  
**关联概念：** 终止掩码与Smooth L1损失。

## 学习目标

1. 说清一条转移样本五个字段的含义与形状。
2. 用 gather 从每行全部动作价值中取出实际动作对应的 $Q(s,a)$。
3. 正确构造带终止掩码的DQN一步TD目标。
4. 解释TD目标为什么必须停止梯度。
5. 完成一次从转移批次到反向传播的完整PyTorch训练流程。

> 本课使用人工构造的固定转移数据，目的是隔离TD损失的计算。它还不是完整DQN训练循环：第59课加入经验回放，第60课加入目标网络。

---

## 1. 前课回忆与易错点｜5分钟

第57课中，状态批量形状为 $(B,2)$，Q网络输出形状为 $(B,4)$。请先回忆：

1. 为什么每个状态输出4个值，而不是4个概率？
2. 动作批量有5个样本时，为什么动作张量长度是5，而不是4？
3. gather 如何从每行选出各样本实际动作对应的价值？

**易错点：** Q网络输出所有动作的价值，但一次环境转移只执行了一个动作。因此TD损失只直接监督这一行中被执行动作对应的那个值。

---

## 2. 核心概念与直观解释｜15分钟

### 2.1 一条转移样本

一次交互记录为：

$$
(s_t,a_t,r_{t+1},s_{t+1},d_{t+1})
$$

$s_t$是当前状态，$a_t$是实际动作，$r_{t+1}$是奖励，$s_{t+1}$是下一状态，$d_{t+1}$表示是否真正终止。

批量大小为$B$、状态维度为$D$时：

- states 与 next_states：$(B,D)$；
- actions、rewards、dones：$(B,)$；
- q_net(states)：$(B,|A|)$；
- gather后选中的Q值：$(B,)$。

### 2.2 DQN的一步TD目标

对每个样本，目标为：

$$
y_i=r_i+\gamma(1-d_i)\max_{a'}Q(s'_i,a')
$$

若$d_i=1$，未来项被乘成0，目标只剩奖励；若未终止，目标包含下一状态的最大动作价值。注意时间截断与真正终止在严格实现中应区分，本课人工数据只使用真正终止标记。

### 2.3 只训练实际动作的预测

网络会输出所有动作价值，但当前样本只知道实际执行动作$a_i$的TD目标。用gather取得：

$$
\hat q_i=Q_\theta(s_i,a_i),
\qquad
L(\theta)=\frac{1}{B}\sum_{i=1}^{B}\ell(\hat q_i,y_i)
$$

本课的$\ell$使用Smooth L1。小误差区域近似平方损失，大误差区域近似绝对误差，面对偶发的大TD误差通常比纯MSE温和。

### 2.4 为什么目标不参与反向传播

TD目标充当本次更新的标签。若梯度同时穿过$y_i$中的下一状态Q值，优化器会一边移动预测、一边移动标签，更新含义会变得混乱。

PyTorch中通常使用 with torch.no_grad() 或 detach() 构造目标。停止梯度并不表示目标永远不变；下一轮可以用更新后的网络重新估计。目标网络会在第60课专门学习。

---

## 3. 三道思考题｜5分钟

1. q_all形状为$(32,4)$，actions形状为$(32,)$。gather前为什么要把actions变成$(32,1)$？squeeze后得到什么形状？
2. 某样本奖励为$1$且done=True。即使下一状态最大Q值为10，TD目标应是多少？为什么？
3. 如果忘记使用no_grad或detach，让梯度流入TD目标，训练含义会发生什么变化？

先独立回答，再查看文末答案。

---

## 4. 主实验：从固定转移批次计算TD损失｜25分钟

### 4.1 人工数据

- 状态：二维连续坐标；
- 动作：上、右、下、左，共4个；
- 行为：随机选择动作，生成2048条固定转移；
- 普通奖励：$-0.02$；
- 移动后进入目标半径：奖励$1$并终止；
- 本课不使用外部数据，也不实现经验回放。

为了让实验只聚焦损失计算，代码会在训练前一次性构造并冻结TD目标。下一课将从经验回放中反复采样批次，后续再用独立目标网络降低移动目标问题。

### 4.2 TODO

1. 将actions扩展为$(B,1)$并用gather取得$(B,)$的chosen_q；
2. 在no_grad环境中计算next_q_max；
3. 用done掩码构造td_targets；
4. 用Smooth L1计算损失；
5. 完成zero_grad、backward和step；
6. 检查终止样本的目标严格等于奖励。

~~~python
q_all = q_net(states)

# TODO 1
chosen_q = q_all.gather(
    dim=1,
    index=actions.unsqueeze(1)
).squeeze(1)

with torch.no_grad():
    # TODO 2
    next_q_max = q_net(next_states).max(dim=1).values

    # TODO 3
    td_targets = rewards + gamma * (~dones).float() * next_q_max

# TODO 4
loss = F.smooth_l1_loss(chosen_q, td_targets)
~~~

### 4.3 检查点

- states形状为$(2048,2)$，actions形状为$(2048,)$；
- 网络输出8个状态时形状为$(8,4)$；
- gather后的chosen_q形状为$(B,)$；
- td_targets不需要梯度；
- 对done=True的样本，td_target与reward完全一致；
- 损失和梯度为有限数；
- 训练后的固定目标回归损失低于训练前。

### 4.4 可选扩展

人为加入一个极端负奖励，比较MSE和Smooth L1的损失及异常样本梯度。思考：Smooth L1为什么常用于DQN？它是否能解决所有训练不稳定问题？

---

## 5. 复盘与知识关联｜5分钟

1. 每条转移只直接监督实际执行动作的Q值。
2. gather把$(B,|A|)$中的每行指定列取出，形成$(B,)$。
3. 终止掩码阻止在真正终止状态之后继续bootstrap。
4. TD目标需要停止梯度，作为本次更新的标签。
5. Smooth L1能降低极端TD误差的影响，但不能替代经验回放和目标网络。
6. 本课使用固定转移集和固定目标，尚未形成完整DQN智能体。

---

# 参考答案与完整可运行实现

## A. 思考题答案

1. gather要求索引张量与输出保持相同维数，因此把actions变为$(32,1)$；选出每行一个值后，squeeze得到$(32,)$。
2. 目标是1。终止状态没有后续回报，done掩码会把bootstrap项清零。
3. 网络会同时改变当前预测与用于定义标签的下一状态预测，目标不再是固定参照，可能产生不符合预期的梯度耦合与不稳定。

## B. 完整参考实现

### 1. 导入、随机种子和人工转移数据

~~~python
import random
import numpy as np
import matplotlib.pyplot as plt

SEED = 58
random.seed(SEED)
np.random.seed(SEED)

try:
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    TORCH_AVAILABLE = True
    torch.manual_seed(SEED)
except ImportError:
    TORCH_AVAILABLE = False
    print("当前内核未安装 PyTorch；安装 torch 后重启内核即可运行完整训练。")

# 人工构造的一批转移样本，不使用外部数据，也不是经验回放缓冲区
N_SAMPLES = 2048
STATE_DIM = 2
N_ACTIONS = 4
GAMMA = 0.95
STEP = 0.18
GOAL = np.array([0.75, 0.75], dtype=np.float32)
ACTION_DELTAS = np.array(
    [[0.0, STEP], [STEP, 0.0], [0.0, -STEP], [-STEP, 0.0]],
    dtype=np.float32
)

rng = np.random.default_rng(SEED)
states_np = rng.uniform(-1.0, 1.0, size=(N_SAMPLES, STATE_DIM)).astype(np.float32)
actions_np = rng.integers(0, N_ACTIONS, size=N_SAMPLES, dtype=np.int64)
selected_deltas = ACTION_DELTAS[actions_np]
next_states_np = np.clip(states_np + selected_deltas, -1.0, 1.0).astype(np.float32)
distances = np.linalg.norm(next_states_np - GOAL[None, :], axis=1)
dones_np = distances < 0.20
rewards_np = np.where(dones_np, 1.0, -0.02).astype(np.float32)

assert states_np.shape == (N_SAMPLES, STATE_DIM)
assert actions_np.shape == (N_SAMPLES,)
assert rewards_np.shape == (N_SAMPLES,)
assert next_states_np.shape == (N_SAMPLES, STATE_DIM)
assert dones_np.dtype == np.bool_

print("states:", states_np.shape)
print("actions:", actions_np.shape)
print("terminal ratio:", round(float(dones_np.mean()), 4))

~~~

~~~python
if TORCH_AVAILABLE:
    class QNetwork(nn.Module):
        def __init__(self, state_dim=2, hidden_dim=64, n_actions=4):
            super().__init__()
            self.net = nn.Sequential(
                nn.Linear(state_dim, hidden_dim),
                nn.ReLU(),
                nn.Linear(hidden_dim, hidden_dim),
                nn.ReLU(),
                nn.Linear(hidden_dim, n_actions),
            )

        def forward(self, states):
            return self.net(states)


    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    states = torch.from_numpy(states_np).to(device)
    actions = torch.from_numpy(actions_np).to(device)
    rewards = torch.from_numpy(rewards_np).to(device)
    next_states = torch.from_numpy(next_states_np).to(device)
    dones = torch.from_numpy(dones_np).to(device)

    q_net = QNetwork(STATE_DIM, 64, N_ACTIONS).to(device)
    optimizer = torch.optim.Adam(q_net.parameters(), lr=2e-3)

    # 教学控制：在训练前一次性计算并冻结TD目标。
    # 下一课会把样本放入经验回放；后续还会引入独立目标网络。
    q_net.eval()
    with torch.no_grad():
        next_q_all = q_net(next_states)
        next_q_max = next_q_all.max(dim=1).values
        td_targets = rewards + GAMMA * (~dones).float() * next_q_max

    assert td_targets.shape == (N_SAMPLES,)
    assert td_targets.requires_grad is False
    assert torch.allclose(td_targets[dones], rewards[dones])

    q_net.train()
    with torch.no_grad():
        initial_selected_q = q_net(states).gather(
            1, actions.unsqueeze(1)
        ).squeeze(1)
        initial_loss = F.smooth_l1_loss(
            initial_selected_q, td_targets
        ).item()

    batch_size = 128
    updates = 500
    losses = []

    for update in range(updates):
        indices = torch.randint(
            0, N_SAMPLES, (batch_size,), device=device
        )
        batch_states = states[indices]
        batch_actions = actions[indices]
        batch_targets = td_targets[indices]

        q_all = q_net(batch_states)
        chosen_q = q_all.gather(
            1, batch_actions.unsqueeze(1)
        ).squeeze(1)
        loss = F.smooth_l1_loss(chosen_q, batch_targets)

        optimizer.zero_grad()
        loss.backward()
        grad_norm = torch.nn.utils.clip_grad_norm_(
            q_net.parameters(), max_norm=10.0
        )
        optimizer.step()
        losses.append(float(loss.item()))

    q_net.eval()
    with torch.no_grad():
        final_q_all = q_net(states)
        final_selected_q = final_q_all.gather(
            1, actions.unsqueeze(1)
        ).squeeze(1)
        final_loss = F.smooth_l1_loss(
            final_selected_q, td_targets
        ).item()

    print("device:", device)
    print("initial full loss:", round(initial_loss, 6))
    print("final full loss:", round(final_loss, 6))
    print("last gradient norm:", round(float(grad_norm), 6))

    assert q_net(states[:8]).shape == (8, N_ACTIONS)
    assert chosen_q.shape == (batch_size,)
    assert np.all(np.isfinite(losses))
    assert final_loss < initial_loss
else:
    q_net = None
    td_targets = None
    losses = []
    initial_loss = None
    final_loss = None

~~~

~~~python
if TORCH_AVAILABLE:
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))

    axes[0].plot(losses)
    axes[0].set_title("TD regression loss")
    axes[0].set_xlabel("Update")
    axes[0].set_ylabel("Smooth L1 loss")
    axes[0].grid(alpha=0.3)

    sample_count = 500
    target_values = td_targets[:sample_count].cpu().numpy()
    predicted_values = final_selected_q[:sample_count].cpu().numpy()
    low = float(min(target_values.min(), predicted_values.min()))
    high = float(max(target_values.max(), predicted_values.max()))
    axes[1].scatter(target_values, predicted_values, s=12, alpha=0.5)
    axes[1].plot([low, high], [low, high], linestyle="--", color="black")
    axes[1].set_title("Chosen Q versus fixed TD target")
    axes[1].set_xlabel("TD target")
    axes[1].set_ylabel("Predicted Q(s,a)")
    axes[1].grid(alpha=0.3)

    plt.tight_layout()
    plt.show()
else:
    print("跳过可视化：当前内核未安装 PyTorch。")

~~~

~~~python
RUN_OPTIONAL = False

if RUN_OPTIONAL and TORCH_AVAILABLE:
    # 构造一个极端负奖励，观察MSE和Smooth L1对异常TD误差的敏感程度
    base_prediction = torch.zeros(8, device=device, requires_grad=True)
    ordinary_targets = torch.ones(8, device=device)
    outlier_targets = ordinary_targets.clone()
    outlier_targets[-1] = -20.0

    mse_loss = F.mse_loss(base_prediction, outlier_targets)
    huber_loss = F.smooth_l1_loss(base_prediction, outlier_targets)

    mse_grad = torch.autograd.grad(
        mse_loss, base_prediction, retain_graph=True
    )[0]
    huber_grad = torch.autograd.grad(
        huber_loss, base_prediction
    )[0]

    print("MSE loss:", round(float(mse_loss), 4))
    print("Smooth L1 loss:", round(float(huber_loss), 4))
    print("MSE outlier gradient:", round(float(mse_grad[-1]), 4))
    print("Smooth L1 outlier gradient:", round(float(huber_grad[-1]), 4))
else:
    print("可选扩展默认关闭。把 RUN_OPTIONAL 改为 True 后重新运行。")

~~~


### 2. Q网络、TD目标与优化

### 3. 损失曲线与预测检查

### 4. 可选扩展：MSE与Smooth L1

> 可选扩展默认关闭。将RUN_OPTIONAL改为True后重新运行。

## C. 结果解释

- gather选的是当前转移实际执行动作的Q值；
- TD目标由奖励、终止标记和下一状态最大Q值组成；
- no_grad只阻断本次目标路径的梯度，不代表下一次目标永远不更新；
- 固定转移集不是经验回放缓冲区，固定TD目标也不是完整目标网络机制。

## D. 最终检查清单

- [ ] 能写出转移批次各张量形状；
- [ ] 能正确使用unsqueeze、gather和squeeze；
- [ ] 能正确处理done掩码；
- [ ] 能解释目标停止梯度的原因；
- [ ] 能完成一轮TD损失反向传播；
- [ ] 能区分本课实验与完整DQN。

**下一课：第59课《经验回放：打破样本相关性与复用交互数据》。**
