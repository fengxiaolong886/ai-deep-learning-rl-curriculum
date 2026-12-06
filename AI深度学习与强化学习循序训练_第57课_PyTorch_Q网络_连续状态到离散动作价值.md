# 第57课｜PyTorch Q 网络：把连续状态映射为离散动作价值

**阶段：** 深度强化学习 DQN（第56–62课）  
**连续课号：** 第57课  
**建议总用时：** 55分钟（5 + 15 + 5 + 25 + 5）  
**核心知识点：** 用 PyTorch 的一个 MLP 同时输出所有离散动作的 $Q(s,a)$ 估计。  
**关联概念：** 批量状态张量与动作维度的对应关系。

**学习目标：** 完成本课后，你应能：（1）解释为什么连续状态不适合直接用 Q 表；（2）画出 $2\to64\to64\to4$ 的 Q 网络结构；（3）区分 `Q(s, :)` 和 `Q(s,a)`；（4）使用一个人工构造的可计算目标训练并验证 PyTorch Q 网络；（5）解释本课与真正 DQN 训练的不同。

> **范围说明：** 本节训练的是 Q 网络的**函数近似能力**，使用人工可计算的“一步动作评分”作为监督信号。它不是使用 Bellman TD 目标训练的 DQN。第58课才开始研究 TD 损失。


## 1. 前课回忆与易错点｜5分钟

第56课从表格型 Q-learning 进入函数近似。请用一句话回答：

1. 表格 `Q[state, action]` 在连续状态空间里为什么难以直接使用？
2. Q-learning 中，为什么需要比较同一个状态下的多个动作？
3. 如果状态是二维连续坐标，而动作只有上下左右四个，网络的输入和输出各需要几个数字？

**易错点：** Q 网络的输出不是环境的“下一个状态”，也不是动作的概率，而是每个动作的**价值评分**。这些评分可以是负数，不要求和为1。


## 2. 核心概念与直观解释｜15分钟

### 2.1 从 Q 表走向 Q 网络

假设机器人的状态是坐标 $s=(x,y)$，其中 $x,y\in[-1,1]$。每次可选 **上、右、下、左** 四个动作。

在 Q 表中，需为每个状态、每个动作单独存值。但实数坐标几乎无法穷尽。解决办法是用参数为 $\theta$ 的神经网络，将相近的状态映射到相近的动作价值。

**输入**：一行形状为 `(2,)` 的二维状态；批量输入 `(batch_size, 2)`。  
**输出**：四个动作的评分，即 `(4,)`；批量输出 `(batch_size, 4)`。

$$
Q_\theta(s)=[Q_\theta(s,\text{上}),Q_\theta(s,\text{右}),Q_\theta(s,\text{下}),Q_\theta(s,\text{左})]
$$

其中 $\theta$ 是网络权重，$Q_\theta(s,a)$ 表示在状态 $s$ 下选择动作 $a$ 的估计长期价值。实际 DQN 中，这些分数会使用 TD 目标训练；本课先用一个简单可验证的人工目标学习网络结构。

### 2.2 今天怎样构造一个可验证的小实验？

**模拟数据，明确标注：** 随机生成二维状态，设目标点 `GOAL=(0.65, 0.65)`。四个动作分别将状态沿某一坐标移动 `0.15`，之后把坐标限制在 `[-1,1]`。我们人为定义一个**单步动作评分**：

$$
y(s,a)=-\|\operatorname{clip}(s+\Delta_a,-1,1)-g\|_2
$$

$\Delta_a$ 是动作位移，$g$ 是目标点，$\|\cdot\|_2$ 表示欧氏距离，$y(s,a)$ 是移动后到目标点的**负距离**；越接近目标，评分越高。它不是从长期交互计算的真实 $Q^*(s,a)$，而是一个明确的、无需采样就能验证的练习标签。

使用这个任务的目的：先看清楚网络输入、输出、误差、训练和评估。随后才学习如何用 TD 目标替换这些人工标签。

### 2.3 如何训练网络？

训练时，对每个状态一次性给出四个动作的模拟目标评分；最小化预测与目标的均方误差：

$$
L(\theta)=\frac{1}{B|\mathcal A|}\sum_{i=1}^{B}\sum_{a\in\mathcal A}[Q_\theta(s_i,a)-y(s_i,a)]^2
$$

这里 $B$ 是批量大小，$|\mathcal A|=4$，$y(s_i,a)$ 是**人工生成的监督标签**。使用 `torch.nn.MSELoss` 和 Adam 优化器即可。

推理时，用 `torch.argmax(q_values, dim=1)` 找当前最高评分的动作；若要取每行**指定动作**的评分，可以使用 `q_values.gather(1, actions[:,None])`，得到形状 `(batch_size,1)` 的张量。

### 2.4 看懂三个关键张量形状

如果 `states.shape == (N,2)`，`ACTION_DELTAS.shape == (4,2)`：

- `states[:, None, :]` 形状为 `(N,1,2)`：给每个状态增加“动作维度”。
- `ACTION_DELTAS[None, :, :]` 形状为 `(1,4,2)`：给四个动作增加“样本维度”。
- 相加利用广播得到 `(N,4,2)`，即 **N个状态 × 4个动作 × 2维坐标**。
- 对最后一维求距离，得到 `(N,4)`，正好与网络输出一致。

**易错点：** 使用 `argmax` 得到的动作下标不是奖励；这一步只是在选择四个评分中最高的动作。


## 3. 三道思考题｜5分钟

1. **形状题：** 网络输入 `states` 的形状是 `(32,2)`，输出层有4个神经元。网络输出和 `argmax(dim=1)` 的形状分别是什么？
2. **区分题：** 为什么本课用人工标签训练得到的网络，还不能直接叫做“已经学会长期回报的 DQN”？
3. **代码题：** `q_values.shape=(32,4)`，`actions.shape=(32,)`。怎样使用 `gather` 取出32个状态中各自**实际选中动作**对应的评分？输出形状是什么？

请先独立思考，再看参考答案。


## 4. 主实验｜25分钟：PyTorch Q 网络的形状、训练与评估

### 4.1 实验设置

**全部使用人工模拟数据，不使用真实机器人或市场数据。** 随机采样状态 `(x,y)`，四个离散动作对应 `UP, RIGHT, DOWN, LEFT`。数据按独立随机种子生成并划分为训练集（2400）、验证集（400）、测试集（400）。测试集只在训练完和模型选择结束后评估一次。

主实验流程：

1. 构造状态与四动作的人工单步目标 `(N,4)`。
2. 实现 `QNet(nn.Module)`，网络为 `2→64→64→4`，隐藏层用 ReLU，输出层不使用 Softmax。
3. 用 `DataLoader`、MSE 与 Adam 训练，跟踪训练/验证损失并恢复验证集上表现最好的模型。
4. 在独立测试集上报告 MSE 与动作选择一致率（预测最高评分动作 vs 人工评分最高动作）。
5. 绘制损失曲线和状态平面的贪心动作地图。

### 4.2 练习 TODO（不要提前打开后面的参考实现）

```python
# TODO 1：生成状态坐标，形状 (N, 2)。
# TODO 2：用广播构造 next_states，形状 (N, 4, 2)。
# TODO 3：返回四动作目标评分，形状 (N, 4)。
# TODO 4：构造 QNet：Linear(2,64)->ReLU->Linear(64,64)->ReLU->Linear(64,4)。
# TODO 5：写训练循环：loss.backward()、optimizer.step()。
# TODO 6：计算验证损失，保存并恢复最佳模型参数。
# TODO 7：独立测试评估；用 argmax 得到动作，用 gather 提取指定动作价值。
```

**检查点：**

- `analytic_targets(np.zeros((5,2))).shape == (5,4)`。
- `model(torch.zeros(5,2)).shape == (5,4)`。
- 对 `(5,4)` 的输出和 `(5,)` 的动作编号使用 `gather`，结果形状是 `(5,1)`。
- 验证损失应明显低于训练初期，测试集的动作选择一致率应明显高于随机猜测的25%（本实验目标≥80%）。
- 数值没有 NaN 或 Inf，图像可以正常显示。

### 4.3 可选扩展

在不查看测试集的前提下，把隐藏层宽度从64改为16，其他超参数保持不变。比较两种模型的**验证集 MSE** 和动作选择一致率，解释更小的模型可能带来的拟合能力变化。只在确认最终方案后，再使用测试集做一次报告。


## 5. 复盘与知识关联｜5分钟

1. 维度为2的连续状态输入，可以一次输出4个离散动作的评分。
2. `QNet(s)` 输出的是数值评分，不是动作概率，也不是下一个状态。
3. 本课的目标标签是人工单步负距离，**不是**真正 DQN 的 Bellman TD target。
4. `argmax(dim=1)` 用来选动作；`gather(dim=1, index=...)` 用来取指定动作的价值。
5. 训练/验证/测试分开，不能反复根据测试集调整模型。
6. 下一课会把“已知人工标签”替换成“根据奖励和下一状态估计生成 TD 目标”。


---

# 参考答案与完整可运行参考实现

> 先完成前面练习，再看答案。所有代码可从上到下运行。Notebook 中的代码单元与这里完全一致。

### 三道思考题答案

1. `(32,4)` 和 `(32,)`；后者是32个动作编号。
2. 本课训练使用已知人工评分标签和监督 MSE，还没有从真实交互经验生成 Bellman TD 目标，故不是 DQN 的强化学习训练过程。
3. `q_values.gather(1, actions.unsqueeze(1))` 的输出是 `(32,1)`；`squeeze(1)` 可以变成 `(32,)`。


### 参考实现 1：模拟目标与独立数据集

```python
import copy
import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset
import matplotlib.pyplot as plt

SEED = 57
np.random.seed(SEED)
torch.manual_seed(SEED)
torch.set_num_threads(2)

# 人工模拟二维状态，四个离散动作，目标是 (0.65, 0.65)
GOAL = np.array([0.65, 0.65], dtype=np.float32)
STEP = 0.15
ACTIONS = ["UP", "RIGHT", "DOWN", "LEFT"]
ACTION_DELTAS = np.array([
    [0.0, STEP], [STEP, 0.0], [0.0, -STEP], [-STEP, 0.0]
], dtype=np.float32)


def analytic_targets(states):
    """人工的一步负距离评分；不是长期最优 Q 值。返回 (N,4)。"""
    states = np.asarray(states, dtype=np.float32)
    assert states.ndim == 2 and states.shape[1] == 2
    next_states = np.clip(
        states[:, None, :] + ACTION_DELTAS[None, :, :], -1.0, 1.0
    )
    distances = np.linalg.norm(
        next_states - GOAL[None, None, :], axis=-1
    )
    return -distances.astype(np.float32)

assert analytic_targets(np.zeros((5, 2))).shape == (5, 4)

# 独立种子构造训练/验证/测试数据，所有特征在 [-1, 1] 内
rng_train = np.random.default_rng(SEED)
rng_val = np.random.default_rng(SEED + 1)
rng_test = np.random.default_rng(SEED + 2)

X_train = rng_train.uniform(-1, 1, size=(2400, 2)).astype(np.float32)
X_val = rng_val.uniform(-1, 1, size=(400, 2)).astype(np.float32)
X_test = rng_test.uniform(-1, 1, size=(400, 2)).astype(np.float32)

y_train = analytic_targets(X_train)
y_val = analytic_targets(X_val)
y_test = analytic_targets(X_test)

train_loader = DataLoader(
    TensorDataset(torch.from_numpy(X_train), torch.from_numpy(y_train)),
    batch_size=128, shuffle=True
)
val_states = torch.from_numpy(X_val)
val_targets = torch.from_numpy(y_val)
test_states = torch.from_numpy(X_test)
test_targets = torch.from_numpy(y_test)

print("state shape:", X_train.shape, "target shape:", y_train.shape)
print("broadcast check:", (X_train[:, None, :] + ACTION_DELTAS[None, :, :]).shape)
assert y_train.shape == (2400, 4)
```


### 参考实现 2：定义 PyTorch Q 网络和选择动作价值

```python
class QNet(nn.Module):
    """输入 (B,2)，输出每个离散动作的评分 (B,4)。"""
    def __init__(self, hidden_dim=64):
        super().__init__()
        self.network = nn.Sequential(
            nn.Linear(2, hidden_dim), nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim), nn.ReLU(),
            nn.Linear(hidden_dim, len(ACTIONS))
        )

    def forward(self, x):
        return self.network(x)


model = QNet(hidden_dim=64)
with torch.no_grad():
    sample_q = model(torch.zeros(5, 2))
    example_actions = torch.tensor([0, 1, 2, 3, 0])
    chosen_q = sample_q.gather(1, example_actions.unsqueeze(1))

print("Q output:", tuple(sample_q.shape))
print("Chosen-action Q output:", tuple(chosen_q.shape))
assert sample_q.shape == (5, 4)
assert chosen_q.shape == (5, 1)
```


### 参考实现 3：训练和验证（含最佳模型恢复）

```python
def fit_qnet(hidden_dim=64, epochs=110, patience=18, lr=2e-3):
    """监督式函数近似练习：以模拟标签训练 Q 网络，并按验证集保存最佳模型。"""
    torch.manual_seed(SEED + hidden_dim)
    net = QNet(hidden_dim)
    optimizer = torch.optim.Adam(net.parameters(), lr=lr)
    loss_fn = nn.MSELoss()
    best_val = float("inf")
    best_state = None
    best_epoch = 0
    bad_epochs = 0
    train_losses, val_losses = [], []

    for epoch in range(epochs):
        net.train()
        total_loss, total_count = 0.0, 0
        for x, y in train_loader:
            optimizer.zero_grad()
            predicted = net(x)
            loss = loss_fn(predicted, y)
            loss.backward()
            optimizer.step()
            total_loss += loss.item() * len(x)
            total_count += len(x)
        train_loss = total_loss / total_count

        net.eval()
        with torch.no_grad():
            val_loss = loss_fn(net(val_states), val_targets).item()
        train_losses.append(train_loss)
        val_losses.append(val_loss)

        if val_loss < best_val - 1e-6:
            best_val = val_loss
            best_epoch = epoch + 1
            best_state = copy.deepcopy(net.state_dict())
            bad_epochs = 0
        else:
            bad_epochs += 1
            if bad_epochs >= patience:
                break

    net.load_state_dict(best_state)
    net.eval()
    return net, np.array(train_losses), np.array(val_losses), best_epoch


model, train_losses, val_losses, best_epoch = fit_qnet(hidden_dim=64)
print(f"best epoch={best_epoch}, best val MSE={val_losses.min():.5f}")
print(f"train MSE: {train_losses[0]:.4f} -> {train_losses[-1]:.4f}")
assert np.isfinite(train_losses).all() and np.isfinite(val_losses).all()
assert val_losses.min() < val_losses[0]
```


### 参考实现 4：可选扩展：比较两种模型的验证集表现

```python
# 可选扩展：比较更小的隐藏层；仅看验证集，不重复使用测试集做模型选择
small_model, small_train, small_val, small_epoch = fit_qnet(hidden_dim=16)
with torch.no_grad():
    small_val_pred = small_model(val_states)
    small_val_agreement = (
        small_val_pred.argmax(dim=1) == val_targets.argmax(dim=1)
    ).float().mean().item()
    main_val_pred = model(val_states)
    main_val_agreement = (
        main_val_pred.argmax(dim=1) == val_targets.argmax(dim=1)
    ).float().mean().item()
print(f"width=16: val MSE={small_val.min():.5f}, val action agreement={small_val_agreement:.1%}")
print(f"width=64: val MSE={val_losses.min():.5f}, val action agreement={main_val_agreement:.1%}")
assert np.isfinite(small_val).all()
```


### 参考实现 5：独立测试与断言

```python
# 测试集仅用于最终一次报告，不用它调参
model.eval()
with torch.no_grad():
    q_hat = model(test_states)
    test_mse = nn.MSELoss()(q_hat, test_targets).item()
    action_hat = torch.argmax(q_hat, dim=1)
    action_truth = torch.argmax(test_targets, dim=1)
    action_accuracy = (action_hat == action_truth).float().mean().item()
    picked_q = q_hat.gather(1, action_hat[:, None])

print(f"held-out test MSE={test_mse:.5f}")
print(f"action agreement={action_accuracy:.1%}")
print("predicted Q for first state:", q_hat[0].numpy().round(3))
print("chosen action:", ACTIONS[action_hat[0].item()])
print("selected Q tensor shape:", tuple(picked_q.shape))

assert q_hat.shape == (400, 4)
assert picked_q.shape == (400, 1)
assert torch.isfinite(q_hat).all()
assert test_mse < 0.03
assert action_accuracy >= 0.80
```


### 参考实现 6：可视化

```python
plt.figure(figsize=(7, 4))
plt.plot(train_losses, label="train MSE")
plt.plot(val_losses, label="validation MSE")
plt.axvline(best_epoch - 1, linestyle="--", alpha=0.7, label="best epoch")
plt.xlabel("Epoch")
plt.ylabel("Mean squared error")
plt.title("Simulated Q-target approximation")
plt.grid(alpha=0.3)
plt.legend()
plt.tight_layout()
plt.show()

# 展示模型在连续状态平面上偏好的动作（独立于训练样本）
grid = np.linspace(-1, 1, 51, dtype=np.float32)
xx, yy = np.meshgrid(grid, grid)
plane = np.stack([xx.ravel(), yy.ravel()], axis=-1)
with torch.no_grad():
    choices = model(torch.from_numpy(plane)).argmax(dim=1).numpy()
choice_map = choices.reshape(xx.shape)

plt.figure(figsize=(6, 5))
plt.imshow(choice_map, origin="lower", extent=(-1, 1, -1, 1),
           interpolation="nearest", aspect="equal")
plt.scatter([GOAL[0]], [GOAL[1]], marker="*", s=140, label="Goal")
plt.xlabel("x")
plt.ylabel("y")
plt.title("Greedy actions predicted by the Q-network")
plt.colorbar(ticks=range(4), label="Action id (0=UP,1=RIGHT,2=DOWN,3=LEFT)")
plt.legend(loc="lower left")
plt.tight_layout()
plt.show()
```


## C. 结果解释与自测

- 如果输出为 `(B,4)`，说明同一批状态的四动作价值一次算出；预测值无需介于0与1之间。
- 如果训练损失、验证损失下降，说明模型正在拟合**人工的一步评分函数**。
- 测试集动作一致率是和人工评分对应的最佳动作比较，不是 GridWorld 环境中真实长期成功率。
- `Q(s,a)` 指“某状态某动作的单个值”，因此 `gather` 只选择一列；而 `argmax` 返回下标用于选动作。
- 真正的 DQN 将在交互经验上使用奖励和下一状态的最大 Q 值计算 TD target，而不是本课的人工负距离标签。

**下一课：第58课《DQN的TD损失：用转移样本训练Q网络》**。先理解训练目标如何从已知标签变为自举目标，再逐步加入经验回放和目标网络。
