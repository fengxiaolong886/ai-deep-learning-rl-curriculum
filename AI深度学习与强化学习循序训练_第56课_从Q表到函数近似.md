# AI深度学习与强化学习循序训练

## 第56课：从表格 Q-learning 到函数近似——为什么需要 DQN

**阶段：** 深度强化学习 DQN（第56—62课）  
**课号：** 第56课（第55课已成功交付；交付不代表已经完成学习）  
**建议总用时：** 55分钟  
**核心目标：** 理解 Q 表在大状态空间中的局限；掌握用神经网络近似动作价值的基本形式；用 PyTorch 完成一个受控的 Q 值拟合实验。

> 本课实验使用人工构造的连续二维状态和解析动作价值目标，不使用外部数据。本课先隔离“函数近似”问题；下一课再把网络输出与强化学习中的动作选择连接起来。

## 学习目标

1. 解释 Q 表为何难以扩展到连续或高维状态。
2. 理解 Q 网络输入状态、一次输出全部动作价值的结构。
3. 区分“记住每个状态”与“从相似状态泛化”。
4. 用 PyTorch 训练一个小型 MLP 逼近四个动作的价值。
5. 为后续 DQN 的 TD 目标、经验回放与目标网络建立接口直觉。

---

## 1. 前课回忆与易错点｜5分钟

第55课中，Cliff Walking 的 Q 表形状为 行数×列数×动作数。请先回忆：

1. 表中一个元素代表什么？
2. Q-learning 为何可以用带探索的行为策略训练贪心目标策略？
3. 独立贪心评估为什么要关闭探索？

**易错点：** 从 Q 表换成神经网络后，Bellman 目标没有自动消失。改变的是动作价值的表示方式，不是 Q-learning 的任务定义。

---

## 2. 核心概念与直观解释｜15分钟

### 2.1 Q 表为什么会失效

若状态数为 $|S|$、动作数为 $|A|$，Q 表需要的存储量近似为：

$$
\mathcal{O}(|S||A|)
$$

Cliff Walking 只有48个格子，表格很方便。但一张84×84灰度图若每个像素只有256种可能，状态组合已经大到无法枚举；连续状态更是有无限多个取值。

表格还有一个根本限制：状态彼此独立。即使两个状态非常相似，更新其中一个格子的 Q 值，也不会自动改变另一个格子。

### 2.2 用参数共享实现泛化

函数近似使用参数 $\theta$ 表示动作价值。对于离散动作，常见 Q 网络输入一个状态，一次输出全部动作价值：

$$
Q_\theta(s)=
\left[
Q_\theta(s,a_1),\ldots,Q_\theta(s,a_{|A|})
\right]
$$

同一组网络参数服务所有状态。训练一个状态会改变参数，因此可能同时改善附近状态的预测，这就是泛化；它提高样本效率，也带来相互干扰与训练不稳定的可能。

### 2.3 从受控拟合走向 DQN

本课先给网络一个可直接计算的人工目标。状态是二维坐标 $s=(x,y)$，动作使坐标向左、右、下、上移动一步，目标点为 $g$。动作价值目标定义为移动后到目标点距离的负值：

$$
y(s,a)=-\left\|\operatorname{clip}(s+\Delta_a)-g\right\|_2
$$

价值越大，表示移动后越接近目标。这个实验类似监督学习，可以单独检查网络结构、输出维度和泛化。

真正 DQN 不知道解析目标，而使用自举目标与平方 TD 损失：

$$
y=r+\gamma(1-d)\max_{a'}Q_{\theta^-}(s',a'),
\qquad
L(\theta)=\frac{1}{B}\sum_i\left(Q_\theta(s_i,a_i)-y_i\right)^2
$$

$d$ 表示终止标记，$B$ 是批量大小，$\theta^-$ 表示用于构造目标的参数。经验回放和目标网络将在后续课程逐步加入。

---

## 3. 三道思考题｜5分钟

1. 如果一个状态有4个离散动作，Q网络最后一层为什么通常输出4个数，而不是1个类别概率？
2. Q表中只更新一个状态—动作对；神经网络更新一次参数后，为什么其他状态的预测也可能改变？
3. 函数近似能够泛化，为什么反而可能让强化学习更不稳定？

先独立作答，再查看文末参考答案。

---

## 4. 主实验：用 PyTorch 近似连续状态的动作价值｜25分钟

### 4.1 输入与目标

- 输入：二维连续状态 $(x,y)\in[-1,1]^2$；
- 动作：左、右、下、上，共4个；
- 目标：每个动作执行后，到人工目标点 $(0.75,0.75)$ 的负距离；
- 训练集：4000个随机状态；
- 验证集：1000个独立随机状态；
- 模型：2→64→64→4 的 MLP；
- 损失：四个动作价值的均方误差。

### 4.2 TODO

1. 完成 QNetwork 的最后一层输出维度；
2. 在训练循环中补全清零梯度、反向传播与参数更新；
3. 计算验证 MSE；
4. 比较网络贪心动作与解析贪心动作的一致率；
5. 绘制训练/验证损失和二维动作区域图。

练习提示：

~~~python
class QNetwork(nn.Module):
    def __init__(self, state_dim=2, hidden_dim=64, n_actions=4):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(state_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, n_actions),  # TODO：为什么是 n_actions？
        )

    def forward(self, states):
        return self.net(states)
~~~

Notebook 将 TODO 保留在 Markdown 中；后面的参考代码单元可从上到下运行，不会被未填写内容阻断。

### 4.3 预期检查点

- 训练状态形状为 $(4000,2)$；
- 网络输入8个状态时，输出形状为 $(8,4)$；
- 所有损失均为有限数；
- 验证 MSE 小于0.02；
- 默认参数下，贪心动作一致率高于90%；
- 训练损失和验证损失总体下降；
- 预测动作区域与解析动作区域大致一致。

### 4.4 可选扩展

将隐藏层宽度改为8、32、128，比较参数量、验证MSE和贪心动作一致率。思考：更宽的网络是否必然更好？若训练数据变少，哪一种网络更容易过拟合？

---

## 5. 复盘与知识关联｜5分钟

1. Q 表存储每个状态—动作对；Q网络用共享参数计算动作价值。
2. 离散动作的 Q 网络通常一次输出全部动作价值，而不是类别概率。
3. 函数近似能在未见状态上泛化，也会让不同状态的更新相互影响。
4. 本课使用解析目标隔离了函数近似问题，还不是完整 DQN。
5. 完整 DQN 还需要由转移样本构造 TD 目标，并处理相关数据和移动目标带来的不稳定。

---

# 参考答案与完整可运行实现

## A. 思考题答案

1. 四个输出分别是四个动作的标量价值，智能体通过最大值选择动作；它们不需要和为1，也不是分类概率。
2. 不同状态共享同一组参数。一次梯度更新改变参数后，所有通过这些参数计算的状态预测都可能改变。
3. 自举目标依赖当前价值估计，参数更新又会同时改变许多状态的估计；数据还可能高度相关，因此误差可能相互放大。后续将用经验回放和目标网络缓解这些问题。

## B. 完整参考实现

### 1. 导入、随机种子与人工数据

~~~python
import random
import numpy as np
import matplotlib.pyplot as plt

SEED = 56
random.seed(SEED)
np.random.seed(SEED)

try:
    import torch
    import torch.nn as nn
    TORCH_AVAILABLE = True
    torch.manual_seed(SEED)
except ImportError:
    TORCH_AVAILABLE = False
    print("当前内核未安装 PyTorch；课程内容仍可阅读，安装 torch 后重启内核即可运行训练。")

# 人工构造的连续二维状态，不使用外部数据
N_TRAIN = 4000
N_VALID = 1000
N_ACTIONS = 4
STEP = 0.18
GOAL = np.array([0.75, 0.75], dtype=np.float32)
ACTION_DELTAS = np.array(
    [[-STEP, 0.0], [STEP, 0.0], [0.0, -STEP], [0.0, STEP]],
    dtype=np.float32
)
ACTION_NAMES = ["left", "right", "down", "up"]

rng = np.random.default_rng(SEED)
train_states = rng.uniform(-1.0, 1.0, size=(N_TRAIN, 2)).astype(np.float32)
valid_states = rng.uniform(-1.0, 1.0, size=(N_VALID, 2)).astype(np.float32)


def analytic_q_targets(states):
    next_states = np.clip(
        states[:, None, :] + ACTION_DELTAS[None, :, :],
        -1.0,
        1.0
    )
    distances = np.linalg.norm(
        next_states - GOAL[None, None, :],
        axis=-1
    )
    return -distances.astype(np.float32)


train_targets = analytic_q_targets(train_states)
valid_targets = analytic_q_targets(valid_states)

assert train_states.shape == (N_TRAIN, 2)
assert train_targets.shape == (N_TRAIN, N_ACTIONS)
assert np.all(np.isfinite(train_targets))

print("训练状态形状：", train_states.shape)
print("每个状态的动作价值目标形状：", train_targets.shape)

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
    model = QNetwork(n_actions=N_ACTIONS).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=3e-3)
    loss_fn = nn.MSELoss()

    x_train = torch.from_numpy(train_states).to(device)
    y_train = torch.from_numpy(train_targets).to(device)
    x_valid = torch.from_numpy(valid_states).to(device)
    y_valid = torch.from_numpy(valid_targets).to(device)

    train_losses = []
    valid_losses = []
    epochs = 300

    for epoch in range(epochs):
        model.train()
        predictions = model(x_train)
        loss = loss_fn(predictions, y_train)

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        model.eval()
        with torch.no_grad():
            valid_loss = loss_fn(model(x_valid), y_valid)

        train_losses.append(float(loss.item()))
        valid_losses.append(float(valid_loss.item()))

    model.eval()
    with torch.no_grad():
        valid_predictions = model(x_valid).cpu().numpy()

    valid_mse = float(np.mean((valid_predictions - valid_targets) ** 2))
    greedy_accuracy = float(np.mean(
        np.argmax(valid_predictions, axis=1)
        == np.argmax(valid_targets, axis=1)
    ))

    print("设备：", device)
    print("验证 MSE：", round(valid_mse, 6))
    print("贪心动作一致率：", round(greedy_accuracy, 4))

    assert model(x_valid[:8]).shape == (8, N_ACTIONS)
    assert np.isfinite(valid_mse)
    assert valid_mse < 0.02
    assert greedy_accuracy > 0.90
else:
    model = None
    train_losses = []
    valid_losses = []
    valid_mse = None
    greedy_accuracy = None

~~~

~~~python
if TORCH_AVAILABLE:
    fig, axes = plt.subplots(1, 3, figsize=(15, 4))

    axes[0].plot(train_losses, label="train")
    axes[0].plot(valid_losses, label="validation")
    axes[0].set_title("Q-value approximation loss")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("MSE")
    axes[0].set_yscale("log")
    axes[0].grid(alpha=0.3)
    axes[0].legend()

    grid_axis = np.linspace(-1.0, 1.0, 60, dtype=np.float32)
    xx, yy = np.meshgrid(grid_axis, grid_axis)
    grid_states = np.column_stack([xx.ravel(), yy.ravel()]).astype(np.float32)
    true_actions = np.argmax(analytic_q_targets(grid_states), axis=1)

    with torch.no_grad():
        grid_tensor = torch.from_numpy(grid_states).to(device)
        predicted_actions = model(grid_tensor).argmax(dim=1).cpu().numpy()

    axes[1].imshow(
        true_actions.reshape(xx.shape),
        origin="lower",
        extent=[-1, 1, -1, 1],
        vmin=0,
        vmax=3,
        cmap="viridis"
    )
    axes[1].scatter([GOAL[0]], [GOAL[1]], marker="*", s=140, c="red")
    axes[1].set_title("Analytic greedy action")
    axes[1].set_xlabel("state x")
    axes[1].set_ylabel("state y")

    axes[2].imshow(
        predicted_actions.reshape(xx.shape),
        origin="lower",
        extent=[-1, 1, -1, 1],
        vmin=0,
        vmax=3,
        cmap="viridis"
    )
    axes[2].scatter([GOAL[0]], [GOAL[1]], marker="*", s=140, c="red")
    axes[2].set_title("Network greedy action")
    axes[2].set_xlabel("state x")
    axes[2].set_ylabel("state y")

    plt.tight_layout()
    plt.show()
else:
    print("跳过可视化：当前内核未安装 PyTorch。")

~~~

~~~python
RUN_OPTIONAL = False

if RUN_OPTIONAL and TORCH_AVAILABLE:
    results = {}
    for hidden_dim in [8, 32, 128]:
        torch.manual_seed(SEED)
        candidate = QNetwork(hidden_dim=hidden_dim, n_actions=N_ACTIONS).to(device)
        candidate_optimizer = torch.optim.Adam(candidate.parameters(), lr=3e-3)

        for _ in range(200):
            candidate.train()
            candidate_loss = loss_fn(candidate(x_train), y_train)
            candidate_optimizer.zero_grad()
            candidate_loss.backward()
            candidate_optimizer.step()

        candidate.eval()
        with torch.no_grad():
            candidate_predictions = candidate(x_valid).cpu().numpy()

        results[hidden_dim] = {
            "mse": float(np.mean((candidate_predictions - valid_targets) ** 2)),
            "greedy_accuracy": float(np.mean(
                np.argmax(candidate_predictions, axis=1)
                == np.argmax(valid_targets, axis=1)
            )),
            "parameters": sum(p.numel() for p in candidate.parameters()),
        }

    for width, metrics in results.items():
        print(width, {key: round(value, 5) for key, value in metrics.items()})
else:
    print("可选扩展默认关闭。把 RUN_OPTIONAL 改为 True 后重新运行本单元。")

~~~


### 2. PyTorch Q网络与训练

### 3. 损失曲线和动作区域

### 4. 可选扩展

> 可选扩展默认关闭。将 RUN_OPTIONAL 改为 True 后重新运行，可比较不同网络宽度。

## C. 结果解释

- Q网络输出的是动作价值向量，不使用 softmax；
- 验证集从未参与梯度更新，用于检查网络是否泛化到未见状态；
- 动作一致率比单纯 MSE 更贴近控制任务，因为控制通常关心哪个动作价值最大；
- 本课的解析目标是教学用替代品，完整 DQN 的目标来自环境转移与自举。

## D. 最终检查清单

- [ ] 能解释 Q 表的扩展瓶颈；
- [ ] 能说出 Q 网络的输入与输出；
- [ ] 能解释参数共享为何产生泛化和干扰；
- [ ] 能运行 PyTorch MLP 并检查输出形状；
- [ ] 能区分本课受控拟合与完整 DQN。

**下一课：第57课《PyTorch Q网络：批量状态、动作选择与 gather》。**
