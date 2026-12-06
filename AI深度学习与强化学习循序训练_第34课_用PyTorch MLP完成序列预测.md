# 深度学习阶段｜第34课：用PyTorch MLP完成序列预测
## 目标： 跑通完整的神经网络训练流程，理解前向传播、MSE损失、反向传播和训练/验证曲线。

建议总用时：约55分钟

今天集中解决一个问题：

滑动窗口已经生成，怎样用MLP学习“过去序列→下一个值”的映射？

# 1. 前课回忆与易错点｜5分钟
1. 多变量滑动窗口的常见形状是什么？  (sample#， windows#, feature#)
2. 窗口长度为20、特征数为2，展平后的MLP输入维度是多少？ (samples, 40)
3. horizon=1 时，输入窗口最后一个索引为 end-1，标签索引是多少？ end
4. 为什么标准化参数只能使用训练期数据计算？ 避免泄露
易错点
MLP不会把输入自动理解成时间序列。

它看到的只是一个向量：
$$
[x_{t-19}^{(1)},x_{t-19}^{(2)},\ldots,x_t^{(1)},x_t^{(2)}]
$$
窗口中的时间顺序由输入元素的位置隐式表示。

# 思考题｜5分钟
1. 输入形状是 [32, 20, 2]，展平后为什么是 [32, 40]，而不是 [1280]？ windows * feature
2. 回归模型的输出层为什么不应该使用Sigmoid？ 回归是预测值
3. 训练损失持续下降，但验证损失从第40轮开始上升，应该优先考虑什么措施？early stop

# 4. Python主实验：训练序列MLP｜25分钟
本实验使用模拟时间序列，不涉及量化回测。
## 4.1 准备数据
以下代码包含上一课的数据准备，可独立运行：

```python
import copy
import numpy as np
import matplotlib.pyplot as plt
import torch
import torch.nn as nn

from torch.utils.data import (
    Dataset,
    DataLoader
)

rng = np.random.default_rng(42)
torch.manual_seed(42)

n = 600
time = np.arange(n)

signal = (
    np.sin(time / 15)
    + 0.4 * np.sin(time / 5)
    + 0.002 * time
    + rng.normal(0, 0.15, n)
)

change = np.r_[
    0.0,
    np.diff(signal)
]

features = np.column_stack([
    signal,
    change
]).astype(np.float32)

target = signal.astype(np.float32)

split_time = 450

train_mean = features[
    :split_time
].mean(axis=0)

train_std = features[
    :split_time
].std(axis=0) + 1e-8

features_scaled = (
    features - train_mean
) / train_std
```

```python
def make_windows(
    features,
    target,
    window_size,
    horizon=1
):
    X, y, target_indices = [], [], []

    for end in range(
        window_size,
        len(features) - horizon + 1
    ):
        start = end - window_size
        target_index = end + horizon - 1

        X.append(
            features[start:end]
        )

        y.append(
            target[target_index]
        )

        target_indices.append(
            target_index
        )

    return (
        np.asarray(X, dtype=np.float32),
        np.asarray(y, dtype=np.float32),
        np.asarray(target_indices)
    )


window_size = 20

X, y_window, target_indices = make_windows(
    features_scaled,
    target,
    window_size=window_size
)

train_mask = target_indices < split_time
validation_mask = ~train_mask

X_train = X[train_mask]
y_train = y_window[train_mask]

X_validation = X[validation_mask]
y_validation = y_window[validation_mask]

print("train:", X_train.shape)
print("validation:", X_validation.shape)
```

```text
train: (430, 20, 2)
validation: (150, 20, 2)
```

# 4.2 建立Dataset与DataLoader

```python
class WindowDataset(Dataset):
    def __init__(self, X, y):
        self.X = torch.tensor(
            X,
            dtype=torch.float32
        )

        self.y = torch.tensor(
            y,
            dtype=torch.float32
        ).reshape(-1, 1)

    def __len__(self):
        return len(self.X)

    def __getitem__(self, index):
        return (
            self.X[index],
            self.y[index]
        )


train_loader = DataLoader(
    WindowDataset(X_train, y_train),
    batch_size=32,
    shuffle=True
)

validation_loader = DataLoader(
    WindowDataset(
        X_validation,
        y_validation
    ),
    batch_size=32,
    shuffle=False
)
```

在训练集内部打乱batch是允许的，因为：
- 训练集和验证集已经按时间分开；
- MLP没有跨batch隐藏状态；
- 每个窗口内部的时间顺序没有改变。

# 4.3 定义MLP
补全展平操作：

```python
class WindowMLP(nn.Module):
    def __init__(
        self,
        window_size,
        n_features
    ):
        super().__init__()

        input_dim = (
            window_size * n_features
        )

        self.network = nn.Sequential(
            nn.Linear(input_dim, 64),
            nn.ReLU(),
            nn.Linear(64, 32),
            nn.ReLU(),
            nn.Linear(32, 1)
        )

    def forward(self, x):
        # x: [B, L, F]

        # TODO 1：
        # 保留batch维，展平L和F
        x = x.reshape(x.shape[0], -1)   # `-1` 在 reshape 里：**让程序自己算出这个维度该是多大，不是取最后一个数据**。

        return self.network(x)


model = WindowMLP(
    window_size=20,
    n_features=2
)

batch_X, batch_y = next(  #训练数据加载器 `train_loader` 里，拿出**第一批 batch**：, next取下一个batch， iter迭代器
    iter(train_loader)
)

prediction = model(batch_X)

print("input:", batch_X.shape)
print("prediction:", prediction.shape)

assert prediction.shape == batch_y.shape
```

```text
input: torch.Size([32, 20, 2])
prediction: torch.Size([32, 1])
```

# 4.4 训练函数


```python
criterion = nn.MSELoss()

optimizer = torch.optim.Adam(
    model.parameters(),
    lr=1e-3
)


def run_epoch(
    model,
    data_loader,
    criterion,
    optimizer=None
):
    is_training = optimizer is not None

    if is_training:
        model.train()
    else:
        model.eval()

    total_loss = 0.0
    total_samples = 0

    for batch_X, batch_y in data_loader:
        if is_training:
            # TODO 2：
            # 完成梯度清零
            optimizer.zero_grad()

        prediction = model(batch_X)

        loss = criterion(
            prediction,
            batch_y
        )

        if is_training:
            # TODO 3：
            # 反向传播并更新参数
            loss.backward()
            optimizer.step()
            

        batch_size = len(batch_X)

        total_loss += (
            loss.item() * batch_size
        )

        total_samples += batch_size

    return total_loss / total_samples
```

# 4.5 训练并保存最佳模型

```python
epochs = 150

train_losses = []
validation_losses = []

best_validation_loss = np.inf
best_state = None

for epoch in range(epochs):
    train_loss = run_epoch(
        model,
        train_loader,
        criterion,
        optimizer
    )

    with torch.no_grad():
        validation_loss = run_epoch(
            model,
            validation_loader,
            criterion
        )

    train_losses.append(train_loss)
    validation_losses.append(
        validation_loss
    )

    if validation_loss < best_validation_loss:
        best_validation_loss = (
            validation_loss
        )

        best_state = copy.deepcopy(
            model.state_dict()
        )

    if (epoch + 1) % 25 == 0:
        print(
            f"epoch={epoch + 1:3d}, "
            f"train={train_loss:.4f}, "
            f"validation="
            f"{validation_loss:.4f}"
        )

model.load_state_dict(best_state)

print(
    "best validation MSE:",
    best_validation_loss
)
```

```text
epoch= 25, train=0.0172, validation=0.0497
epoch= 50, train=0.0065, validation=0.0626
epoch= 75, train=0.0023, validation=0.0677
epoch=100, train=0.0005, validation=0.0743
epoch=125, train=0.0001, validation=0.0755
epoch=150, train=0.0000, validation=0.0767
best validation MSE: 0.04813192039728165
```

```python
plt.figure(figsize=(8, 4))

plt.plot(
    train_losses,
    label="train"
)

plt.plot(
    validation_losses,
    label="validation"
)

plt.xlabel("epoch")
plt.ylabel("MSE")
plt.title("Training and Validation Loss")
plt.grid(alpha=0.3)
plt.legend()
plt.show()
```

![Notebook 输出图表](课程配图/第34课_单元16_输出1.png)

```text
<Figure size 800x400 with 1 Axes>
```

观察：
- 前期两个损失是否都下降？
- 验证损失最低点出现在哪一轮附近？
- 后期是否出现训练继续下降、验证不再改善？

# 4.7 与简单基准比较
一个必须比较的基准是：

直接把窗口最后一个观测值当作下一期预测。

```python
baseline_prediction = target[   #基线不学习、不用模型，就用**前一时刻真实数据，当作对未来的猜测**。
    target_indices[validation_mask] - 1
]

baseline_mse = np.mean(
    (
        baseline_prediction
        - y_validation
    ) ** 2
)

model.eval()

with torch.no_grad():
    validation_prediction = model(
        torch.tensor(
            X_validation,
            dtype=torch.float32
        )
    ).squeeze(1).numpy()

model_mse = np.mean(
    (
        validation_prediction
        - y_validation
    ) ** 2
)

print("baseline MSE:", baseline_mse)
print("MLP MSE:", model_mse)
```

```text
baseline MSE: 0.048387494
MLP MSE: 0.048131917
```

模型是否真的有价值，应比较：
$$
\text{MSE}_{MLP}
<
\text{MSE}_{baseline}
$$
不是只看自己的损失是否下降。

画出部分预测：

```python
plt.figure(figsize=(10, 4))

plt.plot(
    y_validation[:100],
    label="actual"
)

plt.plot(
    validation_prediction[:100],
    label="MLP"
)

plt.plot(
    baseline_prediction[:100],
    label="last-value baseline",
    alpha=0.7
)

plt.xlabel("validation sample")
plt.ylabel("signal")
plt.title("Validation Predictions")
plt.grid(alpha=0.3)
plt.legend()
plt.show()
```

![Notebook 输出图表](课程配图/第34课_单元21_输出1.png)

```text
<Figure size 1000x400 with 1 Axes>
```

## 结果判断
由于模拟数据具有周期和趋势，MLP通常能够学到部分规律，并取得比“最后值预测”更低的验证MSE。

但具体结果受随机初始化影响。如果MLP没有胜过基准，应依次检查：
1. 输入和标签是否对齐；
2. 损失是否下降；
3. 学习率是否合理；
4. 模型是否过拟合；
5. 简单基准本身是否已经很强。
不要仅通过增加网络层数解决问题。
# 5. 今日复盘与知识关联｜5分钟
今天需要掌握：
- MLP将序列窗口展平为普通向量；
- 回归输出层通常不加Sigmoid；
- MSE衡量预测值与真实值的平方误差；
- backward()计算梯度，step()更新参数；
- train()与eval()表示不同运行模式；
- 验证损失用于选择模型，不能只看训练损失；
- 深度学习模型必须与简单基准比较；
- 训练曲线是排查欠拟合、过拟合和学习率问题的重要工具。
