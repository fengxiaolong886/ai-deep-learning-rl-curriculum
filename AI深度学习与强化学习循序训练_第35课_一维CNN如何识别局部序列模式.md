# 深度学习阶段｜第35课：一维CNN如何识别局部序列模式
## 目标： 理解一维卷积核如何沿时间轴提取局部模式，掌握 Conv1d 的张量形状，并完成序列回归实验。

建议总用时：约55分钟

今天只替换上一课的模型结构：

输入窗口和预测目标保持不变，用一维CNN代替MLP。

# 1. 前课回忆与易错点｜5分钟
先不看答案：
1. 输入窗口形状为 [B, L, F]，MLP需要将它变成什么形状？ [B, L x F]
2. loss.backward() 和 optimizer.step() 分别完成什么工作？  前面计算梯度，后面是更新参数
3. 训练损失下降，但验证损失上升，通常说明什么？开始过拟合了
4. 为什么神经网络必须与简单基准比较？  比基础好，才有用
易错点
Conv1d 中的“一维”指卷积核只沿一个空间维度移动。本课中，这个维度就是时间。

PyTorch Conv1d 的输入不是 [B,L,F]，而是：
$$
[B,C,L]
$$
其中：
- $B$：批量大小；
- $C$：输入通道数，本课等于特征数 $F$；
- $L$：序列长度。
因此需要：
x = x.permute(0, 2, 1)
# 这是 **PyTorch** 的张量维度置换操作，作用：**调换张量第 1 维和第 2 维（下标从 0 开始）**


把 [B,L,F] 转为 [B,F,L]。

# 一维卷积的输出长度为：
$$
L_{\text{out}}
=
\left\lfloor
\frac{
L_{\text{in}}+2p-d(k-1)-1
}{s}
+1
\right\rfloor
$$
其中：
- $k$：卷积核长度；
- $p$：padding；
- $s$：stride；
- $d$：dilation，默认是1。


#  思考题｜5分钟
1. 输入形状为 [32, 20, 2]。转换为 Conv1d 输入后是什么形状？32, 2, 20
2. 输入长度20，使用 kernel_size=5、padding=0、stride=1，输出长度是多少？ 16
3. 卷积核为 [-1, 0, 1]。当它作用在局部序列 [2, 3, 6] 上时，忽略偏置的输出是多少？输出4，  这个卷积核可能对什么模式敏感？对第一天跌，第三天涨的模式敏感

# 4. Python主实验：训练一维CNN｜25分钟
实验继续使用模拟时间序列，不涉及交易或回测。

建议先运行第34课的数据准备代码，得到：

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

4.1 定义一维CNN

补全两个TODO：

```python
import torch
import torch.nn as nn


class SequenceCNN(nn.Module):
    def __init__(
        self,
        n_features,
        window_size
    ):
        super().__init__()

        self.feature_extractor = nn.Sequential(
            nn.Conv1d(
                in_channels=n_features,
                out_channels=16,
                kernel_size=3,
                padding=1
            ),
            nn.ReLU(),

            nn.Conv1d(
                in_channels=16,
                out_channels=32,
                kernel_size=3,
                padding=1
            ),
            nn.ReLU()
        )

        self.regressor = nn.Sequential(
            nn.Linear(
                32 * window_size,
                32
            ),
            nn.ReLU(),
            nn.Linear(32, 1)
        )

    def forward(self, x):
        # 输入x：[B, L, F]

        # TODO 1：
        # 转换为Conv1d需要的[B, F, L]
        x = x.permute(0, 2, 1)

        x = self.feature_extractor(x)

        # TODO 2：
        # 保留batch维，展平其余维度
        x = x.reshape(x.shape[0], -1)

        return self.regressor(x)
```

4.2 检查张量形状

```python
cnn_model = SequenceCNN(
    n_features=2,
    window_size=20
)

batch_X, batch_y = next(
    iter(train_loader)
)

with torch.no_grad():
    prediction = cnn_model(batch_X)

print("input:", batch_X.shape)
print("prediction:", prediction.shape)

assert prediction.shape == batch_y.shape
```

```text
input: torch.Size([32, 20, 2])
prediction: torch.Size([32, 1])
```

可以临时检查卷积层输出：

```python
with torch.no_grad():
    cnn_input = batch_X.permute(0, 2, 1)

    feature_maps = (
        cnn_model.feature_extractor(cnn_input)
    )

print("CNN input:", cnn_input.shape)
print("feature maps:", feature_maps.shape)

assert feature_maps.shape == (
    len(batch_X), 32, 20
)
```

```text
CNN input: torch.Size([32, 2, 20])
feature maps: torch.Size([32, 32, 20])
```

4.3 训练CNN

复用上一课的 run_epoch：

```python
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

```python
import copy
import numpy as np

criterion = nn.MSELoss()

optimizer = torch.optim.Adam(
    cnn_model.parameters(),
    lr=1e-3
)

epochs = 120
train_losses = []
validation_losses = []

best_validation_loss = np.inf
best_state = None

for epoch in range(epochs):
    train_loss = run_epoch(
        cnn_model,
        train_loader,
        criterion,
        optimizer
    )

    with torch.no_grad():
        validation_loss = run_epoch(
            cnn_model,
            validation_loader,
            criterion
        )

    train_losses.append(train_loss)
    validation_losses.append(
        validation_loss
    )

    if validation_loss < best_validation_loss:
        best_validation_loss = validation_loss
        best_state = copy.deepcopy(
            cnn_model.state_dict()
        )

    if (epoch + 1) % 20 == 0:
        print(
            f"epoch={epoch + 1:3d}, "
            f"train={train_loss:.4f}, "
            f"validation={validation_loss:.4f}"
        )

cnn_model.load_state_dict(best_state)
```

```text
epoch= 20, train=0.0195, validation=0.0472
epoch= 40, train=0.0095, validation=0.0528
epoch= 60, train=0.0027, validation=0.0598
epoch= 80, train=0.0010, validation=0.0582
epoch=100, train=0.0002, validation=0.0614
epoch=120, train=0.0001, validation=0.0623
```

```text
<All keys matched successfully>
```

4.4 观察训练曲线

```python
import matplotlib.pyplot as plt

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
plt.title("1D CNN Training Curve")
plt.grid(alpha=0.3)
plt.legend()
plt.show()
```

![Notebook 输出图表](课程配图/第35课_单元19_输出1.png)

```text
<Figure size 800x400 with 1 Axes>
```

## 记录三个观察：
- 验证损失大约在哪一轮最低？2?
- 后期是否出现过拟合？ yes
- CNN是否比上一课的MLP更稳定？ no

```python
cnn_model.eval()

with torch.no_grad():
    cnn_prediction = cnn_model(
        torch.tensor(
            X_validation,
            dtype=torch.float32
        )
    ).squeeze(1).numpy()

cnn_mse = np.mean(
    (cnn_prediction - y_validation) ** 2
)

baseline_prediction = target[
    target_indices[validation_mask] - 1
]

baseline_mse = np.mean(
    (
        baseline_prediction
        - y_validation
    ) ** 2
)

print("baseline MSE:", baseline_mse)
print("CNN MSE:", cnn_mse)
```

```text
baseline MSE: 0.048387494
CNN MSE: 0.0453195
```

```python
plt.figure(figsize=(10, 4))

plt.plot(
    y_validation[:100],
    label="actual"
)

plt.plot(
    cnn_prediction[:100],
    label="CNN"
)

plt.plot(
    baseline_prediction[:100],
    label="last-value baseline",
    alpha=0.7
)

plt.xlabel("validation sample")
plt.ylabel("signal")
plt.title("CNN Validation Predictions")
plt.grid(alpha=0.3)
plt.legend()
plt.show()
```

![Notebook 输出图表](课程配图/第35课_单元22_输出1.png)

```text
<Figure size 1000x400 with 1 Axes>
```

# 5. 今日复盘与知识关联｜5分钟
今天需要掌握：
- Conv1d要求输入形状为 [B,C,L]；
- 序列特征数对应输入通道数；
- 卷积核沿时间轴移动，并在不同位置共享参数；
- out_channels表示网络学习多少类局部模式；
- padding可以控制卷积前后的序列长度；
- 多层卷积会扩大感受野；
- CNN保留局部时间结构，MLP则直接展平窗口；
- CNN并不保证胜过MLP，模型判断仍应基于相同数据和验证标准；
- 训练曲线、简单基准和预测图需要结合起来分析。
