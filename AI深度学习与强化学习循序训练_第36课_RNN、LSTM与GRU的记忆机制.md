# 深度学习阶段｜第36课：RNN、LSTM与GRU的记忆机制
循序进阶
建议总用时：55分钟

本课目标
1. 理解普通 RNN 怎样把过去的信息传递到当前时刻。
2. 理解为什么 RNN 可能逐渐遗忘较早的信息。
3. 用 PyTorch 对比 RNN 与 LSTM，亲自观察它们的学习效果。

# 1. 前课回忆与易错点｜5分钟
先试着回答下面三个问题，不必查资料。
1. CNN 使用卷积核提取局部模式。它与 RNN 处理时间序列的主要区别是什么？RNN feedinto data at each timestep. CNN input window step to the network.
2. 如果输入有32个样本、每个样本包含40个时间步、每个时间步有2个特征，RNN 的输入形状是什么？32, 40, 2
3. 如果一个模型需要根据50个时间步之前的信息做判断，为什么只使用最后一个时间步的原始输入可能不够？不提供之前信息，模型不知道数据啊
今天的核心区别
CNN 主要通过卷积核识别局部模式；RNN 则通过隐藏状态（hidden state），将历史信息逐步传递到后续时间步。

RNN 的隐藏状态更新可以写成：

$$
h_t=\tanh(W_xx_t+W_h h+ b)
$$

$x_t$	当前时刻的输入

$h$	上一时刻保存的历史信息

$W_x$	当前输入对应的权重

$W_h$	历史状态对应的权重

$b$	偏置

$\tanh$	将结果限制在 $(-1,1)$ 的激活函数

# 3. 思考题｜5分钟
建议先独立思考，再看后面的参考答案。
1. 基础题： RNN 为什么不能只根据当前输入 $x_t$ 计算结果，而要使用 $h_$？ 因为要去记忆历史信息，通过隐藏状态去记忆历史信息。 
2. 理解题： 如果 LSTM 的遗忘门在某段时间里接近1，通常意味着什么？ 完全保留记忆
3. 应用题： 假设模型需要判断一段50个时间步的序列在开头是否出现过某个信号。你会优先尝试 RNN 还是 LSTM？为什么？这种选择是否意味着 LSTM 一定更好？LSTM,  因为时间长度有点长，需要记忆的内容多。看测试结果了，不能保证一定更好

# 4. Python 实践：让模型学会记住早期信号｜25分钟
今天使用一个简单的模拟序列任务。不涉及金融数据，也不需要安装额外的强化学习库。

实验问题：

序列开头出现一个正信号或负信号，后面连续出现许多随机噪声。模型需要读完整段序列后，判断开头的信号是什么。

这是一种简单的“记忆测试”。

# 4.1 生成模拟数据
先运行以下代码.

```python
import numpy as np
import torch
import torch.nn as nn
import matplotlib.pyplot as plt

from torch.utils.data import DataLoader, TensorDataset

np.random.seed(42)
torch.manual_seed(42)

# 模拟数据：每个样本都是一条独立序列
n_samples = 4000
seq_len = 40

X = np.random.normal(
    0, 1.0,
    size=(n_samples, seq_len, 1)
).astype(np.float32)

# 随机生成二分类标签
y = np.random.randint(
    0, 2,
    size=n_samples
).astype(np.float32)

# 开头放入信号：正类为+1，负类为-1
X[:, 0, 0] = (
    2 * y - 1
    + np.random.normal(0, 0.15, n_samples)
)

# 按样本划分训练集和验证集
split = 3200

X_train = torch.tensor(X[:split])
y_train = torch.tensor(y[:split]).reshape(-1, 1) #成为（3200， 1）

X_val = torch.tensor(X[split:])
y_val = torch.tensor(y[split:]).reshape(-1, 1) 

train_loader = DataLoader(
    TensorDataset(X_train, y_train),
    batch_size=64,
    shuffle=True
)

val_loader = DataLoader(
    TensorDataset(X_val, y_val),
    batch_size=128,
    shuffle=False
)

print("训练输入:", X_train.shape)
print("训练标签:", y_train.shape)
print("验证输入:", X_val.shape)
```

```text
训练输入: torch.Size([3200, 40, 1])
训练标签: torch.Size([3200, 1])
验证输入: torch.Size([800, 40, 1])
```

这里每个样本都是独立生成的模拟序列，因此按样本划分训练集和验证集是合理的。

观察几条序列：

```python
plt.figure(figsize=(10, 4))

for i in range(4):
    plt.plot(
        X[i, :, 0],
        label=f"label={int(y[i])}"
    )

plt.xlabel("Time step")
plt.ylabel("Input")
plt.title("Simulated Memory Task")
plt.legend()
plt.grid(alpha=0.3)
plt.show()
```

![Notebook 输出图表](课程配图/第36课_单元9_输出1.png)

```text
<Figure size 1000x400 with 1 Axes>
```

注意：开头有信号，但后面大部分值都是噪声。模型必须利用开头的信息作出判断。

# 4.2 定义 RNN 和 LSTM 模型
下面的模型使用同样的隐藏维度和分类头，只切换循环单元类型。

```python
class SequenceClassifier(nn.Module):
    def __init__(
        self,
        cell_type="RNN",
        hidden_size=32
    ):
        super().__init__()

        if cell_type == "RNN":
            self.rnn = nn.RNN(
                input_size=1,
                hidden_size=hidden_size,
                batch_first=True
            )
        elif cell_type == "LSTM":
            self.rnn = nn.LSTM(
                input_size=1,
                hidden_size=hidden_size,
                batch_first=True
            )
        else:
            raise ValueError(
                "cell_type must be RNN or LSTM"
            )

        self.classifier = nn.Linear(
            hidden_size,
            1
        )

    def forward(self, x):
        # RNN和LSTM都会返回：
        # output, hidden_state
        output, hidden = self.rnn(x)

        # 取最后一个时间步的输出
        last_output = output[:, -1, :] # 时间步这一维被 “抽掉” 了，只剩下样本 × 隐特征。

        return self.classifier(last_output)
```

```python
# 检查张量形状：
sample_model = SequenceClassifier("RNN")

with torch.no_grad():
    sample_output = sample_model(X_train[:8])

print(sample_output.shape)

assert sample_output.shape == (8, 1)
```

```text
torch.Size([8, 1])
```

输出是未经 Sigmoid 的 logits，因为接下来会使用 BCEWithLogitsLoss，它内部已经包含了适合数值稳定计算的 Sigmoid 与二元交叉熵组合。

# 4.3 训练函数
先阅读训练过程，尝试补全三个位置。

```python
def train_model(
    cell_type,
    epochs=12
):
    torch.manual_seed(7)

    model = SequenceClassifier(
        cell_type=cell_type,
        hidden_size=32
    )

    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=1e-3
    )

    criterion = nn.BCEWithLogitsLoss()

    history = {
        "train_loss": [],
        "val_loss": [],
        "val_accuracy": []
    }

    for epoch in range(epochs):
        model.train()

        total_loss = 0.0
        total_count = 0

        for batch_X, batch_y in train_loader:
            # TODO 1：清空旧梯度
            optimizer.zero_grad()

            logits = model(batch_X)

            loss = criterion(
                logits,
                batch_y
            )

            # TODO 2：反向传播并更新参数
            loss.backward()
            optimizer.step()

            total_loss += (
                loss.item() * len(batch_X)
            )
            total_count += len(batch_X)

        train_loss = total_loss / total_count

        model.eval()

        val_losses = []
        correct = 0
        total = 0

        with torch.no_grad():
            for batch_X, batch_y in val_loader:
                logits = model(batch_X)

                loss = criterion(
                    logits,
                    batch_y
                )

                val_losses.append(
                    loss.item() * len(batch_X)
                )

                probability = torch.sigmoid(logits)
                prediction = (
                    probability >= 0.5
                ).float()

                correct += (
                    prediction == batch_y
                ).sum().item()

                total += len(batch_X)

        val_loss = sum(val_losses) / total
        val_accuracy = correct / total

        history["train_loss"].append(train_loss)
        history["val_loss"].append(val_loss)
        history["val_accuracy"].append(val_accuracy)

        if (epoch + 1) % 3 == 0:
            print(
                f"{cell_type} | "
                f"epoch={epoch + 1:02d} | "
                f"train_loss={train_loss:.4f} | "
                f"val_loss={val_loss:.4f} | "
                f"val_acc={val_accuracy:.3f}"
            )

    return model, history
```

4.4 比较两个模型

补全代码后运行：

```python
rnn_model, rnn_history = train_model("RNN")
lstm_model, lstm_history = train_model("LSTM")
```

```text
RNN | epoch=03 | train_loss=0.6925 | val_loss=0.6938 | val_acc=0.490
RNN | epoch=06 | train_loss=0.6925 | val_loss=0.6949 | val_acc=0.492
RNN | epoch=09 | train_loss=0.6922 | val_loss=0.6943 | val_acc=0.491
RNN | epoch=12 | train_loss=0.6920 | val_loss=0.6950 | val_acc=0.487
LSTM | epoch=03 | train_loss=0.6928 | val_loss=0.6928 | val_acc=0.504
LSTM | epoch=06 | train_loss=0.6928 | val_loss=0.6931 | val_acc=0.501
LSTM | epoch=09 | train_loss=0.6925 | val_loss=0.6928 | val_acc=0.497
LSTM | epoch=12 | train_loss=0.6923 | val_loss=0.6933 | val_acc=0.502
```

```python
# 比较验证准确率：
print(
    "RNN final validation accuracy:",
    rnn_history["val_accuracy"][-1]
)

print(
    "LSTM final validation accuracy:",
    lstm_history["val_accuracy"][-1]
)
```

```text
RNN final validation accuracy: 0.4875
LSTM final validation accuracy: 0.5025
```

```python
# 比较训练曲线：

plt.figure(figsize=(9, 4))

plt.plot(
    rnn_history["val_loss"],
    label="RNN"
)

plt.plot(
    lstm_history["val_loss"],
    label="LSTM"
)

plt.xlabel("Epoch")
plt.ylabel("Validation BCE Loss")
plt.title("RNN vs LSTM")
plt.grid(alpha=0.3)
plt.legend()
plt.show()
```

![Notebook 输出图表](课程配图/第36课_单元20_输出1.png)

```text
<Figure size 900x400 with 1 Axes>
```

# 观察并记录：
- 哪个模型更快学会识别开头的信号？ LSTM
- 哪个模型的验证损失更低？ LSTM
- 两个模型的表现是否存在波动？ yes
- 你是否能从结果中看到门控机制可能带来的帮助？ yes
- 
重要： 这只是一个小型合成实验。LSTM 不保证每次都胜过 RNN；随机初始化、学习率、数据难度和训练轮数都会影响结果。

# 5. 今日复盘与知识关联｜5分钟
今天最重要的三个结论：

1. RNN 通过隐藏状态传递历史信息。 公式为：

$$
h_t=\tanh(W_xx_t+W_hh_{t-1}+b)
$$

2. 普通 RNN 可能难以学习长程依赖。 多步计算中的梯度消失会使早期信息难以有效影响参数学习。

3. LSTM 与 GRU 使用门控机制调节记忆。 它们提供了更灵活的历史信息保留方式，但也不保证在所有任务上都优于简单 RNN。

今天你已经从理论走到了 PyTorch 实验：不是只知道 LSTM 是什么，而是可以切换循环单元、运行训练并检查结果。
