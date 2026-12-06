# 深度学习阶段｜第38课：Transformer编码器与位置编码
目标： 理解Query、Key、Value和自注意力；通过对照实验观察Transformer为什么必须获得位置信息。

建议总用时：约55分钟

今天集中解决一个问题：

Transformer可以同时比较序列中的所有位置，但它怎样知道元素的先后顺序？

# 1. 前课回忆与易错点｜5分钟
先尝试回答：
1. 注意力分数经过Softmax后具有什么性质？ 变成和为1的概率分布
2. 上下文向量如何由注意力权重和隐藏状态计算？ sum of weight * h_t
3. 注意力池化输出一个向量，而自注意力需要为多少个位置生成新表示？自注意力会为序列中的每个位置生成一个新表示。
4. 注意力权重能否直接作为严格的因果解释？不能
易错点
自注意力会比较不同位置的内容，但注意力计算本身没有“第1步、第2步”的天然概念。

如果不加入位置信息： [A, B, C]  和： [C, B, A]

对于经过对称汇总的Transformer来说，可能只是相同元素的不同排列。

# 3. 思考题｜5分钟
1. 序列长度为10时，单个样本的自注意力分数矩阵形状是什么？（10，10）
2. 如果两个位置的Query与某个Key点积更大，经过Softmax后，哪个位置通常会获得更高的注意力权重？ query * key 大的注意力权重大
3. 一个任务要求判断“A出现在B之前还是之后”。如果模型没有任何位置编码，并在最后对所有位置取平均，它为什么难以完成这个任务？没有位置编码时，模型知道序列中包含A和B，却无法可靠区分A、B出现在哪个位置。对输出进行对称汇总后，交换A和B的位置不会提供明确的顺序差异。

# 4. Python主实验：位置编码是否必要？｜25分钟
本实验使用模拟符号序列，不涉及金融数据。

每条序列都包含：
- 一个符号A；
- 一个符号B；
- 其余位置为填充符号。
标签定义为：
$$
y=
\begin{cases}
1,&A\text{出现在}B\text{之前}\\
0,&A\text{出现在}B\text{之后}
\end{cases}
$$
所有样本包含完全相同数量的A、B和填充符号，真正有用的信息只有相对顺序。

我们将比较：
- 不使用位置编码的Transformer；
- 使用可学习位置编码的Transformer。
# 4.1 生成模拟数据

```python
import numpy as np
import torch
import torch.nn as nn
import matplotlib.pyplot as plt

from torch.utils.data import (
    TensorDataset,
    DataLoader
)

rng = np.random.default_rng(42)
torch.manual_seed(42)

n_samples = 5000
seq_len = 12

# 0=填充，1=A，2=B
X = np.zeros(
    (n_samples, seq_len),
    dtype=np.int64
)

y = np.zeros(
    n_samples,
    dtype=np.float32
)

for i in range(n_samples):
    pos_a, pos_b = rng.choice(
        seq_len,
        size=2,
        replace=False
    )

    X[i, pos_a] = 1
    X[i, pos_b] = 2

    y[i] = float(pos_a < pos_b)

print("X shape:", X.shape)
print("y shape:", y.shape)
print("正类比例:", y.mean())

print("示例序列:", X[0])
print("示例标签:", y[0])

assert X.shape == (5000, 12)
```

```text
X shape: (5000, 12)
y shape: (5000,)
正类比例: 0.5188
示例序列: [1 0 0 0 0 0 0 0 0 2 0 0]
示例标签: 1.0
```

```python
split = 4000

X_train = torch.tensor(X[:split])
y_train = torch.tensor(
    y[:split]
).reshape(-1, 1)

X_val = torch.tensor(X[split:])
y_val = torch.tensor(
    y[split:]
).reshape(-1, 1)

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
```

# 4.2 定义Transformer分类器
模型会在序列前加入一个可学习的CLS表示。编码完成后，用CLS位置的输出进行分类。

补全两个TODO：

```python
class TinyTransformer(nn.Module):
    def __init__(
        self,
        seq_len,
        d_model=32,
        nhead=4,
        use_position=True
    ):
        super().__init__()

        self.seq_len = seq_len
        self.use_position = use_position

        # 0、1、2三种符号
        self.token_embedding = nn.Embedding(
            num_embeddings=3,
            embedding_dim=d_model
        )

        # 可学习的CLS向量
        self.cls_token = nn.Parameter(
            torch.zeros(1, 1, d_model)
        )

        # 需要覆盖CLS和原序列
        self.position_embedding = nn.Embedding(
            seq_len + 1,
            d_model
        )

        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=nhead,
            dim_feedforward=64,
            dropout=0.1,
            batch_first=True
        )

        self.encoder = nn.TransformerEncoder(
            encoder_layer,
            num_layers=1
        )

        self.classifier = nn.Linear(
            d_model,
            1
        )

    def forward(self, x):
        batch_size = x.shape[0]

        token_vectors = self.token_embedding(x)
        # [B, L, D]

        cls = self.cls_token.expand(
            batch_size,
            -1,
            -1
        )

        hidden = torch.cat(
            [cls, token_vectors],
            dim=1
        )
        # [B, L+1, D]

        if self.use_position:
            positions = torch.arange(
                self.seq_len + 1,
                device=x.device
            )

            # TODO 1：
            # 取得位置嵌入并加入hidden
            hidden = (
                hidden + self.position_embedding(
                    positions
                ).unsqueeze(0)
            )

        # TODO 2：送入Transformer编码器
        encoded = self.encoder(hidden)

        cls_output = encoded[:, 0, :]

        return self.classifier(cls_output)
```

4.3 检查张量形状

```python
sample_model = TinyTransformer(
    seq_len=seq_len,
    use_position=True
)

with torch.no_grad():
    sample_logits = sample_model(
        X_train[:8]
    )

print("输入:", X_train[:8].shape)
print("输出:", sample_logits.shape)

assert sample_logits.shape == (8, 1)
```

```text
输入: torch.Size([8, 12])
输出: torch.Size([8, 1])
```

4.4 训练函数

```python
def train_transformer(
    use_position,
    epochs=12
):
    torch.manual_seed(7)

    model = TinyTransformer(
        seq_len=seq_len,
        d_model=32,
        nhead=4,
        use_position=use_position
    )

    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=2e-3
    )

    criterion = nn.BCEWithLogitsLoss()

    history = {
        "train_loss": [],
        "val_loss": [],
        "val_accuracy": []
    }

    for epoch in range(epochs):
        model.train()

        train_loss_sum = 0.0
        train_count = 0

        for batch_X, batch_y in train_loader:
            optimizer.zero_grad()

            logits = model(batch_X)
            loss = criterion(
                logits,
                batch_y
            )

            loss.backward()
            optimizer.step()

            train_loss_sum += (
                loss.item() * len(batch_X)
            )
            train_count += len(batch_X)

        train_loss = (
            train_loss_sum / train_count
        )

        model.eval()

        val_loss_sum = 0.0
        correct = 0
        val_count = 0

        with torch.no_grad():
            for batch_X, batch_y in val_loader:
                logits = model(batch_X)

                loss = criterion(
                    logits,
                    batch_y
                )

                val_loss_sum += (
                    loss.item()
                    * len(batch_X)
                )

                prediction = (
                    torch.sigmoid(logits)
                    >= 0.5
                ).float()

                correct += (
                    prediction == batch_y
                ).sum().item()

                val_count += len(batch_X)

        val_loss = (
            val_loss_sum / val_count
        )

        val_accuracy = (
            correct / val_count
        )

        history["train_loss"].append(
            train_loss
        )
        history["val_loss"].append(
            val_loss
        )
        history["val_accuracy"].append(
            val_accuracy
        )

        if (epoch + 1) % 3 == 0:
            print(
                f"position={use_position} | "
                f"epoch={epoch + 1:02d} | "
                f"val_loss={val_loss:.4f} | "
                f"val_acc={val_accuracy:.3f}"
            )

    return model, history
```

4.5 进行对照实验

```python
model_without_pos, history_without_pos = (
    train_transformer(
        use_position=False
    )
)

model_with_pos, history_with_pos = (
    train_transformer(
        use_position=True
    )
)
```

```text
position=False | epoch=03 | val_loss=0.6945 | val_acc=0.501
position=False | epoch=06 | val_loss=0.6935 | val_acc=0.499
position=False | epoch=09 | val_loss=0.6937 | val_acc=0.499
position=False | epoch=12 | val_loss=0.6948 | val_acc=0.501
position=True | epoch=03 | val_loss=0.0117 | val_acc=1.000
position=True | epoch=06 | val_loss=0.0012 | val_acc=1.000
position=True | epoch=09 | val_loss=0.0004 | val_acc=1.000
position=True | epoch=12 | val_loss=0.0003 | val_acc=1.000
```

比较结果：

```python
print(
    "无位置编码最终准确率:",
    history_without_pos[
        "val_accuracy"
    ][-1]
)

print(
    "有位置编码最终准确率:",
    history_with_pos[
        "val_accuracy"
    ][-1]
)
```

```text
无位置编码最终准确率: 0.501
有位置编码最终准确率: 1.0
```

画出验证准确率：

```python
plt.figure(figsize=(8, 4))

plt.plot(
    history_without_pos["val_accuracy"],
    label="without position"
)

plt.plot(
    history_with_pos["val_accuracy"],
    label="with position"
)

plt.axhline(
    0.5,
    color="gray",
    linestyle="--",
    label="random guess"
)

plt.xlabel("epoch")
plt.ylabel("validation accuracy")
plt.title("Effect of Positional Embeddings")
plt.grid(alpha=0.3)
plt.legend()
plt.show()
```

![Notebook 输出图表](课程配图/第38课_单元18_输出1.png)

```text
<Figure size 800x400 with 1 Axes>
```

预期观察：
- 无位置编码的模型通常接近随机猜测；
- 加入位置编码后，模型可以逐渐学会A和B的相对顺序；
- 两个模型结构基本相同，主要区别是位置信息。

# 5. 今日复盘与知识关联｜5分钟
今天需要掌握的主线：
$$
X
\rightarrow
Q,K,V
\rightarrow
\frac{QK^\top}{\sqrt{d_k}}
\rightarrow
\operatorname{Softmax}
\rightarrow
\text{加权汇总 }V
$$
重点结论：
- 自注意力让每个位置直接收集其他位置的信息；
- Query表示“寻找什么”，Key表示“提供什么索引”，Value表示“传递什么内容”；
- 注意力分数矩阵形状通常为$[L,L]$；
- Transformer可以并行处理序列，不必像RNN一样逐步递归；
- 自注意力本身不能可靠表示元素顺序；
- 内容嵌入与位置嵌入相加后，模型才能利用位置信息；
- 对照实验比单独观察一个模型更能说明位置编码的作用。
