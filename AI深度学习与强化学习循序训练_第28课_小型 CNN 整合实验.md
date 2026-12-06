# 深度学习基础｜第28课 小型 CNN 整合实验

> 教材重建版。按现存课程的教学结构编写，原始课名及正文未能核实。

**建议用时 55 分钟** · Python 3，依赖 PyTorch。

训练一个识别基本视觉方向的卷积网络，对比方向特征与简单基线。

## 1. 前课回忆与易错点 · 5 分钟

上一课练习了**卷积窗口与特征图**。PyTorch 一维卷积的输入按批次、通道、长度排列。不要把传感器通道与滑动的时间轴交换。 先复述其中一项假设，再预测这项假设在今天的实验中是否仍然成立。

**本课要留意**　同分布模拟数据的测试分数描述这个受控实验。更强噪声、边缘位置和真实图像需要另设评估。

## 2. 核心概念与直观解释 · 15 分钟

给灰度图添加噪声，再随机放一条竖线或横线，标签由方向决定。共享卷积核可在不同位置寻找方向局部模式。卷积后先非线性激活，再对空间维做全局平均，可将“出现在哪里”转为“是否常出现”。

图像张量是批次、通道、高度、宽度。最后的线性层把各特征图均值变成类别 logits，用交叉熵训练。保留样本要与训练随机生成过程隔离，且始终使用同一评估协议。

## 3. 思考题 · 5 分钟

1. 全局平均池化压缩了哪些轴？
2. 为何最后一层输出两个数字？
3. 如果验证中预处理拟合了测试图片会怎样？

## 4. 主实验与可选扩展 · 25 分钟

以下使用人工模拟数据或手工构造的数值。在 Python 或 Jupyter 中运行时，可以把参考实现完整复制到同一个代码单元。

**TODO**　TODO 1：将模拟图按 288、96、96 切为训练、验证、测试。TODO 2：训练带全局池化的 CNN，对照多数类基线。练习时先看验证结果，确定实验完成后再执行测试代码。

**可选扩展**　测试时逐渐增强噪声，或将线条移到最外一行和最外一列，找出最容易混淆的组合。

## 5. 复盘与知识关联 · 5 分钟

用一句话解释第一道思考题，再根据第三题写下实验结论的适用条件。后续可以沿用同一套张量形状与训练检查方法学习更复杂的卷积网络、序列模型和注意力。

---

## 参考答案与完整实现

1. 高度和宽度，保留每个通道的一个数。
2. 每个类别有一个原始得分，交叉熵会结合真实类别索引使用。
3. 测试分布提前参与实验，结果失去独立评价意义。

```python
import torch
from torch import nn

torch.manual_seed(28)
torch.set_num_threads(1)
count = 480
images = .12 * torch.randn(count, 1, 12, 12)
labels = torch.randint(0, 2, (count,))
positions = torch.randint(2, 10, (count,))
for i, (direction, position) in enumerate(zip(labels.tolist(), positions.tolist())):
    if direction == 0:
        images[i, 0, :, position] += 1.
    else:
        images[i, 0, position, :] += 1.

model = nn.Sequential(nn.Conv2d(1, 12, 3, padding=1), nn.ReLU(),
                      nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Linear(12, 2))
optim = torch.optim.Adam(model.parameters(), lr=.03)
loss_fn = nn.CrossEntropyLoss()
for epoch in range(24):
    model.train()
    for batch in torch.randperm(288).split(48):
        optim.zero_grad()
        loss = loss_fn(model(images[batch]), labels[batch])
        loss.backward()
        optim.step()

def accuracy(data):
    model.eval()
    with torch.no_grad():
        pred = model(images[data]).argmax(dim=1)
        return (pred == labels[data]).float().mean().item()

val = slice(288, 384)
test = slice(384, 480)
majority = labels[:288].bincount().argmax()
baseline = (labels[val] == majority).float().mean().item()
val_score = accuracy(val)
assert val_score > baseline and val_score > .9
test_score = accuracy(test)
assert test_score > .9
print("baseline/val/test", baseline, val_score, test_score)
```
