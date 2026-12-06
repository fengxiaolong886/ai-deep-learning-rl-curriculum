# 深度学习基础｜第20课 Dataset DataLoader 与小批量训练

> 教材重建版。按现存课程的教学结构编写，原始课名及正文未能核实。

**建议用时 55 分钟** · Python 3，依赖 PyTorch。

用样本数据集和加载器构造批次，按样本数归约一轮的结果。

## 1. 前课回忆与易错点 · 5 分钟

上一课练习了**多分类 logits 与交叉熵**。批次数据通常形状为样本数乘类别数。选错归一化维度可能让各样本的概率和偏离 1。 先复述其中一项假设，再预测这项假设在今天的实验中是否仍然成立。

**本课要留意**　训练通常可打乱互相独立的样本。验证默认保留所有样本，预测序列任务还要保留时间语义。

## 2. 核心概念与直观解释 · 15 分钟

数据集负责按索引返回一个样本及标签，加载器组织抽样、批次和批内拼接。一个 epoch 通常遍历一次训练集。小批次给出噪声较大的梯度估计，但能控制内存和提高单次向量化运算效率。

10 条数据用批大小 4 会形成 4、4、2 条三个批次。若要汇报每样本平均损失，对每批均值乘实际批大小再求总平均。直接平均三个批次的均值会给末批更高的相对权重。

## 3. 思考题 · 5 分钟

1. 一个样本包括什么？
2. 为什么批次均值的简单平均可能错误？
3. 固定种子应作用在哪里？

## 4. 主实验与可选扩展 · 25 分钟

以下使用人工模拟数据或手工构造的数值。在 Python 或 Jupyter 中运行时，可以把参考实现完整复制到同一个代码单元。

**TODO**　TODO 1：用 TensorDataset 构造批大小为 4 的迭代器。TODO 2：对照全量均值，验证按样本加权的批次均值。

**可选扩展**　打开 drop_last，重新计算样本数和均值，说明为什么评价时一般要保留尾批。

## 5. 复盘与知识关联 · 5 分钟

用一句话解释第一道思考题，再根据第三题写下实验结论的适用条件。下一课学习[神经网络训练循环整合](<AI深度学习与强化学习循序训练_第21课_神经网络训练循环整合.md>)。

---

## 参考答案与完整实现

1. 本例包含一行特征和一个对应目标。
2. 尾批样本更少，简单平均给尾批过高的权重。
3. 作用在数据生成、切分、初始化及加载器的随机抽样等相应随机源上。

```python
import torch
from torch.utils.data import DataLoader, TensorDataset

x = torch.arange(10, dtype=torch.float32).reshape(-1, 1)
dataset = TensorDataset(x, 2 * x.squeeze(1))
loader = DataLoader(dataset, batch_size=4, shuffle=False)
sizes, total = [], 0.
for xb, yb in loader:
    sizes.append(len(xb))
    total += yb.mean().item() * len(xb)
assert sizes == [4, 4, 2]
assert total / sum(sizes) == dataset.tensors[1].mean().item() == 9
print(sizes, total / sum(sizes))
```
