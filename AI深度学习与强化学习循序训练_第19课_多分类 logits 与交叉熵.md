# 深度学习基础｜第19课 多分类 logits 与交叉熵

> 教材重建版。按现存课程的教学结构编写，原始课名及正文未能核实。

**建议用时 55 分钟** · Python 3，依赖 PyTorch。

由 logits 计算类别概率，核对多分类交叉熵的输入与预测轴。

## 1. 前课回忆与易错点 · 5 分钟

上一课练习了**激活函数与非线性**。手工构造的网络只用来说明表达能力。对于连续输入，仍要检查超出训练范围后的行为。 先复述其中一项假设，再预测这项假设在今天的实验中是否仍然成立。

**本课要留意**　批次数据通常形状为样本数乘类别数。选错归一化维度可能让各样本的概率和偏离 1。

## 2. 核心概念与直观解释 · 15 分钟

对一条样本，网络输出每个类别的原始得分。Softmax $p_k=\exp(z_k)/\sum_j\exp(z_j)$ 把整行转成概率分布，最大值所在的类别仍与 logits 相同。对全行同时加常数，Softmax 的分子分母会乘以相同因子，结果不变。

单标签交叉熵只读取真实类别的 $-\log p_y$。PyTorch 的稳定接口直接接收未归一化的 logits 和整数类别。显式 Softmax 可用于展示概率。

## 3. 思考题 · 5 分钟

1. 分类预测为什么可直接用 logits 的 argmax？
2. 单标签给出类别 2，该取哪一项？
3. 先做 Softmax 再传给 CrossEntropyLoss 会怎样？

## 4. 主实验与可选扩展 · 25 分钟

以下使用人工模拟数据或手工构造的数值。在 Python 或 Jupyter 中运行时，可以把参考实现完整复制到同一个代码单元。

**TODO**　TODO 1：构造两行三分类得分并按行求概率。TODO 2：从真实类别概率手算平均交叉熵，再和稳定接口比较。

**可选扩展**　给任意一行的得分加 1000，比对两种概率和损失。

## 5. 复盘与知识关联 · 5 分钟

用一句话解释第一道思考题，再根据第三题写下实验结论的适用条件。下一课学习[Dataset DataLoader 与小批量训练](<AI深度学习与强化学习循序训练_第20课_Dataset DataLoader 与小批量训练.md>)。

---

## 参考答案与完整实现

1. 指数和除以正的公共分母不改变行内顺序。
2. 取第三个概率，因为类别索引从 0 开始。
3. 接口会再次按 logits 方式归一化，实际优化的损失发生变化。

```python
import torch
from torch.nn import functional as F

logits = torch.tensor([[3., 1., 0.], [0., 2., 4.]])
labels = torch.tensor([0, 2])
prob = logits.softmax(dim=1)
loss = F.cross_entropy(logits, labels)
torch.testing.assert_close(prob.sum(dim=1), torch.ones(2))
torch.testing.assert_close(loss, -prob[torch.arange(2), labels].log().mean())
assert logits.argmax(dim=1).tolist() == [0, 2]
print(loss.item())
```
