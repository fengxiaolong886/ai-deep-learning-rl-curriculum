# 机器学习基础｜第11课 K 近邻与距离尺度

> 教材重建版。按现存课程的教学结构编写，原始课名及正文未能核实。

**建议用时 55 分钟** · Python 3，依赖 scikit-learn。

理解邻居投票，将特征标准化放进预测流水线。

## 1. 前课回忆与易错点 · 5 分钟

上一课练习了**混淆矩阵与分类阈值**。阈值是可调参数的一部分。确认成本假设和验证集之后再锁定阈值。 先复述其中一项假设，再预测这项假设在今天的实验中是否仍然成立。

**本课要留意**　标准化提供一种简单的相对尺度；特征应按实际相似度加权时，仍要结合验证数据检验。

## 2. 核心概念与直观解释 · 15 分钟

K 近邻把与查询点最相似的若干已标注样本作为参考。欧氏距离 $d(x,x')=\sqrt{\sum_j(x_j-x'_j)^2}$ 会受到每列单位的影响。如果温差按个位计而频差按千位计，距离可能几乎只看频差。

小 $k$ 容易被单个噪声点影响，较大 $k$ 更平滑，也可能丢失边界细节。选择时需保持同样的特征处理和验证划分。

## 3. 思考题 · 5 分钟

1. K 近邻主要保存什么？
2. 为何换单位会改变邻居？
3. 怎样选择 k？

## 4. 主实验与可选扩展 · 25 分钟

以下使用人工模拟数据或手工构造的数值。在 Python 或 Jupyter 中运行时，可以把参考实现完整复制到同一个代码单元。

**TODO**　TODO 1：用两个训练点预测同一个查询。TODO 2：给第二个模型加标准化，核对两个模型分别预测 1 和 0。

**可选扩展**　把查询第一列改为 0.8，再解释原始距离和标准化距离下最近邻是否一致。

## 5. 复盘与知识关联 · 5 分钟

用一句话解释第一道思考题，再根据第三题写下实验结论的适用条件。下一课学习[决策树与特征划分](<AI深度学习与强化学习循序训练_第12课_决策树与特征划分.md>)。

---

## 参考答案与完整实现

1. 标注样本，有时也保存用于加快搜索的数据结构。
2. 它改变该列在欧氏距离中的贡献。
3. 用训练集内交叉验证或独立验证，同折内只用训练数据拟合缩放。

```python
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

X, y = [[0, 0], [1, 1000]], [0, 1]
q = [[.1, 550]]
raw = KNeighborsClassifier(n_neighbors=1).fit(X, y)
scaled = make_pipeline(StandardScaler(), KNeighborsClassifier(n_neighbors=1)).fit(X, y)
predictions = [raw.predict(q)[0], scaled.predict(q)[0]]
assert predictions == [1, 0]
print(predictions)
```
