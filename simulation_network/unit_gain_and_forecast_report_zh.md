# CIP–V3A 逐单元波动校准与留出放电预测

四组记录仍按原来规模比较，共 76 个记录单元条目。每组的八个完整导出区块分为四折，每折用六块训练、两块测试。两项分析使用相同折，但回答不同问题。生成模型从模拟历史产生 spikes。预测模型根据真实试次中已经观察到的 spikes，估计下一个 10 ms 时间窗的计数分布。两项分析都沿用已经探索过的记录，结论限于这批数据。

## 逐单元波动校准

从每折已保存的 v3 拟合开始，用六个训练区块的计数估计逐单元离散度。真实与模拟均先在条件 × 区块格内平均重复条目，再去除可加的条件和区块效应。将残差方差除以原始平均 spike 数，得到调整后的 Fano。也报告 v3 使用的条件内 Fano，后者包含区块间变化。

每折在无试次增益波动和 log 标准差为 0.55 的参考设置下各模拟两次，配对使用相同随机种子。以模拟离散度变化估计局部斜率，对每个单元做一次有界、收缩的增益更新。斜率来自全网络增益同时变化，代表有效响应。随后用训练数据做两次均值校正。v4 的结果反映这两项改变的组合。乘性增益用于描述计数变异。[Goris 等，2014](https://www.nature.com/articles/nn.3711)

| 留出误差 | v3 | v4 |
|---|---:|---:|
| 条件与区块调整后的 Fano，平均绝对 log 比值 | 0.399 | 0.234 |
| 仅按条件计算的 Fano，平均绝对 log 比值 | 0.400 | 0.265 |
| 平均 PSTH，RMSE（Hz/单元） | 3.466 | 3.438 |
| 首 spike 分布，平均绝对 CDF 差 | 0.0390 | 0.0375 |
| 跨区残差相关，平均绝对差 | 0.0789 | 0.0868 |
| 跨区残差协方差，平均绝对差（spike 数平方） | 0.327 | 0.323 |

脑区统计对八个脑区记录等权，每折两次模拟分别评分。两种 Fano 误差均在全部 16 个记录对 × 留出折中下降。去除条件与区块效应后，逐单元计数方差的平均绝对误差从 15.17 降到 6.28 spike 数平方，平均计数误差从 0.734 降到 0.707 spikes。调整后 Fano 的改善伴随着计数方差本身更接近真实数据。

跨区相关存在取舍。第三组 CIP_3/V3A_1 的相关误差从 0.088 升到 0.133，协方差误差从 0.365 升到 0.499。表中的协方差总体变化还包括第一、二组的改善。每个外层评价只有两个重复区块，残差统计仍可能包含条件与区块的交互。v4 优先校准单元波动，跨区共同波动的拟合仍有限。[脑区指标](/Users/qinliu/PycharmProjects/HaiLab_research/results/simulation_network/unit_gain/area_metrics.csv) · [配对指标](/Users/qinliu/PycharmProjects/HaiLab_research/results/simulation_network/unit_gain/pair_metrics.csv)

![逐单元离散度与跨区统计的留出对比](/Users/qinliu/PycharmProjects/HaiLab_research/results/simulation_network/unit_gain/heldout_unit_gain.png)

## 真实 spikes 的 10 ms 条件预测

预测覆盖视觉刺激起始后 0–500 ms。每个时间窗的输入包括已知刺激条件、刺激相对时间和同一试次已完成时间窗的放电。依次加入目标单元历史、同区其他单元的平均历史、另一脑区平均历史。各步模型用固定正则化，刺激响应模板、历史的条件期望和尺度均来自训练区块。计数模型的对数得分以 bit/spike 表示，分母为测试数据中的加权 spike 数。预测方法沿用使用刺激和历史作为条件协变量的点过程建模思路。[Truccolo 等，2005](https://pubmed.ncbi.nlm.nih.gov/15356183/)

| 新增输入 | 相对上一步的留出得分增益（bit/spike） |
|---|---:|
| 目标单元自身的历史 | +0.04000 |
| 同区其他单元的历史 | +0.00704 |
| 另一脑区的历史 | +0.00127 |

所有历史项相对仅刺激模型合计增加 0.04831 bit/spike。另一脑区的增益在四组的合计得分均为正，在 16 个组 × 留出折中 14 个为正，第四组中两折为负。上述折共享训练数据，来自同一只动物。这一结果描述另一脑区历史在模型中提供的条件预测信息，可能包含共同输入和刺激响应模板未捕捉的结构。概率校准的变化并不一致，Brier 得分从 0.13247 降到 0.13004，分箱校准误差从 0.00652 升到 0.00672。完整数据按组、脑区和单元保存。[预测汇总](/Users/qinliu/PycharmProjects/HaiLab_research/results/simulation_network/spike_forecast/summary.csv) · [预测图](/Users/qinliu/PycharmProjects/HaiLab_research/results/simulation_network/spike_forecast/heldout_forecast.png)

```bash
OPENBLAS_NUM_THREADS=1 python analysis/simulation_unit_gain.py
OPENBLAS_NUM_THREADS=1 python analysis/simulation_spike_forecast.py
```
