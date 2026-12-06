# 自主网络：适应机制与背景波动的联合检验

完整保留四组记录及四折后，最终TRAIN所选网络的群体曲线误差为 **8.285 Hz/单元**，本次工作前为 **9.880**，改善16.1%。相对刚完成的“固定噪声＋适应”轮次9.956，改善16.8%。下面同时报告变异性及其他误差，不把单一曲线指标当作整个系统已经恢复。

## 做了两步什么改动

第一步把输入资源衰减／抑制驱动募集，与模型自己放电触发的适应电流结合。固定25 pA版本的曲线误差降至8.242，但Fano分布误差升至1.349，说明放电过于规则；按完整合格规则选择后，整体曲线反而为9.956。[第一轮完整结果](/Users/qinliu/PycharmProjects/HaiLab_research/simulation_network/mechanistic_combined_report_zh.md)

第二步另设两个固定候选，只把25 pA版本的背景OU电流标准差乘2或4。每个新版本在自己的噪声条件下重新求基线、固定基线后拟合视觉幅度；预算仍为11个基线点和21个视觉点，每点两图各576试次。初值仍取更早closure实验的同一个TRAIN募集初值，没有让新候选接着已优化结果多训练一轮。原四个版本直接复用冻结结果，与新增两版本一起按原TRAIN平均率及Fano限制选择。

网络仍是纯自主电导LIF模拟。仅接受已知刺激时序及生成的背景噪声，膜电位越阈产生spike；没有输入真实早期spike、真实逐试次隐状态或经验PSTH。参数由训练统计校准，因此这不是完全无数据标定的网络；它与观察真实前100 ms再预测后续spike的模型不同。四组CIP/V3A读出数量仍为9/6、10/13、8/13、7/10，未隐藏任何模型I细胞。

[第二轮执行前协议](/Users/qinliu/PycharmProjects/HaiLab_research/simulation_network/mechanistic_noise_protocol_zh.md) · [继承的物理机制及文献](/Users/qinliu/PycharmProjects/HaiLab_research/simulation_network/mechanistic_combined_literature_zh.md)

## 与真实数据的完整比较

黑线是真实；灰线为固定噪声轮次所选；橙线为25 pA适应、原噪声固定版本；绿线为六版本中的TRAIN所选。显示四折、两张图平均10 ms曲线，评分先逐图计算再平均。

![自主网络与真实记录](/Users/qinliu/PycharmProjects/HaiLab_research/results/simulation_network/mechanistic_lif_noise/heldout_noise_brief.png)

| 指标，越低越好 | 本次工作前 | 仅加适应后所选 | 加噪声候选后所选 | 相对工作前 |
|---|---:|---:|---:|---|
| PSTH RMSE，Hz/单元 | 9.880 | 9.956 | 8.285 | 改善16.1% |
| Fano分布W1 | 0.893 | 1.003 | 0.876 | 改善1.9% |
| ISI CDF误差，百分点 | 16.121 | 16.086 | 16.408 | 变差1.8% |
| 协方差归一化误差 | 0.890 | 1.104 | 0.984 | 变差10.6% |
| 单元平均率分布W1，Hz | 5.413 | 7.428 | 6.480 | 变差19.7% |
| 基线误差，Hz/单元 | 1.387 | 1.298 | 1.061 | 改善23.5% |
| 启动峰误差，Hz/单元 | 30.533 | 25.628 | 18.887 | 改善38.1% |
| 晚期减基线误差，Hz/单元 | 2.572 | 2.662 | 1.719 | 改善33.2% |
| 中段减基线误差，Hz/单元 | 3.986 | 3.452 | 2.654 | 改善33.4% |

PSTH评分覆盖0–500 ms。峰为50–150 ms最大10 ms率；晚期为200–500 ms减−250–0 ms基线，中段为100–200 ms减基线。真实／模拟细胞不按任意索引匹配，Fano比较区域内单元分布。真实TRAIN平均曲线对真实留出平均曲线的差异约1.984 Hz/单元，仍明显更小；它只是重复性参考，不能当作严格噪声下限或准确率分母。

| 记录对 | 工作前RMSE | 仅加适应所选 | 最终所选 | 相对工作前 |
|---|---:|---:|---:|---|
| CIP_1/V3A_3 | 11.420 | 10.808 | 9.963 | 改善12.8% |
| CIP_2/V3A_2 | 14.686 | 13.194 | 13.194 | 改善10.2% |
| CIP_3/V3A_1 | 9.405 | 11.921 | 6.239 | 改善33.7% |
| CIP_4/V3A_4 | 4.008 | 3.899 | 3.744 | 改善6.6% |

| 全部固定候选 | PSTH RMSE | Fano W1 | ISI误差，百分点 | TRAIN率合格；候选合格 |
|---|---:|---:|---:|---|
| 矩形E/I | 11.554 | 0.922 | 15.05 | 16/16；16/16 |
| 募集，无适应 | 9.693 | 0.906 | 16.46 | 16/16；12/16 |
| 募集＋10 pA适应 | 8.812 | 1.001 | 17.66 | 16/16；8/16 |
| 25 pA适应，原噪声 | 8.242 | 1.349 | 18.43 | 16/16；5/16 |
| 25 pA适应，噪声×2 | 8.336 | 0.922 | 16.98 | 16/16；8/16 |
| 25 pA适应，噪声×4 | 8.593 | 1.206 | 14.30 | 16/16；12/16 |
| TRAIN所选 | 8.285 | 0.876 | 16.41 | 所选合格16/16 |

最终选择：矩形E/I 0例、募集，无适应 0例、募集＋10 pA适应 0例、25 pA适应，原噪声 5例、25 pA适应，噪声×2 2例、25 pA适应，噪声×4 9例。32个新增候选中0个未通过四率限制，12个未通过Fano限制；失败可重叠，全部保留。没有按外层表现改选，更大噪声也未被自动当作更好的版本。

![曲线误差与变异性误差](/Users/qinliu/PycharmProjects/HaiLab_research/results/simulation_network/mechanistic_lif_noise/heldout_noise_errors.png)

## 剩余差距指向哪些假设

第一组CIP晚期相对基线：真实-4.361 Hz，最终所选+2.004 Hz。第二组V3A中段相对基线：真实-4.876 Hz，模型+0.785 Hz。曲线改善不等于这些下冲已经复现。

事后只读误差分解发现，最终模型有56.6%的总平方误差集中在40–50 ms这个10 ms时段，位于模型固定50 ms视觉输入到达之前。这是误差贡献，不是保证能减少的比例；固定感觉输入时延是下一项需要独立检验的假设。本轮没有按这些结果调整时延。峰中心误差低于10 ms的平均值也不代表亚毫秒预测精度。

早期50–100 ms放电与后续窗口的群体计数残差相关如下，分别去除条件／导出组效应，未参与选择：

| 相关 | 真实 | 最终所选 |
|---|---:|---:|
| CIP：早期→100–200 ms | +0.147 | +0.171 |
| CIP：早期→200–500 ms | +0.095 | +0.032 |
| V3A：早期→100–200 ms | +0.179 | +0.148 |
| V3A：早期→200–500 ms | +0.117 | -0.003 |

这种相关还受背景状态及循环连接影响，不能单凭符号鉴定内源适应。跨区残差相关r仍为模型0.029、真实0.114；本轮只比较局部回路，跨区耦合尚未因此解释。

## 同一试次内的多次刺激

沿用空白／首个100 ms脉冲／两次100 ms脉冲间隔50、150、300 ms／连续200 ms的反事实设计，每图24试次。保留原192次模拟，只新增两个噪声版本的96次模拟，共六版本288次实现；资源和适应状态跨刺激延续，不再拟合。以下是所有区域／图的平均第二增量除以平均首作用：

| 25 pA适应版本 | 50 ms间隔 | 150 ms | 300 ms |
|---|---:|---:|---:|
| 25 pA适应，原噪声 | 0.664 | 0.799 | 0.889 |
| 25 pA适应，噪声×2 | 0.633 | 0.784 | 0.904 |
| 25 pA适应，噪声×4 | 0.573 | 0.747 | 0.880 |

第二增量为双脉冲减仅首脉冲在第二窗口的计数，首作用为首脉冲减空白。所有带符号响应及失败标记保留，非正首作用的个体比值仍为未定义。旧四版本的历史选择标记保持原样，另列当前六候选选择背景，不混淆两个选择池。

![配对刺激预测](/Users/qinliu/PycharmProjects/HaiLab_research/results/mechanistic_noise_pulses/paired_noise_effects.png)

目前没有匹配的真实多脉冲记录，这些仍是可检验的机制预测，不能声称更多刺激已使模拟更接近真实。

## 可信度与边界

沿用139项已通过的物理／校准测试，新增3项噪声参数契约测试通过。独立审计核对16案例、96候选、原四版本逐数组／事件保持不变，以及新增32个拟合的352个基线点、672个视觉点和64个外层模拟。真实MAT计数、权重、分组及全部新spike计数、w状态、噪声缩放与参数选择均另行重建检查；配对新增96次和原192次的合并来源亦通过验证。

这些折已经被多轮探索，图也在折间复用，不等于新增独立生物重复。噪声敏感性候选是在看到上一轮TRAIN变异性不足后才固定的。较好的输出相容性不能唯一恢复真实连接、细胞类别或噪声来源；这轮检验的是适应与背景波动的联合模型。

[主清单](/Users/qinliu/PycharmProjects/HaiLab_research/results/simulation_network/mechanistic_lif_noise/manifest.json) · [全部指标](/Users/qinliu/PycharmProjects/HaiLab_research/results/simulation_network/mechanistic_lif_noise/outer_metrics.csv) · [独立主审计](/Users/qinliu/PycharmProjects/HaiLab_research/results/mechanistic_noise_audit/final_audit.json) · [原始MAT核对](/Users/qinliu/PycharmProjects/HaiLab_research/results/simulation_network/mechanistic_lif_noise/raw_data_audit.json) · [时间误差分解](/Users/qinliu/PycharmProjects/HaiLab_research/results/simulation_network/mechanistic_lif_noise/timing_error_summary.csv) · [配对原始验证](/Users/qinliu/PycharmProjects/HaiLab_research/results/mechanistic_noise_pulses/raw_validation.json)

[模拟与校准实现](/Users/qinliu/PycharmProjects/HaiLab_research/analysis/mechanistic_lif_noise.py) · [报告生成实现](/Users/qinliu/PycharmProjects/HaiLab_research/analysis/mechanistic_noise_report.py)
