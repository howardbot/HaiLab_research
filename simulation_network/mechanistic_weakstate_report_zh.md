# 较弱自主共享状态：时间分布与跨区依赖共同约束

这一轮确实得到更平衡的模拟结果：相对仅条件调谐模型，原始试次5ms联合MMD由 **0.06535降到0.06330**，两区群体计数的完整2×2协方差矩阵误差由 **0.976降到0.759**。这两个平均指标同时改善。单次spike的时间还没有与真实神经元逐一对应；首次刺激后spike分布的误差仅从 **9.208降到9.172个百分点**，改善很小。

相比上一轮较强共享状态，新的弱状态避免了平均跨区相关明显过高的问题，但分布分数没有上一轮低。因此本轮支持的是“较弱共享状态可以改善某些时间分布和试次依赖”，尚不能说已复原真实spike时间或识别了唯一脑结构。

## 改了什么，哪些仍然固定

本轮完成 **416个实际自主LIF模拟**：16个配对／折案例，各9个内部候选×2张TRAIN图，再加2个最终分支×4个TRAIN／OUTER图实现。最终实际生成的两个分支为 `condition` 与 `weak_selected`；`historical_current`、`historical_previous_selected` 是冻结的上一轮原始事件重新评分，没有计为新增模拟。

四组同步配对分别是CIP_1/V3A_3、CIP_2/V3A_2、CIP_3/V3A_1、CIP_4/V3A_4；观察读出为9/6、10/13、8/13、7/10个单元，每组保留20个隐藏细胞。不同会话没有拼接，没有把记录单元臆定成直接跨区突触对。E/I身份、隐藏细胞、连接及物理参数仍沿用既有建模先验。

父代拓扑、电流、膜和突触动力学、输入时间轮廓以及条件增益模型全部固定；条件γ继承上一轮选择，内部四组拟合系数与最终六组拟合系数分别原样复用。这轮没有再拟合条件系数、背景电流或观察spike前缀。网络仍只接收已知视觉刺激参数、固定物理输入和自己生成的随机状态，spike由膜越阈产生。

新增搜索只改变私有／区域／全局OU噪声的混合比例：`f=0,0.025,0.05,0.1,0.2`；非零f各比较`c=0,0.25`，共有9个候选，时间常数固定0.2s。瞬时每细胞总噪声方差保持不变；时间频谱和网络输出的平均率、相关性仍可能改变。`c=0`时区域波动仍可经冻结跨区通路传播，不等于输出跨区相关必为零。

[计算前固定的协议](/Users/qinliu/PycharmProjects/HaiLab_research/simulation_network/mechanistic_weakstate_protocol_zh.md) · [上一轮四版本结果](/Users/qinliu/PycharmProjects/HaiLab_research/simulation_network/mechanistic_factorial_report_zh.md) · [实际生成引擎](/Users/qinliu/PycharmProjects/HaiLab_research/analysis/mechanistic_lif_factorial.py)

## 怎样选择

每例仍在六个TRAIN导出组中，固定两组作内部比较，其余四组提供核带宽；内部模拟使用预先固定的新seed。每个候选先通过相对OFF的放电率和Fano限制，再同时要求：

- 两张图各自的跨区残差相关绝对误差，再取平均，不大于OFF+1e-10；
- 两张图各自的归一化协方差Frobenius误差，再取平均，不大于OFF+1e-10。

这里的跨区依赖来自0..500ms群体总计数，经条件和导出组调整；不是5ms零时滞残差相关。两项限制独立生效，不能先平均两张图的协方差或带符号误差，靠抵消获得合格。合格者按原始试次核分数SS−2RS最小选择；OFF参与且平局优先，若全不合格仍返回OFF并标记。

16例内部选择没有全不合格回退：12例选择非零状态，4例保留OFF。f=0/0.025/0.05/0.1/0.2的计数为4/2/3/2/5；c=0与0.25分别10与6例。完整六TRAIN结果及OUTER结果只报告，不改选。

最终六TRAIN绝对放电率闭合16/16；完整相对资格15/16。**CIP_3/V3A_1折3保留失败**：最终相关误差0.10456，大于OFF的0.08227，虽然协方差误差改善。没有在看过完整TRAIN或OUTER后调回OFF。

这仍是条件式探索：父代已用过六TRAIN组，冻结的条件γ也曾在同一内部组上选择；新随机seed不产生新的生物学数据，所有外层折以前也探索过。因此不能把内部比较或这些外层数字称为全流程独立验证。

## 与真实spike分布有多接近

所有模型用同一个原始试次评分。0..500ms观察spike按每区1/N单元质量表示，保留每个原始试次，先计算两区联合RBF核再加权；不先平均成组×条件spike测度。96条件等权、组等权，额外重复行在条件×组内按逆重复权重处理；RR和SS只用不同组重复。四个时间尺度的带宽均由真实完整六TRAIN组确定，在打开模拟OUTER事件之前冻结。

主要forecast分数为SS−2RS，共同的RR另加成MMD。负forecast分数合法，MMD也保留符号；它们不是毫秒误差、准确率或噪声下限。不同时间尺度的带宽各自固定，数值不用于跨尺度排序。

| 指标，跨16例和两张OUTER图平均 | 历史current | 仅条件 | 本轮弱状态所选 | 上轮较强状态所选 |
|---|---:|---:|---:|---:|
| 5ms kernel forecast score | -0.52674 | -0.53343 | -0.53548 | -0.53910 |
| 5ms原始试次联合MMD | 0.07205 | 0.06535 | 0.06330 | 0.05968 |
| 10ms群体曲线RMSE，Hz/观察单元 | 6.449 | 6.425 | 6.424 | 6.396 |
| 归一化协方差矩阵误差，完整2×2 | 0.975 | 0.976 | 0.759 | 1.655 |
| 跨区协方差绝对误差，先平均每例两图协方差 | 0.4029 | 0.4051 | 0.4245 | 1.3562 |
| 每图相关绝对误差平均 | 0.1273 | 0.1290 | 0.1255 | 0.2692 |
| 模拟跨区r，真实平均0.1139 | 0.0401 | 0.0337 | 0.0843 | 0.2955 |
| Fano分布W1 | 0.8956 | 0.8954 | 0.8912 | 0.8295 |
| 首次刺激后spike CDF误差，百分点 | 9.219 | 9.208 | 9.172 | 8.934 |
| 无spike概率绝对误差，百分点 | 3.112 | 3.113 | 3.104 | 2.962 |
| 单元平均计数分布W1 | 3.5803 | 3.5825 | 3.5816 | 3.5815 |

本轮相对仅条件模型，5ms MMD降低约3.1%，协方差误差降低约22.3%；这是距离分数的相对变化，不是spike准确率提高。PSTH几乎不变，首次spike分布只改善0.036个百分点。ISI CDF误差由16.408到16.430个百分点，略差。不能把本轮描述为每个指标全面进步。

**完整2×2矩阵误差包含两个区各自的方差项，其22.3%的下降不表示跨区非对角协方差本身改善。** 另一个既有诊断是每例先平均两张图的协方差，再取跨区协方差与真实值的绝对差；这个指标由0.4051升到0.4245，略差。它与先逐图计算归一化矩阵范数再平均的主要协方差诊断定义不同，不能混用。

![四个模型的时间分布、曲线、协方差和相关误差](/Users/qinliu/PycharmProjects/HaiLab_research/results/simulation_network/mechanistic_weakstate/heldout_weakstate_scores.png)

平均r更接近真实，不等于每个案例都更好。相对仅条件模型，16例中MMD **9改善／3变差／4相同**；协方差误差 **11改善／1变差／4相同**；相关绝对误差 **4改善／8变差／4相同**。因此相关误差的平均改善很小且不稳定，不能只用平均模拟r=0.084来宣称已恢复真实依赖。图与折有重叠，不能当成16个独立动物做显著性推断。

![逐案例的取舍和首次spike分布](/Users/qinliu/PycharmProjects/HaiLab_research/results/simulation_network/mechanistic_weakstate/heldout_weakstate_tradeoffs.png)

| 原始试次联合MMD时间尺度 | 历史current | 仅条件 | 本轮弱状态所选 | 上轮较强状态所选 |
|---|---:|---:|---:|---:|
| 2ms | 0.03664 | 0.03332 | 0.03321 | 0.03260 |
| 5ms，预先规定主要尺度 | 0.07205 | 0.06535 | 0.06330 | 0.05968 |
| 10ms | 0.11352 | 0.10212 | 0.09689 | 0.08763 |
| 20ms | 0.16244 | 0.14407 | 0.13382 | 0.11692 |

弱状态相对仅条件在四尺度的平均MMD都下降，但2ms改善尤其小。较强历史版本在各尺度MMD仍更低，代价是明显较差的跨区依赖。MMD不是唯一选择依据。

## 还缺什么

真实和模拟的群体平均峰位置已接近，但峰高度与随后抑制仍有明显差距。固定30..100ms窗口内，本轮CIP真实／模拟平均峰约78.58／63.32Hz，V3A约68.18／47.02Hz；图中CIP_1和部分V3A峰后下降没有被充分重现。弱状态并未解决这些平均响应形状。

本轮宽窗口群体峰时间平均绝对误差约3.13ms，来自10ms箱中心和两图平均；这**不是单个真实spike的预测误差**。首次POST-event spike CDF按观察单元×试次计算，未放电记为无穷，包含自发spike；它也不是视觉诱发响应的起始潜伏期。不同真实和模拟细胞没有已知身份，不能任意逐一匹配。

条件／组调整的单元Fano仍偏低：真实CIP/V3A分别1.526/1.529，本轮约0.815/0.922。弱共享状态改善了群体协方差，却没有充分恢复真实单元的试次波动。结构推断还需要不同连接机制的可区分预测、模拟模型恢复和真正新刺激／新记录确认；相似输出目前只说明候选机制与部分数据相容。

![各组真实与模拟群体平均曲线](/Users/qinliu/PycharmProjects/HaiLab_research/results/simulation_network/mechanistic_weakstate/heldout_weakstate_curves.png)

## 所选水平与审计

| 配对／折 | f | c | 最终TRAIN完整相对资格 |
|---|---:|---:|---|
| CIP_1/V3A_3／0 | 0.2 | 0.25 | 合格 |
| CIP_1/V3A_3／1 | 0.05 | 0.25 | 合格 |
| CIP_1/V3A_3／2 | 0 | 0 | 合格 |
| CIP_1/V3A_3／3 | 0.025 | 0.25 | 合格 |
| CIP_2/V3A_2／0 | 0.2 | 0 | 合格 |
| CIP_2/V3A_2／1 | 0 | 0 | 合格 |
| CIP_2/V3A_2／2 | 0 | 0 | 合格 |
| CIP_2/V3A_2／3 | 0 | 0 | 合格 |
| CIP_3/V3A_1／0 | 0.1 | 0 | 合格 |
| CIP_3/V3A_1／1 | 0.2 | 0 | 合格 |
| CIP_3/V3A_1／2 | 0.2 | 0.25 | 合格 |
| CIP_3/V3A_1／3 | 0.2 | 0.25 | 相关限制失败，原样保留 |
| CIP_4/V3A_4／0 | 0.05 | 0 | 合格 |
| CIP_4/V3A_4／1 | 0.025 | 0 | 合格 |
| CIP_4/V3A_4／2 | 0.05 | 0 | 合格 |
| CIP_4/V3A_4／3 | 0.1 | 0.25 | 合格 |

64个最终条件分支TRAIN／OUTER实现实际运行，并与冻结条件父代的完整观察+隐藏事件及物理／噪声状态逐项精确重放核对。新版本同样保留完整事件、阈前电压、膜／突触／适应及噪声状态，物理独立审计另行核验，不以均值数组代替网络生成事实。

四尺度时间独立审计已通过：128个OUTER原始事件图实现、49,152个条件×尺度分数、16组TRAIN带宽重新计算；独立重建真实MAT和模拟原始事件的首spike、无spike和计数分布。它只复用冻结的精确指数内积原语，不调用主要评分器的权重、距离、带宽或评分内部实现。额外重复行和固定观察读出均保留；没有增加网络运行或按OUTER选模。

[主运行清单](/Users/qinliu/PycharmProjects/HaiLab_research/results/simulation_network/mechanistic_weakstate/manifest.json) · [内部选择](/Users/qinliu/PycharmProjects/HaiLab_research/results/simulation_network/mechanistic_weakstate/selection.csv) · [全部外层指标](/Users/qinliu/PycharmProjects/HaiLab_research/results/simulation_network/mechanistic_weakstate/outer_metrics.csv) · [独立响应诊断](/Users/qinliu/PycharmProjects/HaiLab_research/results/simulation_network/mechanistic_weakstate/validation_manifest.json) · [四尺度时间清单](/Users/qinliu/PycharmProjects/HaiLab_research/results/mechanistic_weakstate_timing/manifest.json) · [时间与首spike独立审计PASS](/Users/qinliu/PycharmProjects/HaiLab_research/results/mechanistic_weakstate_timing/raw_validation.json) · [诊断汇总JSON](/Users/qinliu/PycharmProjects/HaiLab_research/results/simulation_network/mechanistic_weakstate/diagnostic_summary.json)
