# Spike后双相反馈：首发时间继续改善，快速成簇仍未恢复

本轮完成192次实际自主网络模拟。相对最新首发所选父模型，留出组5..150ms首spike CDF误差由 **10.014降到9.608个百分点**，约降低4.05%；原始试次5ms联合MMD由 **0.06210降到0.05831**，群体PSTH误差由 **6.225降到5.985Hz/观察单元**。9例在预先规定的完整TRAIN筛选后晋级，这9例的留出首发指标和MMD都改善；其余7例保持父模型。

**这不等于恢复了真实的快速成簇。** 刺激前四个25ms窗口的至少双spike概率误差，仅从6.755降到6.690个百分点，改善约0.065个百分点；10ms以内的自发ISI仍远少于真实。平均率也同时更接近记录，不能把首发CDF收益全部归因于新增burst。完整协方差误差和Fano分布距离略差，所有取舍都保留。

## 检验的是哪种自主机制

只在合成观察E单元自己的模拟spike之后，增加8ms快去极化状态与80ms慢补偿状态；下一积分步使用`I_parent+x_fast−x_slow`。固定快跳增b=0/50/100/150pA，慢跳增由离散指数比计算，使一次孤立spike的**无限START采样电流面积**相等。有限窗口可有残余，非线性膜电位、率和网络输出不保证守恒。状态从预热开始、由网络自己的spike驱动，不输入真实spike，不插入额外spike；原2ms不应期继续生效。

四同步配对和观察规模仍是CIP_1/V3A_3的9/6、CIP_2/V3A_2的10/13、CIP_3/V3A_1的8/13、CIP_4/V3A_4的7/10，每组另20隐藏单元。刺激、噪声、条件增益、资源、既有基线异质性、回路权重和延迟全部继承。不同会话不拼接，记录单元之间没有直接跨区边或真实细胞身份配对。

这是对spike后兴奋与慢补偿的简化机制检验，8/80ms与幅度是探索参数；文献提供现象动机，不能据此把这些值称为CIP/V3A实测参数或确定的离子通道机制。[固定协议与核验文献](/Users/qinliu/PycharmProjects/HaiLab_research/simulation_network/mechanistic_burstfeedback_protocol_zh.md) · [实际反馈生成器](/Users/qinliu/PycharmProjects/HaiLab_research/analysis/mechanistic_burstfeedback_model.py)

## 两阶段TRAIN筛选在留出运行前完成

每例四候选先在固定两个内部TRAIN组、两张图各192试次评价，其他四组提供已冻结条件系数与核带宽。主要分数为5、10、…、150ms首spike CDF绝对误差，先算每图／区误差再平均。无spike记为无穷，包含自发活动；这是分布概率误差，不是逐spike毫秒预测误差或准确率。

资格沿用首发轮预定的率、Fano和其他容差：MMD+0.001、跨区r误差+0.02、完整协方差矩阵误差+0.05、峰时间+2.5ms、归一化峰高／峰后误差各+0.04、旧首发量表+0.05个百分点、无spike误差+0.5个百分点。新增要求刺激前四个固定25ms半开窗口（−175、−125、−75、−25ms起点）的至少双spike概率MAE不大于本轮b0对照。所有候选包括OFF参与，合格者最小化首发误差。

仅内部首选实际运行完整六TRAIN组，两图各576试次。非零候选需通过同一资格，且主要首发误差严格下降超过1e−10，才晋级最终OUTER。未晋级就回到b0，保留被拒候选的TRAIN档案，不测试第二候选。完整TRAIN与内部组有重叠，这个预定晋级门是进一步选择，不是独立验证。OUTER从不参与选择。

内部12例选非零、4例OFF；12个非零候选中9例晋级，3例回退。最终为4例b100、5例b150、7例b0。三个被拒b150均改善了首发TRAIN指标，但不能覆盖其他失败：

| 配对／折 | 完整TRAIN拒绝原因 | 最终处理 |
|---|---|---|
| CIP_2/V3A_2／0 | MMD超过预定相对界 | b0，实际生成OUTER |
| CIP_3/V3A_1／0 | 完整协方差误差超过界 | b0，实际生成OUTER |
| CIP_4/V3A_4／2 | 完整协方差误差超过界 | b0，实际生成OUTER |

最终TRAIN全部16例符合**相对本轮父代**的资格；父代包含以前报告的超限案例，这不代表此前所有目标都已满足。被拒的临时候选TRAIN与有效最终TRAIN明确分开，回退时后者读取冻结父档案，没有把被拒模型的训练结果错误归到b0。

## 留出组主要结果

| 指标，16例×两张OUTER图平均 | 最新首发父模型 | 本轮最终模型 |
|---|---:|---:|
| 5..150ms首发CDF误差，百分点 | 10.0140 | 9.6081 |
| 旧八阈值首发CDF误差，百分点 | 8.7196 | 8.4208 |
| 5..500ms首发CDF误差，百分点 | 6.4833 | 6.3459 |
| 25ms后未首发子群的条件CDF误差，百分点 | 11.6342 | 11.4111 |
| 无spike概率误差，百分点 | 2.9805 | 2.9735 |
| 刺激前四窗至少双spike概率MAE，百分点 | 6.7547 | 6.6901 |
| [0,25ms)至少双spike概率MAE，百分点 | 6.6412 | 6.5556 |
| 5ms原始试次联合MMD | 0.062101 | 0.058306 |
| 群体PSTH RMSE，Hz/观察单元 | 6.2248 | 5.9848 |
| 归一化早峰高度误差 | 0.3453 | 0.3226 |
| 群体峰时间误差，ms，10ms箱 | 3.4375 | 3.4375 |
| 归一化峰后分段误差 | 0.5021 | 0.4497 |
| 完整2×2协方差矩阵误差 | 0.7525 | 0.7617 |
| Fano分布W1 | 0.8670 | 0.8744 |
| 既有POST ISI CDF误差，百分点 | 16.0032 | 15.5864 |

9个晋级案例的主要首发误差与MMD全部改善，7例OFF不变；至少双spike概率MAE在8个晋级案例改善，CIP_3/V3A_1折2略差。局部结果不是每个统计量均改善，也不能将重复图和重叠折作为独立动物推断。

25ms首发CDF仍偏高：CIP模拟减真实从 **+10.664降到+9.440个百分点**，V3A从 **+14.054降到+13.036个百分点**。可见早期差距减小，但仍很明显。首发包含刺激前已建立的状态和自发活动，不等于视觉诱发响应起始潜伏期。

![首发CDF及有符号差异](/Users/qinliu/PycharmProjects/HaiLab_research/results/mechanistic_burstfeedback_diagnostics/burstfeedback_first_cdf.png)

## 更接近的部分与仍然缺失的快速spike

留出组刺激前四窗的原始计数剖面如下；每个25ms窗为半开区间，先算案例／图／区域概率后平均。

| 区域／短窗统计 | 真实 | 父模型 | 本轮 |
|---|---:|---:|---:|
| CIP至少1个spike | 29.918% | 41.528% | 40.372% |
| V3A至少1个spike | 26.056% | 39.429% | 38.376% |
| CIP至少2个spike | 9.316% | 2.135% | 2.218% |
| V3A至少2个spike | 8.804% | 2.585% | 2.631% |
| CIP平均spike数 | 0.4344 | 0.4383 | 0.4276 |
| V3A平均spike数 | 0.4047 | 0.4205 | 0.4104 |

平均率同步向记录靠近：留出CIP基线17.502→17.058Hz，真实17.188；V3A16.777→16.405Hz，真实16.351。刺激后也从CIP25.177→24.617Hz、V3A21.046→20.604Hz，分别更接近真实24.378、20.158Hz。更多静默／较长间隔和率修正可能共同影响首发CDF；仅凭本轮比较不能分离各因素的因果贡献。

![短窗至少一次、至少两次与平均计数](/Users/qinliu/PycharmProjects/HaiLab_research/results/mechanistic_burstfeedback_diagnostics/burstfeedback_short_windows.png)

独立从同单元、同试次原始事件重建ISI，排除跨窗口的间隔后，快速成簇不足更加清楚：

| 留出刺激前ISI比例 | 真实 | 父模型 | 本轮 |
|---|---:|---:|---:|
| CIP <5ms | 18.470% | 0 | 0 |
| V3A <5ms | 22.294% | 0 | 0 |
| CIP <10ms | 33.969% | 1.362% | 1.362% |
| V3A <10ms | 38.591% | 1.077% | 1.077% |
| CIP <20ms | 50.044% | 10.756% | 11.859% |
| V3A <20ms | 53.338% | 13.136% | 14.255% |

POST 0..500ms的<10ms比例有所增加：CIP5.053→5.807%，真实33.388%；V3A2.084→2.201%，真实33.419%。这仍远不足以称为恢复真实burst。固定2ms不应期还使模型的<2ms间隔必为零，而真实记录存在这部分间隔；本轮没有更改不应期，故不能跨越这个模型限制，也不凭此判断记录中每个短间隔的细胞类型或来源。

![同单元同试次的短ISI分布](/Users/qinliu/PycharmProjects/HaiLab_research/results/mechanistic_burstfeedback_diagnostics/burstfeedback_isi.png)

所有四个固定候选的**内部TRAIN**剂量趋势仍保存，包含不合格候选。b0→50→100→150时，主要首发误差平均9.427→9.150→8.915→8.711个百分点；刺激前至少双spike概率约2.299→2.369→2.437→2.533%，<10ms ISI约1.247→1.388→1.528→1.709%。趋势说明反馈确实改变网络时间行为，但短时聚集变化很小，不能用该曲线绕过资格或按OUTER再调网格。

![全部内部候选的剂量结果](/Users/qinliu/PycharmProjects/HaiLab_research/results/mechanistic_burstfeedback_diagnostics/burstfeedback_inner_dose.png)

## 可复核的生成事实与结论边界

本轮16例×(4候选×2内部图+2临时完整TRAIN图+2最终OUTER图)=192次实际运行；64内部、16临时TRAIN、16最终OUTER原始档案全部保留。4例初始OFF的8个TRAIN实现和7例最终OFF的14个OUTER实现，共22个完整实现与父代精确重放。192是总运行数，恢复运行后的manifest分段计时不代表整个任务总耗时。

独立后分析PASS：64个OUTER原始图实现、12,800个首发CDF概率及448个首发／短窗误差标量重建，主表最大差4.44e−16；保存的首spike、短窗计数与概率剖面一致。有效最终TRAIN的来源、临时被拒档案、所有内部剂量与原始ISI分别保存，没有额外网络运行或OUTER选择。

这是反复使用同一只动物、四组稀疏记录的条件式机制探索。两阶段TRAIN筛选降低本轮可见的附带退化，却不是独立生物学验证。本轮更好的首发CDF和整体分布、很小的双spike增益、仍严重缺失的快速ISI、略差的协方差／Fano应同时报告。相似结果支持候选机制与部分记录相容，不能唯一揭示真实脑结构或确认具体burst机制。

[主运行清单](/Users/qinliu/PycharmProjects/HaiLab_research/results/simulation_network/mechanistic_burstfeedback/manifest.json) · [内部全部候选](/Users/qinliu/PycharmProjects/HaiLab_research/results/simulation_network/mechanistic_burstfeedback/inner_candidates.csv) · [临时完整TRAIN结果](/Users/qinliu/PycharmProjects/HaiLab_research/results/simulation_network/mechanistic_burstfeedback/provisional_training.csv) · [最终选择和晋级](/Users/qinliu/PycharmProjects/HaiLab_research/results/simulation_network/mechanistic_burstfeedback/selection.csv) · [网络物理／资格／晋级独立审计PASS](/Users/qinliu/PycharmProjects/HaiLab_research/results/mechanistic_burstfeedback_audit/final_audit.json) · [原始后分析清单](/Users/qinliu/PycharmProjects/HaiLab_research/results/mechanistic_burstfeedback_diagnostics/manifest.json) · [独立原始事件核对PASS](/Users/qinliu/PycharmProjects/HaiLab_research/results/mechanistic_burstfeedback_diagnostics/raw_validation.json) · [完整短ISI剖面](/Users/qinliu/PycharmProjects/HaiLab_research/results/mechanistic_burstfeedback_diagnostics/isi_profiles.csv)
