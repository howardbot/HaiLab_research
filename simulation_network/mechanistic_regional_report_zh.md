# 自主网络：CIP与V3A分别选择输入动力学

四组／四折区域模型的群体曲线误差为 **6.517 Hz/单元**，原全局输入主选择为 **6.590**，改善1.1%。宽启动峰时间MAE为 **4.219 ms**，对照为 **5.781 ms**。这些结果来自完整网络实际运行，而非事后拼接实际spike输出。

## 为什么检验区域差异

此前两区共用同一种指令到达／上升规则。单独改变上升过程后曲线误差由6.926降至6.590，继续配对提前输入没有额外改善。联合检验已完整结束并冻结。[联合检验完整报告](/Users/qinliu/PycharmProjects/HaiLab_research/simulation_network/mechanistic_phase_rise_report_zh.md)

本轮让CIP和V3A分别从已有五个物理来源中选择：step、rise5、rise10、advance5_rise5、advance10_rise10。每个来源的电流幅度已用相同预算校准，本轮不再拟合幅度。每区选定自己的输入到达、r上升时间常数、背景电流和E/I视觉幅度，组装六电流与双区域输入状态，然后实际模拟整个电导LIF网络。噪声、连接、合成E/I身份、膜参数、不应期、读出和随机数矩阵／抽样顺序保持相同。

TRAIN选择要求来源原全局基础合格、本区平均率闭合、Fano有限，本区Fano W1和峰时间不超出原主选择同区的预设相对限度，再按本区两图TRAIN曲线RMSE平均选择。细TRAIN曲线已用于选择，不作为神经驱动或spike模板。逐区域选择最小化区域误差之和，不保证原全局两区平方根指标或外层误差最优。某区无合格来源时会显式退回原全局来源并标记；本轮0个区域触发回退。

模型类别从五个全局输入扩展为25个可能区域组合，增加了选择自由度；不能将改进完全归因于更精确的真实生物机制。四组CIP/V3A读出仍为9/6、10/13、8/13、7/10，全部模型细胞参与读出。

[执行前协议与区域限制定义](/Users/qinliu/PycharmProjects/HaiLab_research/simulation_network/mechanistic_regional_protocol_zh.md)

## 完整留出对比

黑线是真实，灰线是原共用输入模型，绿线是区域输入模型。曲线为四折／两图平均的10 ms率，误差先逐图计算再平均。

![区域输入模型与真实数据](/Users/qinliu/PycharmProjects/HaiLab_research/results/simulation_network/mechanistic_lif_regional/heldout_regional_brief.png)

| 指标，越低越好 | 原全局输入 | 区域输入模型 | 变化 |
|---|---:|---:|---|
| PSTH RMSE，Hz/单元 | 6.590 | 6.517 | 改善1.1% |
| Fano分布W1 | 0.892 | 0.894 | 变差0.2% |
| ISI CDF误差，百分点 | 16.436 | 16.432 | 改善0.0% |
| 协方差归一化误差 | 0.980 | 0.981 | 变差0.0% |
| 单元平均率分布W1，Hz | 7.061 | 7.058 | 改善0.1% |
| 宽启动峰高度误差，Hz/单元 | 18.283 | 18.356 | 变差0.4% |
| 宽启动峰时间MAE，ms | 5.781 | 4.219 | 绝对变化-1.562 ms |
| 基线误差，Hz/单元 | 1.061 | 1.061 | 持平 |
| 中段减基线误差，Hz/单元 | 2.682 | 2.718 | 变差1.3% |
| 晚期减基线误差，Hz/单元 | 1.764 | 1.783 | 变差1.0% |

宽启动峰搜索窗为30–100 ms，10 ms峰箱中心，数值平峰容差1e−10 Hz取最早箱。平均时间差低于10 ms不代表亚毫秒精度，也不是逐个真实spike预测准确率。单元分布比较不按任意真实／模拟细胞索引配对。

| 记录对 | 原模型RMSE | 区域模型RMSE | 变化 |
|---|---:|---:|---|
| CIP_1/V3A_3 | 8.941 | 8.926 | 改善0.2% |
| CIP_2/V3A_2 | 8.592 | 8.324 | 改善3.1% |
| CIP_3/V3A_1 | 6.058 | 6.058 | 持平 |
| CIP_4/V3A_4 | 2.770 | 2.760 | 改善0.4% |

![区域模型的曲线及峰时间误差](/Users/qinliu/PycharmProjects/HaiLab_research/results/simulation_network/mechanistic_lif_regional/heldout_regional_errors.png)

## 每个区域选了什么

16例中9例两区选择不同来源。下表为来源名称及“输入到达／上升时间常数”；它们相对导出118事件定义，不是测得的神经传导时间。

| 记录对／折 | CIP输入 | V3A输入 |
|---|---|---|
| CIP_1/V3A_3／折0 | rise5：40/5 ms | rise5：40/5 ms |
| CIP_1/V3A_3／折1 | rise5：35/5 ms | step：35/0 ms |
| CIP_1/V3A_3／折2 | rise10：35/10 ms | rise5：35/5 ms |
| CIP_1/V3A_3／折3 | rise5：40/5 ms | rise5：40/5 ms |
| CIP_2/V3A_2／折0 | step：40/0 ms | rise5：40/5 ms |
| CIP_2/V3A_2／折1 | step：40/0 ms | rise5：40/5 ms |
| CIP_2/V3A_2／折2 | step：40/0 ms | rise5：40/5 ms |
| CIP_2/V3A_2／折3 | step：40/0 ms | rise5：40/5 ms |
| CIP_3/V3A_1／折0 | rise5：45/5 ms | rise5：45/5 ms |
| CIP_3/V3A_1／折1 | rise5：45/5 ms | rise5：45/5 ms |
| CIP_3/V3A_1／折2 | rise5：45/5 ms | rise5：45/5 ms |
| CIP_3/V3A_1／折3 | rise5：45/5 ms | rise5：45/5 ms |
| CIP_4/V3A_4／折0 | step：35/0 ms | rise5：35/5 ms |
| CIP_4/V3A_4／折1 | step：35/0 ms | rise5：35/5 ms |
| CIP_4/V3A_4／折2 | rise5：35/5 ms | rise5：35/5 ms |
| CIP_4/V3A_4／折3 | advance5_rise5：40/5 ms | step：45/0 ms |

第一组CIP晚期相对基线：真实-4.361 Hz，区域模型+1.991 Hz；第二组V3A中段相对基线：真实-4.876 Hz，模型+0.727 Hz。这两处真实反应低于基线，模型仍高于基线，方向尚未复现。整体宽峰高度误差也未改善，因此本轮主要收益是峰时序，尚未解决启动峰高度和峰后抑制。

跨区残差r为模型0.028、真实0.114。区域输入的选择不能识别或调出真实跨区耦合。真实TRAIN与真实留出平均曲线约1.984 Hz/单元的差异只作重复性参考，不是严格噪声下限或相似度百分比。

## 生成性与核对

每例实际运行两张TRAIN图各576试次、两张外层图各192试次，共64个区域网络实现。输出由膜电位阈值生成，r/q/h按区域输入积分，w仅由生成spike累积。当前local_only有效跨区权重为零，故新模拟每区应与所选来源在相同随机流下精确复现；这只是特殊局部模型的正确性合同。

生产TRAIN计数逐区域对照缓存来源；生产外层另外逐项对照完整burn-in事件、阈前电压、膜／电导／w及视觉电流轨迹。父代TRAIN未保存全事件，因此不声称生产TRAIN全事件比较，另用纯模拟夹具验证完整逐事件分解。故意加入有效跨区连接时，精确分解合同必须拒绝；这不证明真实脑区独立。

## 多脉冲预测

固定fold0四组区域模型／原两图／每图24试次，用六种指令模拟48次：空白、仅首100 ms、双100 ms间隔50/150/300 ms、连续200 ms。两区按各自输入到达定义响应窗，r/q/h/w跨OFF和间隔演化。每区事件／状态对照其已冻结来源的同种子反事实。

| 区域模型第二增量／首作用，汇总比值 | 50 ms间隔 | 150 ms | 300 ms |
|---|---:|---:|---:|
| CIP | 0.664 | 0.813 | 0.907 |
| V3A | 0.589 | 0.756 | 0.900 |

![区域网络的脉冲间恢复预测](/Users/qinliu/PycharmProjects/HaiLab_research/results/mechanistic_regional_pulses/regional_pulse_recovery.png)

首作用=首脉冲减空白，第二增量=双脉冲减仅首脉冲在第二窗口计数。全部有符号效果保留，非正首作用时个体比值未定义。相同指令不保证不同输入状态的实际电荷相同，积分另行保存。尚无匹配的真实多脉冲记录，这些仍是模型预测。

## 完整性与边界

区域参数组装、生成引擎、实际有效跨区权重限制、同源／异源区域逐事件复现、TRAIN选择契约测试通过。独立审计重建区域选择与所有物理模拟计数、输入r/q/h、w、source区域事件／轨迹、原始MAT引用、指标和来源指纹。旧全局输出与文件保持冻结。

这是一种更灵活的区域输入异质性模型，所有外层折已多轮探索，不是独立生物学确认。若更接近，只能说明区域输入差异在当前local_only模型中足以解释某些统计；不能证明真实脑区不相连，也不能唯一恢复连接、受体或系统结构。

[主清单](/Users/qinliu/PycharmProjects/HaiLab_research/results/simulation_network/mechanistic_lif_regional/manifest.json) · [全部外层指标](/Users/qinliu/PycharmProjects/HaiLab_research/results/simulation_network/mechanistic_lif_regional/outer_metrics.csv) · [独立审计](/Users/qinliu/PycharmProjects/HaiLab_research/results/mechanistic_regional_audit/final_audit.json) · [原始MAT核对](/Users/qinliu/PycharmProjects/HaiLab_research/results/simulation_network/mechanistic_lif_regional/raw_data_audit.json) · [瞬态／宽峰指标](/Users/qinliu/PycharmProjects/HaiLab_research/results/simulation_network/mechanistic_lif_regional/independent_validation_summary.csv) · [配对审计](/Users/qinliu/PycharmProjects/HaiLab_research/results/mechanistic_regional_pulses/raw_validation.json)

[实际生成引擎](/Users/qinliu/PycharmProjects/HaiLab_research/analysis/mechanistic_lif_regional.py) · [报告生成](/Users/qinliu/PycharmProjects/HaiLab_research/analysis/mechanistic_regional_report.py)
