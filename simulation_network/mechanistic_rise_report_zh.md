# 自主网络：有限输入上升过程与启动峰约束

完整四组／四折后，新TRAIN所选模型的群体曲线误差为 **6.590 Hz/单元**，同预算瞬时输入对照为 **6.926**，改善4.8%。宽启动窗峰时间平均绝对误差为 **5.781 ms**，对照为 **5.469 ms**。这里同时报告所有统计的变化，不能只凭曲线误差判断真实系统已被恢复。

## 新增的物理状态

在已知视觉指令S与输入资源之间增加状态r，满足τr dr/dt=S−r。比较τr=0、5、10 ms，分别为瞬间开启和两档有限上升时间。资源qE/qI由r驱动，E视觉电流为A_E·r·qE，I驱动由r·qI经原25 ms募集状态h产生。S关闭后r、q、h继续演化，产生因果尾部；适应w仍只由模型自己的spike累积。没有把真实spike、逐试次状态或经验PSTH输入网络，也没有平移或平滑已生成的spike。

每个记录对／折沿用上一轮TRAIN所选的输入到达时间、噪声强度、机制和自身基线；四组CIP/V3A读出仍为9/6、10/13、8/13、7/10。全部细胞读出，图、膜、突触、时延、不应期、种子与预运行不变。5/10 ms是待检验的有效传入驱动假设，不是CIP/V3A实测受体参数。相同指令持续时间也不意味着经过资源与募集后的电流积分相同，各驱动积分单独保存，未事后补偿。

r在每步精确指数更新，q/h用精确r中点冻结后的解析子步；这是耦合状态的中点近似，膜电位仍用START驱动积分。拟合前独立高精度ODE和0.2/0.1/0.05 ms步长检查通过，不能将输入状态的数值收敛解释为所有随机spike逐事件收敛。

[执行前协议](/Users/qinliu/PycharmProjects/HaiLab_research/simulation_network/mechanistic_rise_protocol_zh.md) · [原始文献与适用边界](/Users/qinliu/PycharmProjects/HaiLab_research/simulation_network/mechanistic_rise_literature_zh.md)

[输入状态示意图](/Users/qinliu/PycharmProjects/HaiLab_research/results/simulation_network/mechanistic_lif_rise/input_rise_states.png)显示相同双脉冲指令下r、资源及实际E/I驱动的变化；该示意没有读取神经数据或拟合输出。

## 校准与选择分别用了什么

三候选全部从同一个原closure TRAIN视觉初值开始，各21个参数点、每点两张训练图各576试次；固定自身基线，拟合每区30–50、50–100、100–200、200–500 ms共八个粗窗口，完整平均率约束及Fano限制沿用原值。

本轮主选择新增了两项明确的TRAIN用途：峰时间误差不能高于本轮瞬时输入对照；在合格者中，以完整0–500 ms的TRAIN 10 ms群体PSTH RMSE选择。误差均先逐图／区域计算后平均。细TRAIN曲线是候选选择目标，不能再称为未用于训练的摘要；它只用于比较生成模型的输出，不作为模型输入。另保留旧规则仅凭基础合格＋八窗口误差选出的反事实`legacy_coarse`。两种规则事先固定，未按外层挑规则。

外层仍使用两张预定新图各192试次。三个固定候选共96个物理外层实现，主选择和旧规则反事实引用这些输出。真实数据沿用30 kHz时钟、原始分组／条件和重复权重，未按任意索引匹配真实／模拟细胞。

## 完整留出结果

黑线是真实，灰线是瞬时输入对照，橙线是旧粗窗口规则所选，绿线是新TRAIN规则所选。曲线显示四折、两图平均，10 ms箱；评分先逐图计算后平均。

![有限上升输入与真实响应](/Users/qinliu/PycharmProjects/HaiLab_research/results/simulation_network/mechanistic_lif_rise/heldout_rise_brief.png)

| 指标，越低越好 | 瞬时输入对照 | 旧粗窗口规则 | 新TRAIN规则 | 相对瞬时输入 |
|---|---:|---:|---:|---|
| PSTH RMSE，Hz/单元 | 6.926 | 6.728 | 6.590 | 改善4.8% |
| Fano分布W1 | 0.884 | 0.890 | 0.892 | 变差1.0% |
| ISI CDF误差，百分点 | 16.641 | 16.460 | 16.436 | 改善1.2% |
| 协方差归一化误差 | 0.982 | 0.981 | 0.980 | 改善0.2% |
| 单元平均率分布W1，Hz | 7.128 | 7.064 | 7.061 | 改善0.9% |
| 基线误差，Hz/单元 | 1.061 | 1.061 | 1.061 | 持平 |
| 30–100 ms峰高度误差，Hz/单元 | 19.822 | 17.592 | 18.283 | 改善7.8% |
| 30–100 ms峰时间误差，ms | 5.469 | 5.469 | 5.781 | 绝对变化+0.312 ms |
| 中段减基线误差，Hz/单元 | 2.374 | 2.578 | 2.682 | 变差12.9% |
| 晚期减基线误差，Hz/单元 | 1.700 | 1.781 | 1.764 | 变差3.8% |

峰搜索固定30–100 ms，取最大10 ms箱中心；≤1e−10 Hz数值平峰取最早箱。低于10 ms的平均时间误差不代表亚毫秒精度，也不是个体真实spike预测误差。Fano和单元率比较区域内分布；条件调谐未在本模型中显式表示。真实TRAIN与留出平均曲线约1.984 Hz/单元差异仅是重复性参考，不是严格噪声下限。

| 记录对 | 瞬时输入RMSE | 旧粗窗口所选 | 新规则所选 | 相对瞬时输入 |
|---|---:|---:|---:|---|
| CIP_1/V3A_3 | 9.270 | 9.270 | 8.941 | 改善3.5% |
| CIP_2/V3A_2 | 8.592 | 8.592 | 8.592 | 持平 |
| CIP_3/V3A_1 | 6.848 | 6.058 | 6.058 | 改善11.5% |
| CIP_4/V3A_4 | 2.993 | 2.993 | 2.770 | 改善7.5% |

| 全部固定候选／选择 | PSTH RMSE | Fano W1 | ISI误差，百分点 | 基础合格；含峰时间合格 |
|---|---:|---:|---:|---|
| 瞬时输入对照 | 6.926 | 0.884 | 16.64 | 16/16；16/16 |
| 5 ms上升状态 | 6.656 | 0.896 | 16.51 | 16/16；16/16 |
| 10 ms上升状态 | 7.545 | 0.892 | 16.58 | 16/16；11/16 |
| 旧粗窗口规则所选 | 6.728 | 0.890 | 16.46 | 所选引用 |
| 新TRAIN规则所选 | 6.590 | 0.892 | 16.44 | 所选引用 |

主选择分布：瞬时输入对照 6例、5 ms上升状态 10例、10 ms上升状态 0例。所有固定候选保留，旧规则反事实单独报告。主选择与旧规则差异说明改变训练摘要本身也可能影响输出匹配，不能把所有改善都算作上升机制的生物学证据。

![曲线与宽启动峰时间误差](/Users/qinliu/PycharmProjects/HaiLab_research/results/simulation_network/mechanistic_lif_rise/heldout_rise_errors.png)

## 仍需解释的现象

第一组CIP晚期减基线：真实-4.361 Hz，模型+1.987 Hz；第二组V3A中段减基线：真实-4.876 Hz，模型+0.496 Hz。必须看这些有符号响应，不能把平均误差下降直接当作下冲已复现。跨区残差r为模型0.028、真实0.114；局部独立回路仍未解释共同波动。

输入到达时间仍相对导出118事件，其光电来源尚未核实；到达参数、上升状态和真实感觉路径潜伏期不能直接等同。两区共用输入上升规则，细胞类别是模型先验，当前结果不足以唯一鉴定连接、受体或结构。

## 同一试次内的多脉冲预测

固定fold0四组、三候选、两张图，每图24试次，共144次模拟。空白／首100 ms脉冲／双100 ms间隔50、150、300 ms／连续200 ms指令；输入到达固定，r/q/h/w在OFF尾部及间隔内持续运行，不重新拟合。

| 汇总第二增量／首作用 | 50 ms间隔 | 150 ms | 300 ms |
|---|---:|---:|---:|
| 瞬时输入对照 | 0.645 | 0.803 | 0.897 |
| 5 ms上升状态 | 0.626 | 0.790 | 0.907 |
| 10 ms上升状态 | 0.613 | 0.774 | 0.898 |

首作用=首脉冲减空白，第二增量=双脉冲减仅首脉冲在第二窗口的计数。所有有符号效果和候选标记均保留，非正首作用的个体比值未定义。OFF尾部可进入后续窗口，同指令不保证相同实际驱动电荷。目前没有匹配的真实多脉冲数据，仍是模型反事实预测。

![输入状态记忆与配对预测](/Users/qinliu/PycharmProjects/HaiLab_research/results/mechanistic_rise_pulses/paired_rise_effects.png)

## 复核与边界

新增物理状态、积分、基线前缀、生成spike适应、选择及预算契约测试通过。独立审计覆盖16案例、48固定候选、1,008个视觉参数点、96个物理外层实现，重建输入r/q/h、w、训练峰时间与细PSTH选择、旧规则反事实和全部指标。真实MAT目标与计数另外重建核对，配对144次的事件、状态、输入边界和来源亦审计通过。旧源码和结果保持冻结。

上升假设与新选择摘要由此前已查看的外层峰问题启发，外层折已多轮探索，不是全新独立确认。需要新记录或专门改变刺激时间的实验检验这些候选。输出更相似支持有限模型的相容性，不能唯一恢复真实系统结构。

[主清单](/Users/qinliu/PycharmProjects/HaiLab_research/results/simulation_network/mechanistic_lif_rise/manifest.json) · [全部指标](/Users/qinliu/PycharmProjects/HaiLab_research/results/simulation_network/mechanistic_lif_rise/outer_metrics.csv) · [独立审计](/Users/qinliu/PycharmProjects/HaiLab_research/results/mechanistic_rise_audit/final_audit.json) · [原始MAT核对](/Users/qinliu/PycharmProjects/HaiLab_research/results/simulation_network/mechanistic_lif_rise/raw_data_audit.json) · [宽启动峰与瞬态](/Users/qinliu/PycharmProjects/HaiLab_research/results/simulation_network/mechanistic_lif_rise/independent_validation_summary.csv) · [配对原始审计](/Users/qinliu/PycharmProjects/HaiLab_research/results/mechanistic_rise_pulses/raw_validation.json)

[生成引擎与校准](/Users/qinliu/PycharmProjects/HaiLab_research/analysis/mechanistic_lif_rise.py) · [报告生成](/Users/qinliu/PycharmProjects/HaiLab_research/analysis/mechanistic_rise_report.py)
