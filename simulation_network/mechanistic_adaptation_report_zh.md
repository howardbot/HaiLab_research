# 自主机制网络：输入衰减、放电后适应与配对刺激

2026-11-11。本轮完成五种动力学在四组记录、四个留出折、六种结构上的96个比较案例，包含480个训练候选和960个固定版本的留出图模拟。训练所选版本的群体响应曲线误差从 **11.89降至10.16 Hz/单元，改善14.6%**；启动峰绝对误差从 **45.28降至34.08 Hz/单元，改善24.7%**。第二、三组改善较明显，第一、四组仍失配。Fano和放电间隔误差没有同步改善，当前结果尚未充分解释真实spike统计，也没有识别唯一真实连接结构。

## 这次网络增加了什么

模型仍由电导型LIF膜电位、E/I突触、阈值、重置、不应期及传导延迟产生所有spike。测试试次只接受已知视觉日程和自身背景噪声。没有输入真实早期spike、真实试次状态或经验PSTH，没有事后移动生成spike。

五个版本为矩形对照、两档输入资源衰减（u=1/4）、两档放电后适应（每个生成spike跳增10/25 pA）。资源q由刺激驱动，影响视觉电流并在刺激间恢复；w由各模拟细胞自己的spike驱动，作为负电流反馈。恢复时间均固定200 ms，两机制本轮不叠加。q是连续外源驱动的简化资源状态，不是完整逐突触前spike释放模型；w没有指数spike项，不是完整AdEx。机制动机和原始研究见[文献说明](/Users/qinliu/PycharmProjects/HaiLab_research/simulation_network/mechanistic_adaptation_literature_zh.md)。

四组CIP/V3A规模保持9/6、10/13、8/13、7/10，模拟E/I身份仍为先验设定。六类局部、共享、单向及双向结构全部保留。各版本从−1.25 s自行运行，基线评分前有1 s预热；0.2 ms步长、统一50 ms视觉到达、固定突触权重与延迟。背景噪声沿用上一轮训练选择，不对新增机制联合重选噪声。

五个版本分别重新标定两区基线和视觉增量四个电流，使用相同的解析初始化、三次评价及两次有界校正。训练选择使用平均率、Fano限制，以及50–150 ms相对200–500 ms的两区粗对比。**粗早／晚期形状已参与选择**；细时间曲线、峰值高度、协方差、时滞和ISI没有用于重新选择。固定协议及方法边界见[预设协议](/Users/qinliu/PycharmProjects/HaiLab_research/simulation_network/mechanistic_adaptation_protocol_zh.md)。

## 与真实留出数据有多接近

黑线是真实记录，灰线是相同长预热下重新标定的矩形对照，绿线是训练规则所选版本。全部使用相同10 ms显示箱；每格平均四折、两张留出图及全部六种结构。合成细胞与实际单元没有逐个身份配对。

![真实记录、矩形对照与训练所选机制](/Users/qinliu/PycharmProjects/HaiLab_research/results/simulation_network/mechanistic_lif_adaptation/heldout_adaptation_brief.png)

| 版本 | 群体PSTH RMSE，Hz/单元 ↓ | 启动峰绝对误差，Hz/单元 ↓ | Fano分布W1 ↓ | 群体协方差归一化误差 ↓ | ISI CDF误差，百分点 ↓ |
|---|---:|---:|---:|---:|---:|
| 矩形对照 | 11.89 | 45.28 | 0.992 | 1.222 | 18.02 |
| 输入衰减u=1 | 11.09 | 40.98 | 0.992 | 1.218 | 18.02 |
| 输入衰减u=4 | 9.89 | 32.81 | 0.995 | 1.210 | 18.07 |
| 放电后适应10 pA | 11.21 | 42.34 | 1.084 | 1.137 | 19.15 |
| 放电后适应25 pA | 10.62 | 38.55 | 1.382 | 1.232 | 19.68 |
| **训练所选版本** | **10.16** | **34.08** | **1.011** | **1.071** | **18.29** |

PSTH评分为0–500 ms两区群体曲线的10 ms RMSE，先逐图计算再平均。峰值为50–150 ms内最大10 ms率，绝对误差也先逐图计算；表中再平均两区。Fano比较区域内单元分布。ISI为五个固定短间隔阈值的CDF误差。所有案例等权保留，包括未通过训练限制的固定版本及退回结果。这些数字是输出统计差异，不是逐个真实spike的预测准确率。

强输入衰减的固定版本在总体外层PSTH上较低，但只有51/96候选通过训练平均率要求，不能观察外层成绩后把所有案例改选为它。训练所选版本的完整响应误差下降14.6%、粗对比误差下降29.9%、协方差归一化误差下降12.4%；Fano W1上升约2.0%，ISI误差增加0.27个百分点。[逐图指标](/Users/qinliu/PycharmProjects/HaiLab_research/results/simulation_network/mechanistic_lif_adaptation/outer_metrics.csv) · [独立曲线与瞬态诊断](/Users/qinliu/PycharmProjects/HaiLab_research/results/simulation_network/mechanistic_lif_adaptation/independent_validation_summary.csv)

| 记录对 | 矩形PSTH RMSE | 训练所选RMSE | 改善 | 无合格候选案例 |
|---|---:|---:|---:|---:|
| CIP_1 / V3A_3 | 12.54 | 12.03 | 4.1% | 7/24 |
| CIP_2 / V3A_2 | 17.98 | 14.82 | 17.6% | 1/24 |
| CIP_3 / V3A_1 | 12.35 | 9.29 | 24.8% | 0/24 |
| CIP_4 / V3A_4 | 4.68 | 4.50 | 3.9% | 9/24 |

平均响应率仍接近：CIP真实24.38、所选模型25.41 Hz/单元；V3A真实20.16、模型20.78。启动峰仍偏低：CIP真实平均78.35、所选模型44.41；V3A真实68.16、模型33.94 Hz/单元。图中的峰后下冲、部分脑区低于刺激前基线的持续响应也仍未恢复。较小的整体RMSE不能代替这些局部缺口。

跨区计数残差r的全结构平均仍为模型0.360、真实0.114。较强共享输入等固定结构仍拉高相关，不能以PSTH改善认定连接方向。5 ms残差时滞诊断误差从0.0444变为0.0408，属于描述性改善。不同版本在波动与瞬态上的取舍说明需要多指标检验。[全部五机制曲线](/Users/qinliu/PycharmProjects/HaiLab_research/results/simulation_network/mechanistic_lif_adaptation/heldout_adaptation_curves.png) · [误差简图](/Users/qinliu/PycharmProjects/HaiLab_research/results/simulation_network/mechanistic_lif_adaptation/heldout_adaptation_errors.png)

## 训练选择及失败保留

96次选择中，输入衰减u=4共50次、u=1共17次；放电后适应10 pA共18次、25 pA共8次；矩形共3次。其中79例存在合格候选，合格选择分别为50、15、5、7、2次。另17例执行固定退回规则，不能当作候选已经通过验证。

10个失败案例的五候选均未同时闭合四个平均率；另外7例虽有率合格候选，却未同时满足相对矩形的Fano限制。所有模拟Fano均有限。有限优化预算、当前参数边界与冻结噪声都会影响这些失败，不能据此排除生物机制。固定版本的合格数为矩形73/96、u=1为72/96、u=4为51/96、10 pA为32/96、25 pA为17/96。[全部480候选](/Users/qinliu/PycharmProjects/HaiLab_research/results/simulation_network/mechanistic_lif_adaptation/training_candidates.csv) · [96次选择](/Users/qinliu/PycharmProjects/HaiLab_research/results/simulation_network/mechanistic_lif_adaptation/selection.csv)

## 同一试次内第二次刺激的预测

配对实验固定local_only结构、第一折、全部四组规模和全部五种机制；没有按外层成绩选择赢家或重新拟合。每组两张预指定新图、每图24试次，共240个日程／图／机制模拟。日程包括空白、仅首个100 ms脉冲、两个100 ms脉冲（间隔50/150/300 ms）、连续200 ms输入。配对与连续版本的总刺激时长均为200 ms。q和w在同一试次内连续运行，第二脉冲前不重置。

首响应定义为首脉冲减空白，第二增量定义为配对减仅首脉冲，两者各使用对应100 ms到达窗口。图的纵轴为第二增量减首响应；负值表示第二次作用较小。图中保留所有拟合状态，平均四组、两个图，逐脑区显示。

![配对刺激的恢复差异](/Users/qinliu/PycharmProjects/HaiLab_research/results/mechanistic_adaptation_pulses/paired_recovery_effects.png)

| 机制 | CIP：50 / 150 / 300 ms间隔 | V3A：50 / 150 / 300 ms间隔 |
|---|---|---|
| 矩形对照 | +0.040 / +0.012 / +0.012 | +0.003 / +0.010 / +0.021 |
| 输入衰减u=1 | −0.157 / −0.099 / −0.050 | −0.103 / −0.054 / −0.020 |
| 输入衰减u=4 | −0.520 / −0.276 / −0.146 | −0.235 / −0.132 / −0.057 |
| 放电后适应10 pA | +0.008 / −0.012 / −0.006 | +0.010 / −0.003 / −0.015 |
| 放电后适应25 pA | −0.016 / −0.023 / +0.005 | +0.019 / +0.005 / +0.022 |

单位为每单元100 ms内spike数的反事实差。输入衰减在当前参数下给出较明显的第二脉冲抑制及间隔恢复；本轮放电后适应在此指标上的效应较小。这是当前方程、强度和小网络的预测，不能推广为所有内在适应模型都没有配对抑制。

240个图／区域／间隔比值中有3个因首响应非正而未定义，未强行算比值；原始带符号差始终保留。按图合并的120个记录对／区域／间隔／机制汇总比值均可定义。这里的比值是模型配对反事实效应之比，不是普通实测生理PPR。**尚无匹配的真实多脉冲数据**，所以没有证明增加脉冲数会让模拟更接近真实。[逐图脉冲效应及拟合标记](/Users/qinliu/PycharmProjects/HaiLab_research/results/mechanistic_adaptation_pulses/area_incremental_response.csv) · [逐记录对汇总](/Users/qinliu/PycharmProjects/HaiLab_research/results/mechanistic_adaptation_pulses/area_incremental_summary.csv)

恢复趋势是平均结果，并非每组每区都单调。第四组CIP的25 pA版本汇总首响应仅0.00595 spike/单元，有限样本下的比值很不稳定；其图0首响应恰为零，对应三个未定义比值。本报告用带符号计数差作主图，保留弱响应案例。

## 完整性与当前结论

实现相关116项测试已通过。最终另独立复核480个训练候选的统计量、解析初值与两次校正、96次选择、960个固定留出模拟的稀疏spike计数、q/w状态更新及不应期。全部96份真实计数、分组、重复权重、训练目标及PSTH从原始MAT独立重建一致。配对实验240份输出的计数、PSTH、差值、比值和指纹均复核通过，120组配对的第二输入到达前膜电位、电导、q/w和spike历史保持一致。

本轮计算曾中断。续跑只补58个缺失案例，原38份文件保持字节一致；原引擎、适应源文件与固定协议均未修改。全部汇总从保存数组重建，其中新增案例的1044行直接原程序结果逐值一致。详情见[主清单与续跑来源](/Users/qinliu/PycharmProjects/HaiLab_research/results/simulation_network/mechanistic_lif_adaptation/manifest.json)、[独立模拟审计](/Users/qinliu/PycharmProjects/HaiLab_research/results/mechanistic_adaptation_audit/final_audit.json)、[原始数据重建](/Users/qinliu/PycharmProjects/HaiLab_research/results/simulation_network/mechanistic_lif_adaptation/raw_data_audit.json)、[配对实验验证](/Users/qinliu/PycharmProjects/HaiLab_research/results/mechanistic_adaptation_pulses/validation.json)。

本轮支持在自主网络中继续检验适应动力学，尤其是输入衰减对部分记录的瞬态贡献。它仍不足以解释完整启动峰、峰后下冲、短间隔和跨区波动。恢复时间、E/I差异、隐藏群体与跨区参数尚未系统识别，多个机制可能产生相似曲线。下一项机制比较宜围绕峰后抑制及E/I招募，并与本轮冻结结果并列；重复刺激的预测需要对应真实实验验证。

[适应引擎与拟合](/Users/qinliu/PycharmProjects/HaiLab_research/analysis/mechanistic_lif_adaptation.py) · [安全续跑入口](/Users/qinliu/PycharmProjects/HaiLab_research/analysis/mechanistic_lif_adaptation_resume.py) · [配对刺激实现](/Users/qinliu/PycharmProjects/HaiLab_research/analysis/mechanistic_adaptation_pulses.py)
