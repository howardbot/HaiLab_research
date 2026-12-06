# 自主机制网络：平均率校准成功，整体时间形状仍未改善

2026-11-12。本轮完成四组记录、四折、三个固定E/I机制的比较，保留同一电导LIF引擎、连接图、细胞数和读出方式，只改变参数校准程序。**全部48个候选通过训练平均率检查，16/16个训练所选版本合格**，上一轮分别为17/48和7/16。

这解决了校准失败，但没有使完整留出曲线更接近真实：所选版本的PSTH RMSE从 **9.68变为9.88 Hz/单元，变差2.1%**。留出基线误差下降15.8%，晚期相对基线的误差下降29.1%；启动峰误差却上升10.7%。应把它理解为更严格、可比较的机制检验，不能宣布整体拟合进步。

## 修正了什么

上一轮共同优化基线和视觉输入时，算法把原本接近目标的基线电流调低。31个平均率失败候选中，29个包含基线失败；初始基线偏差平均仅+0.032 Hz，优化后变为−1.27至−1.78 Hz。这主要是目标之间的折中，不是增加模拟试次数后才出现的偏差。[独立诊断](/Users/qinliu/PycharmProjects/HaiLab_research/results/mechanistic_recruitment_optimizer_audit/findings.md)

本轮先用自主背景活动求两区基线，再固定它们，只调整四个非负E/I视觉幅度。三个机制仍为矩形E/I、输入资源衰减加I驱动招募、较快E资源版本。四组CIP/V3A单元数仍为9/6、10/13、8/13、7/10，E/I身份仍是模型先验。本轮只比较local_only局部回路，没有排名六类跨区结构。

基线每案例固定11个参数点评价；视觉阶段每机制固定21点。每点均使用两张固定训练图、每图576试次及同一组模拟噪声种子。三个机制共用同一基线，候选从各自上一轮的训练参数开始，不根据外层成绩选择初值。粗训练时间窗口及完整0–500 ms率都用于校准；实际平均率已合格后，参数更新必须保持合格并降低形状误差。优化预测满足约束还不够，必须用完整模拟验证。[固定协议](/Users/qinliu/PycharmProjects/HaiLab_research/simulation_network/mechanistic_closure_protocol_zh.md)

网络继续从刺激前自行运行，仅接受已知视觉日程和背景噪声，没有真实spike前缀或经验PSTH输入。两阶段使用相同随机流使自主模拟的基线前缀精确一致，并不使用真实试次状态。模型实际用于外层评价的图和噪声种子仍独立保留。

## 留出数据：改善和代价

黑线是真实记录，灰线是上一轮联合拟合，紫线是本轮矩形对照，绿线是本轮训练选择。每格平均四折及两张留出图，均用10 ms显示箱；评分先逐图计算再平均。

![固定基线后的自主网络与真实记录](/Users/qinliu/PycharmProjects/HaiLab_research/results/simulation_network/mechanistic_lif_closure/heldout_closure_brief.png)

| 指标，越低越好 | 上一轮所选 | 本轮所选 | 变化 |
|---|---:|---:|---|
| 0–500 ms群体PSTH RMSE，Hz/单元 | 9.677 | 9.880 | 变差2.1% |
| 留出基线绝对误差，Hz/单元 | 1.646 | 1.387 | 改善15.8% |
| 启动峰绝对误差，Hz/单元 | 27.59 | 30.53 | 变差10.7% |
| 晚期200–500 ms减基线误差，Hz/单元 | 3.626 | 2.572 | 改善29.1% |
| 中段100–200 ms减基线误差，Hz/单元 | 4.807 | 3.986 | 改善17.1% |
| 单元Fano分布W1 | 0.908 | 0.893 | 略改善 |
| ISI CDF误差，百分点 | 16.34 | 16.12 | 略改善 |
| 群体协方差归一化误差 | 0.876 | 0.890 | 略变差 |

基线、峰和相对基线指标先逐图取绝对误差，再平均脑区及案例。峰值定义仍为50–150 ms内最大10 ms率。Fano比较区域内单元分布，未按任意索引配对真实／模拟细胞。以上是输出统计差异，不是逐个真实spike时间预测准确率。[全部外层指标](/Users/qinliu/PycharmProjects/HaiLab_research/results/simulation_network/mechanistic_lif_closure/outer_metrics.csv) · [独立瞬态与基线诊断](/Users/qinliu/PycharmProjects/HaiLab_research/results/simulation_network/mechanistic_lif_closure/independent_validation_summary.csv)

| 固定动力学 | 本轮PSTH RMSE | Fano W1 | ISI CDF误差，百分点 | 训练率合格／候选合格 |
|---|---:|---:|---:|---|
| 矩形E/I | 11.63 | 0.915 | 14.88 | 16/16，16/16 |
| 招募 | 9.69 | 0.894 | 16.35 | 16/16，15/16 |
| 快E招募 | 9.90 | 0.883 | 16.15 | 16/16，15/16 |
| 训练所选 | 9.88 | 0.893 | 16.12 | 16/16，16/16 |

候选合格除平均率外，还要求有限Fano及预设的矩形相对Fano限制。第三组第一折的两个动态版本未通过该Fano限制，规则因此选了矩形版本；即使其外层曲线较差，也没有事后改选。固定招募版本外层平均9.69低于本轮所选9.88，不能把外层最好者替换成训练选择。相对本轮矩形对照，本轮所选PSTH误差低15.1%，这也不能代替相对上一轮的进展比较。

| 记录对 | 上一轮所选RMSE | 本轮所选RMSE | 留出基线误差：上一轮→本轮 |
|---|---:|---:|---:|
| CIP_1 / V3A_3 | 11.64 | 11.42 | 1.94→1.20 Hz |
| CIP_2 / V3A_2 | 14.63 | 14.69 | 1.92→1.19 Hz |
| CIP_3 / V3A_1 | 8.39 | 9.40 | 1.96→2.71 Hz |
| CIP_4 / V3A_4 | 4.04 | 4.01 | 0.77→0.44 Hz |

第三组说明训练闭合不等于新图／真实留出组也闭合。当前所选模型总体基线为CIP18.24、V3A17.02 Hz，真实分别17.19、16.35；完整响应率为26.04、20.80 Hz，真实24.38、20.16。局部独立模型的跨区残差r仍为0.022，真实0.114，本轮没有添加跨区机制补救。

![曲线和留出基线误差](/Users/qinliu/PycharmProjects/HaiLab_research/results/simulation_network/mechanistic_lif_closure/heldout_closure_errors.png)

## 峰后下冲仍然缺失

第一组CIP真实晚期相对基线为−4.36 Hz，本轮为+1.78；比上一轮+5.18更近，却仍没有产生同号下冲。第二组V3A真实中段为−4.88 Hz，本轮+1.28，上一轮+3.18。提高校准有效性并没有消除主要机制缺口。

独立缓存检查还发现，提高I细胞输入在77/96个局部雅可比中反而提高整个区域的晚期平均率。I细胞自己的spike包含在读出里；某些模拟E群体已经受抑制，但直接驱动I细胞的放电使合并平均率仍高于基线。这不表示抑制电导失效，也不鉴定真实细胞类型。原固定图还存在无直接I输入的E单元。[读出及参数作用诊断](/Users/qinliu/PycharmProjects/HaiLab_research/results/mechanistic_recruitment_optimizer_audit/findings.md)

因此不能事后只显示模型E细胞来宣称匹配成功。隐藏群体、不同观测抽样和细胞动力学需要各自作为新、明确的竞争假设检验；目前不能把下冲缺失唯一归因于其中一项，也不能认为当前连接已经恢复真实结构。

## 配对刺激仍是机制预测

冻结第一折参数、原两张外层图、全部三个版本，每图24试次，完成144个配对反事实模拟。两次100 ms脉冲的间隔为50/150/300 ms，包含空白、仅首脉冲及连续200 ms对照，保持相同总刺激时长。资源和招募状态在同一试次内持续运行。

| 机制 | 50 ms间隔 | 150 ms | 300 ms |
|---|---:|---:|---:|
| 矩形E/I | 0.969 | 0.992 | 0.996 |
| 招募 | 0.597 | 0.768 | 0.905 |
| 快E招募 | 0.780 | 0.940 | 0.977 |

表为所有区域／图汇总平均第二增量除以平均首作用，包含全部带符号效果，不是对有效单元比值取平均。第二增量定义为配对减仅首脉冲在第二100 ms窗口的计数，首作用为首脉冲减空白。144个区域／图／间隔比值中6个因首作用非正而未定义，原始差始终保留；24行来自未通过Fano限制的固定候选，未删除。它们是模型反事实比值，不是已验证的实测生理PPR。[脉冲作用与标记](/Users/qinliu/PycharmProjects/HaiLab_research/results/mechanistic_closure_pulses/area_incremental_response.csv)

![固定参数配对刺激预测](/Users/qinliu/PycharmProjects/HaiLab_research/results/mechanistic_closure_pulses/paired_closure_effects.png)

动态候选仍预测短间隔抑制与随间隔恢复。当前没有匹配的真实多脉冲记录，因此不能说增加脉冲数使模拟更接近真实。

## 完整性与当前结论

132项测试通过。独立审计重算16案例、48候选、176个共享基线点、1,008个视觉参数点、全部约束提案与选择、96个固定留出实现及128行含所选副本的指标。所有32个区域基线目标均被采样端点括住，采样点未见超过0.25 Hz的反向变化；这不是全局单调性证明。训练基线绝对误差平均0.080、最大0.188 Hz。全部192个小型约束求解成功，119个提案被实际模拟接受，无数值退回。[校准诊断](/Users/qinliu/PycharmProjects/HaiLab_research/results/simulation_network/mechanistic_lif_closure/calibration_diagnostics.json)

16份真实训练／留出计数、标签、分组、重复权重和目标从原始MAT独立重建一致。配对实验144份输出、原始spike计数、状态前缀、参数及来源均核对通过。所有旧源码、协议、连接和结果保持不变。

[主清单](/Users/qinliu/PycharmProjects/HaiLab_research/results/simulation_network/mechanistic_lif_closure/manifest.json) · [独立主审计](/Users/qinliu/PycharmProjects/HaiLab_research/results/mechanistic_closure_audit/final_audit.json) · [原始数据核对](/Users/qinliu/PycharmProjects/HaiLab_research/results/simulation_network/mechanistic_lif_closure/raw_data_audit.json) · [配对原始验证](/Users/qinliu/PycharmProjects/HaiLab_research/results/mechanistic_closure_pulses/raw_validation.json)

本轮完成了必要的校准修正，使后续机制比较更可信；整体留出时间形状尚未改善。继续增加同类拟合次数，不能替代检验当前小网络、混合读出与细胞动力学是否足以产生真实启动和下冲。

[校准实现](/Users/qinliu/PycharmProjects/HaiLab_research/analysis/mechanistic_lif_closure.py) · [冻结物理引擎](/Users/qinliu/PycharmProjects/HaiLab_research/analysis/mechanistic_lif_recruitment.py) · [配对实现](/Users/qinliu/PycharmProjects/HaiLab_research/analysis/mechanistic_closure_pulses.py)
