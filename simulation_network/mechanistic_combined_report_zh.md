# 联合输入动力学与放电后适应：完整四组结果

本轮完成四组记录、四折、四种固定机制的比较。训练所选自主网络的完整留出曲线误差从 **9.880变为9.956 Hz/单元，变差0.8%**。相对本轮同预运行长度、同预算的无适应募集对照，变差2.7%。这是群体响应统计的变化，不是逐个真实spike的预测准确率。

更早的六电流联合拟合版本误差为9.677 Hz/单元，相对它本轮变差2.9%；该历史版本有9/16个训练选择未合格。历史比较中的预运行和校准程序不同，直接机制对照仍以本轮无适应募集版本为准。

## 新机制与公平比较

四组CIP/V3A读出数量保持9/6、10/13、8/13、7/10，所有模拟细胞都参与读出。本轮仍比较local_only局部网络，未重新排名跨区连接结构。矩形和募集对照，加上募集＋10或25 pA放电后适应，共四个固定版本。每次模拟放电使自身适应电流w增加b，随后以200 ms时间常数衰减，并从膜电流中减去w。w只依赖模型自己产生的spike，刺激间隔和不应期内继续衰减，不输入真实前100 ms spike或经验PSTH。

所有版本从−1.25 s运行，评分基线为−250–0 ms。b=0、10、25各自重新校准基线，再固定它们，以相同21点预算拟合四个视觉幅度；每点两张训练图、每图576个试次。两个适应版本与募集对照使用同一个冻结TRAIN初值。候选必须通过四项平均率、有限Fano及预设Fano分布限制，再按粗训练窗口误差选择。外层用原两张新图，各192个试次。所有固定版本的结果均保留。

这些强度是可检验的模型假设，尚不是CIP/V3A的实测参数；所有E/I细胞统一适应也是简化。[执行前协议](/Users/qinliu/PycharmProjects/HaiLab_research/simulation_network/mechanistic_combined_protocol_zh.md) · [原始文献及适用边界](/Users/qinliu/PycharmProjects/HaiLab_research/simulation_network/mechanistic_combined_literature_zh.md)

## 留出曲线与统计

黑线是真实记录，灰线是上一轮所选，橙线是本轮无适应募集对照，绿线是本轮TRAIN所选。显示为四折及两图平均的10 ms曲线；误差先逐图计算再平均。

![真实记录与自主模拟](/Users/qinliu/PycharmProjects/HaiLab_research/results/simulation_network/mechanistic_lif_combined/heldout_combined_brief.png)

| 指标，越低越好 | 上轮所选 | 本轮所选 | 变化 |
|---|---:|---:|---|
| 群体PSTH RMSE，Hz/单元 | 9.880 | 9.956 | 变差0.8% |
| 基线绝对误差，Hz/单元 | 1.387 | 1.298 | 改善6.5% |
| 启动峰绝对误差，Hz/单元 | 30.533 | 25.628 | 改善16.1% |
| 晚期200–500 ms减基线误差，Hz/单元 | 2.572 | 2.662 | 变差3.5% |
| 中段100–200 ms减基线误差，Hz/单元 | 3.986 | 3.452 | 改善13.4% |
| 群体峰时间绝对误差，ms | 1.406 | 0.625 | 改善55.6% |
| 单元Fano分布W1 | 0.893 | 1.003 | 变差12.3% |
| ISI CDF误差，百分点 | 16.121 | 16.086 | 改善0.2% |
| 协方差归一化误差 | 0.890 | 1.104 | 变差24.1% |

峰值为50–150 ms最大10 ms率，峰时间取该箱中心；相同最大值取最早箱。平均时间误差低于10 ms不代表亚毫秒精度；本组真实峰均位于该搜索窗首箱55 ms，指标的时序鉴别力有限。它不是单spike预测误差。真实／模拟细胞未按任意索引匹配。上述误差定义与前轮一致。

| 固定版本 | PSTH RMSE | Fano W1 | ISI误差，百分点 | TRAIN率合格；候选合格 |
|---|---:|---:|---:|---|
| 矩形E/I | 11.554 | 0.922 | 15.05 | 16/16；16/16 |
| 募集，无适应 | 9.693 | 0.906 | 16.46 | 16/16；12/16 |
| 募集＋10 pA适应 | 8.812 | 1.001 | 17.66 | 16/16；8/16 |
| 募集＋25 pA适应 | 8.242 | 1.349 | 18.43 | 16/16；5/16 |
| 训练所选 | 9.956 | 1.003 | 16.09 | 所选合格16/16 |

训练选择分布：矩形E/I 4例、募集，无适应 4例、募集＋10 pA适应 3例、募集＋25 pA适应 5例。第一组的25 pA版本虽然形状更接近，却因Fano限制被排除，未依据外层成绩重新选择。适应会同时改变平均率、时间形状和变异性，较强适应并非普遍更好。

| 记录对 | 上轮RMSE | 本轮RMSE | 变化 |
|---|---:|---:|---|
| CIP_1/V3A_3 | 11.420 | 10.808 | 改善5.4% |
| CIP_2/V3A_2 | 14.686 | 13.194 | 改善10.2% |
| CIP_3/V3A_1 | 9.405 | 11.921 | 变差26.8% |
| CIP_4/V3A_4 | 4.008 | 3.899 | 改善2.7% |

![全部固定版本的误差](/Users/qinliu/PycharmProjects/HaiLab_research/results/simulation_network/mechanistic_lif_combined/heldout_combined_errors.png)

作为尺度参考，用真实TRAIN平均PSTH直接对比真实留出平均PSTH，误差为1.984 Hz/单元。它只是描述性重复性参考，既不是纯模拟，也不是严格噪声下限。本轮模拟仍有明显差距。

## 仍未解释的形状与试次关系

第一组CIP的晚期减基线，真实为-4.361 Hz，本轮所选为+1.916 Hz。第二组V3A的100–200 ms减基线，真实为-4.876 Hz，模型为+0.785 Hz。应直接检查这些有符号响应，不能用平均误差下降代替下冲复现。

另在主运行尚无完成案例时固定了早期50–100 ms与后续窗口的关系诊断。真实与模拟分别折叠重复行、去除加性条件及导出组效应，再计算群体平均计数残差相关；不用于拟合或选择。

| 群体残差相关 | 真实 | 本轮无适应募集 | 本轮所选 |
|---|---:|---:|---:|
| CIP：早期→100–200 ms | +0.147 | +0.290 | +0.094 |
| CIP：早期→200–500 ms | +0.095 | +0.191 | +0.093 |
| V3A：早期→100–200 ms | +0.179 | +0.261 | +0.081 |
| V3A：早期→200–500 ms | +0.117 | +0.186 | +0.051 |

总体表内未定义群体相关条目共0个，逐细胞相关及未定义数量另存。正负相关还受背景状态、噪声和循环连接影响，不能直接鉴定适应因果。[固定诊断方案](/Users/qinliu/PycharmProjects/HaiLab_research/simulation_network/mechanistic_combined_history_plan_zh.md) · [完整相关结果](/Users/qinliu/PycharmProjects/HaiLab_research/results/simulation_network/mechanistic_lif_combined/spike_history_summary.csv)

跨区残差相关r：真实0.114，本轮所选0.009；局部独立网络的跨区限制仍需单独处理。当前结果不唯一确定真实系统结构，也不能恢复实际细胞类型。外层折已经多轮探索，属于探索性比较；缺少矩形＋适应组，不能声称析因交互已被证明。

## 同一试次内的第二次刺激

冻结第一折四组参数、全部四种机制及两张外层图，完成192次模拟，每次24个试次。刺激方案为空白、首个100 ms脉冲、两次100 ms脉冲间隔50/150/300 ms，以及连续200 ms；不重新拟合。状态跨脉冲延续。

| 第二增量／首作用，汇总比值 | 50 ms间隔 | 150 ms | 300 ms |
|---|---:|---:|---:|
| 矩形E/I | 1.035 | 1.012 | 1.046 |
| 募集，无适应 | 0.602 | 0.765 | 0.888 |
| 募集＋10 pA适应 | 0.632 | 0.783 | 0.906 |
| 募集＋25 pA适应 | 0.664 | 0.799 | 0.889 |

第二增量为双脉冲减仅首脉冲在第二窗口的响应，首作用为首脉冲减空白；表为所有区域／图均值的比值，未删除有符号效果。192条区域记录中3条首作用非正，个体比值未定义；72条来自未通过候选限制的固定版本，仍保留。没有匹配的真实多脉冲数据，尚不能证明增加脉冲数使模拟更接近真实。

![配对刺激预测](/Users/qinliu/PycharmProjects/HaiLab_research/results/mechanistic_combined_pulses/paired_combined_effects.png)

## 复核与产物

139项引擎／校准测试通过。独立主审计复核16案例、64候选、528个基线参数点、1,344个视觉参数点及128个固定外层实现，包括完整burn-in事件、w重建、原始spike计数、QP决策和选择。原始MAT计数、分组、标签、权重与目标另行重建一致。中断前六份拟合与日志逐字节保留，只续跑缺失十例；源码和旧结果未改。

基线TRAIN平均绝对误差0.057 Hz，最大0.159 Hz；96/96个区域目标被端点括住，0个区域触发已测非单调标记。248/256次QP成功，157个提案被实际模拟接受。预运行漂移与w变化单独保留，5τ预运行不是严格平稳性证明。

[主清单](/Users/qinliu/PycharmProjects/HaiLab_research/results/simulation_network/mechanistic_lif_combined/manifest.json) · [完整外层指标](/Users/qinliu/PycharmProjects/HaiLab_research/results/simulation_network/mechanistic_lif_combined/outer_metrics.csv) · [独立审计](/Users/qinliu/PycharmProjects/HaiLab_research/results/mechanistic_combined_audit/final_audit.json) · [原始数据核对](/Users/qinliu/PycharmProjects/HaiLab_research/results/simulation_network/mechanistic_lif_combined/raw_data_audit.json) · [预运行与校准诊断](/Users/qinliu/PycharmProjects/HaiLab_research/results/simulation_network/mechanistic_lif_combined/calibration_diagnostics.json) · [配对原始验证](/Users/qinliu/PycharmProjects/HaiLab_research/results/mechanistic_combined_pulses/raw_validation.json)

[模拟与校准实现](/Users/qinliu/PycharmProjects/HaiLab_research/analysis/mechanistic_lif_combined.py) · [独立评价实现](/Users/qinliu/PycharmProjects/HaiLab_research/analysis/mechanistic_combined_validation.py) · [报告生成实现](/Users/qinliu/PycharmProjects/HaiLab_research/analysis/mechanistic_combined_report.py)
