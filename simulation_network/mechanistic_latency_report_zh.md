# 自主网络：有效视觉输入到达时间的完整检验

完整四组／四折的TRAIN所选模型群体曲线误差为 **6.926 Hz/单元**，上一轮为 **8.285**，改善16.4%。与本轮同训练目标、同预算的50 ms对照8.285相比，改善16.4%。所有候选与失败均保留；下表同时展示变异性、时间关系及仍未解释的现象。

这项改善存在代价：宽启动窗的平均峰时间误差从1.875变为5.469 ms，部分模拟峰提前过多；第三组完整曲线变差，峰后低于基线的抑制仍未复现。因此不能将群体曲线RMSE改善等同于全部时序更准确。

## 改动与校准边界

上一轮固定输入在50 ms到达，56.594%的总平方误差发生在40–50 ms。本轮因此比较35、40、45、50 ms四个输入到达假设。网络从−1.25 s自主运行，仅改变外部视觉矩形包络何时到达，膜电位、资源、适应和抑制电导继续逐步积分；没有平移输出spike或输入经验PSTH。

每个记录对／折固定上一轮仅凭TRAIN所选的25 pA适应机制及噪声档位，四候选共用该版本自身的基线。四组CIP/V3A读出仍为9/6、10/13、8/13、7/10。各候选从相同原closure TRAIN视觉初值开始，均用21个参数点、每点两张图各576试次，拟合八个粗窗口目标：每区30–50、50–100、100–200、200–500 ms，各归一化后等权。完整0–500 ms率与Fano限制沿用原规则；外层两张新图各192试次，未用于时延选择。

30–50 ms启动窗口本轮参与TRAIN拟合，50 ms版本也重新拟合，是同目标的直接对照。相对历史所选的变化可包含目标改变的作用；相对新50 ms对照更能体现时间假设的作用。这里只检验先前噪声选择条件下的时延，未搜索全部噪声×时延组合。

本轮还核对了全部16例的50 ms对照：它们的21个参数点和留出计数逐项重现上一轮所选版本。原因是该版本30–50 ms目标位于输入前，新增两项残差不随视觉幅度改变，对应雅可比行为零；相同初值和种子提供了直接的重复性对照。

[执行前协议](/Users/qinliu/PycharmProjects/HaiLab_research/simulation_network/mechanistic_latency_protocol_zh.md) · [文献与事件锚点说明](/Users/qinliu/PycharmProjects/HaiLab_research/simulation_network/mechanistic_latency_literature_zh.md)

## 与真实记录的比较

黑线是真实，灰线是上一轮所选，橙线是本轮同目标50 ms对照，绿线是本轮TRAIN所选。显示四折、两图平均的10 ms曲线，误差先逐图计算后平均。

![有效输入时延与真实响应](/Users/qinliu/PycharmProjects/HaiLab_research/results/simulation_network/mechanistic_lif_latency/heldout_latency_brief.png)

| 指标，越低越好 | 上一轮所选 | 新50 ms对照 | 新TRAIN所选 | 相对上一轮 |
|---|---:|---:|---:|---|
| PSTH RMSE，Hz/单元 | 8.285 | 8.285 | 6.926 | 改善16.4% |
| Fano分布W1 | 0.876 | 0.876 | 0.884 | 变差0.9% |
| ISI CDF误差，百分点 | 16.408 | 16.408 | 16.641 | 变差1.4% |
| 协方差归一化误差 | 0.984 | 0.984 | 0.982 | 改善0.2% |
| 单元平均率分布W1，Hz | 6.480 | 6.480 | 7.128 | 变差10.0% |
| 基线误差，Hz/单元 | 1.061 | 1.061 | 1.061 | 持平 |
| 原50–150 ms峰误差，Hz/单元 | 18.887 | 18.887 | 28.754 | 变差52.2% |
| 30–100 ms峰误差，Hz/单元 | 18.997 | 18.997 | 19.822 | 变差4.3% |
| 30–100 ms峰时间误差，ms | 1.875 | 1.875 | 5.469 | 增加3.594 ms |
| 晚期减基线误差，Hz/单元 | 1.719 | 1.719 | 1.700 | 改善1.1% |
| 中段减基线误差，Hz/单元 | 2.654 | 2.654 | 2.374 | 改善10.5% |

新增30–100 ms宽启动窗峰值与时间避免早到候选的峰移出旧50–150 ms搜索窗。峰时间为10 ms箱中心，峰箱率相差≤1e−10 Hz时按数值平峰取最早箱，避免浮点求和改变等高峰的时间；这一规则只影响输出诊断，不改变模型、校准或选择。低于10 ms的平均时间误差不代表亚毫秒精度。真实／模拟单元不按任意索引配对；PSTH仍为群体平均率，不是逐个真实spike的预测。真实TRAIN对真实留出平均曲线的差异约1.984 Hz/单元，仅作重复性参考，不能解释为严格噪声下限或准确率分母。

| 记录对 | 上一轮RMSE | 新50 ms对照 | 新TRAIN所选 | 相对上一轮 |
|---|---:|---:|---:|---|
| CIP_1/V3A_3 | 9.963 | 9.963 | 9.270 | 改善6.9% |
| CIP_2/V3A_2 | 13.194 | 13.194 | 8.592 | 改善34.9% |
| CIP_3/V3A_1 | 6.239 | 6.239 | 6.848 | 变差9.8% |
| CIP_4/V3A_4 | 3.744 | 3.744 | 2.993 | 改善20.0% |

| 固定到达假设 | PSTH RMSE | Fano W1 | ISI误差，百分点 | TRAIN率合格；候选合格 |
|---|---:|---:|---:|---|
| 50 ms同目标对照 | 8.285 | 0.876 | 16.41 | 16/16；16/16 |
| 45 ms | 7.090 | 0.887 | 16.62 | 16/16；16/16 |
| 40 ms | 7.151 | 0.867 | 16.58 | 16/16；16/16 |
| 35 ms | 8.393 | 0.841 | 16.26 | 16/16；16/16 |
| TRAIN所选 | 6.926 | 0.884 | 16.64 | 所选合格16/16 |

训练选择分布：50 ms同目标对照 0例、45 ms 5例、40 ms 6例、35 ms 5例。没有把外层最优候选替换成TRAIN获胜者，全部固定版本均完整展示。

固定45 ms版本的RMSE为7.090，宽启动峰时间误差为2.344 ms，体现曲线误差与峰位置之间的另一取舍。这里完整展示该固定假设，没有依据外层峰时间把它改选为最终模型。

![全部固定时延假设误差](/Users/qinliu/PycharmProjects/HaiLab_research/results/simulation_network/mechanistic_lif_latency/heldout_latency_errors.png)

## 哪些差距仍存在

第一组CIP晚期相对基线：真实-4.361 Hz，模型+1.999 Hz；第二组V3A中段相对基线：真实-4.876 Hz，模型+0.496 Hz。这些有符号响应单独报告，平均曲线误差下降不自动代表下冲机制被解释。

最终模型的40–50 ms窗口占当前总平方误差7.3%；该比例不是平均RMSE的比例或可保证获得的改进。跨区残差相关r为模型0.024、真实0.114，局部独立回路的跨区共同状态仍有缺口。

记录中118事件虽被标记为刺激开始，现有导出文件尚不能证实其光电传感器来源。原始文献的神经响应潜伏期与模型外部电流到达不同，刺激／判据也不同；这里得到的是相对118事件的**有效模型输入时延**，不能直接报告为已恢复的视觉传导或区域神经元潜伏期。

## 同一试次内的配对刺激

固定fold0全部四组、四种到达时间及两图，每个实现24试次，共192次模拟。空白、仅首100 ms脉冲、两个100 ms脉冲间隔50/150/300 ms、连续200 ms；各候选把相同视觉日程整体延迟自身到达时间，响应窗口相对到达时间。资源与适应跨脉冲延续，不重新拟合。

| 汇总第二增量／首作用 | 50 ms间隔 | 150 ms | 300 ms |
|---|---:|---:|---:|
| 50 ms同目标对照 | 0.642 | 0.796 | 0.905 |
| 45 ms | 0.636 | 0.796 | 0.901 |
| 40 ms | 0.645 | 0.794 | 0.897 |
| 35 ms | 0.637 | 0.782 | 0.898 |

首作用=首脉冲减空白，第二增量=双脉冲减仅首脉冲在第二窗口的计数。全部有符号效果保留；首作用非正时个体比值未定义。没有匹配真实多脉冲数据，这些仍是生成模型预测。

![配对刺激恢复预测](/Users/qinliu/PycharmProjects/HaiLab_research/results/mechanistic_latency_pulses/paired_latency_effects.png)

## 验证与解释

147项测试通过，包括新增5项时序／目标／校准契约检查；膜／突触／适应引擎保持冻结。独立审计核对16案例、64候选、1,344个视觉参数点、128个固定外层实现，以及八窗口目标、QP／实际接受／Fano选择、物理输入起点、基线前缀、完整burn-in spike与适应状态。原始MAT计数、条件、分组、权重和十个含基线窗口目标另行核对。配对192次的事件计数、状态、输入边界和来源亦检查通过；旧文件保持冻结。

此前查看过的外层误差启发了本轮网格，外层折已多轮探索，因此属于探索性机制／时序比较，仍需新的记录或实验确认。相似群体曲线只支持固定生成模型在某些统计上的相容性，不能唯一恢复真实连接或证明某种结构。本轮使用两区共用输入时延，没有分别识别区域间输入潜伏期、输入上升过程与跨区耦合。

[主清单](/Users/qinliu/PycharmProjects/HaiLab_research/results/simulation_network/mechanistic_lif_latency/manifest.json) · [全部外层指标](/Users/qinliu/PycharmProjects/HaiLab_research/results/simulation_network/mechanistic_lif_latency/outer_metrics.csv) · [独立审计](/Users/qinliu/PycharmProjects/HaiLab_research/results/mechanistic_latency_audit/final_audit.json) · [原始MAT核对](/Users/qinliu/PycharmProjects/HaiLab_research/results/simulation_network/mechanistic_lif_latency/raw_data_audit.json) · [宽启动峰与瞬态指标](/Users/qinliu/PycharmProjects/HaiLab_research/results/simulation_network/mechanistic_lif_latency/independent_validation_summary.csv) · [配对原始验证](/Users/qinliu/PycharmProjects/HaiLab_research/results/mechanistic_latency_pulses/raw_validation.json)

[实现](/Users/qinliu/PycharmProjects/HaiLab_research/analysis/mechanistic_lif_latency.py) · [报告生成实现](/Users/qinliu/PycharmProjects/HaiLab_research/analysis/mechanistic_latency_report.py)
