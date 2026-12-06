# 输入电荷平衡的资源衰减：峰形改善，首次spike时间分布没有改善

这一轮完成256个实际自主LIF模拟。较弱共享状态父代的5ms原始试次联合MMD从 **0.06330降到0.06163**，群体曲线RMSE从 **6.424降到6.216Hz/观察单元**，早峰高度更接近真实。但与用户关心的spike时间直接相关的首次刺激后spike CDF误差从 **9.1721升到9.2361个百分点**，略差；群体峰时间误差仍为 **3.125ms**，没有改善。

因此，这轮得到的是部分峰形和群体spike分布改善，不能宣称单个真实spike时间已经更接近。16例中13例保留原模型，只有3例选择改变资源参数；其中仅1例继续通过最终完整TRAIN全部限制。所有失败和退回原参数的结果都保留。

## 这轮检验的机制

只改变已有兴奋输入资源方程中的全局耗竭强度u：`dqE/dt=(1−qE−u*r*qE)/tauE`，τE固定200ms，r由已知视觉指令因果生成。候选为u=4/6/8/12；u4为完整父代对照，同时作用两区，不独立选择两区后拼接。

对每个候选，根据冻结参考刺激日程，在原0.2ms时钟的START采样点0≤t<500ms计算原／新E输入profile积分；各区视觉E幅度乘κa=Aold,a/Anew,a，隐藏common池乘两区积分之和的比。κ约1/1.374/1.749/2.498，在任何网络输出之前确定，不由真实PSTH、模拟率或spike拟合。I输入、基线、条件增益、冻结电流与回路、适应b=25pA/τ=200ms、已选共享状态全部保持原样。

保持的是指定参考日程中0..500ms的外部E视觉电流积分，不是完整刺激总电荷、递归输入、spike数或每细胞放电率。补偿主要使起始驱动更强更窄，300..500ms驱动只降低约2–4%；不能预先承诺深抑制。未来改变脉冲次数、时间或间隔时必须沿用已保存κ，不能按每个新日程重新平衡，否则首脉冲会依赖后来有多少脉冲。

**瞬态幅度的代价必须明确。** 在16例×两区×96条件中，按已知输入计算的观察E电流波形最大值，u4/6/8/12分别为903.44/1241.54/1579.89/2256.48pA。这是被评估波形中的最大值，不是平均；按条件增益名义上界1.5约可到2.27nA。κ后的有效幅度可超过原静态校准边界，没有剪裁后继续声称电荷匹配。u是聚合刺激驱动耗竭强度，不是0..1的单突触释放概率，也不是实测CIP/V3A参数。

四同步配对仍为CIP_1/V3A_3、CIP_2/V3A_2、CIP_3/V3A_1、CIP_4/V3A_4；观察单元9/6、10/13、8/13、7/10，每组20隐藏细胞。不同会话没有拼接，也没有为记录单元臆造直接跨区突触身份。网络只接受已知输入和自身状态，spike由膜越阈产生。

[计算前固定协议与文献边界](/Users/qinliu/PycharmProjects/HaiLab_research/simulation_network/mechanistic_resourcebalance_protocol_zh.md) · [弱状态父代报告](/Users/qinliu/PycharmProjects/HaiLab_research/simulation_network/mechanistic_weakstate_report_zh.md) · [本轮资源与固定窗口实现](/Users/qinliu/PycharmProjects/HaiLab_research/analysis/mechanistic_resourcebalance_model.py)

## 如何选择，以及为何多数保留原参数

每例在既有两个TRAIN内部组上，四候选各两张冻结图×192试次；核带宽只来自另四个真实TRAIN组。保留父代的相对四率、有限Fano、Fano分布、逐图跨区r误差及完整2×2协方差误差限制，再加入三个相对u4不得变差的独立形状限制：

- 30..100ms早峰高度差，按max(|真实峰−真实基线|,5Hz)归一；
- 同一窗口最早最大10ms箱中心的峰时间绝对差，1e-10Hz内数值并列取最早；
- 100..150、150..200、200..500ms窗口各自减基线的有符号对比误差，按max(|真实对比|,5Hz)归一，再对三个窗口×两区六项取RMS。

每张图先算误差，再对图平均；不能用正负误差、下降与反弹相互抵消。合格者按主要原始试次5ms核forecast分数SS−2RS最小选择；u4参与且平局优先，全不合格才标记回退。形状只用于评价，没有将真实响应曲线输入网络。

下表是每个u的16例内部结果，**各限制失败数可重叠，不能相加当成案例数**。

| u | 合格 | 跨区r失败 | 完整协方差失败 | 峰高失败 | 峰时间失败 | 峰后对比失败 | 四率／Fano失败 |
|---|---:|---:|---:|---:|---:|---:|---:|
| 4，对照 | 16 | 0 | 0 | 0 | 0 | 0 | 0／0 |
| 6 | 3 | 10 | 6 | 1 | 6 | 0 | 0／0 |
| 8 | 2 | 9 | 9 | 1 | 7 | 2 | 0／0 |
| 12 | 0 | 11 | 11 | 1 | 5 | 4 | 0／0 |

48个非对照候选中，跨区r限制拒绝30个、完整协方差限制26个、峰时间限制18个；峰高限制3个、峰后对比6个。所有候选Fano有限、核分数有限，主要障碍不是数值失败或平均率闭合。较强起始驱动往往能提高峰，却未必保持峰时和试次依赖；分数改善不能覆盖失败限制。

最终选择为13例u4、2例u6、1例u8、0例u12，没有全不合格回退。完整六TRAIN只报告、不改选：16例绝对率闭合，完整资格14/16。失败的两例均是已固定的活跃选择，而不是看过OUTER后重新挑出的版本。

![各候选内部限制失败与全部评分](/Users/qinliu/PycharmProjects/HaiLab_research/results/simulation_network/mechanistic_resourcebalance/resourcebalance_inner_guards.png)

## 真实spike分布和响应形状

所有历史和本轮输出使用同一个新定义评分：每个原始试次保留0..500ms观察spike，两区联合RBF核在试次加权前计算；条件、导出组等权，额外重复行按组内逆重复权重处理；RR/SS只比较不同组。2/5/10/20ms各尺度带宽均由真实完整六TRAIN组确定，在读取模拟OUTER事件前冻结。

主要forecast分数SS−2RS另加共同RR成为MMD，符号原样保留。这些数值不是毫秒误差、spike准确率、噪声下限或真实结构识别率。历史current和condition取冻结原始事件重新评分，没有计为新增网络运行。

| 指标，16例×两张OUTER图平均 | 历史current | 历史condition | 弱状态对照 | 本轮资源所选 |
|---|---:|---:|---:|---:|
| 5ms kernel forecast score | -0.52674 | -0.53343 | -0.53548 | -0.53715 |
| 5ms原始试次联合MMD | 0.07205 | 0.06535 | 0.06330 | 0.06163 |
| 10ms群体PSTH RMSE，Hz/观察单元 | 6.449 | 6.425 | 6.424 | 6.216 |
| 归一化早峰高度MAE | 0.3622 | 0.3663 | 0.3633 | 0.3433 |
| 群体早峰时间MAE，ms | 3.594 | 3.281 | 3.125 | 3.125 |
| 归一化六分量峰后对比RMSE | 0.5064 | 0.5070 | 0.5134 | 0.5051 |
| 首次POST-event spike CDF误差，百分点 | 9.2194 | 9.2084 | 9.1721 | 9.2361 |
| 无spike概率绝对误差，百分点 | 3.1121 | 3.1129 | 3.1037 | 3.1037 |
| 完整2×2协方差矩阵误差 | 0.9746 | 0.9761 | 0.7586 | 0.7576 |
| 每图跨区r绝对误差 | 0.1273 | 0.1290 | 0.1255 | 0.1256 |
| Fano分布W1 | 0.8956 | 0.8954 | 0.8912 | 0.8914 |

本轮相对弱状态对照，MMD约降低2.64%，PSTH误差约降低3.25%，归一化峰高误差约降低5.52%。这些是距离分数变化，不是逐spike准确率提升。首次spike CDF反而变差约0.064个百分点，三个活跃案例各自都变差；无spike概率误差完全相同。不能用较好平均峰形替代单次时间评价。

首次spike是观察单元×试次在0≤t<500ms中的首spike，未放电记为无穷，包含自发spike；它不是视觉诱发起始潜伏期。峰时间取10ms箱中心，平均3.125ms不意味着逐spike预测精度3.125ms。真实与模拟单元也没有已知对应身份。

![原始试次评分和预先规定形状指标](/Users/qinliu/PycharmProjects/HaiLab_research/results/simulation_network/mechanistic_resourcebalance/heldout_resourcebalance_scores.png)

| 原始试次联合MMD时间尺度 | 历史current | 历史condition | 弱状态对照 | 本轮资源所选 |
|---|---:|---:|---:|---:|
| 2ms | 0.03664 | 0.03332 | 0.03321 | 0.03266 |
| 5ms，主要尺度 | 0.07205 | 0.06535 | 0.06330 | 0.06163 |
| 10ms | 0.11352 | 0.10212 | 0.09689 | 0.09439 |
| 20ms | 0.16244 | 0.14407 | 0.13382 | 0.13109 |

四尺度平均MMD都下降，各尺度分别使用TRAIN带宽，其数值不用于跨尺度优劣排序。16例中3例发生变化，其余13例与弱状态对照相同；不能把这个平均改善推广成所有记录均获益。

## 三个实际改变的案例

| 配对／折 | u | 最终六TRAIN资格 | OUTER MMD，对照→新 | PSTH RMSE，Hz | 首spike CDF误差，百分点 |
|---|---:|---|---:|---:|---:|
| CIP_2/V3A_2／0 | 6 | r与协方差限制失败，保留 | 0.09047→0.07786 | 7.922→6.909 | 13.382→13.532 |
| CIP_3/V3A_1／1 | 8 | 全部通过 | 0.03844→0.02978 | 5.826→4.257 | 8.997→9.583 |
| CIP_3/V3A_1／3 | 6 | r与协方差限制失败，保留 | 0.04709→0.04165 | 5.737→4.981 | 7.383→7.670 |

最清楚的局部正结果是CIP_3/V3A_1折1：归一化峰高误差0.2730→0.1425，峰后对比0.3765→0.3554，完整协方差误差0.2782→0.2759；峰时间误差仍为0。它既通过最终TRAIN限制，又改善OUTER峰形／MMD，但其首spike CDF仍变差，不能作为单次时间吻合的成功证明。

另外两例最终TRAIN失败幅度虽小，也不能省略：CIP_2/V3A_2折0的r误差0.03132→0.03550、矩阵误差0.89650→0.89829；CIP_3/V3A_1折3分别0.10456→0.10689、0.28079→0.28400。选择在内部阶段已经固定，最终失败没有触发改回u4。

## 峰后抑制仍未重现

下表展示有符号窗口对比，相对各自−250..0ms基线；跨案例平均可能掩盖区域异质性，因此逐例曲线另完整保留。真实CIP2并不在这些窗口普遍抑制，本轮没有统一要求所有区低于基线。

| 区域与窗口，Hz/观察单元 | 真实 | 弱状态对照 | 资源所选 |
|---|---:|---:|---:|
| CIP，100..150ms减基线 | 4.987 | 7.896 | 7.179 |
| V3A，100..150ms减基线 | -1.563 | 3.868 | 3.119 |
| CIP，150..200ms减基线 | 5.452 | 4.705 | 4.504 |
| V3A，150..200ms减基线 | 1.348 | 1.625 | 1.405 |
| CIP，200..500ms减基线 | 3.144 | 5.408 | 5.414 |
| V3A，200..500ms减基线 | 2.023 | 2.616 | 2.622 |

V3A前半段仍是模拟高于基线、真实低于基线。最明显的CIP_1/V3A_3和CIP_4/V3A_4没有选择新u，抑制与反弹仍未解决。单元Fano也仍偏低：真实CIP/V3A约1.526/1.529，资源所选约0.814/0.919。可见本轮输入重分配改善某些峰，但没有全面恢复真实波动或响应形状。

![各组真实和模拟响应曲线](/Users/qinliu/PycharmProjects/HaiLab_research/results/simulation_network/mechanistic_resourcebalance/heldout_resourcebalance_curves.png)

## 验证和可解释范围

16例×(4内部候选×2图+2最终分支×4图)=256个新实际模拟，保存64内部与32最终原始档案及16输入平衡计划。64个最终weak_control TRAIN／OUTER实现与冻结weak_selected完整观察／隐藏事件及物理状态精确重放；各候选的输入资源、积分、κ、原／有效幅度、噪声、膜／突触／适应轨迹和最终状态均保存，物理与内部选择独立审计另行核验。

四尺度独立时间审计PASS：重建128个OUTER原始图实现、49,152个条件×尺度核分数、16组TRAIN带宽；从真实MAT和原始模拟事件独立复核首spike／无spike／计数分布。独立oracle只复用冻结精确指数内积原语，不调用主评分器的权重、距离、带宽或评分内部函数。主表与新时间复算320个标量最大差1.11e−16；独立形状诊断96个标量最大差4.55e−15。

父代回路、电流、条件／状态选择和本轮假设都来自反复探索的记录。新seed不是新动物或新生物学试次，图与折也有重叠。这个受限全局u检验支持部分相容性，不确定真实释放概率、输入衰减常数或唯一回路结构。文献中的输入衰减与回路适应是机制动机，不能把本项目刺激驱动qE或电荷补偿规则当成已经实测的脑机制。

[主运行清单](/Users/qinliu/PycharmProjects/HaiLab_research/results/simulation_network/mechanistic_resourcebalance/manifest.json) · [全部内部候选与限制](/Users/qinliu/PycharmProjects/HaiLab_research/results/simulation_network/mechanistic_resourcebalance/inner_candidates.csv) · [固定内部选择](/Users/qinliu/PycharmProjects/HaiLab_research/results/simulation_network/mechanistic_resourcebalance/selection.csv) · [最终TRAIN限制](/Users/qinliu/PycharmProjects/HaiLab_research/results/simulation_network/mechanistic_resourcebalance/final_training.csv) · [独立响应／形状诊断](/Users/qinliu/PycharmProjects/HaiLab_research/results/simulation_network/mechanistic_resourcebalance/validation_manifest.json) · [多尺度时间清单](/Users/qinliu/PycharmProjects/HaiLab_research/results/mechanistic_resourcebalance_timing/manifest.json) · [原始时间与首spike独立审计PASS](/Users/qinliu/PycharmProjects/HaiLab_research/results/mechanistic_resourcebalance_timing/raw_validation.json) · [诊断汇总JSON](/Users/qinliu/PycharmProjects/HaiLab_research/results/simulation_network/mechanistic_resourcebalance/diagnostic_summary.json)
