# E/I视觉招募：启动峰有所改善，峰后下冲仍未解释

2026-11-12。本轮完成四组记录、四折的16个局部回路比较，包含48个训练候选、96个固定版本留出模拟和144个配对刺激模拟。相对上一轮**同为local_only**的训练所选模型，新版本的留出群体曲线RMSE从 **9.92降至9.68 Hz/单元，改善2.5%**；启动峰绝对误差从 **32.90降至27.59 Hz/单元，改善16.2%**。

进步有限：第二组曲线略变差，9/16案例仍未通过训练平均率限制。本轮希望恢复的峰后下冲没有实现，晚期相对基线的误差反而增大。不能用启动峰更高或总体RMSE较低，代替完整响应和波动的检验。

## 模型与公平对照

所有输出仍由电导LIF膜电位越阈产生，包含模型E/I细胞、突触电导、阈值重置、不应期及传导延迟。测试输入只有已知视觉日程和背景噪声。没有真实spike前缀、经验PSTH输入或事后spike修补。

四组CIP/V3A规模仍为9/6、10/13、8/13、7/10。本轮只检验局部回路，保留原先的随机图、E/I先验身份、突触权重和训练选择的噪声，不进行六种跨区结构排名。三个版本都有相同六个电流参数：每区一个共享E/I基线、一个E视觉幅度、一个I视觉幅度。视觉幅度非负，不能直接输入负电流制造下冲。

| 固定版本 | E视觉驱动 | I视觉驱动 |
|---|---|---|
| 匹配自由度矩形对照 `rect_EI` | 即时矩形，E幅度独立 | 即时矩形，I幅度独立 |
| `recruitment_EI` | 资源qE衰减，恢复200 ms、u=4 | 资源qI恢复200 ms、u=1，再经过25 ms低通h |
| `fast_recruitment_EI` | 仅把qE恢复改为80 ms | 与上一行相同 |

资源满足 `τq dq/dt=1−q−uSq`，低通满足 `τh dh/dt=S qI−h`，视觉电流分别为`A_E S qE`及`A_I h`。每步使用精确指数级联解；状态在同一试次内持续运行，第二刺激前不重置。h是**外源驱动的招募假设**，不是新增的循环抑制群体；真正的抑制电导仍必须由模拟I细胞放电并沿现有连接产生。因此本轮同时改变了E/I输入资源和I输入时间过程，不能单独归因于抑制细胞的因果作用。

视觉皮层原始研究为比较这些机制提供一般依据，但没有给出本项目CIP/V3A的参数。猕猴V1研究表明不同类型抑制具有不同时间过程；小鼠胞内记录也显示兴奋、抑制输入可以有不同持续时间。另一些快速适应实验则支持兴奋与抑制输入共同衰减，不能把所有响应抑制都解释为额外抑制。[Smith等, 2006](https://pubmed.ncbi.nlm.nih.gov/16672656/) · [Haider等, 2013](https://www.nature.com/articles/nature11665) · [Li与Glickfeld, 2023](https://pmc.ncbi.nlm.nih.gov/articles/PMC10592405/)。完整证据与模型限制见[文献和原图检查](/Users/qinliu/PycharmProjects/HaiLab_research/results/mechanistic_inhibitory_recruitment_audit/literature_notes.md)。上述时间常数是固定候选值，不是CIP/V3A测量结果。

## 拟合使用了哪些真实信息

每区四个训练窗口率参与标定：−250–0 ms基线、50–100 ms早期、100–200 ms中段、200–500 ms晚期，共八个量。各残差按max(训练目标率,5 Hz)归一化。**这些粗时间形状已用于拟合**，不能说整条响应曲线都未被拟合；细时间箱、最大峰值、协方差、时滞和ISI没有用来修改参数或重新选择。

三版本使用相同初始六电流，以及相同29参数点评价预算：初值一次、四次有限差分LM更新，每次六个扰动和一个提案；每点评价两张固定训练图、每图24试次。所有提案、雅可比、接受／拒绝、阻尼、奇异值与边界状态均保存。没有为失败模型增加次数。

最终每版本用两图各576试次评价训练平均率和Fano。合格要求两区基线及完整0–500 ms四个平均率误差不超过max(1 Hz,10%目标)，模拟Fano有限，且Fano分布误差不超出新矩形对照的预设允许量。合格者按八窗口归一化RMSE选择；无合格者按四项平均相对率误差退回并标记。外层两个预定新图各192试次，全部固定候选及所选版本均保留。[固定协议](/Users/qinliu/PycharmProjects/HaiLab_research/simulation_network/mechanistic_recruitment_protocol_zh.md)

## 留出曲线：与上一轮的实际差距

黑线真实、灰线上一轮局部模型、紫线新匹配自由度矩形对照、绿线新训练选择。每格平均四折及两个图，全部使用相同10 ms显示箱。区域内合成细胞不与某个真实单元按索引配对。

![局部E/I网络的真实留出比较](/Users/qinliu/PycharmProjects/HaiLab_research/results/simulation_network/mechanistic_lif_recruitment/heldout_recruitment_brief.png)

| 版本 | 群体PSTH RMSE，Hz/单元 ↓ | 启动峰绝对误差，Hz/单元 ↓ | Fano分布W1 ↓ | ISI CDF误差，百分点 ↓ | 协方差归一化误差 ↓ |
|---|---:|---:|---:|---:|---:|
| 上一轮local_only所选 | 9.92 | 32.90 | 0.924 | 18.07 | 0.872 |
| 新矩形E/I对照 | 11.96 | 39.62 | 0.839 | 15.16 | 0.938 |
| 招募固定版本 | 9.35 | 24.85 | 0.899 | 16.63 | 0.876 |
| 快E招募固定版本 | 9.66 | 24.76 | 0.904 | 15.85 | 0.878 |
| **新训练所选** | **9.68** | **27.59** | **0.908** | **16.34** | **0.876** |

表中包括所有失败或退回结果。PSTH为0–500 ms两区10 ms曲线RMSE，先逐留出图计算再平均。峰值是50–150 ms内最大10 ms率，绝对误差先逐图计算，再平均两区。ISI比较五个固定短间隔阈值的CDF差。它们是生成输出的统计差异，**不是逐spike时间预测准确率**。

相对本轮匹配六参数矩形对照，所选版本的PSTH误差降低19.1%；相对上一轮局部模型仅降低2.5%。两种比较不能混淆：上一轮有四个输入参数、不同标定目标／预算和预热长度，属于描述性进展比较。上一轮跨六结构平均的10.16也不是本轮local_only的对应基准。

固定招募版本的外层RMSE低于训练所选结果，不能事后据此把所有案例改选为它。相对上一轮局部模型，新所选的Fano与ISI误差略有改善，协方差误差略升；相对新矩形对照，Fano与ISI反而较差。新增候选没有在所有统计量上一致占优。[逐图全部指标](/Users/qinliu/PycharmProjects/HaiLab_research/results/simulation_network/mechanistic_lif_recruitment/outer_metrics.csv) · [独立瞬态诊断](/Users/qinliu/PycharmProjects/HaiLab_research/results/simulation_network/mechanistic_lif_recruitment/independent_validation_summary.csv)

| 记录对 | 上一轮局部RMSE | 新所选RMSE | 相对变化 | 训练无合格候选 |
|---|---:|---:|---:|---:|
| CIP_1 / V3A_3 | 12.01 | 11.64 | 改善3.0% | 4/4 |
| CIP_2 / V3A_2 | 14.20 | 14.63 | 变差3.0% | 4/4 |
| CIP_3 / V3A_1 | 8.98 | 8.39 | 改善6.6% | 0/4 |
| CIP_4 / V3A_4 | 4.49 | 4.04 | 改善10.0% | 1/4 |

**峰后下冲仍是明确失败点。** 第一组CIP真实晚期相对基线为−4.36 Hz，新所选为+5.18；第二组V3A真实100–200 ms相对基线为−4.88，新模型为+3.18。虽然第三组CIP的峰值误差降到约1.20 Hz，其晚期相对基线仍偏高，不能仅展示这个成功峰值。

总体CIP晚期减基线的绝对误差从上一轮2.81升至5.30 Hz，V3A从1.19升至1.95。总体所选模型CIP完整响应率25.84、真实24.38 Hz；V3A为20.52、真实20.16。局部独立背景模型的跨区残差r仍低估：模拟0.020、真实0.114，本轮没有用跨区连接补救。[误差简图](/Users/qinliu/PycharmProjects/HaiLab_research/results/simulation_network/mechanistic_lif_recruitment/heldout_recruitment_errors.png)

## 九个失败案例意味着什么

16次选择为招募10次、快E招募4次、矩形2次。其中只有7例存在合格候选，9例执行退回。第一、二组全部四折及第四组第三折失败；这些案例中三个候选均没有同时闭合四个平均率，Fano无未定义值。第一组部分基线误差达2.65–5.09 Hz，超过约2.2 Hz阈值，不能当作微不足道的边界误差。

八窗口的归一化目标可以在基线、启动和晚期之间作折中；固定四步优化没有保证率约束。三个版本的合格数分别为3/16、7/16、7/16。因此尚不能把第一、二组的退回结果称为已验证的成功拟合，更不能把优化失败当作生物结构被排除。[48个候选](/Users/qinliu/PycharmProjects/HaiLab_research/results/simulation_network/mechanistic_lif_recruitment/training_candidates.csv) · [16次选择](/Users/qinliu/PycharmProjects/HaiLab_research/results/simulation_network/mechanistic_lif_recruitment/selection.csv)

192个有限差分雅可比均局部满秩，但条件数中位约118、最大约4541，说明部分参数方向仍不稳定。所选参数没有触及视觉700 pA或基线500 pA上界，部分I视觉幅度退到零；当前失败没有证据可归咎于上界太小。局部满秩也不证明全局参数唯一。

固定外层图中，112个模型E单元有37个没有直接I输入。图不随折改变，四折不是新增独立回路。增大现有I权重无法给这些单元增加缺失边。该限制、同区共享基线及输入动力学都可能影响下冲能力；本轮没有根据外层结果修补连接。[连接覆盖](/Users/qinliu/PycharmProjects/HaiLab_research/results/mechanistic_inhibitory_recruitment_audit/graph_inhibitory_coverage.csv)

## 单试次重复刺激的预测

固定第一折、两张原留出图及全部三个版本的已拟合参数，每图24试次。比较空白、仅首个100 ms脉冲、两个100 ms脉冲（空隙50/150/300 ms），以及连续200 ms输入，共144个模拟。两脉冲与连续版本保持相同总刺激时长。第二脉冲前qE、qI、h和神经元状态不重置。

首作用为首脉冲减空白；第二增量为配对减仅首脉冲，在各自100 ms到达窗口计算。下图为第二增量减首作用，负值表示第二作用较弱，平均四组与两个图；包含全部拟合失败版本。

![重复刺激的固定机制预测](/Users/qinliu/PycharmProjects/HaiLab_research/results/mechanistic_recruitment_pulses/paired_recruitment_effects.png)

| 机制 | CIP，50 / 150 / 300 ms | V3A，50 / 150 / 300 ms |
|---|---|---|
| 矩形E/I | +0.007 / +0.029 / +0.026 | −0.011 / −0.023 / −0.020 |
| 招募 | −0.691 / −0.393 / −0.181 | −0.472 / −0.292 / −0.140 |
| 快E招募 | −0.277 / −0.053 / −0.016 | −0.156 / −0.055 / −0.012 |

单位为每单元100 ms内spike数的反事实差。两个动态版本的平均结果显示短间隔抑制及随间隔恢复，快E版本恢复更快；这不能单独归因于I招募，因为E资源动力学也不同。当前没有对应的真实多脉冲数据，不能证明更多脉冲就更接近真实。模拟配对效应之比也不是普通实测生理PPR。[逐图脉冲作用与拟合标记](/Users/qinliu/PycharmProjects/HaiLab_research/results/mechanistic_recruitment_pulses/area_incremental_response.csv)

## 验证与后续问题

125项测试通过，包括精确资源／低通级联、时间常数相等极限、E/I电流映射、原引擎重放、突触延迟及相同29点评价预算。最终另独立重算16个缓存、48个训练候选、全部LM提案及接受过程、96个固定留出模拟的spike计数和128行含所选副本的指标。16份真实训练／测试计数、条件、分组、重复权重及目标从原始MAT独立重建一致。[主清单](/Users/qinliu/PycharmProjects/HaiLab_research/results/simulation_network/mechanistic_lif_recruitment/manifest.json) · [独立数值审计](/Users/qinliu/PycharmProjects/HaiLab_research/results/mechanistic_recruitment_audit/final_audit.json) · [原始数据核对](/Users/qinliu/PycharmProjects/HaiLab_research/results/simulation_network/mechanistic_lif_recruitment/raw_data_audit.json)

配对刺激的144份输出、全部生成CSV和主输入指纹均核对通过；独立从原始spike重建计数、PSTH与作用差，并检查配对的因果前缀和状态，见[配对验证](/Users/qinliu/PycharmProjects/HaiLab_research/results/mechanistic_recruitment_pulses/raw_validation.json)。运行前修正过一次缓存接口断言：主缓存保存完整潜在权重，局部模拟使用屏蔽跨区通道后的权重。修正仅把两者分别正确核对，发生在生成任何配对结果之前，没有修改主模拟、连接、参数或日程。

当前证据支持继续比较E/I输入动力学，但没有支持“已解释峰后下冲”或“已揭示真实结构”。下一步应先解决基线闭合与粗窗口目标的折中，并把抑制覆盖及未记录群体作为明确的竞争网络假设，而不是继续提高启动峰或只追加自由参数。所有旧结果与本轮冻结输出均保留。

[实现](/Users/qinliu/PycharmProjects/HaiLab_research/analysis/mechanistic_lif_recruitment.py) · [独立诊断与比较](/Users/qinliu/PycharmProjects/HaiLab_research/analysis/mechanistic_recruitment_validation.py) · [配对刺激实现](/Users/qinliu/PycharmProjects/HaiLab_research/analysis/mechanistic_recruitment_pulses.py)
