# 自主机制网络：首次真实标定、结构恢复检查与多脉冲预测

本轮完成了真正电导型 LIF 网络的真实数据标定。六种结构、四组记录、四个留出折共 96 个拟合，包含 384 个训练候选与 192 个留出图模拟。网络从刺激前自行运行，只接受背景电流和已知矩形视觉输入，产生完整的 0–500 ms 响应。没有输入真实的前 100 ms spike、真实试次增益或经验 PSTH 曲线。

目前平均放电率大体标定到了正确范围，但模型尚未充分解释真实响应，尤其缺少真实记录中强烈的启动瞬态和随后回落。因此本轮没有选出真实 CIP–V3A 连接结构。

## 固定程序与可复现性

四组 CIP/V3A 单元数仍为 9/6、10/13、8/13、7/10。E/I 身份是模拟假设。六类结构为局部 E/I、共同输入、V3A→CIP、CIP→V3A、双向、双向加共同输入。每类使用相同的四个区域电流参数、四种 OU 电流候选、参数边界和模拟预算。

电流只按训练基线与响应平均率标定；背景波动候选再按训练单元 Fano 分布选择。PSTH 时间形状、跨区协方差、时滞和放电间隔均不参与选择。真实与模拟使用相同的条件／导出组去均值算子。训练图与两个新留出图分开，图种子不按结果挑选。

模拟 −500–500 ms，前 250 ms 为不计分预热；基线为 −250–0 ms，响应为 0–500 ms。统一 50 ms 视觉输入到达延迟是模型假设，未预先给两区加入相对延迟。按原始 30 kHz 时钟处理真实数据，重复导出行使用逆重复权重。首轮混合 96 个刺激条件，不解释各条件的调谐。完整预设见 [拟合协议](/Users/qinliu/PycharmProjects/HaiLab_research/simulation_network/mechanistic_fit_protocol_zh.md)。

88/96 个所选拟合通过全部四个训练平均率检查。8 个未通过者都在第四组，四个背景候选的 Fano 都可计算，但没有候选使所有平均率进入预设范围。所选版本的最大绝对率误差为 1.042–1.289 Hz，相应低率检查阈值为 1 Hz。失败记录、退回规则及全部候选均保留，没有额外手工重试；不能把这些优化未达标案例解释为结构被生物学排除。

## 留出响应：均值接近，时间形状仍明显不同

四组与四折等权平均，CIP 真实 0–500 ms 放电率为 24.38 Hz/单元，六类模型为 25.54–26.41；V3A 真实为 20.16，模型为 20.91–21.60。均值相近并没有保证响应过程相近：真实启动峰远高于模型，部分脑区还有启动后的下冲。图中黑线为真实记录，彩线为六种机制结构；两者均以相同 10 ms 显示箱呈现。

![四组真实响应和六类自主 LIF 网络](/Users/qinliu/PycharmProjects/HaiLab_research/results/simulation_network/mechanistic_lif_fit/heldout_population_curves.png)

| 结构 | 区域 PSTH RMSE（Hz/单元）↓ | 单元 Fano 分布 W1 ↓ | 群体协方差归一化误差 ↓ | 模型跨区残差 r；真实平均 0.114 |
|---|---:|---:|---:|---:|
| 局部 E/I | 11.83 | 0.932 | 0.844 | 0.013 |
| 共同输入 | 11.78 | 0.994 | 1.711 | 0.728 |
| V3A→CIP | 11.93 | 0.963 | 0.874 | 0.150 |
| CIP→V3A | 11.91 | 0.992 | 0.914 | 0.158 |
| 双向 | 12.04 | 1.034 | 0.944 | 0.278 |
| 双向＋共同输入 | 11.94 | 0.924 | 1.616 | 0.829 |

表中先逐留出图、逐折计算，再平均四组；图中先合并平均曲线，因此图上差异不等同于表中逐图误差。Fano 比较的是区域内单元分布，不把合成单元与某个真实神经元按任意索引配对。PSTH 误差使用 10 ms 评分箱，独立补充诊断的 5 ms 误差数值属于不同分辨率。

单元波动没有在各脑区一致恢复。例如第二组 V3A 的模拟 Fano 中位数约 4.39，真实约 2.16；第三组 V3A 的模拟约 0.27–0.30，真实约 1.52。五个固定真实间隔阈值（<1、<2、<5、<10、<20 ms）的平均 CDF 误差仍为 17.9–18.3 个百分点。当前 2 ms 不应期与 0.2 ms 积分步长使最早可能生成的下一个 spike 相隔 2.2 ms，也不能解释所有实际短间隔。

这些结果说明，在当前固定权重、时间常数、同区恒定电流和四种噪声候选下，改变跨区拓扑不足以补上真实启动爆发和时间形状。它没有排除整个 LIF 模型类别，也没有指定缺少哪一种细胞或突触机制。[完整留出指标](/Users/qinliu/PycharmProjects/HaiLab_research/results/simulation_network/mechanistic_lif_fit/summary.csv) · [逐图结果](/Users/qinliu/PycharmProjects/HaiLab_research/results/simulation_network/mechanistic_lif_fit/outer_metrics.csv)

## 跨区统计目前不能决定连接方向

固定共享比例 0.35 的两类模型明显高估跨区共同波动；这只说明这组较强共同输入设定不合适，不能排除更弱或有到达时差的共同输入。两个单向模型的平均 r 都更接近真实，但它们在完整协方差、瞬态和间隔上仍有偏差，不能凭一个 r 判断方向。

另在 5 ms 箱上逐时间去除条件与导出组效应，再计算 corr[CIP(t), V3A(t+lag)]。负 lag 表示 V3A 较早，正 lag 表示 CIP 较早。模拟常出现比真实更强的窄峰或振荡；没有用这些曲线调整参数。

![未参与拟合的跨区残差时滞比较](/Users/qinliu/PycharmProjects/HaiLab_research/results/simulation_network/mechanistic_lif_fit/heldout_residual_lag.png)

模型中的共同输入目前没有跨区到达时差，局部电导、跨区电导、突触延迟、E/I 比例和膜参数也都是固定设定；这些尚未被识别为真实参数。完整网络目前仍与观测样本同样小，没有加入未记录的隐藏群体。每组只有两个训练潜在图和两个新潜在图，四个折与六类结构重复使用这些图，并非每一行输出都是一个独立皮层回路。[独立时滞与协方差诊断](/Users/qinliu/PycharmProjects/HaiLab_research/results/simulation_network/mechanistic_lif_fit/independent_validation_summary.csv)

## 已知模拟结构能否被辨认

作为受限的结构恢复检查，使用每类模型的两个训练图，把各自六组模拟试次拆为三个平衡的两组子集。十个预设特征只包含调整 Fano、率归一化的群体方差、跨区计数相关和五种残差时滞相关，不使用原始平均率或 PSTH。标准化和最近类别中心全部由模拟训练样本估计，再预测两个新图的结构标签。分类器不读取真实神经数据。

192 个模拟测试案例中正确 180 个，宏平均分类率为 **93.75%**；576 个训练与 192 个测试特征向量均有效，没有丢弃失败案例或无法分类案例。图中的错误主要发生在单向和双向类之间。

![六类已知模拟结构的恢复混淆](/Users/qinliu/PycharmProjects/HaiLab_research/results/mechanistic_lif_recovery/synthetic_family_confusion.png)

93.75% 是这六个受限生成家族之间的分类率，不是识别真实回路的准确率。各类的已标定电流和噪声参数也可能留下可分类的参数特征。四折重复使用潜在图，192 个案例仅涉及八个新潜在图，不是 192 个独立回路；没有做独立案例显著性检验。缺少有时差的共同输入、隐藏神经元及其他突触／细胞模型等替代结构。由于当前六类模型尚未充分解释真实响应，没有将该分类率当作真实结构的认定。[恢复检查说明与指纹](/Users/qinliu/PycharmProjects/HaiLab_research/results/mechanistic_lif_recovery/manifest.json) · [逐案例结果](/Users/qinliu/PycharmProjects/HaiLab_research/results/mechanistic_lif_recovery/predictions.csv)

## 单试次增加脉冲数的机制预测

固定第一折训练所得参数，保留全部四组、六种结构和两个已指定的新图。每图运行 48 个新背景噪声试次，刺激脉冲间隔为 250 ms，输入统一延迟 50 ms。比较 1、2、4 个脉冲：一组固定每个脉冲 80 ms，另一组固定总输入时长 320 ms。后者在固定电流幅值下保持总输入电荷，不能称为严格保持电能。

增加脉冲数同时增加总时长时，四脉冲相对一脉冲平均增加约 1.41–1.60 spike/单元；固定总时长后，六类模型跨四组、两脑区及两个图的平均差异仅为 −0.006 至 +0.027 spike/单元。在分别看 CIP 与 V3A 时，变化约 −0.031 至 +0.035，方向因结构与记录配置而异。这些小效应不能当作稳健的生物学机制判别证据。

![固定单脉冲宽度与固定总时长的对照](/Users/qinliu/PycharmProjects/HaiLab_research/results/simulation_network/mechanistic_lif_fit_pulses/pulse_duration_controls.png)

本批没有匹配的真实多脉冲响应，因而这些是外推预测，没有证明脉冲更多就更接近真实，也没有测量真实多脉冲预测准确率。当前模型没有适应变量或短时突触可塑性；脉冲效应来自现有膜电位、突触、电流背景和回路动力学。脉冲 Fano 是单个已知日程下 48 次重复的样本方差／均值，与主拟合中条件／导出组控制后的 Fano 定义不同。[脉冲计数与波动](/Users/qinliu/PycharmProjects/HaiLab_research/results/simulation_network/mechanistic_lif_fit_pulses/area_count_metrics.csv) · [脉冲运行验证](/Users/qinliu/PycharmProjects/HaiLab_research/results/simulation_network/mechanistic_lif_fit_pulses/validation.json)

## 验证与下一项机制问题

全仓库 106 项测试通过，包括 LIF 物理单位、阈值／重置、延迟、不应期、试次重置、观测子集、训练数据排除、标定预算、率闭合和 Fano 分布选择。独立审计重算了全部 384 个训练候选的均值、Fano、协方差、目标更新和 96 个选择；全部来源与输出指纹有效。全部 96 个真实留出 5 ms 计数数组从原始 MAT 时间戳独立重建，完全一致。补充时滞诊断由冻结输出独立计算。

多脉冲共运行 240 个不同日程／图配置的模拟，保存 288 个带日程标签的文件；这些配置重用图和配对噪声流，并非 240 个统计独立回路。四脉冲在两种时长对照下是同一日程，验证为完全相同。全部脉冲计数、Fano 和曲线都从稀疏 spike 独立重算，模拟输入前的活动也保持配对。历史源文件与历史结果保留。

下一项需要检验的是能否由机制产生真实的启动瞬态、随后抑制／适应和短间隔，而不是进一步靠输入曲线修补形状。可围绕 E/I 招募、输入适应和突触动力学提出新候选；本轮尚不能确定哪一个必要。待这些模型同时解释真实响应和波动，再扩大替代结构与隐藏网络的恢复检查，才适合推进真实系统结构的解释。

[拟合实现](/Users/qinliu/PycharmProjects/HaiLab_research/analysis/mechanistic_lif_fit.py) · [主运行清单](/Users/qinliu/PycharmProjects/HaiLab_research/results/simulation_network/mechanistic_lif_fit/manifest.json) · [机制研究主线](/Users/qinliu/PycharmProjects/HaiLab_research/simulation_network/mechanistic_direction_zh.md)

```bash
OPENBLAS_NUM_THREADS=1 python analysis/mechanistic_lif_fit.py --workers 2
OPENBLAS_NUM_THREADS=1 python analysis/mechanistic_lif_validation.py
OPENBLAS_NUM_THREADS=1 python analysis/mechanistic_lif_fit_visual.py
OPENBLAS_NUM_THREADS=1 python analysis/mechanistic_lif_recovery.py
OPENBLAS_NUM_THREADS=1 python analysis/mechanistic_lif_recovery_visual.py
OPENBLAS_NUM_THREADS=1 python analysis/mechanistic_lif_fit_pulses.py --workers 2 --trials 48
OPENBLAS_NUM_THREADS=1 python analysis/mechanistic_lif_pulse_visual.py
```
