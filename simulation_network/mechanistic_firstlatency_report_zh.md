# 直接按首个spike时间分布选择：有改善，仍有明显差距

本轮直接改善了首个spike时间分布：留出组5..150ms密集CDF误差从 **10.596降到10.014个百分点**，下降0.582个百分点，约5.50%。旧八阈值CDF误差也从 **9.236降到8.720个百分点**。13个实际改变的配对／折案例都改善了主要首发指标，另外3例保留原模型。

改善幅度仍有限，尤其前25ms过早发放没有解决。完整TRAIN的16例中只有9例继续通过本轮全部容差，7例失败并原样保留；整体spike分布MMD和群体曲线误差略差。因此不能称为全面更好、独立泛化证明，或逐spike毫秒级预测成功。

## 从训练数据发现的问题

上一轮只读内部诊断显示：模拟在视觉输入到达前的25ms，就比真实数据多约11–14个百分点的观察单元×试次已经出现首spike。仅改变视觉到达时间无法改变这段已经发生的过程。原有资源u4/6/8/12候选在原资格不变时，改按旧首发CDF评价会在16例全部选择u4；提高早期输入峰通常使首发更早，并没有解决首发误差。

六组TRAIN中，两区平均基线率接近，但记录单元之间的平均率差异远大于模型；真实短窗内多spike也明显更多。基线异质性是本轮预先规定的机制候选。它是合成单元的兴奋性差异，不把某个模拟单元对应到某个真实神经元，也不能仅凭相似输出认定为真实细胞参数。

## 九个固定候选和自主网络

参考网络为上一轮每例资源所选模型。本轮保留其资源u、固定视觉幅度κ、条件增益、共享状态、膜／突触／适应动力学、输入形状、回路与权重；四同步配对分别模拟，仍有9/6、10/13、8/13、7/10个观察单元和每组20个隐藏单元。不同会话没有拼接，记录单元之间没有臆定的直接突触身份。真实spike不作为网络输入，所有输出均由网络自身积分越阈生成。

候选按固定顺序为：

1. 参考OFF；
2. 只把CIP视觉指令提前或延后4ms；
3. 只把V3A视觉指令提前或延后4ms；
4. 观察单元持续基线电流偏置标准差20/40/60/80pA。

没有组合两区时移，也没有把时移与基线异质性联合优化。基线偏置用每个观察区内中心化、标准化的等距秩生成，再由图种子+88100001排列；候选之间沿用同一排列，只缩放幅度。从预热开始持续施加，名义区域平均电流保持不变，输出平均率仍需检查。隐藏单元没有直接添加该偏置，但可受既有回路影响。±4ms改变已知输入到达，事件锚点不动，固定κ也不重新归一。

[计算前固定协议、文献动机与范围](/Users/qinliu/PycharmProjects/HaiLab_research/simulation_network/mechanistic_firstlatency_protocol_zh.md) · [上一轮资源结果](/Users/qinliu/PycharmProjects/HaiLab_research/simulation_network/mechanistic_resourcebalance_report_zh.md) · [首发指标和预定选择规则](/Users/qinliu/PycharmProjects/HaiLab_research/analysis/mechanistic_firstlatency_metrics.py)

## 主要指标到底是什么

每个观察单元×试次取事件118后0≤t<500ms的首spike，未发放记为无穷。真实与模拟不逐细胞配对。条件和导出组等权，额外重复行保留逆重复权重，区域内单元等权；先分别计算每张图的概率误差，再平均图和区域。

主要指标是5、10、…、150ms共30个固定阈值的CDF绝对误差平均。另报告旧25/50/75/100/150/200/300/500ms八阈值、5..500ms全窗和无spike概率误差。25ms后条件CDF为`[F(t)−F(25ms)]/[1−F(25ms)]`，在30..150ms评价，用于检查尚未首发的子群，而不是把前25ms错误掩去。

这些误差的单位是概率或百分点，**不是spike时间相差多少毫秒，也不是预测准确率**。首发包含自发活动，不等于视觉诱发响应起始潜伏期。指标聚焦首个spike，不等于所有spike的完整时间结构。

## 留出组：首发指标改善，其他指标有取舍

| 指标，16例×两图平均 | 资源对照 | 本轮首发所选 |
|---|---:|---:|
| 主要5..150ms首发CDF误差，百分点 | 10.5964 | 10.0140 |
| 旧八阈值首发CDF误差，百分点 | 9.2361 | 8.7196 |
| 5..500ms首发CDF误差，百分点 | 6.8720 | 6.4833 |
| 25ms后条件首发CDF误差，百分点 | 12.8530 | 11.6342 |
| 无spike概率绝对误差，百分点 | 3.1037 | 2.9805 |
| 5ms原始试次联合MMD | 0.061633 | 0.062101 |
| 群体PSTH RMSE，Hz/观察单元 | 6.2156 | 6.2248 |
| 归一化早峰高度误差 | 0.3433 | 0.3453 |
| 群体峰时间误差，ms，10ms箱 | 3.1250 | 3.4375 |
| 归一化分段峰后对比误差 | 0.5051 | 0.5021 |
| 完整2×2协方差矩阵误差 | 0.7576 | 0.7525 |
| 每图跨区r绝对误差 | 0.1256 | 0.1237 |
| Fano分布W1 | 0.8914 | 0.8670 |
| ISI CDF误差，百分点 | 16.3459 | 16.0032 |

两区主要首发误差分别改善：CIP **8.652→8.061个百分点**，V3A **12.541→11.967个百分点**。完整spike分布MMD略升，并不与首发CDF下降矛盾：两个指标评价不同统计对象。MMD是原始试次先计算两区联合RBF核再加权，使用既有真实TRAIN带宽；它不是首发CDF，也不能换算成毫秒误差。

按最终选出的机制分组，8例基线异质性案例的主要误差均值11.441→10.330个百分点；5例时移案例9.932→9.846个百分点；3例OFF不变。分组由同一内部选择产生，案例起始误差、回路和数据不同，这个描述性差异不能当成基线机制优于时移机制的因果证据。

![真实和模拟首发CDF及有符号误差](/Users/qinliu/PycharmProjects/HaiLab_research/results/mechanistic_firstlatency_diagnostics/firstlatency_cdf.png)

## 前25ms仍然过多单元先发

在留出组，25ms时真实CDF为CIP30.894%、V3A25.649%；模拟对照为42.139%、39.834%，本轮为41.558%、39.704%。也就是CIP有符号偏差从 **+11.245降到+10.664个百分点**，V3A从 **+14.185降到+14.054个百分点**。前25ms差距只小幅缩小，仍然显著可见；主要指标改善不能解释为这一基础问题已解决。

所有单区时移候选在同种子参考下，完整观察／隐藏事件和物理状态到25ms精确一致，因输入在此后才到达。其首发收益主要来自后续时间段。对25ms尚未首发子群的条件CDF也改善，但这不会修复已在25ms前发生的过早首发。

## 单元差异更接近，短窗spike聚集仍不足

下表是完整六组TRAIN的−250..0ms原始事件诊断，按案例和图平均。标准差是同一区域不同单元的平均放电率差异，不是试次Fano，也没有真实／模拟细胞身份配对。

| 区域／统计 | 真实 | 资源对照 | 首发所选 |
|---|---:|---:|---:|
| CIP平均基线率，Hz | 17.188 | 17.471 | 17.699 |
| V3A平均基线率，Hz | 16.351 | 16.613 | 16.571 |
| CIP单元平均率标准差，Hz | 9.193 | 1.430 | 3.447 |
| V3A单元平均率标准差，Hz | 8.412 | 1.421 | 3.797 |
| CIP单元基线率分布W1，Hz | — | 6.691 | 5.482 |
| V3A单元基线率分布W1，Hz | — | 5.831 | 4.369 |

基线异质性确实增加了模拟单元间的差异，分布距离下降，但仍远窄于真实。平均电流中心化不保证非线性网络平均率完全不变，故率限制始终保留。

![六组TRAIN基线平均率、单元差异与分布距离](/Users/qinliu/PycharmProjects/HaiLab_research/results/mechanistic_firstlatency_diagnostics/firstlatency_baseline.png)

完整TRAIN的固定[0,25ms)单元×试次计数进一步显示，同样平均spike数可对应不同的时间聚集：

| 区域／25ms计数统计 | 真实 | 资源对照 | 首发所选 |
|---|---:|---:|---:|
| CIP平均spike数 | 0.4446 | 0.4402 | 0.4438 |
| V3A平均spike数 | 0.3926 | 0.4155 | 0.4134 |
| CIP至少2个spike的比例 | 9.533% | 1.845% | 2.133% |
| V3A至少2个spike的比例 | 8.286% | 2.130% | 2.562% |

−100..0ms分成四个固定25ms窗，也存在同方向的聚集不足。这里是完整TRAIN、半开计数窗口，与上节留出组阈值CDF分别定义，不能混成同一组数。它说明均值和单元率差异不足以完整刻画短时发放；静态兴奋性异质性不是已证实的唯一原因，也没有充分恢复真实短窗spike聚集。

## 预先限制取舍，没有最终补救重选

在六TRAIN组中的固定两组评价九候选，另外四组提供已冻结条件系数和核带宽。两张TRAIN图各192试次，所有候选共享匹配噪声流。保留相对参考的基线／刺激后率、有限Fano、Fano分布限制及有限依赖／形状统计。本轮计算前规定如下最大允许误差增量，合格后才最小化主要首发CDF：

| 指标 | 相对参考最大增量 |
|---|---:|
| 5ms MMD | 0.001 |
| 跨区r绝对误差 | 0.02 |
| 完整协方差矩阵误差 | 0.05 |
| 群体峰时间误差 | 2.5ms |
| 归一化峰高误差 | 0.04 |
| 峰后分段对比误差 | 0.04 |
| 旧八阈值CDF误差 | 0.05个百分点 |
| 无spike概率误差 | 0.5个百分点 |

容差是探索选择规则，不是从文献确定的生理误差界。最终六TRAIN和OUTER只报告，**没有在看到结果后再筛掉失败案例、改回OFF或第二次选参数**。最终9例通过全部限制，7例失败：6例仅MMD超过本轮相对界，1例仅旧CDF超过界。以下主要CDF数字来自OUTER；资格来自完整TRAIN，两个数据分区不能混用。

| 配对／折 | 内部固定选择 | 主要CDF误差，对照→新，百分点 | 最终TRAIN资格 |
|---|---|---:|---|
| CIP_1/V3A_3／0 | OFF | 7.132→7.132 | 合格 |
| CIP_1/V3A_3／1 | CIP提前4ms | 9.489→9.310 | 合格 |
| CIP_1/V3A_3／2 | OFF | 5.312→5.312 | 合格 |
| CIP_1/V3A_3／3 | 基线SD40pA | 10.416→9.520 | MMD失败 |
| CIP_2/V3A_2／0 | 基线SD20pA | 15.822→15.609 | 合格 |
| CIP_2/V3A_2／1 | 基线SD60pA | 14.893→13.049 | MMD失败 |
| CIP_2/V3A_2／2 | V3A延后4ms | 15.249→15.237 | 合格 |
| CIP_2/V3A_2／3 | V3A延后4ms | 13.595→13.542 | 合格 |
| CIP_3/V3A_1／0 | 基线SD40pA | 13.823→13.376 | MMD失败 |
| CIP_3/V3A_1／1 | 基线SD80pA | 11.448→9.538 | MMD失败 |
| CIP_3/V3A_1／2 | 基线SD80pA | 8.950→6.802 | MMD失败 |
| CIP_3/V3A_1／3 | 基线SD40pA | 9.725→8.816 | MMD失败 |
| CIP_4/V3A_4／0 | 基线SD20pA | 6.451→5.930 | 合格 |
| CIP_4/V3A_4／1 | CIP延后4ms | 6.157→6.009 | 合格 |
| CIP_4/V3A_4／2 | CIP提前4ms | 5.168→5.130 | 旧CDF失败 |
| CIP_4/V3A_4／3 | OFF | 15.914→15.914 | 合格 |

这13例改善是已固定选择的留出结果，但既有回路、参数和机制假设都经历多轮探索，现有折也反复使用。重复图和重叠折不等于13个独立动物；最终资格不等于未见数据泛化证明。

![群体曲线的同步检查](/Users/qinliu/PycharmProjects/HaiLab_research/results/mechanistic_firstlatency_diagnostics/firstlatency_population.png)

## 原始事件核对与范围

本轮实际运行352次：16例×9内部候选×两图，加16例新所选×四个完整TRAIN／OUTER实现；保留144内部档案与16新最终档案。最终参考是上一轮已验证资源所选原始档案，明确标记缓存，没有计为新模拟。OFF所选也实际运行，并与父代完整观察／隐藏事件和状态精确重放；时移候选另核对25ms以前不变。

独立首发诊断已PASS：从64个OUTER原始图实现重新提取首spike，核验12,800个CDF概率及320个主要／旧量表／条件／全窗／无spike指标，主表最大差1.11e−16。保存的首spike数组、100阈值CDF及完整TRAIN单元基线率也与原始事件核对。短窗聚集和基线率分布由原始TRAIN事件重建，没有调用模拟器、重新拟合或重新选模。

这些结果支持“合成单元间兴奋性差异与局部输入到达时间可部分改变首发分布”的相容性。首个spike稍近、完整spike结构略有取舍、前25ms和短时聚集仍差，是本轮同时存在的事实；输出相似性不能唯一识别真实脑结构。

[主运行清单](/Users/qinliu/PycharmProjects/HaiLab_research/results/simulation_network/mechanistic_firstlatency/manifest.json) · [内部全部候选](/Users/qinliu/PycharmProjects/HaiLab_research/results/simulation_network/mechanistic_firstlatency/inner_candidates.csv) · [固定选择](/Users/qinliu/PycharmProjects/HaiLab_research/results/simulation_network/mechanistic_firstlatency/selection.csv) · [最终TRAIN全部资格](/Users/qinliu/PycharmProjects/HaiLab_research/results/simulation_network/mechanistic_firstlatency/final_training.csv) · [机制与结果汇总诊断](/Users/qinliu/PycharmProjects/HaiLab_research/results/mechanistic_firstlatency_diagnosis.json) · [网络物理与选择独立审计PASS](/Users/qinliu/PycharmProjects/HaiLab_research/results/mechanistic_firstlatency_audit/final_audit.json) · [独立诊断清单](/Users/qinliu/PycharmProjects/HaiLab_research/results/mechanistic_firstlatency_diagnostics/manifest.json) · [原始首发核对PASS](/Users/qinliu/PycharmProjects/HaiLab_research/results/mechanistic_firstlatency_diagnostics/raw_validation.json) · [完整CDF与有符号差](/Users/qinliu/PycharmProjects/HaiLab_research/results/mechanistic_firstlatency_diagnostics/first_cdf.csv) · [基线短窗聚集](/Users/qinliu/PycharmProjects/HaiLab_research/results/mechanistic_firstlatency_diagnostics/train_clustering.csv)
