# CIP–V3A 分段群体波动与 5 ms 放电预测

## V6 在留出记录上更接近哪些统计量

V6 保留 CIP 与 V3A 全部四组同步记录，每组网络分别为 15、23、21、17 个单元。冻结 V5 的网络、刺激输入模板和逐单元增益分布。在同一试次内使用同一组高斯随机数，让两个脑区群体增益的协方差在 0–150 ms 与 150–500 ms 分别可调。150 ms 是根据此前残差检查选定的探索性分界。0、150、500 ms 后各用 20 ms 过渡，对潜在协方差矩阵插值并保持每个单元的潜在增益边缘分布。500–520 ms 逐步返回 V5 增益设置。

每折使用六个完整区块拟合、两个完整区块测试。每折用 14 次配对训练模拟估计局部响应，用另 6 次配对训练模拟在基线、半步和全步中选择，限制对训练 PSTH、单元 Fano、跨时间段协方差和整窗协方差的影响。最终 11 折取全步、4 折取半步、1 折保留 V5。外层测试每折使用两组与 V5 相同的模拟种子。

对每个区块与刺激组合的计数先扣除条件及区块效应，然后计算早期 CIP、早期 V3A、后期 CIP、后期 V3A 四个群体计数的协方差。以真实记录各项标准差的乘积归一化矩阵元素，再求 Frobenius 误差。表中等权平均四组、四折和两次模拟；折数先在折内平均两次模拟再比较。

| 留出协方差误差，越低越接近 | V5 | V6 | V6 改善的折数 |
|---|---:|---:|---:|
| 联合 4×4 矩阵 | 1.022 | 0.930 | 11/16 |
| 0–150 ms | 0.589 | 0.490 | 12/16 |
| 150–500 ms | 0.533 | 0.521 | 12/16 |
| 早期 × 后期 | 0.394 | 0.368 | 10/16 |
| 整段 0–500 ms | 0.458 | 0.466 | 8/16 |

第二组改善最大，早期误差从 0.806 降到 0.498。第三组早期误差下降，后期误差从 0.447 升到 0.493，整段从 0.543 升到 0.590。第三组早期 V3A 与晚期 CIP 的平均协方差在记录中约为零，V6 从 V5 的 0.183 降到 0.124 spike 数²，仍有偏差。第四组总体变化很小。各阶段协方差的绝对值和误差可按组、折、模拟种子核对。[分段指标](/Users/qinliu/PycharmProjects/HaiLab_research/results/simulation_network/phase_gain/pair_metrics.csv) · [协方差分量](/Users/qinliu/PycharmProjects/HaiLab_research/results/simulation_network/phase_gain/covariance_entries.csv)

整段跨区协方差平均绝对误差从 0.387 升到 0.421 spike 数²。群体 PSTH RMSE 为 3.441 → 3.443 Hz/单元，130–190 ms 的单元 PSTH RMSE 为 6.443 → 6.442 Hz，调整后的 Fano 误差为 0.2318 → 0.2319，首 spike 分布的平均绝对 CDF 差为 0.03769 → 0.03753。[脑区指标](/Users/qinliu/PycharmProjects/HaiLab_research/results/simulation_network/phase_gain/area_metrics.csv)

![四组留出记录的分段和整段协方差误差](/Users/qinliu/PycharmProjects/HaiLab_research/results/simulation_network/phase_gain/heldout_phase_gain.png)

## 真实记录的 5 ms 条件预测

沿用 10 ms 完整模型的自身、同区和跨区放电历史，以及刺激前和刺激初期状态特征。固定历史的物理时长，把更新频率提高到每 5 ms。用训练 PSTH 的半箱比例拆分旧模型的 10 ms 期望计数，再让两个模型预测完全相同的 5 ms 留出计数。旧模型的两个半箱共用一次历史更新，新模型可以用第一半箱观察到的 spike 更新第二半箱的预测。两种模型都按 Poisson 计数评分。

| 评分窗口 | 原生 5 ms 相对拆分 10 ms 的增益（bit/spike） |
|---|---:|
| 0–500 ms | +0.01104 |
| 200–500 ms | +0.00991 |
| 每个原 10 ms 箱的前半 | +0.00195 |
| 每个原 10 ms 箱的后半 | +0.02014 |

四组各四折的整体增益均为正。二元占用 Brier 得分从 0.08677 降到 0.08650。5 ms 内有至少两个 spike 的箱占 0.925%，拆分 10 ms 和原生 5 ms 模型分别预测 1.114% 和 1.129%，细化时间后仍有多 spike 概率校准偏差。半箱差异同时包含时间分辨率、重新拟合与历史更新频率的影响。预测以已观察到的同试次放电历史为条件，V6 的自由运行模拟则从随机种子独立生成 spike 序列。[预测指标](/Users/qinliu/PycharmProjects/HaiLab_research/results/simulation_network/fine_forecast/summary.csv)

## V7 测试早晚阶段共享多少群体波动

冻结 V6 的各时点潜在协方差、刺激驱动和网络，仅让晚期的两个群体模式部分使用独立随机状态。每折在六个训练区块用两组配对模拟比较四个共享程度（1、0.67、0.33、0）。以早期 × 晚期协方差误差选择，同时限制训练的持续段与整段协方差、Fano 和单元 PSTH 误差。10 折保留 V6，6 折选择 0.67。32 个留出 V6 结果重放一致，V7 的早期协方差在所有留出模拟中精确匹配 V6。

| 留出指标 | V6 | V7 |
|---|---:|---:|
| 早期 × 后期协方差误差，四组平均 | 0.368 | 0.364 |
| 早期 × 后期协方差误差，第二组 | 0.378 | 0.356 |
| 联合 4×4 矩阵误差，四组平均 | 0.930 | 0.923 |
| 整段 0–500 ms 协方差误差，四组平均 | 0.466 | 0.457 |
| 群体 PSTH RMSE（Hz/单元），四组平均 | 3.443 | 3.444 |

改变设置的六折里，早期 × 后期误差三折下降、三折上升。第二组选用 0.67 的两折都改善。第三组四折均保留 V6，整段误差仍约 0.590。V7 的整段平均误差回到 V5 的水平（0.458），分段联合误差低于 V5（1.022）。共享参数描述模型中两个潜在群体模式的统计依赖。两区的共享程度只能一起改变，阶段间独立性也受逐单元状态及网络历史影响。[V7 留出结果](/Users/qinliu/PycharmProjects/HaiLab_research/results/simulation_network/gain_persistence/pair_metrics.csv) · [训练选择](/Users/qinliu/PycharmProjects/HaiLab_research/results/simulation_network/gain_persistence/training_selection.csv)

![四组的早晚协方差误差与 5 ms 预测得分](/Users/qinliu/PycharmProjects/HaiLab_research/results/simulation_network/figures/cip_v3a_heldout_brief.png)

[矢量图 PDF](/Users/qinliu/PycharmProjects/HaiLab_research/results/simulation_network/figures/cip_v3a_heldout_brief.pdf)

## 单个 spike 的时间有多接近

重放 V7 的 32 次留出模拟。刺激后 0–500 ms 内，按同一记录单元和刺激条件跨两个留出区块配对。V7 与真实记录按两个区块方向比较，并平均两次模拟。重复导出行在各条件与区块格内等权。各试次内一对一匹配时间差在容差内的 spike，汇总配对数后计算 F1（匹配数的两倍除以两边的 spike 总数）。

| 时间容差 | V7 与真实记录 | 两次真实记录 |
|---|---:|---:|
| ±1 ms | 9.08% | 10.32% |
| ±2 ms | 15.69% | 17.72% |
| ±5 ms | 28.36% | 30.80% |
| ±10 ms | 40.42% | 42.67% |

V7 的总 spike 数比匹配的真实记录高约 0.55%。脑区平均 PSTH 和逐单元 PSTH 的留出 RMSE 分别为 3.44 和 7.68 Hz，首 spike 累积概率平均相差 3.76 个百分点。真实重复的匹配分数描述这批记录的重测一致性。V7 的 spike 序列独立生成，时间重合还受刺激锁定的放电率影响。[逐 spike 匹配汇总](/Users/qinliu/PycharmProjects/HaiLab_research/results/simulation_network/spike_agreement/summary.csv) · [分折结果](/Users/qinliu/PycharmProjects/HaiLab_research/results/simulation_network/spike_agreement/fold_metrics.csv)

## V8 修正按注视距离分组的时间曲线

保留 V7 的连接、潜在增益和刺激驱动。用六个训练区块和两次 V7 模拟估计记录与模型的时间曲线差异。比较单元平均修正与加入三种注视距离的平滑修正，距离特异形状向平均形状收缩 50%。在同一训练区块用另两组配对种子比较三种设置，按距离分组的时间交叉熵选择，并限制整段协方差、Fano、总体计数和逐单元 PSTH 误差。16 折均选用距离修正。乘子在 0–500 ms 内作用于强度，首尾各用 20 ms 渐变。归一化保持平滑参考曲线在每个单元与距离组合下的积分，实际生成数随递归网络和放电历史略变。注视距离按任务子区块呈现，分组效果也可能携带任务历史。

| 留出指标 | V7 | 平均曲线修正 | V8 距离修正 |
|---|---:|---:|---:|
| 群体平均 PSTH RMSE（Hz/单元） | 3.44 | 3.03 | 3.04 |
| 按距离和单元计算的 PSTH RMSE（Hz） | 13.58 | 13.41 | 12.99 |
| 首 spike 累积概率差（百分点） | 3.76 | 3.70 | 3.73 |
| 整窗协方差归一化误差 | 0.457 | 0.452 | 0.451 |
| 逐 spike F1，±1 ms | 9.08% | 9.19% | 9.22% |
| 逐 spike F1，±5 ms | 28.36% | 28.51% | 28.63% |
| 总 spike 数相对真实记录 | +0.55% | +0.78% | +0.88% |

群体平均曲线的主要改善来自单元共同修正，距离修正额外改善按距离分组的曲线。V8 在所有 16 折的 ±1 ms 与 ±5 ms 匹配均提高，幅度小。相同刺激下两次真实记录的 ±5 ms F1 是 30.80%。[V8 时间曲线指标](/Users/qinliu/PycharmProjects/HaiLab_research/results/simulation_network/timing_refinement/pair_metrics.csv) · [逐 spike 匹配汇总](/Users/qinliu/PycharmProjects/HaiLab_research/results/simulation_network/timing_refinement/event_summary.csv)

## 真实 spike 历史能改善 1 ms 条件预测

把原有 5 ms 预测用训练 PSTH 比例拆到五个 1 ms 箱。原生 1 ms 模型保留原来各历史窗口的物理时长。进一步加入目标单元过去 1 ms 和 1–2 ms 的计数。三个模型在相同的 1 ms 留出计数上计算 Poisson 对数得分。

| 模型变化 | 0–500 ms 得分增益（bit/spike） | 改善的留出折 |
|---|---:|---:|
| 从拆分 5 ms 到原生 1 ms | +0.00422 | 16/16 |
| 在原生 1 ms 上加入最近 2 ms 自身历史 | +0.03643 | 16/16 |
| 两项合计 | +0.04065 | 16/16 |

加入短时历史后，真实有 spike 的时间箱占 2.381%，模型预测 2.315%。模型仍高估多 spike 箱，预测占比约 0.061%。旧浮点分箱产生了一个双 spike 箱，后来按原始 30 kHz 时钟核对，两次放电分别落在相邻的 1 ms 箱内，整数分箱后完整记录里没有多 spike 箱。模型使用已观察到的 spike 作输入，结果反映下一毫秒的概率预测。旧 1 ms 计数合并后精确复现 5 ms 计数，原模型各折和合并得分精确重放。[1 ms 预测指标](/Users/qinliu/PycharmProjects/HaiLab_research/results/simulation_network/millisecond_forecast/summary.csv) · [重放检查](/Users/qinliu/PycharmProjects/HaiLab_research/results/simulation_network/millisecond_forecast/replay_checks.csv)

## 1 ms 预测的计数分布校准

冻结上一版的 1 ms 预测均值。每折在训练区块为 CIP 和 V3A 分别拟合一个混合权重，将原 Poisson 分布与只在预测均值上下两个相邻整数取值的分布混合。后者在均值小于 1 时给出二元分布。混合前后预测均值相同，训练先验保留小概率尾部。留出评分沿用旧浮点分箱，以精确重放原基线。

校准使 0–500 ms 的留出对数得分提高 **0.03945 bit/spike**，16 折全部改善。实际占用率 2.3808%，Poisson 和校准后预测分别为 2.3154% 和 2.3784%。预期多 spike 箱由 17,718 个降到 43 个，仍高于记录。Brier 得分从 0.022524 小幅升到 0.022530。[计数校准汇总](/Users/qinliu/PycharmProjects/HaiLab_research/results/simulation_network/millisecond_calibration/summary.csv) · [运行清单](/Users/qinliu/PycharmProjects/HaiLab_research/results/simulation_network/millisecond_calibration/manifest.json)

## V9 让自由运行的短放电间隔更接近记录

真实时间戳先还原为 30 kHz 的整数时钟，再按 1 ms 分箱。V8 和 V9 用模拟步号分箱。以最近一次 spike 的间隔为状态，在 1、2、3–4、5–9、10–19、20 ms 及以上六档计数。先分别在刺激后 0–150 ms 和 150–500 ms 比较每档每个单元的放电数和处于该档的总时间，再对相对 20 ms 以上档的危险率差做收缩。V9 使用自己产生的 spike 历史，并用 V8 的训练事件分布近似补偿每单元的计数变化。修改仅在刺激后 0–500 ms 开启，前后各用 20 ms 渐变。

用六个训练区块和新配对种子，在零、半量和全量修正中选短间隔 CDF 误差最小的设置，同时限制 PSTH、总数、逐单元计数、Fano 和群体协方差误差。10 折启用修正，6 折保留 V8。第二组四折都因为训练的单元 PSTH 超过设定余量而保留 V8。四组按原有种子重放，V8 的留出指标及逐 spike 匹配精确复现。

| 0–500 ms 留出指标 | V8 | V9 |
|---|---:|---:|
| 短间隔 CDF 平均误差（百分点） | 3.97 | 3.12 |
| 相隔 1 ms 的箱间放电占比，真实为 1.94% | 5.92% | 5.08% |
| 逐 spike F1，±5 ms，真实重复为 30.80% | 28.63% | 28.72% |
| 群体 PSTH RMSE（Hz/单元） | 3.04 | 3.07 |
| 整段群体协方差归一化误差 | 0.451 | 0.475 |

短间隔统计改善最明显。跨试次的精确时间重合略有提高，群体协方差的匹配有代价。间隔指标按共同的 1 ms 箱衡量，单元的 1 ms 箱间间隔比例也受观测与分箱影响。[间隔计数](/Users/qinliu/PycharmProjects/HaiLab_research/results/simulation_network/short_history/isi_counts.csv) · [逐 spike 匹配](/Users/qinliu/PycharmProjects/HaiLab_research/results/simulation_network/short_history/event_summary.csv)

## V10 平衡短时放电结构与群体波动

继续固定 V8 的网络、输入和潜在状态。在原修正之外增加四分之一强度，以及半强度加一次单元时间曲线补偿。补偿用独立配对训练模拟估计，把加入短时历史后的平滑单元曲线拉回 V8 模拟的训练曲线。另测只抑制相邻毫秒箱并补偿的候选。训练选择新增早期协方差限制，并收紧整窗、PSTH、Fano 和计数限制。六折选四分之一强度、四折选半强度加补偿、三折选半强度原补偿，两折保留 V8，一折沿用 V9。

| 四组留出指标 | V8 | V9 | V10 |
|---|---:|---:|---:|
| 短间隔 CDF 平均误差（百分点） | 3.97 | 3.12 | 3.12 |
| 早期群体协方差归一化误差 | 0.484 | 0.543 | 0.516 |
| 整窗群体协方差归一化误差 | 0.451 | 0.475 | 0.451 |
| 相邻 1 ms 箱间隔占比，真实为 1.94% | 5.92% | 5.08% | 4.61% |
| 逐 spike F1，±1 ms，真实重复为 10.32% | 9.22% | 9.27% | 9.31% |
| 逐 spike F1，±5 ms，真实重复为 30.80% | 28.63% | 28.72% | 28.77% |
| 群体 PSTH RMSE（Hz/单元） | 3.04 | 3.07 | 3.08 |

V10 在 14 折的 ±1 ms 和 ±5 ms 匹配高于 V8，另外两折相同。相对 V9 则是七折升、七折降、两折相同。改善集中在第二、三组，第一、四组牺牲部分短间隔拟合以保住群体协方差。整窗协方差恢复至 V8 的平均水平，早期协方差及最短间隔占比仍偏离记录。[V10 留出指标](/Users/qinliu/PycharmProjects/HaiLab_research/results/simulation_network/history_homeostasis/pair_metrics.csv) · [各折训练选择](/Users/qinliu/PycharmProjects/HaiLab_research/results/simulation_network/history_homeostasis/training_selection.csv)

![短间隔分布与逐 spike 匹配对照](/Users/qinliu/PycharmProjects/HaiLab_research/results/simulation_network/figures/cip_v3a_short_history.png)

## 用原始时钟预测下一毫秒

在原始 30 kHz 整数时钟上重新分箱和拟合，完整的计数仍是 694,817.5 个加权 spike，完整组没有双 spike 的 1 ms 箱。由于旧浮点边界会把一些 spike 放到相邻箱，旧新结果分别保留，评分仅在相同的新箱内比较。

在重新拟合的短时历史与计数校准基线上，加入四个固定的放电间隔基函数。先用上一个 spike 所在的毫秒箱估计间隔，再把相同基函数换成原始时钟给出的真实间隔。两者的模型大小和训练正则化相同，特征均只使用当前箱开始前的 spike。

粗间隔模型相对新基线提高 **0.00475 bit/spike**，精确时钟又提高 **0.00179**，合计 **0.00654**。两步在 16 个留出折均改善。Brier 得分由 0.022530 降到 0.022524，整体占用率预测 2.3779%，真实 2.3808%。持续段占用率仍低估约 1.9%，尽管该段的对数得分和 Brier 改善。[精确时钟预测](/Users/qinliu/PycharmProjects/HaiLab_research/results/simulation_network/exact_clock_forecast/summary.csv)

## V11 检查 slant 对响应时间曲线的贡献

在每折保存的 V10 上，用六个训练区块和两次配对模拟估计时间曲线差异。比较 V10、仅修正单元平均时间曲线、平均修正加四种 slant 的形状差异。Slant 时间模板向单元平均形状收缩 75%，用固定 10 ms 平滑。Slant 对数形状差异在四种 slant 间中心化，然后与平均曲线修正合并。虽然应用时有十二个 slant 与距离组合，slant 修正本身由各 slant 下全部距离和 tilt 共同估计。每个组合与单元的参考积分在归一化后保持相同，实际生成计数仍可能因回路与自身历史发生变化。

训练选择使用新的两组配对种子，限制短间隔、早期及整窗协方差、单元 PSTH、Fano 和计数误差。16 折都选择含 slant 的版本。Slant 与距离分组曲线的外部交叉熵及 RMSE 相对平均修正均在 16 折下降。外部 ±5 ms 匹配相对 V10 为十五折升、一折降；相对只修正平均曲线为十折升、六折降。Slant 额外贡献小，各组差异仍大。

| 四组留出指标 | V10 | 平均曲线修正 | V11 含 slant |
|---|---:|---:|---:|
| 群体平均 PSTH RMSE（Hz/单元） | 3.075 | 2.985 | 2.977 |
| Slant 与距离分组的时间交叉熵（bit/spike） | 6.5583 | 6.5572 | 6.5555 |
| ±1 ms 逐 spike 匹配 F1 | 9.306% | 9.335% | 9.337% |
| ±5 ms 逐 spike 匹配 F1 | 28.774% | 28.813% | 28.825% |
| 整窗协方差误差 | 0.451 | 0.459 | 0.458 |
| 总 spike 数相对记录 | +0.871% | +1.004% | +1.050% |

短间隔 CDF 误差仍约 3.12 个百分点。第三组的整窗协方差误差从 0.597 升到 0.614，四组平均有所上升。图中将四折留出响应合并后显示，全部曲线使用相同 6 ms 平滑；表中误差按各折与模拟计算后平均，因此图上的合并曲线差异会小于逐折误差。[分组时间指标](/Users/qinliu/PycharmProjects/HaiLab_research/results/simulation_network/slant_timing/pair_metrics.csv) · [逐 spike 匹配](/Users/qinliu/PycharmProjects/HaiLab_research/results/simulation_network/slant_timing/event_summary.csv)

![四组记录的真实响应与模拟响应](/Users/qinliu/PycharmProjects/HaiLab_research/results/simulation_network/figures/cip_v3a_slant_responses.png)

另在精确时钟的条件预测上测试注视距离时间曲线。每个距离使用训练 spike 的平滑形状，并加入 64 个训练试次等效的平均形状先验。每个条件的 0–500 ms 输入期望总数保持相同，随后重新拟合历史、计数校准和精确间隔特征。所有比较使用相同的精确 1 ms 留出计数，原基线 34 个分折和汇总得分精确重放。

距离输入使 0–500 ms 留出得分提高 **0.00718 bit/spike**，16 个记录对与留出折均改善；200–500 ms 提高 **0.00276**，12 折改善。按八个目标脑区汇总，七个改善，CIP_4 下降 0.00266 bit/spike。整体 Brier 从 0.022524 降到 0.022514，预测占用率 2.3776%，实际 2.3808%。持续段总数仍低估约 1.9%，其中距离编码 0 的持续段校准变差。这里的 -1、0、1 沿用导出分类，距离效应也可能携带任务区块历史。[距离条件预测汇总](/Users/qinliu/PycharmProjects/HaiLab_research/results/simulation_network/distance_forecast/summary.csv) · [逐折预测](/Users/qinliu/PycharmProjects/HaiLab_research/results/simulation_network/distance_forecast/fold_metrics.csv)

## 检查跨单元作用对拟合的贡献

在保存的 V11 上比较五个固定版本。第一版保留 V11，第二版去掉跨区权重，第三版把两个群体增益模式的跨区协方差设为零，第四版同时做这两项，最后一版只保留已知刺激与区块偏移、独立单元试次增益、各单元自身历史及独立 spike 抽样。前四版保留区内回路和其他共同驱动。各删减版先用两次配对训练模拟做一次朝 V11 平均曲线的有界补偿。随后用新的训练种子选择符合计数、PSTH、间隔和协方差限制的版本，五个固定版本都按相同留出种子报告。

| 四组留出指标 | V11 | 去跨区权重 | 去增益跨区协方差 | 两项都去掉 | 独立单元版 |
|---|---:|---:|---:|---:|---:|
| 早晚联合协方差误差 | 0.937 | 0.931 | 0.938 | 0.932 | 0.959 |
| 整窗协方差误差 | 0.458 | 0.466 | 0.451 | 0.467 | 0.617 |
| 群体 PSTH RMSE（Hz/单元） | 2.977 | 2.974 | 2.977 | 2.972 | 2.976 |
| ±5 ms 匹配 F1 | 28.825% | 28.843% | 28.824% | 28.842% | 29.108% |
| 总 spike 数相对记录 | +1.05% | +0.48% | +1.06% | +0.47% | −1.69% |

独立单元版时间匹配得分上升，但整窗群体协方差与 Fano 更偏离记录。真实 spike 被匹配的比例反而从 28.976% 降到 28.863%，生成 spike 的被匹配比例上升，其中包含生成数减少的影响。跨区权重和增益协方差的删减效应相对较小且因组而异，不能从这组比较唯一确定生理连接。

训练选择十一折保留 V11，五折选择删减版。选择后联合协方差误差从 0.937 降到 0.922，整窗误差从 0.458 升到 0.465，±5 ms 匹配约 28.835%。在独立的真实与模拟试次之间，跨单元相关本身不会把随机状态对齐到同一次实际试验，因此群体协方差与逐 spike 重合需要同时评价。[固定版本和训练选择结果](/Users/qinliu/PycharmProjects/HaiLab_research/results/simulation_network/circuit_ablation/pair_metrics.csv) · [逐 spike 指标](/Users/qinliu/PycharmProjects/HaiLab_research/results/simulation_network/circuit_ablation/event_summary.csv)

![跨区作用删减后的群体统计与 spike 匹配](/Users/qinliu/PycharmProjects/HaiLab_research/results/simulation_network/figures/cip_v3a_circuit_ablation.png)

另在真实 spike 的 1 ms 条件预测上比较三个固定版本，全部使用相同的距离输入曲线、精确时钟、历史窗口和训练正则化。自身版本包含目标单元的三段历史、最近两毫秒、自身刺激前计数、自身早期计数和精确放电间隔。同区版本加入同区其他单元的三段历史及刺激前状态，跨区版本再加入另一区的三段过去计数。自身版本完全去除了其他单元的历史与状态输入。

| 增加的已观察输入 | 0–500 ms 增益（bit/spike） | 改善的留出折 | 200–500 ms 增益 | 改善的留出折 |
|---|---:|---:|---:|---:|
| 同区历史与刺激前状态 | +0.01517 | 16/16 | +0.01388 | 15/16 |
| 跨区历史，接在同区版本之后 | +0.00141 | 15/16 | +0.00036 | 9/16 |

八个目标脑区的整段跨区增益汇总均为正，CIP_2 最小约 0.00006 bit/spike。同区与跨区输入使 Brier 小幅下降，平均校准误差却上升。其他单元的可预测信息也可能反映共同状态和未完全建模的刺激结构。原完整版本全部 136 个分折、距离类别和合并评分精确重放。[历史输入对照](/Users/qinliu/PycharmProjects/HaiLab_research/results/simulation_network/population_forecast/summary.csv) · [重放检查](/Users/qinliu/PycharmProjects/HaiLab_research/results/simulation_network/population_forecast/replay_checks.csv)

## 用同一试次的刺激前计数初始化状态

V13 用各单元在刺激前 −500–0 ms 的计数推断 V11 的原生高斯试次增益。期望基线只由六个训练区块估计，按条件收缩并在区块间插值。采用工作 Poisson 观测模型与 Laplace 后验抽样，比较零、四分之一和半量证据。抽样后的原生潜变量进入原有两阶段增益和历史模型。模拟仍产生自己的预热与 spike 历史，这项更新是对潜在增益的初始化。

两种模型都重新按同一个真实试次匹配。使用原始行的条件、区块和逆重复权重，每个版本四次配对抽样。旧版跨区块事件匹配分数与这次同一行配对的分数不能直接比较。训练选择用计数向量的能量评分，兼顾样本到真实值的距离及样本间分散程度，另限制平均曲线、计数、间隔、Fano 和协方差。

训练选择九折用四分之一证据、一折用半量、六折保留随机先验。第二组四折全部保留随机先验。第三组四折都选较弱更新，计数 RMSE 在四折均改善，但能量评分仅三折改善。四组总体能量评分几乎相同。

| 同一行配对的留出指标 | 随机初始化 | 训练选择后的初始化 |
|---|---:|---:|
| 第三组计数 RMSE | 6.82 | 6.70 |
| 第三组 ±5 ms 匹配 F1 | 32.01% | 32.13% |
| 四组平均计数 RMSE | 5.60 | 5.57 |
| 四组平均计数能量评分 | 2.6752 | 2.6741 |
| 四组合并 ±5 ms 匹配 F1 | 29.28% | 29.33% |
| 四组平均整窗协方差误差 | 0.491 | 0.490 |

该工作观测模型对 V11 的基线至响应增益联系有较强假设。第二组真实联系弱甚至为负，强制半量更新使其计数能量评分变差。真实基线与近似后验也不会自动维持原有潜在分布，所选版本的平均潜变量二阶矩约 0.979，随机先验约 1.000，增益均值约 1.001 与 1.000。[同一试次初始化结果](/Users/qinliu/PycharmProjects/HaiLab_research/results/simulation_network/prestimulus_initialization/count_metrics.csv) · [事件匹配](/Users/qinliu/PycharmProjects/HaiLab_research/results/simulation_network/prestimulus_initialization/event_summary.csv) · [增益诊断](/Users/qinliu/PycharmProjects/HaiLab_research/results/simulation_network/prestimulus_initialization/gain_diagnostics.csv)

另建立在刺激开始时即可给出整个 0–500 ms 预测的对照。仅用已知刺激和距离输入，再依次加入目标单元刺激前计数及同区其他单元刺激前计数。自身基线提高留出得分 **0.00911 bit/spike**，16 折全为正；同区基线额外提高 **0.00148**，10 折为正，合计 **0.01059**。第三组合计增益最大，约 0.02091。整体 Brier 与平均校准误差改善，持续段校准误差上升。训练总数通过未惩罚截距及平衡折设计近似保持，不能把汇总总数接近本身当作强预测证据。[刺激开始时的预测](/Users/qinliu/PycharmProjects/HaiLab_research/results/simulation_network/prestimulus_forecast/summary.csv)

首轮初始化运行因末尾不完整区块的索引而终止，修复为覆盖所有导出区块后重跑。拟合与评分仍使用原定完整区块。增加了观测期望对测试数据扰动不变、后验梯度、精度矩阵抽样及能量评分检查，62 项测试通过。

## V14 允许有正负方向的基线状态联系

在训练区块中先去掉条件与区块均值，再拟合各单元刺激前计数与刺激后计数的斜率。将训练区块拆为两个平衡子集，至少 80% 的拆分需要在两半中重现斜率方向，随后减去 1.5 个标准误作收缩。第二组保留少量稳定的负向联系，第三组主要为正。该修正用 V11 已有的两阶段增益几何映射到原生潜变量，限制预测部分的方差并扣除相应随机残差协方差。在训练特征分布上，原生潜变量的均值和协方差得到保持；非高斯特征、近似映射及测试分布变化仍可能改变实际输出。

新映射在四个内层训练区块拟合，使用另外两个区块的计数能量评分选择零、半量或全量。评分标准化也只由四个拟合区块估计。然后在六个区块重新拟合，并用新配对模拟检查相对 V13 的限制。V11 基础模型此前已使用六个区块，因此这里的内层检验只针对新增修正。六折采用新映射，十折保留 V13。

| 同一试次留出指标，四组平均 | V13 | V14 训练选择 |
|---|---:|---:|
| 计数能量评分，越低越好 | 2.6741 | 2.6729 |
| 计数 RMSE | 5.570 | 5.581 |
| ±5 ms 匹配 F1 | 29.330% | 29.304% |
| 整窗协方差误差 | 0.490 | 0.497 |
| 群体 PSTH RMSE（Hz/单元） | 2.969 | 2.972 |

采用新映射的六折，计数能量评分三折改善、三折变差。V13 在时间匹配、均方计数误差和整窗协方差上略好。符号稳定的单元关系提供了可检查的预测结构，但这次修正的整体收益有限。[状态映射结果](/Users/qinliu/PycharmProjects/HaiLab_research/results/simulation_network/signed_prestimulus/count_metrics.csv) · [逐单元系数与稳定性](/Users/qinliu/PycharmProjects/HaiLab_research/results/simulation_network/signed_prestimulus/coefficients.csv)

刺激开始时的条件预测另比较了线性基线计数与 log(1+计数) 变换。使用同样的内层四区块拟合与两区块选择，然后重新拟合六区块，九折选择对数变换。留出整段得分比原线性版本提高 **0.00126 bit/spike**，持续段提高 **0.00161**；六折升、三折降、七折相同，主要改善来自第三组。Brier 小幅改善，整段平均校准误差上升，持续段校准误差下降。四个对数特征拟合遇到原求解器的数值停止问题，改用相同凸目标与正则化的收敛判断，独立复核最大梯度不超过 1.96×10⁻¹²。原线性模型全部 34 个重放得分精确复现。[非线性基线预测](/Users/qinliu/PycharmProjects/HaiLab_research/results/simulation_network/prestimulus_nonlinearity/summary.csv)

64 项测试通过。V14 完成后将拟合文件中一个协方差字段改名，明确其记录的是预测原生均值的协方差，数值数组和评分相同；执行版本、字段更名后的代码指纹均保存在清单中。

## 观察前 100 ms 后，自主预测 200–500 ms

本轮改变预测时点，先观察同一试次的前 100 ms，再评价 200–500 ms 的未来响应。所有用于初始化的 spike 都在 100 ms 前结束，未来评分包含 100–400 ms 的预测跨度。V11 网络仍自行产生预热及前 200 ms 的内部 spike 历史，实际早期计数仅用于更新潜在增益。

比较随机初始化、仅刺激前计数、仅 0–100 ms 计数、两者合并。早期观测使用已有增益几何与工作 Poisson 似然，迟到的独立状态创新仍单独抽样。训练区块内部选择较弱观测温度，再用新的训练模拟对未来计数能量评分和 PSTH、Fano、协方差、总数设限。十二折选早期计数，四折选早期与基线合并。真实与模拟均按原始时钟在 [200,500) ms 计数、匹配。

| 四组未来留出指标 | 随机初始化 | 训练选择后的状态 |
|---|---:|---:|
| 计数能量评分，越低越好 | 2.6704 | 2.6624 |
| 计数 RMSE | 3.930 | 3.900 |
| ±5 ms 匹配 F1 | 23.65% | 23.74% |
| 未来整窗群体协方差误差 | 0.518 | 0.517 |

计数能量评分在十二折改善、四折变差。相同刺激两次真实记录的未来 ±5 ms 匹配为 24.12%，该值提供重测参照。第三组的条件模拟已高于该组重测匹配，重测值不构成硬上限。该表只评价未来 200–500 ms，前面整段 0–500 ms 的 F1 衡量了不同的事件集合。[未来自主生成指标](/Users/qinliu/PycharmProjects/HaiLab_research/results/simulation_network/early_initialization/future_metrics.csv) · [计数分布评分](/Users/qinliu/PycharmProjects/HaiLab_research/results/simulation_network/early_initialization/count_metrics.csv) · [未来事件匹配](/Users/qinliu/PycharmProjects/HaiLab_research/results/simulation_network/early_initialization/event_summary.csv)

另建立固定在 100 ms 发出、预测相同未来窗口的概率模型。共用的刺激与距离曲线由训练的完整响应估计，状态系数、截距与计数分布校准仅在未来 200–500 ms 训练响应上拟合。原刺激前版本先精确重放，再设置未来训练的刺激前对照，继而加入自身早期计数及同区早期计数。

| 增加的观测信息 | 相对前一模型的未来得分增益（bit/spike） |
|---|---:|
| 自身 0–100 ms 计数 | +0.00637 |
| 同区其他单元 0–100 ms 计数 | +0.00105 |
| 相对未来训练的刺激前对照，合计 | +0.00741 |

合计在十六折均改善。第四组的同区额外贡献为负。Brier 从 0.0200663 降到 0.0200595，平均校准误差从 0.0002837 降到 0.0001121。状态特征控制了训练条件均值，仍可能携带区块慢状态信息。替换测试 100 ms 后所有结果不会改变参数、校准或期望预测，原基线十七个重放得分精确复现。[100 ms 时点概率预测](/Users/qinliu/PycharmProjects/HaiLab_research/results/simulation_network/early_origin_forecast/summary.csv)

## 从已拟合的逐毫秒模型生成后续序列

另外将完整的距离、放电历史、精确间隔和计数校准模型接成自主更新网络。只保留 100 ms 前的真实输入，之后每个时间箱同时抽样所有单元，后续自身、同区、跨区历史与上次放电间隔全部来自生成序列。对照为同一时点的固定状态概率独立抽样。拟合阶段的完整条件预测得分精确重放，但自主运行出现自我放大。

| 200–500 ms 留出指标 | 固定状态独立抽样 | 原逐毫秒模型自主运行 |
|---|---:|---:|
| 计数能量评分 | 2.623 | 3.095 |
| 六个 50 ms 段的序列能量评分 | 5.032 | 5.563 |
| 单元 10 ms PSTH RMSE（Hz） | 4.80 | 8.49 |
| ±5 ms 事件匹配 F1 | 24.22% | 21.67% |

原自主模型的平均调整 Fano 达 25.78，真实为 1.70，对照为 1.10。误差已通过独立重算历史窗口检查，迭代缓冲与逐步特征一致。使用真实历史时的条件拟合得分不能保证模型使用自身历史时仍稳定。[自主运行结果](/Users/qinliu/PycharmProjects/HaiLab_research/results/simulation_network/autoregressive_rollout/summary.csv)

进一步固定三种较弱的普通历史反馈强度（0、四分之一、半量），保留最近两毫秒与精确间隔项。每种设置先用训练序列估计一次单元截距补偿，限制对数补偿在 ±0.25，然后用新的训练序列按计数与六段序列能量评分选择，并限制放电率、PSTH、Fano 及协方差误差。独立状态对照也参加训练选择。九折选择半量普通历史，七折选择状态对照。零普通历史设置仍有自身短历史和间隔依赖，不能等同于完全独立抽样。

| 200–500 ms 留出指标 | 状态独立抽样 | 原自主网络 | 训练选择的稳定版 |
|---|---:|---:|---:|
| 计数能量评分 | 2.623 | 3.095 | 2.629 |
| 六段序列能量评分 | 5.032 | 5.563 | 5.042 |
| 调整 Fano，真实为 1.695 | 1.104 | 25.779 | 1.144 |
| 群体协方差归一化误差 | 0.736 | 148.132 | 0.710 |
| ±1 ms 匹配 F1，真实重复为 7.020% | 6.774% | 6.785% | 6.874% |
| ±2 ms 匹配 F1，真实重复为 12.647% | 12.317% | 11.693% | 12.509% |
| ±5 ms 匹配 F1，真实重复为 24.119% | 24.216% | 21.665% | 24.282% |

稳定版恢复了放电率和群体波动的量级，±1 ms 的匹配在九个改变版本的折均提高。与状态对照相比，计数及序列能量评分是三折改善、六折变差、七折相同。整体计数分布、PSTH 与长期变异仍有偏差。

所有选择完成后，另用相同的 1 ms 时间箱检查窗口内完整放电间隔。连续 spike 落在相邻时间箱的占比，真实为 1.658%，状态对照为 4.094%，原自主网络为 23.115%，稳定版为 2.274%。2、3–4、5–9 ms 间隔占比也列在诊断表中。该项是冻结输出后的描述性检查，模型选择未使用这些测试间隔。[稳定版指标](/Users/qinliu/PycharmProjects/HaiLab_research/results/simulation_network/stable_rollout/summary.csv) · [间隔诊断](/Users/qinliu/PycharmProjects/HaiLab_research/results/simulation_network/stable_rollout/isi_diagnostic.csv) · [训练选择](/Users/qinliu/PycharmProjects/HaiLab_research/results/simulation_network/stable_rollout/training_candidates.csv)

![自主生成未来 spike 的计数分布、短间隔和时间匹配](/Users/qinliu/PycharmProjects/HaiLab_research/results/simulation_network/figures/cip_v3a_autonomous_future.png)

固定网络与稳定化版本均经过独立来源、特征更新和输入时点审计。67 项仓库测试通过，逐步重算历史与滚动缓冲完全一致，测试后缀扰动不会改变生成序列。稳定化的参数选择在六个外层训练区块完成，属于训练内调参；本轮分析已受前期相同留出区块的诊断启发，属于探索性检验。

## 为自主生成加入剩余试次波动

沿用稳定版的四组记录、四个外层留出折及四次抽样。预测时点仍为 100 ms，评分窗口为 [200,500) ms。新增一个在预测时点抽取的试次增益，包含各单元的独立成分和两个可相关的脑区成分，用于补足稳定版偏小的试次间计数波动。实际 100 ms 后的 spike 不进入生成历史或增益初始化。

每折只用六个训练区块及四次新训练模拟估计计数协方差缺口。真实和模拟均先按条件与区块去均值，缺口再除以模拟条件期望计数外积，作为小噪声近似下的增益协方差目标；它也可能包含条件均值误差和有限抽样误差。正的单元方差缺口收缩 25%，每单元总方差上限为 0.45²。区内共同成分及跨区相关再作收缩，独立剩余方差保留，总协方差按构造保持半正定。

固定比较零、半量、全量三个协方差强度。在 Poisson 对数期望中加入中心化的对数正态增益，均值为一的外部乘子不保证历史反馈后的平均输出相同，因此另用两次训练探测作一次 ±0.20 范围内的单元截距补偿，目标为原稳定版的训练平均计数。用另外四次新训练模拟，按标准化的计数与六段序列能量评分之和选择，并约束放电率、PSTH、Fano 和协方差误差。七折选半量、六折选全量、三折保留原版。拟合与选择使用相同六个训练区块，属于训练内调参。

| 200–500 ms 留出指标，四组与四折等权平均 | 稳定版 | 加试次增益并训练选择 |
|---|---:|---:|
| 计数能量评分，越低越好 | 2.6291 | 2.6025 |
| 六段序列能量评分，越低越好 | 5.0419 | 5.0380 |
| 平均调整 Fano，真实为 1.695 | 1.144 | 1.556 |
| 单元调整 Fano 绝对误差 | 0.632 | 0.539 |
| 群体协方差归一化误差 | 0.710 | 0.636 |
| 单元 10 ms PSTH RMSE（Hz） | 4.945 | 4.958 |
| 平均放电率（Hz），真实为 19.724 | 19.964 | 19.927 |
| ±5 ms 事件匹配 F1 | 24.282% | 24.159% |

计数能量评分在十一折改善、两折变差、三折相同，四组平均均改善，总体下降约 1.01%。序列评分仅下降 0.078%，五折改善、八折变差、三折相同。协方差误差总体下降 10.4%，第一组却从 0.782 升到 0.999，单元 Fano 误差也上升。全量增益固定用于所有折会使平均 Fano 达到 2.007，并增加协方差误差，训练选择减轻了这种过度分散。[固定强度及选择结果](/Users/qinliu/PycharmProjects/HaiLab_research/results/simulation_network/latent_rollout/summary.csv) · [逐折训练选择](/Users/qinliu/PycharmProjects/HaiLab_research/results/simulation_network/latent_rollout/training_candidates.csv)

在冻结输出上另检查分布两端。零 spike 试次比例由 7.21% 升到 7.89%，真实为 11.12%；各单元计数第 95 百分位的平均值由 10.72 升到 11.31，真实为 12.45。严格超过该单元真实留出第 95 百分位的试次比例，由 1.99% 升到 2.70%，真实为 3.69%。离散计数有并列值，因此严格超过该阈值的真实比例小于 5%。这些指标先按逆重复权重计算，再对脑区与折等权平均；阈值来自留出计数，仅用于描述，没有参与拟合或选择。

将未来窗口分为六个 50 ms 段，计算两脑区平均计数的 12×12 残差协方差。以真实段方差归一化后的矩阵误差从 2.077 降到 1.943，这项描述性指标与上表整窗单元协方差使用不同的维度与尺度。跨时段共同波动有所改善，序列整体评分仍几乎相同。短间隔也有代价：在未来窗内汇总完整同单元间隔，相邻 1 ms 箱占比由 2.274% 升到 2.414%，真实为 1.658%。[冻结输出的分布、时段协方差及间隔检查](/Users/qinliu/PycharmProjects/HaiLab_research/results/simulation_network/latent_rollout/distribution_diagnostic.csv)

![试次增益对真实计数分布的匹配](/Users/qinliu/PycharmProjects/HaiLab_research/results/simulation_network/figures/cip_v3a_latent_variability.png)

新增增益改善了计数分布与试次间波动，逐 spike 时间匹配略有下降。后续需要在保留这些波动的同时约束短间隔结构，并改善共同状态的时间变化。所有固定候选、失败结果及选择结果均保存。独立审计验证了 48 项候选选择、16 折协方差预算与有界补偿、原稳定版精确重放、所选抽样一致性，以及 100 ms 后实际数据扰动不改变生成序列；67 项仓库测试通过。仍使用此前已探索的外层留出区块，属于探索性结果。[运行清单](/Users/qinliu/PycharmProjects/HaiLab_research/results/simulation_network/latent_rollout/manifest.json) · [代码](/Users/qinliu/PycharmProjects/HaiLab_research/analysis/simulation_latent_rollout.py)

## 校准原始时钟上的放电恢复结构

继续固定上一节的潜在增益形状、训练所选增益强度及原有网络参数。新增软恢复项，根据当前毫秒箱开始时、距上一次严格早于该箱的 spike 的 30 kHz 时间差，调整最终 Bernoulli 对数几率。年龄类别固定为 <1、1–<2、2–<4、4–<8、8–<20、≥20 ms，训练响应分成六个 50 ms 时段。每个风险箱都计入分母，包括没有 spike 的箱与试次。左边界年龄小于 1 ms 仍可能在该箱后部产生间隔更长的 spike，因此没有设置整箱禁放电规则。

每折用四次新训练模拟，比较真实与模拟的单元、时段、年龄类别事件概率。两侧采用相同的共同风险权重 H=R真实×R模拟/(R真实+R模拟+1)，以共同权重估计脑区先验，并使用相同的可靠性 H/(H+200) 收缩单元概率。每个单元及时段都相对其 ≥20 ms 类别计算对数几率差，再按共同风险权重跨时段合并，修正限制在 ±log(2)。没有共同年龄或参考类别观测的项不参与估计。这样，当两侧单元的真实事件概率相同时，单纯改变风险观测次数不会产生恢复效应。

对于原有状态对照分支，也从已观察的 100 ms 时点年龄出发，生成未评分的 100–200 ms 历史；该段使用独立的固定随机流，200–500 ms 保留原版的随机数与箱内相位配对。网络分支继续同步更新所有单元，后续历史完全来自自身生成。零修正分支精确重放原模型。

固定比较零、半量和全量恢复。每个非零版本用两次训练探测作一次 ±0.15 范围的 Poisson 截距补偿，目标为原版训练平均计数。随后用四次新训练模拟选择，联合计数、六段序列能量评分及有共同风险支持的恢复曲线误差；计数和序列评分各自不能超过原版 0.5%，另限制放电率、PSTH、Fano 和协方差误差。五折选半量、九折选全量、两折保留原版。这里的恢复误差只描述两侧都有年龄与参考风险观测的部分，不代表完整危险率一致。拟合阶段的共同支持覆盖全部真实短年龄风险箱；这个覆盖率不等于每个选择候选的覆盖率。

| 200–500 ms 留出指标 | 试次增益版 | 加恢复并训练选择 |
|---|---:|---:|
| 计数能量评分，越低越好 | 2.60250 | 2.59814 |
| 六段序列能量评分，越低越好 | 5.03799 | 5.03297 |
| 单元 10 ms PSTH RMSE（Hz） | 4.958 | 4.931 |
| 群体协方差归一化误差 | 0.636 | 0.623 |
| 平均放电率（Hz），真实为 19.724 | 19.927 | 19.756 |
| 平均调整 Fano，真实为 1.695 | 1.556 | 1.741 |
| 单元调整 Fano 绝对误差 | 0.539 | 0.583 |
| ±5 ms 事件匹配 F1 | 24.159% | 23.960% |

计数评分在九折改善、五折变差、两折相同，总体下降约 0.168%；六段序列评分在十一折改善、三折变差、两折相同，总体下降约 0.100%。单元曲线与总体放电率更接近记录。平均 Fano 更接近真实值，但单元 Fano 绝对误差增加约 8.2%，说明整体平均掩盖了单元差异。第一组的协方差误差从 0.999 降到 0.848，第二、三组则上升；第三组从 0.535 升到 0.667。固定全量恢复的协方差误差达到 0.943，单元 Fano 误差达到 0.852，训练选择减轻了这种失配。[全部固定版本及所选结果](/Users/qinliu/PycharmProjects/HaiLab_research/results/simulation_network/refractory_rollout/summary.csv)

冻结输出后，直接用原始 30 kHz spike 时间差检验窗口内完整同单元间隔。五个预设阈值（严格小于 1、2、5、10、20 ms）的平均 CDF 绝对误差从 **1.628 降到 0.762 个百分点**，是本轮最清楚的改善。相邻 1 ms 箱的间隔占比从 2.414% 降到 1.829%，真实为 1.658%。两种时钟定义仍有重要差别：真正短于 1 ms 的间隔由 1.162% 降到 0.859%，真实仅为 **0.0032%**，最短时间尺度仍明显偏离记录。当前生成器在各占用箱内均匀抽取 spike 相位，这个假设仍允许过短的真实时间间隔，值得在下一版直接检验。[真实时间间隔 CDF](/Users/qinliu/PycharmProjects/HaiLab_research/results/simulation_network/refractory_rollout/interval_cdf_summary.csv) · [两种时钟的间隔计数](/Users/qinliu/PycharmProjects/HaiLab_research/results/simulation_network/refractory_rollout/interval_diagnostic.csv)

零 spike 试次比例由 7.89% 升到 8.28%，真实为 11.12%；高于真实单元第 95 百分位的计数尾部由 2.70% 升到 2.90%，真实为 3.69%。六段两脑区平均计数的 12×12 协方差误差从 1.943 降到 1.917。以上均为冻结输出的描述性检查。间隔分布改善并未提高同一次实际试验的事件重合：±1、±2、±5、±10 ms 的 F1 均略有下降。相同刺激的真实重复 F1 仍只作为重测参照。[分布与时段协方差检查](/Users/qinliu/PycharmProjects/HaiLab_research/results/simulation_network/refractory_rollout/distribution_diagnostic.csv) · [事件匹配](/Users/qinliu/PycharmProjects/HaiLab_research/results/simulation_network/refractory_rollout/event_summary.csv)

![恢复校准后的真实间隔、试次波动和事件匹配](/Users/qinliu/PycharmProjects/HaiLab_research/results/simulation_network/figures/cip_v3a_recovery.png)

独立审计重建了 16 折训练核、48 项候选选择、有界补偿、所选计数及时间戳，全部 62 项输入指纹有效；原版的 128 行事件成分也精确重放。新增检查覆盖相同放电规律但不同风险分布的平坦与非平坦零效应、严格过去时钟、无事件风险、生成预热及随机数重放，76 项仓库测试通过。初始独立脑区先验未通过风险分布零效应检查，已中止并单独归档；最终结果全部来自修正后的共同风险估计。所有旧版源文件与结果均保留。[代码](/Users/qinliu/PycharmProjects/HaiLab_research/analysis/simulation_refractory_rollout.py) · [最终运行清单](/Users/qinliu/PycharmProjects/HaiLab_research/results/simulation_network/refractory_rollout/manifest.json) · [已停用方案说明](/Users/qinliu/PycharmProjects/HaiLab_research/results/simulation_network/refractory_rollout/failed_protocol_area_prior/failure.json)

## 让箱内 spike 时间依赖上一次精确放电

本轮保留恢复版的毫秒箱放电概率公式与全部已拟合参数，改变占用箱内的条件时间分布。设箱左边界距上一次严格早于该箱的 spike 为 a 个 30 kHz tick，箱内位置 j=0,…,29，则 q(j|a) 与 exp(s×β×1[a+j<30]) 成正比。空箱概率仍为 1−p，位置 j 的联合概率为 p×q(j|a)。新时间立即进入下一箱的精确年龄状态，因此后续计数仍可能变化。该模型描述给定占用箱后的条件时间分布，不能当作已识别的连续时间生理危险率。

只用六个训练区块中 [200,500) ms 的占用箱拟合 β。箱左年龄 a 必须为 1–29 tick；观测标签表示实际时间差是否严格小于 30 tick。其条件概率为 logistic(β+log((30−a)/a))，用一维凸似然拟合。先拟合脑区参数，再给单元加入 40 个年龄为 15 tick、短间隔比例为 logistic(β脑区) 的伪观测，β 限制在 [−12,0]。脑区没有相关观测时使用零，单元没有相关观测时继承脑区。155/304 个单元与折组合、18/32 个脑区与折组合达到 −12 下界，28 个单元与折组合没有可用的短年龄占用箱。下界在稀疏单元中具有实际影响；β≤0 也使有限样本的零效应估计存在单侧边界偏差，所以保留原版并使用新的训练模拟选择。

新增连续均匀数 U=(原均匀整数位置+独立抖动)/30，按 q 的逆 CDF 取样。这样可以表示极小的短间隔概率，同时在 β=0、a≥30 或修正强度为零时精确保留原位置。浮点数恰好舍入到 U=1 的情况限制到最接近 1 的较小浮点数。原放电抽样随机流保持配对，独立状态分支仍生成自己的 100–200 ms 预热历史。

固定比较零、半量和全量对数权重，不增加平均计数补偿。每个版本用四次新训练模拟，联合计数能量评分、六段序列能量评分及五个固定真实间隔阈值的 CDF 误差选择。计数与序列评分各自不得超过原版 0.5%，短于 1 ms 的 CDF 误差不得增加，另限制放电率、PSTH、单元 Fano 与协方差误差。十五折选全量、一折选半量；该半量折在所报告的留出抽样上与全量产生相同计数及时间戳。选择仍属于六个训练区块内的调参。

| [200,500) ms 留出结果 | 恢复版 | 加箱内时间校准并训练选择 |
|---|---:|---:|
| 原始时间差严格小于 1 ms，占全部完整间隔；真实为 0.0032% | 0.8588% | 0.0280% |
| 汇总间隔 CDF 误差，五阈值平均（百分点） | 0.762 | 0.585 |
| 计数能量评分，越低越好 | 2.598140 | 2.598137 |
| 六段序列能量评分，越低越好 | 5.032973 | 5.032942 |
| 单元 10 ms PSTH RMSE（Hz） | 4.9308 | 4.9304 |
| 平均调整 Fano，真实为 1.6953 | 1.7413 | 1.7383 |
| 单元调整 Fano 绝对误差 | 0.5834 | 0.5809 |
| 群体协方差归一化误差 | 0.6230 | 0.6215 |
| ±5 ms 事件匹配 F1 | 23.960% | 23.970% |

小于 1 ms 的间隔相对上一版下降约 96.7%，仍约为真实比例的 8.7 倍。完整间隔的总体分布更接近记录，计数、群体波动和实际试验的逐事件重合基本维持。能量评分差别很小，不把这些差别解释为实质预测收益。模型选择的 CDF 误差先对四次模拟各自的 CDF 求平均，再按折汇总；上表间隔诊断则先汇总完整间隔计数，按其数量加权，两种汇总不可混用。[固定候选与逐折指标](/Users/qinliu/PycharmProjects/HaiLab_research/results/simulation_network/phase_rollout/summary.csv) · [汇总真实间隔 CDF](/Users/qinliu/PycharmProjects/HaiLab_research/results/simulation_network/phase_rollout/interval_cdf_summary.csv)

另检查所有 30 种箱内位置，防止通过把大量 spike 移到箱末端来掩盖间隔失配。所选版本最大位置占比为 3.556%，真实最大为 3.402%；与真实位置分布的总变差距离由 0.0041 升到 0.0085，显示新增了轻微的箱内偏移。整体位置直方图不能排除某些短年龄下的局部堆积，这部分仍需要更多数据检验。[箱内位置分布](/Users/qinliu/PycharmProjects/HaiLab_research/results/simulation_network/phase_rollout/phase_diagnostic.csv) · [位置分布误差](/Users/qinliu/PycharmProjects/HaiLab_research/results/simulation_network/phase_rollout/phase_distribution_summary.csv)

![箱内条件时间校准后的间隔分布、时间位置与事件重合](/Users/qinliu/PycharmProjects/HaiLab_research/results/simulation_network/figures/cip_v3a_phase.png)

新增测试覆盖条件概率归一化、严格 30 tick 边界、低概率抽样、逆 CDF、不同年龄分布下的已知参数与零效应、脑区先验、缺失观测、生成时间即时更新后续年龄，以及原版重放。87 项仓库测试通过。独立审计核对原始训练时间戳拟合、选择规则及未来输入排除。浮点端点保护前的执行源文件与输出单独保存，使用保护后的源文件按相同种子完整重跑并核对输出一致性；没有根据留出结果改变模型或候选。[实现](/Users/qinliu/PycharmProjects/HaiLab_research/analysis/simulation_phase_rollout.py) · [运行清单](/Users/qinliu/PycharmProjects/HaiLab_research/results/simulation_network/phase_rollout/manifest.json)

## 数据范围与复现

四组来自同一只动物，外层留出沿用此前已用于探索的导出区块。群体协方差结果描述可匹配的统计结构，细时间箱结果描述给定历史时的预测表现。多脉冲仍属于模型反事实，本批真实记录的参照是单次持续视觉刺激。

V6 的 32 个 V5 留出重放复现了整窗协方差、相关与强度上限指标。测试验证恒定增益设置下逐事件精确重放，以及过渡期间的潜在增益方差。5 ms 计数按两箱合并后精确复现 10 ms 计数，旧 M5 各折及合并后的对数得分也精确复现。59 项测试通过。V10 默认目录运行后补强了自定义输出目录检查，运行版本与该检查修改后的文件指纹均记录在清单里。[V6 运行清单](/Users/qinliu/PycharmProjects/HaiLab_research/results/simulation_network/phase_gain/manifest.json) · [V9 运行清单](/Users/qinliu/PycharmProjects/HaiLab_research/results/simulation_network/short_history/manifest.json) · [V10 运行清单](/Users/qinliu/PycharmProjects/HaiLab_research/results/simulation_network/history_homeostasis/manifest.json)

```bash
OPENBLAS_NUM_THREADS=1 python analysis/simulation_phase_gain.py --jobs 3
OPENBLAS_NUM_THREADS=1 python analysis/simulation_fine_forecast.py
OPENBLAS_NUM_THREADS=1 python analysis/simulation_gain_persistence.py --jobs 3
OPENBLAS_NUM_THREADS=1 python analysis/simulation_brief_visual.py
OPENBLAS_NUM_THREADS=1 python analysis/simulation_spike_agreement.py
OPENBLAS_NUM_THREADS=1 python analysis/simulation_timing_refinement.py --jobs 3
OPENBLAS_NUM_THREADS=1 python analysis/simulation_millisecond_forecast.py
OPENBLAS_NUM_THREADS=1 python analysis/simulation_millisecond_calibration.py
OPENBLAS_NUM_THREADS=1 python analysis/simulation_short_history.py --jobs 3
OPENBLAS_NUM_THREADS=1 python analysis/simulation_history_homeostasis.py --jobs 3
OPENBLAS_NUM_THREADS=1 python analysis/simulation_short_history_visual.py
OPENBLAS_NUM_THREADS=1 python analysis/simulation_exact_clock_forecast.py
OPENBLAS_NUM_THREADS=1 python analysis/simulation_slant_timing.py --jobs 3
OPENBLAS_NUM_THREADS=1 python analysis/simulation_slant_visual.py
OPENBLAS_NUM_THREADS=1 python analysis/simulation_distance_forecast.py
OPENBLAS_NUM_THREADS=1 python analysis/simulation_circuit_ablation.py --jobs 3
OPENBLAS_NUM_THREADS=1 python analysis/simulation_circuit_visual.py
OPENBLAS_NUM_THREADS=1 python analysis/simulation_population_forecast.py
OPENBLAS_NUM_THREADS=1 python analysis/simulation_prestimulus_initialization.py --jobs 3
OPENBLAS_NUM_THREADS=1 python analysis/simulation_prestimulus_forecast.py
OPENBLAS_NUM_THREADS=1 python analysis/simulation_signed_prestimulus.py --jobs 3
OPENBLAS_NUM_THREADS=1 python analysis/simulation_prestimulus_nonlinearity.py
OPENBLAS_NUM_THREADS=1 python analysis/simulation_early_initialization.py --jobs 3
OPENBLAS_NUM_THREADS=1 python analysis/simulation_early_origin_forecast.py
OPENBLAS_NUM_THREADS=1 python analysis/simulation_autoregressive_rollout.py
OPENBLAS_NUM_THREADS=1 python analysis/simulation_stable_rollout.py
OPENBLAS_NUM_THREADS=1 python analysis/simulation_rollout_intervals.py
OPENBLAS_NUM_THREADS=1 python analysis/simulation_future_rollout_visual.py
OPENBLAS_NUM_THREADS=1 python analysis/simulation_latent_rollout.py
OPENBLAS_NUM_THREADS=1 python analysis/simulation_rollout_distribution.py
OPENBLAS_NUM_THREADS=1 python analysis/simulation_latent_visual.py
OPENBLAS_NUM_THREADS=1 python analysis/simulation_refractory_rollout.py
OPENBLAS_NUM_THREADS=1 python analysis/simulation_refractory_diagnostics.py
OPENBLAS_NUM_THREADS=1 python analysis/simulation_refractory_visual.py
OPENBLAS_NUM_THREADS=1 python analysis/simulation_phase_rollout.py
OPENBLAS_NUM_THREADS=1 python analysis/simulation_phase_diagnostics.py
OPENBLAS_NUM_THREADS=1 python analysis/simulation_phase_visual.py
python -m unittest discover -s analysis -p 'test_*.py'
```
