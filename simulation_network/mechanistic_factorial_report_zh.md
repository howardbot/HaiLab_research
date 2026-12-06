# 条件调谐与自主共享状态：四版本自主网络

四组／四折已完成512个实际网络实现。内部所选版本的留出原始试次联合MMD为 **0.0597**，当前父模型为 **0.0720**，本轮降低。这是在固定核下的分布差异分数，不是毫秒误差、逐spike准确率或真实结构识别率。所有四个固定版本及内部选择输出都保留。

**这不是全面改善。** 模型跨区残差相关从0.040升至0.295，真实约0.114，由偏低变成明显偏高；协方差误差也从0.975升至1.655。当前共享状态过强，不能仅凭MMD下降就把它认定为真实结构或全面更优的新模型。

## 这次具体改变了什么

1. **current**：父代每例TRAIN所选的跨区结构/强度、观察六电流、隐藏外源电流、观察及20隐藏细胞、膜/适应/延迟/输入动力学全部冻结。
2. **condition**：只把已知slant/tilt/距离经七个几何/类别特征转换为每区视觉增益。没有逐条件时间模板；增益均值1、范围0.5..1.5；零slant时各tilt具有相同几何特征，距离仅作导出类别。新系数只拟合指定TRAIN行。
3. **state**：只把原私有OU噪声的一部分重新分配为模拟自行生成的区域和跨区共享OU；每细胞瞬时总方差不变，相关性及可能的频谱改变。不是给网络注入真实单试次增益。
4. **both**：复用分别选定的条件/状态水平后实际运行，不额外联合调参。

观察读出仍为9/6、10/13、8/13、7/10；模型35/43/41/37个细胞，各版本同样20隐藏细胞。不同会话不拼接；没有给真实记录单元假定直接跨区突触。E/I身份和隐藏3E/1I仍是先验，未知真实细胞身份不用于任意配对。网络只接收已知刺激参数、固定物理输入及自身随机状态，spike由膜越阈产生。

[计算前固定的完整协议](/Users/qinliu/PycharmProjects/HaiLab_research/simulation_network/mechanistic_factorial_protocol_zh.md) · [条件诊断与迭代依据](/Users/qinliu/PycharmProjects/HaiLab_research/simulation_network/mechanistic_iteration_strategy_zh.md)

## 怎样选择，以及验证的限制

每例六TRAIN组中位置(1,4)的两组用于新增机制内部选择，另四组拟合七特征条件系数。先比较current、两种条件收缩和四种状态水平，共七配置；条件/状态分别选择后另实际运行both，共八个内部配置。每配置两张TRAIN图各192试次、新噪声seed。四最终版本的选择只由这些内部结果决定。

**这是固定父模型之上的条件式内部比较，不是完全未见内部组的整条流程验证。** 父代拓扑/电流/输入来源已用过全部六TRAIN组。本轮新条件拟合不读取内部选择组，且最终六组条件重拟合后，不按最终TRAIN或外层结果改选。所有现有外层折也在前轮探索过，仍不等同独立生物学确认。

内部资格保留相对父代的四率限制与Fano限制，并另外报告绝对率闭合。component-OFF可以获选，故“condition/state/both”名称描述组件比较分支，不保证每例对应水平都非零。16例中条件组件开启16例，状态组件开启15例；四版本全局内部选择计数为{'both': 13, 'condition': 1, 'state': 2}。

本轮没有重新校准背景电流或强迫每个新机制匹配平均率。条件增益平均1及噪声瞬时方差相同，不保证非线性网络平均放电率不变。因此最终TRAIN的未合格案例完整报告，不能把有失败的版本只展示为成功拟合；也不在看过外层后救参数。

## 留出原始试次分布和其他指标

每个真实/模拟试次在0..500ms保留原始观察spike，质量1/N观察；两区精确5ms指数Hilbert距离组成联合RBF核。原始试次**先算核再加权**，不先平均成组×条件spike测度。逆重复权重在条件×组内归一，组与96条件等权，RR/SS只使用不同组重复。最终核带宽只由真实完整六TRAIN组确定，所有版本共用。

主要选择分数SS−2RS，加入共同的RR得到MMD；负分数合法，零不是forecast score目标。它比较当前观察群体表示的条件分布，不自动解决单细胞身份或因果结构问题。旧crossarea报告的折叠均值测度MMD与本轮不是同一个统计对象，不跨定义宣称百分比提升。

| 指标 | 当前 | 条件 | 状态 | 两者 | 内部所选 |
|---|---:|---:|---:|---:|---:|
| 原始试次kernel forecast score | -0.5267 | -0.5334 | -0.5330 | -0.5394 | -0.5391 |
| 原始试次联合MMD | 0.0720 | 0.0653 | 0.0658 | 0.0594 | 0.0597 |
| 群体曲线RMSE，Hz/观察单元 | 6.4489 | 6.4252 | 6.4163 | 6.3990 | 6.3965 |
| Fano分布W1 | 0.8956 | 0.8954 | 0.8304 | 0.8295 | 0.8295 |
| ISI CDF误差，百分点 | 16.4374 | 16.4078 | 16.4659 | 16.4401 | 16.4404 |
| 协方差归一化误差 | 0.9746 | 0.9761 | 1.6529 | 1.6489 | 1.6547 |
| 跨区残差r | 0.0401 | 0.0337 | 0.2955 | 0.2939 | 0.2955 |
| 宽峰时间MAE，ms | 3.594 | 3.281 | 2.812 | 3.125 | 3.125 |
| 宽峰高度误差，Hz | 18.112 | 18.571 | 17.717 | 18.267 | 18.232 |
| 中段减基线误差，Hz | 2.271 | 2.256 | 2.083 | 2.109 | 2.105 |
| 晚期减基线误差，Hz | 1.611 | 1.603 | 1.673 | 1.666 | 1.667 |
| 首次刺激后spike CDF误差，百分点 | 9.2194 | 9.2084 | 8.9488 | 8.9319 | 8.9344 |
| 无spike概率绝对误差，百分点 | 3.1121 | 3.1129 | 2.9685 | 2.9618 | 2.9625 |
| 单元平均计数分布W1 | 3.5803 | 3.5825 | 3.5800 | 3.5819 | 3.5815 |

峰时间使用10ms箱中心，不是单个spike的误差。ISI/Fano/单元率是分布比较，未任意对应真实与模拟细胞。

首次刺激后spike的CDF包含自发放电，未在0..500ms放电的试次记为无spike；它不是视觉诱发响应起始潜伏期。相关误差是概率差，不是毫秒或逐spike准确率。

![四版本主要结果](/Users/qinliu/PycharmProjects/HaiLab_research/results/simulation_network/mechanistic_factorial/heldout_factorial_scores.png)

| 记录配对，原始试次联合MMD | 当前 | 条件 | 状态 | 两者 | 内部所选 |
|---|---:|---:|---:|---:|---:|
| CIP_1/V3A_3 | 0.1020 | 0.1006 | 0.0954 | 0.0941 | 0.0941 |
| CIP_2/V3A_2 | 0.1137 | 0.0911 | 0.1032 | 0.0831 | 0.0831 |
| CIP_3/V3A_1 | 0.0510 | 0.0487 | 0.0463 | 0.0434 | 0.0434 |
| CIP_4/V3A_4 | 0.0215 | 0.0209 | 0.0184 | 0.0170 | 0.0181 |

![四版本与真实平均响应](/Users/qinliu/PycharmProjects/HaiLab_research/results/simulation_network/mechanistic_factorial/heldout_factorial_curves.png)

## 试次间波动有没有更真实

下表为各案例的条件/组调整单元Fano中位数再平均，不把图/折条目当独立神经元或动物。

| 区域 | 当前 | 条件 | 状态 | 两者 | 内部所选 |
|---|---:|---:|---:|---:|---:|
| CIP，真实1.526 | 0.787 | 0.789 | 0.868 | 0.869 | 0.869 |
| V3A，真实1.529 | 0.894 | 0.893 | 0.945 | 0.946 | 0.948 |

![真实与模拟变异](/Users/qinliu/PycharmProjects/HaiLab_research/results/simulation_network/mechanistic_factorial/heldout_factorial_variability.png)

即使分布分数改善，也须同时检查它来自正确波动、计数还是时间形状，而不能靠压低模型随机性或错误平均率让某一个距离变小。额外2/5/10/20ms评分、首spike/无spike统计和每区分布另完整保存。

区域共享驱动即使c=0也可能经冻结的跨区通路传播，因此c=0不保证输出跨区相关为零。此次固定f=0.25/0.5已是较强共享水平，候选中没有联合优化较弱共享强度或将跨区协方差作为硬限制；这些属于下一轮应预先规定的假设，不能回头修改本轮选项。

## 所选水平、失败和生成核对

| 配对／折 | 内部所选版本 | 条件收缩γ | 状态f / 跨区占比c | 最终TRAIN相对资格 |
|---|---|---:|---:|---|
| CIP_1/V3A_3／折0 | both | 1 | 0.5 / 0.5 | 合格 |
| CIP_1/V3A_3／折1 | condition | 1 | 0 / 0.5 | 合格 |
| CIP_1/V3A_3／折2 | both | 1 | 0.5 / 0.5 | 合格 |
| CIP_1/V3A_3／折3 | both | 1 | 0.5 / 0 | 合格 |
| CIP_2/V3A_2／折0 | both | 1 | 0.25 / 0 | 合格 |
| CIP_2/V3A_2／折1 | both | 1 | 0.5 / 0.5 | 合格 |
| CIP_2/V3A_2／折2 | both | 1 | 0.5 / 0 | 合格 |
| CIP_2/V3A_2／折3 | both | 1 | 0.5 / 0.5 | 合格 |
| CIP_3/V3A_1／折0 | both | 1 | 0.5 / 0.5 | 合格 |
| CIP_3/V3A_1／折1 | both | 1 | 0.25 / 0 | 合格 |
| CIP_3/V3A_1／折2 | both | 1 | 0.5 / 0.5 | 合格 |
| CIP_3/V3A_1／折3 | both | 1 | 0.5 / 0 | 合格 |
| CIP_4/V3A_4／折0 | state | 1 | 0.25 / 0 | 合格 |
| CIP_4/V3A_4／折1 | both | 1 | 0.25 / 0.5 | 合格 |
| CIP_4/V3A_4／折2 | both | 0.25 | 0.25 / 0.5 | 合格 |
| CIP_4/V3A_4／折3 | state | 1 | 0.25 / 0.5 | 合格 |

四版本最终TRAIN绝对率闭合失败数：{'current': 0, 'condition': 0, 'state': 0, 'both': 0}；相对完整资格失败数：{'current': 0, 'condition': 0, 'state': 0, 'both': 0}。最终资格不回写内部选择。所有component-OFF、平局、失败和内外结果都保留。

所有current最终实现均实际运行，并逐项与父代完整观察+隐藏事件、阈前电压、膜/突触/适应状态及原始计数精确核对。新增的条件/状态版本同样保存完整spike、有效权重/读出、第一试次膜/电导/视觉/私有及共享噪声轨迹、全部最终状态，独立从事件重计数和重建电导/适应/输入。模拟生成事实不由均值数组代替。

[主清单](/Users/qinliu/PycharmProjects/HaiLab_research/results/simulation_network/mechanistic_factorial/manifest.json) · [全部外层指标](/Users/qinliu/PycharmProjects/HaiLab_research/results/simulation_network/mechanistic_factorial/outer_metrics.csv) · [原始网络独立审计](/Users/qinliu/PycharmProjects/HaiLab_research/results/mechanistic_factorial_audit/final_audit.json) · [原始MAT核对](/Users/qinliu/PycharmProjects/HaiLab_research/results/simulation_network/mechanistic_factorial/raw_data_audit.json) · [多尺度原始时间评价](/Users/qinliu/PycharmProjects/HaiLab_research/results/mechanistic_factorial_timing/manifest.json) · [实际生成引擎](/Users/qinliu/PycharmProjects/HaiLab_research/analysis/mechanistic_lif_factorial.py)

这是一只动物、稀疏观察、重复使用的记录上的探索性机制比较。条件/状态水平是建模假设，文献只提供机制动机；相似输出最多支持相容性，不能唯一识别真实脑结构。若某组件无稳定收益，保留负结果和父代，不通过外层调参改写结论。
