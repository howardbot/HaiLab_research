# CIP–V3A 小规模脉冲网络：文献、设计与可运行原型

最新机制比较：已完成输入衰减／放电后适应的96个比较案例及240个配对刺激模拟。训练所选版本将留出群体PSTH误差从11.89降至10.16 Hz/单元，启动峰误差下降24.7%；Fano和ISI尚未同步改善，17例拟合限制失败全部保留。见[结果与简图](/Users/qinliu/PycharmProjects/HaiLab_research/simulation_network/mechanistic_adaptation_report_zh.md)及[适应机制文献](/Users/qinliu/PycharmProjects/HaiLab_research/simulation_network/mechanistic_adaptation_literature_zh.md)。

2026-11-11 目标澄清：主线改为**自主运行的机制网络与竞争结构检验**。新建的电导型 LIF 引擎包含膜电位、兴奋／抑制突触、阈值重置及传导延迟；不使用测试试次的真实早期 spike 或经验 PSTH 模板作为输入。见 [机制模拟说明](/Users/qinliu/PycharmProjects/HaiLab_research/simulation_network/mechanistic_direction_zh.md) 和 [LIF 引擎](/Users/qinliu/PycharmProjects/HaiLab_research/analysis/mechanistic_lif.py)。已完成六种结构的 96 个真实训练／留出拟合及受限合成结构恢复检查，平均率接近但真实启动瞬态仍明显失配，尚未识别真实结构。[首轮机制结果](/Users/qinliu/PycharmProjects/HaiLab_research/simulation_network/mechanistic_lif_fit_report_zh.md)。下文保留原始点过程原型与统计预测分支的历史设计，其成绩不能作为新机制网络的验证。

2026-11-09。用户已确认：建模的是 CIP 和 V3A 两个脑区，保留全部四组同步记录；首先改变视觉刺激起始时间、持续时间和刺激间隔。

本目录提供一套**生成式假设模型**。已有代码可以生成 spike times、条件放电强度和不同刺激时序的响应；尚未通过独立留出数据验证真实 spike timing 的预测能力。所有新结果保存在 `results/simulation_network/`，原始数据和已有分析结果未改动。

后续直接比较已完成：见 [真实数据对比报告](/Users/qinliu/PycharmProjects/HaiLab_research/simulation_network/real_comparison_report_zh.md)。训练区块估计的输入时间轮廓，在留出区块上比通用阶跃更接近真实平均响应；这仍不是逐spike预测验证。用户进一步明确“更多刺激”指单试次更多脉冲，相应扫描单列报告。

v3 在训练数据内部选择波动与共同输入候选，再用外部区块比较 PSTH、首 spike、条件计数变异、跨区相关和 ISI。[联合校准报告](/Users/qinliu/PycharmProjects/HaiLab_research/simulation_network/joint_fit_report_zh.md)

v4 进一步校准逐单元试次增益。另有真实记录上的 10 ms 放电计数预测，比较自身、同区和跨区历史的贡献。[逐单元校准与预测报告](/Users/qinliu/PycharmProjects/HaiLab_research/simulation_network/unit_gain_and_forecast_report_zh.md)

v5 校准两个脑区的群体增益，降低了区内群体方差误差，跨区协方差误差上升。10 ms 预测加入刺激前和刺激初期的放电计数后，留出得分小幅改善。[群体波动与试次状态报告](/Users/qinliu/PycharmProjects/HaiLab_research/simulation_network/population_gain_and_state_report_zh.md)

V6 分别匹配刺激后早期与持续段的群体波动。另在相同的 5 ms 留出计数上比较了两种预测更新频率。[分段群体波动与 5 ms 预测报告](/Users/qinliu/PycharmProjects/HaiLab_research/simulation_network/phase_gain_and_fine_forecast_report_zh.md)

V7 调整早晚阶段的群体状态共享程度，第二组改善最明显。[留出结果简图](/Users/qinliu/PycharmProjects/HaiLab_research/results/simulation_network/figures/cip_v3a_heldout_brief.png)

## 1. 模型究竟要有多少神经元？

逐一读取全部八个 MAT 文件后的计数如下。每组有775个匹配试次、96个刺激组合。

| 同步记录 | CIP记录单元 | V3A记录单元 | 模型总单元 | CIP模型 E/I，25%先验 | V3A模型 E/I，25%先验 |
|---|---:|---:|---:|---:|---:|
| CIP_1 / V3A_3 | 9 | 6 | 15 | 7 / 2 | 4 / 2 |
| CIP_2 / V3A_2 | 10 | 13 | 23 | 7 / 3 | 10 / 3 |
| CIP_3 / V3A_1 | 8 | 13 | 21 | 6 / 2 | 10 / 3 |
| CIP_4 / V3A_4 | 7 | 10 | 17 | 5 / 2 | 7 / 3 |

`N_I=floor(0.25*N+0.5)`，`N_E=N-N_I`；小样本取整后不会恰好等于25%。这些 E/I 数字是**模型设定**，不是实际记录细胞的类型鉴定。跨日单元可能重复，76个条目不能当作76个已确认独立神经元。当前样本是局部回路的一小部分，所以模型保留外源驱动，不能把15–23个单元当作完整皮层回路。

计数、四极管分布、逐单元放电率及首spike分布：`results/simulation_network/data_audit/`。审计代码：`analysis/simulation_data_audit.py`。MAT中没有波形或细胞类型字段，`UnitID`为空。首spike潜伏期按有spike的试次条件计算，同时单独报告无spike概率；它不是视觉诱发响应起始潜伏期。

## 2. 抑制性神经元比例：文献能告诉我们什么？

针对性搜索没有找到可直接给出**V3A或功能定位CIP的全神经元抑制比例**的定量原始研究。最接近的证据是Hendry等在猴视觉区V2和顶叶5/7区的跨层GABA组织学计数，约25%。因此初始模型两区均用25%，并检查15%、20%、25%、30%；这个敏感性网格是分析者选择，不是文献置信区间。[Hendry et al., 1987](https://pmc.ncbi.nlm.nih.gov/articles/PMC6568832/)

这个比例具有区域、层次和测量方法限制。新的V1计数给出约11%，与旧计数分母不同，不能直接移植到V3A/CIP。[Kelly et al., 2019](https://pmc.ncbi.nlm.nih.gov/articles/PMC6458914/)。2026年包含V3A的标记研究统计的是特定钙结合蛋白阳性群体，也不能当作全神经元E/I普查。[Brigande et al., 2026](https://doi.org/10.1523/JNEUROSCI.0192-26.2026)

本项目动物物种字段仍待核实；以上是macaque文献先验。组织总体比例还不等于胞外记录样本的抽样比例。详细证据、分母和类型鉴定限制见 `ei_literature_notes.md`。

## 3. 为什么先选随机点过程网络？

首版采用带时延、E/I符号和不应期的条件强度模型。它直接描述“给定刺激与过去spikes，下一个时间箱的放电概率”，适合我们现有胞外时间戳。Truccolo的框架同时包含刺激、自身历史和群体历史；Pillow的视觉模型进一步提供耦合群体编码的先例。[Truccolo et al., 2005](https://doi.org/10.1152/jn.00697.2004)，[Pillow et al., 2008](https://doi.org/10.1038/nature07140)

模型形式为：

\[
\lambda_{ir}(t)=R_{ir}(t)\,\operatorname{softplus}_{2\mathrm{Hz}}\left[
b_i+k_i(c_r)S_i(t)+z_{i,b(r)}+u_{a(i),r}(t)+q_i v_r(t-d_{a(i)})
+\sum_j W_{ij}h_{jr}(t-d_{ij})-m_i\right].
\]

其中R是不应期门控，S是视觉脉冲的延迟响应，z是区块基线偏移，u是各区独立而区内共用的外源驱动，v是可开关的跨区共同快速驱动，h是既往spike的指数滤波，m为近似基线中心化。条件强度转为每箱概率：`p=1-exp(-lambda*dt)`。代码使用softplus保证正值与数值稳定；这是我们的建模选择，并非宣称复现了文献中的规范指数GLM。

- 每区有局部E→E、E→I、I→E、I→I连接，禁用自连接；模型I单元的输出为负。
- 跨区投射仅从模型E单元发出，可到达另一脑区E或I；首版“directed_coupling”含两组方向不同、时延不同的投射，并不表示数据已支持双向解剖连接。
- 默认1ms时间箱、2ms不应期、10ms历史滤波；局部2ms、V3A→CIP 6ms、CIP→V3A 10ms均为**待检验设定**。输入只依赖过去spikes，未使用未来目标spikes。
- 独立视觉响应起始先验为V3A46ms、CIP52ms，来自群体视觉潜伏期研究。两者之差**不是测得的轴突传导时延**，也不能与刺激后首spike直接比较。[Doudlah et al., 2022](https://elifesciences.org/articles/78712)
- 每个单元使用全数据的基线率和收缩后的96条件平均率作描述性锚点。0–500ms平均率变为延迟响应的渐近驱动目标，尚未精确拟合经验PSTH或放电率。
- 不同区块的基线均值来自现有数据，并在对应情景中明确注入。模拟再现此偏移是生成检查，不能作为新发现或独立验证。

如果研究目标转向膜电位、适应或特定电流机制，再加LIF/AdEx模型更合适。现有导出不能识别膜电容、阈值和突触电流；增加这些参数并不会自动识别真实回路。[Brunel, 2000](https://pubmed.ncbi.nlm.nih.gov/10809012/)，[Brette & Gerstner, 2005](https://pubmed.ncbi.nlm.nih.gov/16014787/)

## 4. 四极管几何怎样进入模型？

使用名义中心坐标：`8 7 / 6 5 / 4 3 / 2 1`，行、列间距300µm。前两行来自已有记录，后两行编号和两轴间距是用户接受的工作假设。单元暂放在所属四极管中心作为观测位置代理；这不是细胞定位。

局部连边概率为 `0.35*exp(-nominal_distance/600µm)`；600µm衰减长度是模型设定，`--distance-scale-um 0`可关闭空间权重。不同脑区不共享这个局部坐标系，不用300µm计算跨区传导时延，也不由TT编号指定皮层层次。真实细胞定位还需要波形及组织/信号模型。[Mechler et al., 2011](https://pubmed.ncbi.nlm.nih.gov/21613581/)

## 5. 要比较哪些机制？

| 情景 | 经验慢偏移 | 跨区共同快速输入 | 跨区连接 |
|---|---|---|---|
| independent | 无 | 无 | 无 |
| slow_offset | 有 | 无 | 无 |
| common_fast | 无 | 有 | 无 |
| shared_input | 有 | 有 | 无 |
| directed_coupling | 无 | 无 | 有 |
| both | 有 | 有 | 有 |

每个情景仍有局部回路、独立于另一区的背景输入和共同的视觉刺激标签。共同快速输入可晚6ms到达CIP；它提供“没有跨区连接也有方向性时序”的重要对照。未观测神经元可改变观察到的有效耦合，因此不能从拟合的历史系数直接恢复真实突触。[Vidne et al., 2012](https://doi.org/10.1007/s10827-011-0376-2)，[Brinkman et al., 2018](https://journals.plos.org/ploscompbiol/article?id=10.1371/journal.pcbi.1006490)

跨情景放电率尚未严格匹配，故不能把更高相关直接归因于某一种机制；这是后续拟合和机制恢复实验要解决的问题。

## 6. 视觉刺激时间实验

参考脉冲持续1.017s，近似本数据118→120约1016–1025ms的事件间隔。这里的120是刺激结束、靶出现及注视点消失的复合事件；原型只模拟视觉驱动，没有选择、奖励或眼动模型。

| schedule | 相对起始时间 | 持续时间/间隔 |
|---|---|---|
| reference | 0ms | 1017ms |
| delayed | +150ms | 1017ms |
| short | 0ms | 250ms |
| paired_100ms_gap | 0、300ms | 两次各200ms，中间空隙100ms |
| paired_300ms_gap | 0、500ms | 两次各200ms，中间空隙300ms |

这些是模型反事实时序。当前视觉核对两次脉冲线性相加，适应仅可能间接由回路/不应期产生；没有拟合短时突触可塑性或双脉冲视觉适应。真实导出没有绝对时钟，无法恢复实验试次间隔，不能把模拟间隔称为实验已有刺激条件。

## 7. 运行与输出

从项目根目录运行；已验证环境 `/opt/homebrew/Caskroom/miniforge/base/envs/HatLab/bin/python`。

```bash
OPENBLAS_NUM_THREADS=1 python analysis/simulation_data_audit.py
OPENBLAS_NUM_THREADS=1 python analysis/two_area_spiking.py --seeds 20261109 20261110 20261111
OPENBLAS_NUM_THREADS=1 python analysis/two_area_spiking.py --scenario both --schedule reference delayed short paired_100ms_gap paired_300ms_gap --conditions 24 --output-dir results/simulation_network/timing_demo
python -m unittest discover -s analysis -p 'test_*.py'
```

默认各组模拟8个条件完整区块，每块96条件，共768试次；不模拟末尾不完整组，也不复制第四组额外的两行。每试次独立初始化并有250ms预热，区块索引不等于真实采集时钟。时序演示用24个条件、8区块、192试次以加快预览，覆盖全部四组。`--conditions 96`恢复完整条件集。E/I敏感性用12条件、8区块、96试次、两随机种子，四组全部保留；这个缩小网格只检查原型敏感性，不替代正式全条件估计。

NPZ保存稀疏spike的`trial/unit/sample_index/time_s`、平均条件强度、网络权重和模型细胞类型。`sample_index`是时间窗计数依据，避免浮点边界误差；`time_s`为相对参考视觉起始的秒数。PNG显示前8试次raster和全试次PSTH。CSV给出率、无spike概率、条件首spike中位数，以及条件控制/条件加区块控制后的群体相关。manifest记录数据和代码指纹、种子及假设。当前方向去除比较使用全部区块均值去除，并未复刻原项目的交叉拟合一维去除。

每次脚本运行覆盖其指定输出目录中的同名派生文件；不同实验应使用不同`--output-dir`。随机图与spike采样均可复现；三个种子是有限的原型检查，不是完整参数鲁棒性证明。

## 8. 怎样把原型推进到真正的预测？

先固定少量模型，比较“刺激+自身历史”“加刺激前慢因子”“加另一脑区过去spikes”“全部因素”。整区块留出，所有条件率、慢因子、缩放、正则化和连接参数只在训练集估计；在测试试次只使用预测时刻已获得的刺激/基线/过去spikes。当前代码用全数据锚定，因此**尚未完成这一步**。

主要指标应包括留出spike对数似然/信息增益、概率校准、PSTH及ISI/计数变异的后验预测检查；时间重标定还需考虑离散时间修正。[Brown et al., 2002](https://pubmed.ncbi.nlm.nih.gov/11802915/)，[Haslinger et al., 2010](https://pmc.ncbi.nlm.nih.gov/articles/PMC2932849/)

接着在已知生成机制的六类模拟上检查误报与恢复能力：共同输入是否被误判为跨区连接？植入连接后能否恢复时延？换E/I比例、随机图、输入强度或稀疏观测是否改变判断？只有这些验证通过，才适合讨论模型在真实数据上支持哪种解释。完整文献和验证建议见 `model_literature_notes.md`。
