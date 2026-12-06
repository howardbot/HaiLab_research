# 投稿准备评估

2026-09-14。当前判断：**可以形成一篇单动物探索性研究的完整工作稿，但尚不具备直接投稿条件，也不能保证现有结果足以获得接收。**

当前完整可用数据为八个 MAT 文件、四组同步记录、每组 775 个配对试次、76 个记录单元条目。用户确认一只猴、数据未发表、没有更多可用数据。76 不是已核实的跨记录独立神经元数；3,100 个配对试次也不是 3,100 个生物学重复。

## 已完成的实质工作

- 对全部记录进行完整刺激条件、慢漂移和两区域基线控制。
- 完成 1,000 次完整重拟合的分块 bootstrap，替代之前仅重采样固定残差的区间。
- 完成 1,999 次分块符号零假设敏感性检验，并保留之前循环移位检验的不一致结果。
- 完成有时间缓冲的五折内部交叉验证，所有响应模型均在训练数据拟合。
- 复核全部四组记录的区域差异，未只保留 CIP_2/V3A_2。
- 检查原始时间戳、短 ISI 和重复数组，分析负时间戳值的影响。
- 编写英文论文工作稿、参考文献与主张对照表；生成 PNG、SVG、PDF 主图和机器可读结果。
- 两项数值测试通过：重采样权重与显式复制行等价；已知共同刺激/漂移成分可被正确移除。所有真实数据主模型还与直接最小二乘结果核对一致。

## 论文主线应如何调整

**较有依据的主线：**在这只动物的同步 CIP–V3A 记录中，完整条件和慢变化控制后仍存在幅度有限的共同变异，并对内部留出试次提供小幅预测增益。

最稳健的 CIP_1/V3A_3：r = 0.215，重拟合 95% 区间 0.112–0.306；加入另一区域活动后，聚合留出误差降低约 3.4%。这不是“准确率增加 3.4%”，也不是解释全部神经活动变异的 3.4%。该记录仍有一折预测变差。

**不支持作为主结论：**CIP 普遍比 V3A 有更强的刺激/选择阶段增加。两个阶段的区域差值都在四组中两正两负；假设记录独立时的精确符号翻转敏感性检验均为 p = 0.75。这说明证据不支持一致方向，不代表证明两区域等效。

**不能使用的表述：**首次发现、前馈连接、因果传递、选择编码、普遍区域分离、跨动物复现、全新统计方法。

已有相关研究覆盖 CIP/V3A 的感觉、选择、扫视和局部相关性，因此仅凭区域差异图不足以建立新意。[相关文献与主张对照](/Users/qinliu/PycharmProjects/HaiLab_research/publication/literature_and_claims.md)

## 无法从现有导出文件补出的信息

| 信息 | 为什么影响投稿 | 目前状态 |
|---|---|---|
| 物种、性别、年龄、动物 ID、伦理批准 | 构成真实实验方法与动物研究声明 | 未提供，不能代填 |
| 四组采集日期、单元跨记录身份 | 决定记录的独立性和实际样本量 | 未核实 |
| 仪器、采样率、脑区定位、spike sorting | 决定记录质量和方法可复现性 | 原始波形不在当前数据中 |
| 127 个负时间戳单值的含义 | 区分“真实无 spike”与“该单元不可用” | 影响敏感性已评估，语义未确认 |
| 任务说明、刺激单位、FixDistance 编码 | 决定科学问题和条件解释 | −1/0/1 不可当作已知物理距离 |
| 选择方向和眼动编码 | 支持选择调谐或控制眼动混杂 | 有事件时间，缺乏已验证的方向/眼位映射 |
| 作者、贡献、资助、数据公开安排 | 完成投稿材料 | 留有明确待填项 |

这些是事实缺口，不是需要增加更多显著性分析才能解决的问题。已经确认没有更多数据后，不应无限扫描窗口、阈值或神经元子集来寻找更漂亮的结果。

## 可行的投稿路径

1. 先由实验负责人核对上述方法信息与工作稿，尤其是单元占位值、动物身份和独立记录日期。现有代码和图表已可供其逐项审阅。
2. 将论文明确定位为单动物、回顾性、探索性研究。单动物并不自动等于无法发表，但限制推广性，也使科学贡献和质量证据更关键。
3. 补齐方法后，再评估是否有足够独特的生物学问题支撑投稿。可以考虑向领域相关期刊做简短的投稿前咨询；现在未发送任何邮件或上传任何文件。
4. eNeuro 的范围包括有科学价值的观察性研究，作者指南要求清楚定义动物/测量层级并报告效应量和不确定性。可把它作为后续适配评估对象，不能据此预测接收。[官方范围](https://www.eneuro.org/content/overview)、[作者指南](https://www.eneuro.org/content/information-authors)。Journal of Neurophysiology 也是主题相关的候选，详见文献对照文件。

如果实验方法和占位值语义无法核实，应保留为内部研究报告；如果这些可以补齐但科学贡献仍不足，预印本只能作为另一种传播方式，不能被称为同行评审发表。当前没有进行公共发布。

## 交付文件

- [英文论文工作稿](/Users/qinliu/PycharmProjects/HaiLab_research/publication/manuscript_draft.md)
- [分析方案及后续变更记录](/Users/qinliu/PycharmProjects/HaiLab_research/publication/analysis_plan.md)
- [已知/未知实验信息](/Users/qinliu/PycharmProjects/HaiLab_research/publication/study_metadata.json)
- [文献与可支持主张](/Users/qinliu/PycharmProjects/HaiLab_research/publication/literature_and_claims.md)
- [BibTeX 参考文献](/Users/qinliu/PycharmProjects/HaiLab_research/publication/references.bib)
- [投稿阶段验证脚本](/Users/qinliu/PycharmProjects/HaiLab_research/analysis/publication_validation.py)
- [主图 PNG](/Users/qinliu/PycharmProjects/HaiLab_research/results/publication_validation/validation_summary.png)、[SVG](/Users/qinliu/PycharmProjects/HaiLab_research/results/publication_validation/validation_summary.svg)、[PDF](/Users/qinliu/PycharmProjects/HaiLab_research/results/publication_validation/validation_summary.pdf)

![验证主图](/Users/qinliu/PycharmProjects/HaiLab_research/results/publication_validation/validation_summary.png)
