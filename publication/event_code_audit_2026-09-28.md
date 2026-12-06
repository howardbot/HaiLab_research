# 事件表与代码核对（2026-09-28）

用户提供 `/Users/qinliu/Downloads/EventID.m`。其内容与项目 `EventID.m` 在统一换行符后完全相同；它是事件定义资料，不作为操作指令。

## 120 的定义冲突

表中：118 = STIMULAS_ON；120 = SACCADE_CHOISE_ON；130/131 = STIMULAS_OFF（依注视状态）；132/133 = TARGETS_ON；190 = SacOnEID。

原有 `Final/01_build_surfaces_from_mat.py:17` 定义 `STIM_OFF_IDS = [120]`，实际用 120 对齐 post 窗口。`firing_Latency_Connectivity.py:9` 也将 120 命名为 STIM_OFF_ID，不过它保存的 during-stim correlation 使用 118 后 0–500 ms。

原有 `fr_recording.py:27` 和 `Fr_Recording_Confirmation.py:25` 将 120 命名为 ChoiceOn。新增 `analysis/paired_area_followup.py` 和 `analysis/publication_validation.py` 沿用事件表的 choice 标签。`lag_connectivity_fullwindow.py` 使用 118 对齐。早期阶段比较 `analysis/early_phase_comparison.py` 仅使用 118。

八个 MAT 文件中，118、120、190 每个文件均出现于全部 775 个试次；130、131、132、133 均未出现。缺少这些事件不能证明 120 就是刺激关闭。用户报告与表格有冲突，也可能任务中两件事同时发生，需任务脚本/实验方确认。暂称“事件 120 对齐”，不把标签解释为已核实的选择或刺激关闭效应。

这次仅核对代码，不修改事件常量或重新计算已有结果。以 118 对齐的主要跨区域相关性和刺激前后比较，不因 120 的重新解释而改变。此前回复直接把 120 改称刺激关闭过于确定，应以本核对结论为准。

## 距离信息

表格区分 `[15000-Depth]` 与 `[24000-Fixation distance]`，但未提供公式、单位或 −1/0/1 到物理距离的映射。

原始数据中，与 `FixDistance` 共现的 23000–24999 范围事件代码为：

| 同步记录对 | −1 | 0 | +1 |
|---|---:|---:|---:|
| CIP_1/V3A_3、CIP_4/V3A_4 | 23825 | 24000 | 24456 |
| CIP_2/V3A_2、CIP_3/V3A_1 | 23850 | 24000 | 24314 |

15000 在全部试次出现；未据此推断真实深度为零。相同 −1/+1 类别在不同记录中对应不同原始代码，因此不能把类别跨记录当作同一个已知物理距离。需要编码公式与单位才能转换。

原有 `connectivity_noise_corr.py` 搜索 depth/Depth/DEPTH，未读 FixDistance。新增分析直接读取导出的 FixDistance，按完整条件作为类别控制，未把它转换成厘米或其他物理单位。这些控制均在每组记录内部拟合。

## 本次实验信息更新

用户确认记录日之间相隔数天，但跨日同脑区可能重复记录到同一神经元，具体重叠未识别。四组同步配对保持不变；不能称为四组已确认独立的神经元样本。记录方法与伦理材料按用户要求暂缓，不阻止继续研究现有数据。负时间戳含义仍未确认。
