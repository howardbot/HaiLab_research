"""Report the physically verified regional-input hypothesis."""
import json
from pathlib import Path
import numpy as np
from mechanistic_combined_report import ROOT,read,find,avg,change,link

OUT=ROOT/'results/simulation_network/mechanistic_lif_regional'
PULSES=ROOT/'results/mechanistic_regional_pulses'
REPORT=ROOT/'simulation_network/mechanistic_regional_report_zh.md'


def delta(a,b):return '持平' if np.isclose(a,b,atol=1e-10,rtol=0) else change(a,b)


def main():
    audit_path=ROOT/'results/mechanistic_regional_audit/final_audit.json'
    audit=json.loads(audit_path.read_text());assert audit['all_checks_passed'] and audit['fits']==16
    raw=json.loads((OUT/'raw_data_audit.json').read_text());assert raw['fits_checked']==16
    pulse_audit=json.loads((PULSES/'raw_validation.json').read_text());assert pulse_audit['status']=='PASS'
    summary=read(OUT/'summary.csv');detail=read(OUT/'independent_validation_summary.csv')
    previous=find(summary,'all','global_control');new=find(summary,'all','regional');before=find(detail,'all','global_control');after=find(detail,'all','regional')
    table=[]
    for label,key,scale in [('PSTH RMSE，Hz/单元','area_psth_rmse_hz',1),('Fano分布W1','fano_distribution_w1',1),('ISI CDF误差，百分点','isi_cdf_mae',100),('协方差归一化误差','covariance_error',1)]:
        values=[float(r[key])*scale for r in (previous,new)]
        table.append(f'| {label} | {values[0]:.3f} | {values[1]:.3f} | {delta(*values)} |')
    values=[avg(r,'unit_mean_rate_w1') for r in (previous,new)];table.append(f'| 单元平均率分布W1，Hz | {values[0]:.3f} | {values[1]:.3f} | {delta(*values)} |')
    for label,key in [('宽启动峰高度误差，Hz/单元','wide_peak_abs_error_hz'),('宽启动峰时间MAE，ms','wide_peak_time_abs_error_ms'),('基线误差，Hz/单元','baseline_abs_error_hz'),('中段减基线误差，Hz/单元','middle_baseline_abs_error_hz'),('晚期减基线误差，Hz/单元','late_baseline_abs_error_hz')]:
        values=[avg(r,key) for r in (before,after)];note=delta(*values) if values[0]>0 else f'绝对变化{values[1]-values[0]:+.3f}'
        if key=='wide_peak_time_abs_error_ms':note=f'绝对变化{values[1]-values[0]:+.3f} ms'
        table.append(f'| {label} | {values[0]:.3f} | {values[1]:.3f} | {note} |')
    pairs=[]
    for pair in sorted({r['pair'] for r in summary if r['pair']!='all'}):
        values=[float(find(summary,pair,m)['area_psth_rmse_hz']) for m in ('global_control','regional')]
        pairs.append(f'| {pair} | {values[0]:.3f} | {values[1]:.3f} | {delta(*values)} |')
    choice_rows=[];fallback=0;different=0
    for path in sorted(OUT.glob('*_fit.npz')):
        with np.load(path) as s:
            indices=s['regional_source_indices'];names=s['regional_source_names'];arrival=s['regional_arrival_s'];tau=s['regional_rise_tau_s']
            fallback+=int(s['area_fallback'].sum());different+=int(indices[0]!=indices[1])
            choice_rows.append(f"| {str(s['pair'])}／折{int(s['fold'])} | {str(names[0])}：{1000*arrival[0]:g}/{1000*tau[0]:g} ms | {str(names[1])}：{1000*arrival[1]:g}/{1000*tau[1]:g} ms |")
    p1=find(detail,'CIP_1/V3A_3','regional');p2=find(detail,'CIP_2/V3A_2','regional')
    pulse=read(PULSES/'area_incremental_response.csv');pulse_rows=[]
    for area in ('CIP','V3A'):
        values=[]
        for gap in (.05,.15,.3):
            take=[r for r in pulse if r['area']==area and np.isclose(float(r['gap_s']),gap)]
            first=np.mean([float(r['first_evoked_mean_count']) for r in take]);second=np.mean([float(r['second_increment_mean_count']) for r in take])
            values.append(f'{second/first:.3f}' if first>0 else '未定义')
        pulse_rows.append(f'| {area} | '+' | '.join(values)+' |')
    rmse=float(new['area_psth_rmse_hz']);oldrmse=float(previous['area_psth_rmse_hz'])
    text=f'''# 自主网络：CIP与V3A分别选择输入动力学

四组／四折区域模型的群体曲线误差为 **{rmse:.3f} Hz/单元**，原全局输入主选择为 **{oldrmse:.3f}**，{delta(oldrmse,rmse)}。宽启动峰时间MAE为 **{avg(after,'wide_peak_time_abs_error_ms'):.3f} ms**，对照为 **{avg(before,'wide_peak_time_abs_error_ms'):.3f} ms**。这些结果来自完整网络实际运行，而非事后拼接实际spike输出。

## 为什么检验区域差异

此前两区共用同一种指令到达／上升规则。单独改变上升过程后曲线误差由6.926降至6.590，继续配对提前输入没有额外改善。联合检验已完整结束并冻结。{link('联合检验完整报告',ROOT/'simulation_network/mechanistic_phase_rise_report_zh.md')}

本轮让CIP和V3A分别从已有五个物理来源中选择：step、rise5、rise10、advance5_rise5、advance10_rise10。每个来源的电流幅度已用相同预算校准，本轮不再拟合幅度。每区选定自己的输入到达、r上升时间常数、背景电流和E/I视觉幅度，组装六电流与双区域输入状态，然后实际模拟整个电导LIF网络。噪声、连接、合成E/I身份、膜参数、不应期、读出和随机数矩阵／抽样顺序保持相同。

TRAIN选择要求来源原全局基础合格、本区平均率闭合、Fano有限，本区Fano W1和峰时间不超出原主选择同区的预设相对限度，再按本区两图TRAIN曲线RMSE平均选择。细TRAIN曲线已用于选择，不作为神经驱动或spike模板。逐区域选择最小化区域误差之和，不保证原全局两区平方根指标或外层误差最优。某区无合格来源时会显式退回原全局来源并标记；本轮{fallback}个区域触发回退。

模型类别从五个全局输入扩展为25个可能区域组合，增加了选择自由度；不能将改进完全归因于更精确的真实生物机制。四组CIP/V3A读出仍为9/6、10/13、8/13、7/10，全部模型细胞参与读出。

{link('执行前协议与区域限制定义',ROOT/'simulation_network/mechanistic_regional_protocol_zh.md')}

## 完整留出对比

黑线是真实，灰线是原共用输入模型，绿线是区域输入模型。曲线为四折／两图平均的10 ms率，误差先逐图计算再平均。

![区域输入模型与真实数据]({OUT/'heldout_regional_brief.png'})

| 指标，越低越好 | 原全局输入 | 区域输入模型 | 变化 |
|---|---:|---:|---|
{chr(10).join(table)}

宽启动峰搜索窗为30–100 ms，10 ms峰箱中心，数值平峰容差1e−10 Hz取最早箱。平均时间差低于10 ms不代表亚毫秒精度，也不是逐个真实spike预测准确率。单元分布比较不按任意真实／模拟细胞索引配对。

| 记录对 | 原模型RMSE | 区域模型RMSE | 变化 |
|---|---:|---:|---|
{chr(10).join(pairs)}

![区域模型的曲线及峰时间误差]({OUT/'heldout_regional_errors.png'})

## 每个区域选了什么

16例中{different}例两区选择不同来源。下表为来源名称及“输入到达／上升时间常数”；它们相对导出118事件定义，不是测得的神经传导时间。

| 记录对／折 | CIP输入 | V3A输入 |
|---|---|---|
{chr(10).join(choice_rows)}

第一组CIP晚期相对基线：真实{float(p1['cip_real_late_minus_baseline_hz']):+.3f} Hz，区域模型{float(p1['cip_sim_late_minus_baseline_hz']):+.3f} Hz；第二组V3A中段相对基线：真实{float(p2['v3a_real_middle_minus_baseline_hz']):+.3f} Hz，模型{float(p2['v3a_sim_middle_minus_baseline_hz']):+.3f} Hz。这两处真实反应低于基线，模型仍高于基线，方向尚未复现。整体宽峰高度误差也未改善，因此本轮主要收益是峰时序，尚未解决启动峰高度和峰后抑制。

跨区残差r为模型{float(new['sim_cross_r']):.3f}、真实{float(new['real_cross_r']):.3f}。区域输入的选择不能识别或调出真实跨区耦合。真实TRAIN与真实留出平均曲线约1.984 Hz/单元的差异只作重复性参考，不是严格噪声下限或相似度百分比。

## 生成性与核对

每例实际运行两张TRAIN图各576试次、两张外层图各192试次，共64个区域网络实现。输出由膜电位阈值生成，r/q/h按区域输入积分，w仅由生成spike累积。当前local_only有效跨区权重为零，故新模拟每区应与所选来源在相同随机流下精确复现；这只是特殊局部模型的正确性合同。

生产TRAIN计数逐区域对照缓存来源；生产外层另外逐项对照完整burn-in事件、阈前电压、膜／电导／w及视觉电流轨迹。父代TRAIN未保存全事件，因此不声称生产TRAIN全事件比较，另用纯模拟夹具验证完整逐事件分解。故意加入有效跨区连接时，精确分解合同必须拒绝；这不证明真实脑区独立。

## 多脉冲预测

固定fold0四组区域模型／原两图／每图24试次，用六种指令模拟48次：空白、仅首100 ms、双100 ms间隔50/150/300 ms、连续200 ms。两区按各自输入到达定义响应窗，r/q/h/w跨OFF和间隔演化。每区事件／状态对照其已冻结来源的同种子反事实。

| 区域模型第二增量／首作用，汇总比值 | 50 ms间隔 | 150 ms | 300 ms |
|---|---:|---:|---:|
{chr(10).join(pulse_rows)}

![区域网络的脉冲间恢复预测]({PULSES/'regional_pulse_recovery.png'})

首作用=首脉冲减空白，第二增量=双脉冲减仅首脉冲在第二窗口计数。全部有符号效果保留，非正首作用时个体比值未定义。相同指令不保证不同输入状态的实际电荷相同，积分另行保存。尚无匹配的真实多脉冲记录，这些仍是模型预测。

## 完整性与边界

区域参数组装、生成引擎、实际有效跨区权重限制、同源／异源区域逐事件复现、TRAIN选择契约测试通过。独立审计重建区域选择与所有物理模拟计数、输入r/q/h、w、source区域事件／轨迹、原始MAT引用、指标和来源指纹。旧全局输出与文件保持冻结。

这是一种更灵活的区域输入异质性模型，所有外层折已多轮探索，不是独立生物学确认。若更接近，只能说明区域输入差异在当前local_only模型中足以解释某些统计；不能证明真实脑区不相连，也不能唯一恢复连接、受体或系统结构。

{link('主清单',OUT/'manifest.json')} · {link('全部外层指标',OUT/'outer_metrics.csv')} · {link('独立审计',audit_path)} · {link('原始MAT核对',OUT/'raw_data_audit.json')} · {link('瞬态／宽峰指标',OUT/'independent_validation_summary.csv')} · {link('配对审计',PULSES/'raw_validation.json')}

{link('实际生成引擎',ROOT/'analysis/mechanistic_lif_regional.py')} · {link('报告生成',Path(__file__).resolve())}
'''
    REPORT.write_text(text);print(str(REPORT))


if __name__=='__main__':main()
