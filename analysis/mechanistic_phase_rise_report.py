"""Report the complete paired arrival/rise extension and frozen controls."""
import json
from pathlib import Path

import numpy as np

from mechanistic_combined_report import ROOT,read,find,avg,change,link

OUT=ROOT/'results/simulation_network/mechanistic_lif_phase_rise'
OLD=ROOT/'results/simulation_network/mechanistic_lif_rise'
LATENCY=ROOT/'results/simulation_network/mechanistic_lif_latency'
PULSES=ROOT/'results/mechanistic_phase_rise_pulses'
REPORT=ROOT/'simulation_network/mechanistic_phase_rise_report_zh.md'
LABELS={'step':'瞬时输入','rise5':'原到达＋5 ms上升','rise10':'原到达＋10 ms上升',
        'advance5_rise5':'提前5 ms＋5 ms上升','advance10_rise10':'提前10 ms＋10 ms上升',
        'legacy_coarse':'五候选旧粗规则所选','selected':'五候选主规则所选'}


def delta(a,b):return '持平' if np.isclose(a,b,atol=1e-10,rtol=0) else change(a,b)


def main():
    audit_path=ROOT/'results/mechanistic_phase_rise_audit/final_audit.json'
    audit=json.loads(audit_path.read_text());assert audit['all_checks_passed'] and audit['fits']==16
    raw=json.loads((OUT/'raw_data_audit.json').read_text());assert raw['fits_checked']==16
    pulse_audit=json.loads((PULSES/'raw_validation.json').read_text());assert pulse_audit['status']=='PASS'
    summary=read(OUT/'summary.csv');old=read(OLD/'summary.csv');initial=read(LATENCY/'summary.csv')
    detail=read(OUT/'independent_validation_summary.csv');selection=read(OUT/'selection.csv');candidates=read(OUT/'training_candidates.csv')
    chosen=find(summary,'all','selected');before=find(old,'all','selected');step=find(summary,'all','step')
    ind=find(detail,'all','selected');oldind=find(detail,'all','previous_rise');stepind=find(detail,'all','step')
    table=[]
    for label,key,scale in [('PSTH RMSE，Hz/单元','area_psth_rmse_hz',1),('Fano分布W1','fano_distribution_w1',1),('ISI CDF误差，百分点','isi_cdf_mae',100),('协方差归一化误差','covariance_error',1)]:
        values=[float(r[key])*scale for r in (step,before,chosen)]
        table.append(f'| {label} | '+' | '.join(f'{v:.3f}' for v in values)+f' | {delta(values[1],values[2])} |')
    values=[avg(r,'unit_mean_rate_w1') for r in (step,before,chosen)]
    table.append('| 单元平均率分布W1，Hz | '+' | '.join(f'{v:.3f}' for v in values)+f' | {delta(values[1],values[2])} |')
    for label,key in [('宽启动峰高度误差，Hz/单元','wide_peak_abs_error_hz'),('宽启动峰时间MAE，ms','wide_peak_time_abs_error_ms'),('中段减基线误差，Hz/单元','middle_baseline_abs_error_hz'),('晚期减基线误差，Hz/单元','late_baseline_abs_error_hz'),('0–30 ms减基线误差，Hz/单元','early0_30_baseline_abs_error_hz')]:
        values=[avg(r,key) for r in (stepind,oldind,ind)]
        note=delta(values[1],values[2]) if values[1]>0 else f'绝对变化{values[2]-values[1]:+.3f}'
        if key=='wide_peak_time_abs_error_ms':note=f'绝对变化{values[2]-values[1]:+.3f} ms'
        table.append(f'| {label} | '+' | '.join(f'{v:.3f}' for v in values)+f' | {note} |')
    pairs=[]
    for pair in sorted({r['pair'] for r in selection}):
        values=[float(find(t,pair,'selected')['area_psth_rmse_hz']) for t in (initial,old,summary)]
        pairs.append(f'| {pair} | '+' | '.join(f'{v:.3f}' for v in values)+f' | {delta(values[0],values[2])} |')
    fixed=[]
    for name,label in LABELS.items():
        row=find(summary,'all',name);diag=find(detail,'all',name);take=[r for r in candidates if r['mechanism']==name]
        flags=f"{sum(r['base_eligible']=='True' for r in take)}/16；{sum(r['eligible']=='True' for r in take)}/16" if take else '所选引用'
        fixed.append(f"| {label} | {float(row['area_psth_rmse_hz']):.3f} | {avg(diag,'wide_peak_time_abs_error_ms'):.3f} | {float(row['fano_distribution_w1']):.3f} | {flags} |")
    choices='、'.join(f"{LABELS[name]} {sum(r['selected_mechanism']==name for r in selection)}例" for name in list(LABELS)[:5])
    p1=find(detail,'CIP_1/V3A_3','selected');p2=find(detail,'CIP_2/V3A_2','selected')
    pulse=read(PULSES/'five_model_area_incremental_response.csv');prows=[]
    for name in list(LABELS)[:5]:
        values=[]
        for gap in (.05,.15,.3):
            take=[r for r in pulse if r['mechanism']==name and np.isclose(float(r['gap_s']),gap)]
            first=np.mean([float(r['first_evoked_mean_count']) for r in take]);second=np.mean([float(r['second_increment_mean_count']) for r in take])
            values.append(f'{second/first:.3f}' if first>0 else '未定义')
        prows.append(f'| {LABELS[name]} | '+' | '.join(values)+' |')
    rmse=float(chosen['area_psth_rmse_hz']);oldrmse=float(before['area_psth_rmse_hz']);steprmse=float(step['area_psth_rmse_hz'])
    text=f'''# 自主网络：输入到达与上升过程的联合敏感性

完整四组／四折后，五候选主规则所选模型的曲线误差为 **{rmse:.3f} Hz/单元**，上一轮为 **{oldrmse:.3f}**，{delta(oldrmse,rmse)}；相对本次持续工作前的瞬时输入模型{steprmse:.3f}，{delta(steprmse,rmse)}。宽启动峰时间误差为 **{avg(ind,'wide_peak_time_abs_error_ms'):.3f} ms**，上一轮为 **{avg(oldind,'wide_peak_time_abs_error_ms'):.3f} ms**。曲线与时间指标均独立列出，避免把单项改善当作整个系统已恢复。

## 两轮改动及直接对照

第一轮新增因果输入状态r及5/10 ms上升时间，并用TRAIN完整曲线＋峰时间门限选候选，得到6.590 Hz/单元，但留出峰时间仍未改善。该轮完整结果已冻结。{link('第一轮报告',ROOT/'simulation_network/mechanistic_rise_report_zh.md')}

本轮仅新增两种组合：原指令到达时间a提前5 ms并配5 ms上升，以及提前10 ms并配10 ms上升。独立单位增益线性滤波器的平均延迟为τ，因此a−τ与该平均延迟相加仍为a；这只是配对动机。完整模型还有非线性资源消耗、I募集、w和放电阈值，不保证峰、实际驱动质心、有限窗口电荷或spike数相同。改变的是物理指令何时进入生成网络，没有移动真实时间戳或生成spike。

原step/rise5/rise10三个模型的全部参数、TRAIN统计、固定外层事件与轨迹原样复用。两个新版本各用相同的原closure TRAIN视觉初值和21点预算，每点两张图各576试次；只拟合四个视觉幅度，基线、噪声、膜／突触／图、细胞数和标准正态种子固定。新到达25–40 ms均在事件118之后，r/q/h/w连续运行。四组CIP/V3A读出仍为9/6、10/13、8/13、7/10，全部模型细胞读出。

候选校准仍用八个粗TRAIN窗口；主选择沿用原平均率／Fano合格、TRAIN峰时间不差于原step，以及完整TRAIN PSTH RMSE最小的规则。旧粗窗口规则也在五候选中按原定义计算并单列。没有根据外层挑规则或重拟合旧候选。细TRAIN曲线用于候选选择，不作为逐试次输入、刺激驱动或spike模板。

{link('本轮固定协议',ROOT/'simulation_network/mechanistic_phase_rise_protocol_zh.md')} · {link('因果输入状态及文献',ROOT/'simulation_network/mechanistic_rise_literature_zh.md')}

## 留出数据与全部候选

黑线为真实，灰线为前一轮主选择，浅灰线为最初瞬时输入对照，绿线为本轮主选择。显示四折、两张图平均10 ms曲线；误差先逐图计算再平均。

![时间与上升组合的真实数据对比]({OUT/'heldout_phase_rise_brief.png'})

| 指标，越低越好 | 最初瞬时输入 | 上一轮主选择 | 本轮主选择 | 相对上一轮 |
|---|---:|---:|---:|---|
{chr(10).join(table)}

宽启动峰为30–100 ms内最大10 ms箱，峰箱率差≤1e−10 Hz视为数值平峰取最早箱。平均时间误差小于10 ms不代表亚毫秒分辨率，也不是逐个真实spike预测误差。新增0–30 ms检查用于观察提前指令是否带来过早响应。真实／模拟细胞不按任意索引匹配，刺激条件调谐尚未显式表示。

| 记录对 | 持续工作前RMSE | 上升轮主选择 | 本轮主选择 | 相对工作前 |
|---|---:|---:|---:|---|
{chr(10).join(pairs)}

| 固定候选与选择 | PSTH RMSE | 宽启动峰时间MAE，ms | Fano W1 | 基础合格；含峰时间合格 |
|---|---:|---:|---:|---|
{chr(10).join(fixed)}

本轮主选择分布：{choices}。所有固定版本和失败保留，旧规则反事实不按外层优劣替换主结论。

![全部候选的曲线与峰时间误差]({OUT/'heldout_phase_rise_errors.png'})

## 仍有多大差距

真实TRAIN平均曲线与真实留出平均曲线的差异约1.984 Hz/单元，仍是描述性重复性参考，不是严格噪声下限或可换算相似度百分比的分母。模拟曲线误差、单元分布、时间关系仍需分别评估。

第一组CIP晚期相对基线：真实{float(p1['cip_real_late_minus_baseline_hz']):+.3f} Hz，模型{float(p1['cip_sim_late_minus_baseline_hz']):+.3f} Hz；第二组V3A中段相对基线：真实{float(p2['v3a_real_middle_minus_baseline_hz']):+.3f} Hz，模型{float(p2['v3a_sim_middle_minus_baseline_hz']):+.3f} Hz。下冲是否同号必须单独检查。跨区残差r为模型{float(chosen['sim_cross_r']):.3f}、真实{float(chosen['real_cross_r']):.3f}，本轮局部回路没有因此恢复真实跨区耦合。

到达和上升参数相对事件118定义，其显示／光电来源尚未完全核实，不能直接解释为已测感觉传导或受体时间常数。相似输出不唯一恢复实际细胞类别、连接或系统结构。

## 多脉冲恢复预测

保留原144次配对模拟，只新增两个组合的96次，共五版本240次。均固定fold0四组／原两图／每图24试次，空白、首100 ms、双100 ms间隔50/150/300 ms与连续200 ms指令；各模型使用自己的输入到达，r/q/h/w跨OFF及间隔延续，不再拟合。

| 汇总第二增量／首作用 | 50 ms间隔 | 150 ms | 300 ms |
|---|---:|---:|---:|
{chr(10).join(prows)}

首作用=首脉冲减空白，第二增量=双脉冲减仅首脉冲在第二窗口的计数。全部有符号效果保留；首作用非正时个体比值未定义。旧三候选的历史选择标记保持原样，另列当前五候选标记。相同指令不保证相同有效电荷，积分单独审计。尚无匹配真实多脉冲数据，这些是模型反事实预测。

![联合时间／上升的配对预测]({PULSES/'paired_phase_rise_effects.png'})

## 完整性与解释边界

冻结引擎沿用154项已通过测试，另有3项联合时间／参数契约检查通过。独立审计核对16案例、80候选、160个固定外层实现，其中64个为新增物理模拟；新增32个拟合共672个视觉点。旧三候选科学数组、完整事件和轨迹保持一致，两个选择规则、r/q/h/w、原始计数及指标另行重算；原始MAT目标与计数也独立核对。新96次及旧144次配对来源、状态、电荷和响应通过审计。

本轮由此前TRAIN取舍和已查看外层峰问题提出，外层折已多次探索，属于联合敏感性检验，需要新记录／刺激时序实验确认。a−τ配对不是完整到达×时间常数搜索，更好的输出相容性不等于独立识别真实系统结构。

{link('主清单',OUT/'manifest.json')} · {link('全部外层指标',OUT/'outer_metrics.csv')} · {link('独立审计',audit_path)} · {link('原始MAT核对',OUT/'raw_data_audit.json')} · {link('宽启动峰和早期响应',OUT/'independent_validation_summary.csv')} · {link('配对原始审计',PULSES/'raw_validation.json')}

{link('实现',ROOT/'analysis/mechanistic_lif_phase_rise.py')} · {link('报告生成',Path(__file__).resolve())}
'''
    REPORT.write_text(text);print(str(REPORT))


if __name__=='__main__':main()
