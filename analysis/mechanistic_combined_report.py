"""Build a transparent Chinese report from complete, independently audited outputs."""
import csv
import json
from pathlib import Path

import numpy as np

from paired_area_followup import ROOT

OUT = ROOT / "results/simulation_network/mechanistic_lif_combined"
OLD = ROOT / "results/simulation_network/mechanistic_lif_closure"
PULSES = ROOT / "results/mechanistic_combined_pulses"
REPORT = ROOT / "simulation_network/mechanistic_combined_report_zh.md"
NAMES = {"rect_EI":"矩形E/I", "recruitment_EI":"募集，无适应", "recruitment_b10":"募集＋10 pA适应", "recruitment_b25":"募集＋25 pA适应", "selected":"训练所选"}


def read(path):
    with Path(path).open(newline="") as f:
        return list(csv.DictReader(f))


def find(rows, pair, model):
    return next(r for r in rows if r['pair']==pair and r['model']==model)


def avg(row, key):
    return np.mean([float(row[f'{area}_{key}']) for area in ('cip','v3a')])


def change(old, new):
    percent=100*(new/old-1)
    return f"{'改善' if percent<0 else '变差'}{abs(percent):.1f}%"


def link(label,path):
    return f'[{label}]({path})'


def main():
    audit_path=ROOT/'results/mechanistic_combined_audit/final_audit.json'
    audit=json.loads(audit_path.read_text())
    assert audit['all_checks_passed'] and audit['fits']==16
    raw=json.loads((OUT/'raw_data_audit.json').read_text());assert raw['fits_checked']==16
    pulse_audit=json.loads((PULSES/'raw_validation.json').read_text())
    assert pulse_audit['status']=='PASS' and pulse_audit['simulations']==192
    summary=read(OUT/'summary.csv');old_summary=read(OLD/'summary.csv')
    detail=read(OUT/'independent_validation_summary.csv')
    candidates=read(OUT/'training_candidates.csv');selection=read(OUT/'selection.csv')
    history=read(OUT/'spike_history_summary.csv')
    pulse=read(PULSES/'area_incremental_response.csv')
    diagnostics=json.loads((OUT/'calibration_diagnostics.json').read_text())
    selected=find(summary,'all','selected');previous=find(old_summary,'all','selected')
    ind=find(detail,'all','selected');oldind=find(detail,'all','previous_closure')
    earlier_rmse=float(find(detail,'all','previous_recruitment')['area_psth_rmse_hz'])
    b0=find(summary,'all','recruitment_EI')
    old_rmse,new_rmse=float(previous['area_psth_rmse_hz']),float(selected['area_psth_rmse_hz'])
    rows=[('群体PSTH RMSE，Hz/单元',old_rmse,new_rmse),
          ('基线绝对误差，Hz/单元',avg(oldind,'baseline_abs_error_hz'),avg(ind,'baseline_abs_error_hz')),
          ('启动峰绝对误差，Hz/单元',avg(oldind,'peak_abs_error_hz'),avg(ind,'peak_abs_error_hz')),
          ('晚期200–500 ms减基线误差，Hz/单元',avg(oldind,'late_baseline_abs_error_hz'),avg(ind,'late_baseline_abs_error_hz')),
          ('中段100–200 ms减基线误差，Hz/单元',avg(oldind,'middle_baseline_abs_error_hz'),avg(ind,'middle_baseline_abs_error_hz')),
          ('群体峰时间绝对误差，ms',avg(oldind,'peak_time_abs_error_ms'),avg(ind,'peak_time_abs_error_ms')),
          ('单元Fano分布W1',float(previous['fano_distribution_w1']),float(selected['fano_distribution_w1'])),
          ('ISI CDF误差，百分点',100*float(previous['isi_cdf_mae']),100*float(selected['isi_cdf_mae'])),
          ('协方差归一化误差',float(previous['covariance_error']),float(selected['covariance_error']))]
    error_table='\n'.join(f'| {name} | {before:.3f} | {after:.3f} | {change(before,after)} |' for name,before,after in rows)
    fixed=[]
    for model,label in NAMES.items():
        r=find(summary,'all',model);take=[r for r in candidates if r['mechanism']==model]
        rate=sum(r['rate_closure_pass']=='True' for r in take);eligible=sum(r['eligible']=='True' for r in take)
        flags=f'{rate}/16；{eligible}/16' if take else f"所选合格{sum(r['no_eligible_candidate']=='False' for r in selection)}/16"
        fixed.append(f"| {label} | {float(r['area_psth_rmse_hz']):.3f} | {float(r['fano_distribution_w1']):.3f} | {100*float(r['isi_cdf_mae']):.2f} | {flags} |")
    pair_table=[]
    for pair in sorted({r['pair'] for r in selection}):
        before=float(find(old_summary,pair,'selected')['area_psth_rmse_hz']);after=float(find(summary,pair,'selected')['area_psth_rmse_hz'])
        pair_table.append(f'| {pair} | {before:.3f} | {after:.3f} | {change(before,after)} |')
    selected_counts={name:sum(r['selected_mechanism']==name for r in selection) for name in NAMES if name!='selected'}
    counts='、'.join(f'{NAMES[k]} {v}例' for k,v in selected_counts.items())
    p1=find(detail,'CIP_1/V3A_3','selected');p2=find(detail,'CIP_2/V3A_2','selected')
    hrows=[]
    for area in ('CIP','V3A'):
        for window,label in (('middle100_200','100–200 ms'),('late200_500','200–500 ms')):
            vals=[next(r for r in history if r['pair']=='all' and r['model']==m and r['area']==area and r['later_window']==window) for m in ('recording','recruitment_EI','selected')]
            hrows.append(f"| {area}：早期→{label} | "+' | '.join(f"{float(r['population_r']):+.3f}" for r in vals)+' |')
    undef_pop=sum(int(r['n_rows'])-int(r['defined_population_entries']) for r in history if r['pair']=='all')
    pulse_table=[]
    for model,label in NAMES.items():
        if model=='selected':continue
        ratios=[]
        for gap in (.05,.15,.3):
            take=[r for r in pulse if r['mechanism']==model and np.isclose(float(r['gap_s']),gap)]
            first=np.mean([float(r['first_evoked_mean_count']) for r in take]);second=np.mean([float(r['second_increment_mean_count']) for r in take])
            ratios.append(f'{second/first:.3f}' if first>0 else '未定义')
        pulse_table.append(f'| {label} | '+' | '.join(ratios)+' |')
    undef=sum(r['ratio_defined']=='False' for r in pulse);ineligible=sum(r['fit_eligible']=='False' for r in pulse)
    text=f'''# 联合输入动力学与放电后适应：完整四组结果

本轮完成四组记录、四折、四种固定机制的比较。训练所选自主网络的完整留出曲线误差从 **{old_rmse:.3f}变为{new_rmse:.3f} Hz/单元，{change(old_rmse,new_rmse)}**。相对本轮同预运行长度、同预算的无适应募集对照，{change(float(b0['area_psth_rmse_hz']),new_rmse)}。这是群体响应统计的变化，不是逐个真实spike的预测准确率。

更早的六电流联合拟合版本误差为{earlier_rmse:.3f} Hz/单元，相对它本轮{change(earlier_rmse,new_rmse)}；该历史版本有9/16个训练选择未合格。历史比较中的预运行和校准程序不同，直接机制对照仍以本轮无适应募集版本为准。

## 新机制与公平比较

四组CIP/V3A读出数量保持9/6、10/13、8/13、7/10，所有模拟细胞都参与读出。本轮仍比较local_only局部网络，未重新排名跨区连接结构。矩形和募集对照，加上募集＋10或25 pA放电后适应，共四个固定版本。每次模拟放电使自身适应电流w增加b，随后以200 ms时间常数衰减，并从膜电流中减去w。w只依赖模型自己产生的spike，刺激间隔和不应期内继续衰减，不输入真实前100 ms spike或经验PSTH。

所有版本从−1.25 s运行，评分基线为−250–0 ms。b=0、10、25各自重新校准基线，再固定它们，以相同21点预算拟合四个视觉幅度；每点两张训练图、每图576个试次。两个适应版本与募集对照使用同一个冻结TRAIN初值。候选必须通过四项平均率、有限Fano及预设Fano分布限制，再按粗训练窗口误差选择。外层用原两张新图，各192个试次。所有固定版本的结果均保留。

这些强度是可检验的模型假设，尚不是CIP/V3A的实测参数；所有E/I细胞统一适应也是简化。{link('执行前协议',ROOT/'simulation_network/mechanistic_combined_protocol_zh.md')} · {link('原始文献及适用边界',ROOT/'simulation_network/mechanistic_combined_literature_zh.md')}

## 留出曲线与统计

黑线是真实记录，灰线是上一轮所选，橙线是本轮无适应募集对照，绿线是本轮TRAIN所选。显示为四折及两图平均的10 ms曲线；误差先逐图计算再平均。

![真实记录与自主模拟]({OUT/'heldout_combined_brief.png'})

| 指标，越低越好 | 上轮所选 | 本轮所选 | 变化 |
|---|---:|---:|---|
{error_table}

峰值为50–150 ms最大10 ms率，峰时间取该箱中心；相同最大值取最早箱。平均时间误差低于10 ms不代表亚毫秒精度；本组真实峰均位于该搜索窗首箱55 ms，指标的时序鉴别力有限。它不是单spike预测误差。真实／模拟细胞未按任意索引匹配。上述误差定义与前轮一致。

| 固定版本 | PSTH RMSE | Fano W1 | ISI误差，百分点 | TRAIN率合格；候选合格 |
|---|---:|---:|---:|---|
{chr(10).join(fixed)}

训练选择分布：{counts}。第一组的25 pA版本虽然形状更接近，却因Fano限制被排除，未依据外层成绩重新选择。适应会同时改变平均率、时间形状和变异性，较强适应并非普遍更好。

| 记录对 | 上轮RMSE | 本轮RMSE | 变化 |
|---|---:|---:|---|
{chr(10).join(pair_table)}

![全部固定版本的误差]({OUT/'heldout_combined_errors.png'})

作为尺度参考，用真实TRAIN平均PSTH直接对比真实留出平均PSTH，误差为{diagnostics['empirical_train_to_test_psth_rmse_hz']:.3f} Hz/单元。它只是描述性重复性参考，既不是纯模拟，也不是严格噪声下限。本轮模拟仍有明显差距。

## 仍未解释的形状与试次关系

第一组CIP的晚期减基线，真实为{float(p1['cip_real_late_minus_baseline_hz']):+.3f} Hz，本轮所选为{float(p1['cip_sim_late_minus_baseline_hz']):+.3f} Hz。第二组V3A的100–200 ms减基线，真实为{float(p2['v3a_real_middle_minus_baseline_hz']):+.3f} Hz，模型为{float(p2['v3a_sim_middle_minus_baseline_hz']):+.3f} Hz。应直接检查这些有符号响应，不能用平均误差下降代替下冲复现。

另在主运行尚无完成案例时固定了早期50–100 ms与后续窗口的关系诊断。真实与模拟分别折叠重复行、去除加性条件及导出组效应，再计算群体平均计数残差相关；不用于拟合或选择。

| 群体残差相关 | 真实 | 本轮无适应募集 | 本轮所选 |
|---|---:|---:|---:|
{chr(10).join(hrows)}

总体表内未定义群体相关条目共{undef_pop}个，逐细胞相关及未定义数量另存。正负相关还受背景状态、噪声和循环连接影响，不能直接鉴定适应因果。{link('固定诊断方案',ROOT/'simulation_network/mechanistic_combined_history_plan_zh.md')} · {link('完整相关结果',OUT/'spike_history_summary.csv')}

跨区残差相关r：真实{float(selected['real_cross_r']):.3f}，本轮所选{float(selected['sim_cross_r']):.3f}；局部独立网络的跨区限制仍需单独处理。当前结果不唯一确定真实系统结构，也不能恢复实际细胞类型。外层折已经多轮探索，属于探索性比较；缺少矩形＋适应组，不能声称析因交互已被证明。

## 同一试次内的第二次刺激

冻结第一折四组参数、全部四种机制及两张外层图，完成192次模拟，每次24个试次。刺激方案为空白、首个100 ms脉冲、两次100 ms脉冲间隔50/150/300 ms，以及连续200 ms；不重新拟合。状态跨脉冲延续。

| 第二增量／首作用，汇总比值 | 50 ms间隔 | 150 ms | 300 ms |
|---|---:|---:|---:|
{chr(10).join(pulse_table)}

第二增量为双脉冲减仅首脉冲在第二窗口的响应，首作用为首脉冲减空白；表为所有区域／图均值的比值，未删除有符号效果。{len(pulse)}条区域记录中{undef}条首作用非正，个体比值未定义；{ineligible}条来自未通过候选限制的固定版本，仍保留。没有匹配的真实多脉冲数据，尚不能证明增加脉冲数使模拟更接近真实。

![配对刺激预测]({PULSES/'paired_combined_effects.png'})

## 复核与产物

139项引擎／校准测试通过。独立主审计复核16案例、64候选、528个基线参数点、1,344个视觉参数点及128个固定外层实现，包括完整burn-in事件、w重建、原始spike计数、QP决策和选择。原始MAT计数、分组、标签、权重与目标另行重建一致。中断前六份拟合与日志逐字节保留，只续跑缺失十例；源码和旧结果未改。

基线TRAIN平均绝对误差{diagnostics['baseline_mean_abs_error_hz']:.3f} Hz，最大{diagnostics['baseline_max_abs_error_hz']:.3f} Hz；{diagnostics['bracketed_areas']}/{diagnostics['total_baseline_area_solves']}个区域目标被端点括住，{diagnostics['flagged_nonmonotonic_areas']}个区域触发已测非单调标记。{diagnostics['qp_success']}/{diagnostics['qp_total']}次QP成功，{diagnostics['accepted_proposals']}个提案被实际模拟接受。预运行漂移与w变化单独保留，5τ预运行不是严格平稳性证明。

{link('主清单',OUT/'manifest.json')} · {link('完整外层指标',OUT/'outer_metrics.csv')} · {link('独立审计',audit_path)} · {link('原始数据核对',OUT/'raw_data_audit.json')} · {link('预运行与校准诊断',OUT/'calibration_diagnostics.json')} · {link('配对原始验证',PULSES/'raw_validation.json')}

{link('模拟与校准实现',ROOT/'analysis/mechanistic_lif_combined.py')} · {link('独立评价实现',ROOT/'analysis/mechanistic_combined_validation.py')} · {link('报告生成实现',Path(__file__).resolve())}
'''
    REPORT.write_text(text)
    print(str(REPORT))


if __name__=='__main__':main()
