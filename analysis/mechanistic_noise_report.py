"""Create the final two-stage progress report from complete audited artifacts."""
import csv
import json
from pathlib import Path

import numpy as np

from paired_area_followup import ROOT
from mechanistic_combined_report import read,find,avg,change,link

OUT=ROOT/'results/simulation_network/mechanistic_lif_noise'
COMBINED=ROOT/'results/simulation_network/mechanistic_lif_combined'
CLOSURE=ROOT/'results/simulation_network/mechanistic_lif_closure'
PULSES=ROOT/'results/mechanistic_noise_pulses'
REPORT=ROOT/'simulation_network/mechanistic_noise_report_zh.md'
LABELS={'rect_EI':'矩形E/I','recruitment_EI':'募集，无适应','recruitment_b10':'募集＋10 pA适应',
        'recruitment_b25':'25 pA适应，原噪声','recruitment_b25_noise2':'25 pA适应，噪声×2',
        'recruitment_b25_noise4':'25 pA适应，噪声×4','selected':'TRAIN所选'}


def main():
    audit_path=ROOT/'results/mechanistic_noise_audit/final_audit.json'
    audit=json.loads(audit_path.read_text());assert audit['all_checks_passed'] and audit['fits']==16
    raw=json.loads((OUT/'raw_data_audit.json').read_text());assert raw['fits_checked']==16
    pulse_audit=json.loads((PULSES/'raw_validation.json').read_text());assert pulse_audit['status']=='PASS'
    summary=read(OUT/'summary.csv');combined=read(COMBINED/'summary.csv');closure=read(CLOSURE/'summary.csv')
    detail=read(OUT/'independent_validation_summary.csv');candidates=read(OUT/'training_candidates.csv');selection=read(OUT/'selection.csv')
    selected=find(summary,'all','selected');before=find(combined,'all','selected');original=find(closure,'all','selected')
    ind=find(detail,'all','selected');previous=find(detail,'all','previous_combined');start=find(detail,'all','previous_closure')
    rmse=float(selected['area_psth_rmse_hz']);original_rmse=float(original['area_psth_rmse_hz'])
    metrics=[('PSTH RMSE，Hz/单元','area_psth_rmse_hz',1),('Fano分布W1','fano_distribution_w1',1),
             ('ISI CDF误差，百分点','isi_cdf_mae',100),('协方差归一化误差','covariance_error',1)]
    metric_table=[]
    for label,key,scale in metrics:
        vals=[float(r[key])*scale for r in (original,before,selected)]
        metric_table.append(f'| {label} | '+ ' | '.join(f'{v:.3f}' for v in vals)+f' | {change(vals[0],vals[2])} |')
    vals=[avg(r,'unit_mean_rate_w1') for r in (original,before,selected)]
    metric_table.append('| 单元平均率分布W1，Hz | '+' | '.join(f'{v:.3f}' for v in vals)+f' | {change(vals[0],vals[2])} |')
    for label,key in [('基线误差，Hz/单元','baseline_abs_error_hz'),('启动峰误差，Hz/单元','peak_abs_error_hz'),
                      ('晚期减基线误差，Hz/单元','late_baseline_abs_error_hz'),('中段减基线误差，Hz/单元','middle_baseline_abs_error_hz')]:
        vals=[avg(r,key) for r in (start,previous,ind)]
        metric_table.append(f'| {label} | '+' | '.join(f'{v:.3f}' for v in vals)+f' | {change(vals[0],vals[2])} |')
    fixed=[]
    for name,label in LABELS.items():
        r=find(summary,'all',name);take=[c for c in candidates if c['mechanism']==name]
        flags=f"{sum(c['rate_closure_pass']=='True' for c in take)}/16；{sum(c['eligible']=='True' for c in take)}/16" if take else '所选合格'+str(sum(c['no_eligible_candidate']=='False' for c in selection))+'/16'
        fixed.append(f"| {label} | {float(r['area_psth_rmse_hz']):.3f} | {float(r['fano_distribution_w1']):.3f} | {100*float(r['isi_cdf_mae']):.2f} | {flags} |")
    pairs=[]
    for pair in sorted({r['pair'] for r in selection}):
        vals=[float(find(table,pair,'selected')['area_psth_rmse_hz']) for table in (closure,combined,summary)]
        pairs.append(f'| {pair} | '+' | '.join(f'{v:.3f}' for v in vals)+f' | {change(vals[0],vals[2])} |')
    distribution='、'.join(f"{LABELS[name]} {sum(r['selected_mechanism']==name for r in selection)}例" for name in LABELS if name!='selected')
    p1=find(detail,'CIP_1/V3A_3','selected');p2=find(detail,'CIP_2/V3A_2','selected')
    timing=read(OUT/'timing_error_summary.csv')
    portion=float(next(r for r in timing if r['pair']=='all' and r['model']=='selected' and r['phase']=='40_50ms_before_input')['pooled_squared_error_fraction'])
    hist=read(OUT/'spike_history_summary.csv');hrows=[]
    for area in ('CIP','V3A'):
        for window,label in (('middle100_200','100–200 ms'),('late200_500','200–500 ms')):
            values=[next(r for r in hist if r['pair']=='all' and r['area']==area and r['later_window']==window and r['model']==m) for m in ('recording','selected')]
            hrows.append(f"| {area}：早期→{label} | {float(values[0]['population_r']):+.3f} | {float(values[1]['population_r']):+.3f} |")
    pulse=read(PULSES/'six_model_area_incremental_response.csv');prows=[]
    for name in ('recruitment_b25','recruitment_b25_noise2','recruitment_b25_noise4'):
        values=[]
        for gap in (.05,.15,.3):
            take=[r for r in pulse if r['mechanism']==name and np.isclose(float(r['gap_s']),gap)]
            first=np.mean([float(r['first_evoked_mean_count']) for r in take]);second=np.mean([float(r['second_increment_mean_count']) for r in take])
            values.append(f'{second/first:.3f}' if first>0 else '未定义')
        prows.append(f'| {LABELS[name]} | '+' | '.join(values)+' |')
    new_candidates=[r for r in candidates if r['mechanism'].endswith(('noise2','noise4'))]
    rate_fail=sum(r['rate_closure_pass']=='False' for r in new_candidates)
    fano_fail=sum(r['fano_guard_pass']=='False' for r in new_candidates)
    text=f'''# 自主网络：适应机制与背景波动的联合检验

完整保留四组记录及四折后，最终TRAIN所选网络的群体曲线误差为 **{rmse:.3f} Hz/单元**，本次工作前为 **{original_rmse:.3f}**，{change(original_rmse,rmse)}。相对刚完成的“固定噪声＋适应”轮次{float(before['area_psth_rmse_hz']):.3f}，{change(float(before['area_psth_rmse_hz']),rmse)}。下面同时报告变异性及其他误差，不把单一曲线指标当作整个系统已经恢复。

## 做了两步什么改动

第一步把输入资源衰减／抑制驱动募集，与模型自己放电触发的适应电流结合。固定25 pA版本的曲线误差降至8.242，但Fano分布误差升至1.349，说明放电过于规则；按完整合格规则选择后，整体曲线反而为9.956。{link('第一轮完整结果',ROOT/'simulation_network/mechanistic_combined_report_zh.md')}

第二步另设两个固定候选，只把25 pA版本的背景OU电流标准差乘2或4。每个新版本在自己的噪声条件下重新求基线、固定基线后拟合视觉幅度；预算仍为11个基线点和21个视觉点，每点两图各576试次。初值仍取更早closure实验的同一个TRAIN募集初值，没有让新候选接着已优化结果多训练一轮。原四个版本直接复用冻结结果，与新增两版本一起按原TRAIN平均率及Fano限制选择。

网络仍是纯自主电导LIF模拟。仅接受已知刺激时序及生成的背景噪声，膜电位越阈产生spike；没有输入真实早期spike、真实逐试次隐状态或经验PSTH。参数由训练统计校准，因此这不是完全无数据标定的网络；它与观察真实前100 ms再预测后续spike的模型不同。四组CIP/V3A读出数量仍为9/6、10/13、8/13、7/10，未隐藏任何模型I细胞。

{link('第二轮执行前协议',ROOT/'simulation_network/mechanistic_noise_protocol_zh.md')} · {link('继承的物理机制及文献',ROOT/'simulation_network/mechanistic_combined_literature_zh.md')}

## 与真实数据的完整比较

黑线是真实；灰线为固定噪声轮次所选；橙线为25 pA适应、原噪声固定版本；绿线为六版本中的TRAIN所选。显示四折、两张图平均10 ms曲线，评分先逐图计算再平均。

![自主网络与真实记录]({OUT/'heldout_noise_brief.png'})

| 指标，越低越好 | 本次工作前 | 仅加适应后所选 | 加噪声候选后所选 | 相对工作前 |
|---|---:|---:|---:|---|
{chr(10).join(metric_table)}

PSTH评分覆盖0–500 ms。峰为50–150 ms最大10 ms率；晚期为200–500 ms减−250–0 ms基线，中段为100–200 ms减基线。真实／模拟细胞不按任意索引匹配，Fano比较区域内单元分布。真实TRAIN平均曲线对真实留出平均曲线的差异约1.984 Hz/单元，仍明显更小；它只是重复性参考，不能当作严格噪声下限或准确率分母。

| 记录对 | 工作前RMSE | 仅加适应所选 | 最终所选 | 相对工作前 |
|---|---:|---:|---:|---|
{chr(10).join(pairs)}

| 全部固定候选 | PSTH RMSE | Fano W1 | ISI误差，百分点 | TRAIN率合格；候选合格 |
|---|---:|---:|---:|---|
{chr(10).join(fixed)}

最终选择：{distribution}。32个新增候选中{rate_fail}个未通过四率限制，{fano_fail}个未通过Fano限制；失败可重叠，全部保留。没有按外层表现改选，更大噪声也未被自动当作更好的版本。

![曲线误差与变异性误差]({OUT/'heldout_noise_errors.png'})

## 剩余差距指向哪些假设

第一组CIP晚期相对基线：真实{float(p1['cip_real_late_minus_baseline_hz']):+.3f} Hz，最终所选{float(p1['cip_sim_late_minus_baseline_hz']):+.3f} Hz。第二组V3A中段相对基线：真实{float(p2['v3a_real_middle_minus_baseline_hz']):+.3f} Hz，模型{float(p2['v3a_sim_middle_minus_baseline_hz']):+.3f} Hz。曲线改善不等于这些下冲已经复现。

事后只读误差分解发现，最终模型有{100*portion:.1f}%的总平方误差集中在40–50 ms这个10 ms时段，位于模型固定50 ms视觉输入到达之前。这是误差贡献，不是保证能减少的比例；固定感觉输入时延是下一项需要独立检验的假设。本轮没有按这些结果调整时延。峰中心误差低于10 ms的平均值也不代表亚毫秒预测精度。

早期50–100 ms放电与后续窗口的群体计数残差相关如下，分别去除条件／导出组效应，未参与选择：

| 相关 | 真实 | 最终所选 |
|---|---:|---:|
{chr(10).join(hrows)}

这种相关还受背景状态及循环连接影响，不能单凭符号鉴定内源适应。跨区残差相关r仍为模型{float(selected['sim_cross_r']):.3f}、真实{float(selected['real_cross_r']):.3f}；本轮只比较局部回路，跨区耦合尚未因此解释。

## 同一试次内的多次刺激

沿用空白／首个100 ms脉冲／两次100 ms脉冲间隔50、150、300 ms／连续200 ms的反事实设计，每图24试次。保留原192次模拟，只新增两个噪声版本的96次模拟，共六版本288次实现；资源和适应状态跨刺激延续，不再拟合。以下是所有区域／图的平均第二增量除以平均首作用：

| 25 pA适应版本 | 50 ms间隔 | 150 ms | 300 ms |
|---|---:|---:|---:|
{chr(10).join(prows)}

第二增量为双脉冲减仅首脉冲在第二窗口的计数，首作用为首脉冲减空白。所有带符号响应及失败标记保留，非正首作用的个体比值仍为未定义。旧四版本的历史选择标记保持原样，另列当前六候选选择背景，不混淆两个选择池。

![配对刺激预测]({PULSES/'paired_noise_effects.png'})

目前没有匹配的真实多脉冲记录，这些仍是可检验的机制预测，不能声称更多刺激已使模拟更接近真实。

## 可信度与边界

沿用139项已通过的物理／校准测试，新增3项噪声参数契约测试通过。独立审计核对16案例、96候选、原四版本逐数组／事件保持不变，以及新增32个拟合的352个基线点、672个视觉点和64个外层模拟。真实MAT计数、权重、分组及全部新spike计数、w状态、噪声缩放与参数选择均另行重建检查；配对新增96次和原192次的合并来源亦通过验证。

这些折已经被多轮探索，图也在折间复用，不等于新增独立生物重复。噪声敏感性候选是在看到上一轮TRAIN变异性不足后才固定的。较好的输出相容性不能唯一恢复真实连接、细胞类别或噪声来源；这轮检验的是适应与背景波动的联合模型。

{link('主清单',OUT/'manifest.json')} · {link('全部指标',OUT/'outer_metrics.csv')} · {link('独立主审计',audit_path)} · {link('原始MAT核对',OUT/'raw_data_audit.json')} · {link('时间误差分解',OUT/'timing_error_summary.csv')} · {link('配对原始验证',PULSES/'raw_validation.json')}

{link('模拟与校准实现',ROOT/'analysis/mechanistic_lif_noise.py')} · {link('报告生成实现',Path(__file__).resolve())}
'''
    REPORT.write_text(text);print(str(REPORT))


if __name__=='__main__':main()
