"""Report direct/hidden-relay alternatives with TRAIN selection kept explicit."""
import csv
from collections import Counter
import json
from pathlib import Path

import numpy as np

from paired_area_followup import ROOT

OUT=ROOT/'results/simulation_network/mechanistic_crossarea'
TIMING=ROOT/'results/mechanistic_crossarea_timing'
PULSES=ROOT/'results/mechanistic_crossarea_pulses'
REPORT=ROOT/'simulation_network/mechanistic_crossarea_report_zh.md'
FAMILIES=('local','shared','direct_ff','direct_fb','direct_bidir','relay_ff','relay_fb','relay_bidir')
CHINESE=('局部对照','共同隐藏输入','V3A→CIP群体投射','CIP→V3A群体投射','双向群体投射','V3A→隐藏中继→CIP','CIP→隐藏中继→V3A','双向隐藏中继')


def read(path):
    with Path(path).open(newline='') as stream:return list(csv.DictReader(stream))


def mean(rows,key):
    values=[float(row[key]) for row in rows if row.get(key) not in ('',None)]
    return float(np.mean(values)) if values else np.nan


def metric(rows,model,key):return mean([row for row in rows if row['model']==model],key)


def link(label,path):return f'[{label}]({path})'


def main():
    manifest=json.loads((OUT/'manifest.json').read_text());assert len(list(OUT.glob('*_fit.npz')))==16
    raw=json.loads((OUT/'raw_data_audit.json').read_text());assert raw['fits_checked']==16
    audit_path=ROOT/'results/mechanistic_crossarea_audit/final_audit.json'
    audit=json.loads(audit_path.read_text());assert audit['all_checks_passed']
    pulse_audit=json.loads((PULSES/'raw_validation.json').read_text());assert pulse_audit['status']=='PASS'
    outer=read(OUT/'outer_metrics.csv');detail=read(OUT/'independent_validation.csv')
    exact=read(TIMING/'summary.csv');exact=[row for row in exact if row['area']=='joint_direct_sum' and np.isclose(float(row['tau_s']),.005)]
    rbf=read(TIMING/'joint_rbf_summary.csv')
    table=[]
    models=('historical_regional','local','selected')
    for label,key,source,scale in (
        ('5ms原始时间有符号U分数','signed_mean_discrepancy',exact,1),
        ('真实–模拟平均时间距离平方','real_sim_d2',exact,1),
        ('真实重复间平均时间距离平方','real_repeat_d2',exact,1),
        ('模拟重复间平均时间距离平方','sim_repeat_d2',exact,1),
        ('非空试次计数归一化形状距离','real_sim_shape_d2',exact,1),
        ('真实重复间归一化形状距离','real_repeat_shape_d2',exact,1),
        ('联合两区RBF有符号U分数','joint_rbf_u',rbf,1),
        ('10ms群体曲线RMSE，Hz/观察单元','area_psth_rmse_hz',outer,1),
        ('条件/组调整Fano分布W1','fano_distribution_w1',outer,1),
        ('ISI CDF误差，百分点','isi_cdf_mae',outer,100),
        ('协方差归一化误差','covariance_error',outer,1),
        (f"模型跨区残差r，真实{metric(outer,'selected','real_cross_r'):.3f}",'sim_cross_r',outer,1)):
        table.append('| '+label+' | '+' | '.join(f'{scale*metric(source,m,key):.4f}' for m in models)+' |')
    for label,key in (('宽启动峰时间MAE，ms','wide_peak_time_abs_error_ms'),('宽启动峰高度误差，Hz','wide_peak_abs_error_hz'),('中段减基线误差，Hz','middle_baseline_abs_error_hz'),('晚期减基线误差，Hz','late_baseline_abs_error_hz')):
        values=[np.mean([metric(detail,m,f'{a}_{key}') for a in ('cip','v3a')]) for m in models]
        table.append('| '+label+' | '+' | '.join(f'{v:.3f}' for v in values)+' |')
    choices=[];choice_counts=Counter();failed=0;family_failed=Counter();candidate_failure=Counter();hidden_rates=[]
    for path in sorted(OUT.glob('*_fit.npz')):
        with np.load(path) as f:
            index=int(f['selected_candidate_index']);family=str(f['candidate_families'][index]);choice_counts[family]+=1
            failed+=int(f['no_eligible_candidate']);eligible=int(f['candidate_eligible'].sum())
            for name,invalid in zip(f['family_names'],f['family_no_eligible_candidate']):family_failed[str(name)]+=int(invalid)
            candidate_failure['rate']+=int((~f['candidate_rate_closure_pass']).sum());candidate_failure['fano']+=int((~f['candidate_fano_valid']).sum());candidate_failure['fano_guard']+=int((~f['candidate_fano_guard_pass']).sum())
            choices.append(f"| {str(f['pair'])}／折{int(f['fold'])} | {str(f['selected_candidate'])} | {eligible}/15 | {'回退，未合格' if f['no_eligible_candidate'] else '合格'} |")
            hidden_rates.append(f['all_outer_pool_rate_hz'][index])
    family_table=[]
    for family,label in zip(FAMILIES,CHINESE):
        model='family_'+family
        family_table.append(f"| {label} | {metric(exact,model,'signed_mean_discrepancy'):.4f} | {metric(outer,model,'area_psth_rmse_hz'):.3f} | {metric(rbf,model,'joint_rbf_u'):.4f} | {family_failed[family]}/16 |")
    pairs=[]
    for pair in sorted({row['pair'] for row in outer}):
        take=[row for row in outer if row['pair']==pair]
        pairs.append('| '+pair+' | '+' | '.join(f"{metric(take,m,'area_psth_rmse_hz'):.3f}" for m in models)+' |')
    margin_rows=read(OUT/'selection_margins.csv');gaps=[float(row['score_gap']) for row in margin_rows if row['score_gap']!='']
    coverage=[int(row['shape_complete_conditions']) for row in exact if row['model'] in models]
    best_score=metric(exact,'selected','signed_mean_discrepancy');local_score=metric(exact,'local','signed_mean_discrepancy');old_score=metric(exact,'historical_regional','signed_mean_discrepancy')
    score_note='低于' if best_score<local_score else '未低于'
    rates=np.mean(hidden_rates,axis=(0,1));pool_rows='\n'.join(f'| {name} | {value:.3f} |' for name,value in zip(('CIP投射池','V3A投射池','前向中继','反向中继','共同上游'),rates))
    recovery_dir=ROOT/'results/mechanistic_crossarea_recovery';recovery=json.loads((recovery_dir/'manifest.json').read_text())
    assert recovery['status']=='complete' and recovery['predictions']==256
    text=f'''# 跨区群体投射与隐藏中继：自主网络比较

已完成四组／四折、15候选的完整比较。**TRAIN所选模型的留出5ms原始时间U分数为{best_score:.4f}，{score_note}同预算局部对照{local_score:.4f}；旧regional模型为{old_score:.4f}。** 分数越低表示条件均值时间过程更相容，可以为负，不是毫秒误差或spike准确率。本轮16例均有合格候选，整体回退数{failed}；各固定候选的失败仍完整保留。

各指标并未一致改善：真实–模拟重复的平均时间距离平方为{metric(exact,'selected','real_sim_d2'):.4f}，旧版为{metric(exact,'historical_regional','real_sim_d2'):.4f}；不能据主要分数下降就声称逐试次spike更准或全面优于旧版。群体时序/均值嵌入的小幅改善与每次随机spike序列的接近是不同命题。

## 回答这次结构问题

模型不假定实际记录细胞之间直接相连。每个真实配对单独建模，观察读出保持9/6、10/13、8/13、7/10；另外加入20个实际运行的隐藏细胞，构成两区投射池、两个中继和共同上游池。总模型规模35、43、41、37，所有结构具有相同隐藏规模，只有固定观察读出参与主要评价。

观察细胞的合成E/I身份和每个隐藏池3E/1I均为模型先验；MAT没有波形/细胞类型字段，不能把这些标签当成已识别的真实神经元类型。

“直接”指隐藏投射E群到另一脑区E/I的一条长程模型通路；“间接”另经过一个自身积分、越阈发spike的隐藏中继。任何候选都没有记录单元到另一区记录单元的跨区边。不同会话的真实单元从不拼成一张同时网络，跨日身份可能重叠且未追踪。

文献支持在分布式视觉—顶叶网络中提出群体投射及中继假设，但未测定本动物这些记录单元的突触。旧posterior LIP不能无条件重命名现代CIP，已报道V3A–LIP–AIP链也不能改写为已证实V3A–LIP–CIP。隐藏中继不指认一个已知必经脑区。

![候选模型路径示意]({OUT/'crossarea_topologies.png'})

{link('原始解剖文献与证据层级',ROOT/'simulation_network/mechanistic_crossarea_literature_zh.md')} · {link('计算前固定的完整协议',ROOT/'simulation_network/mechanistic_crossarea_protocol_zh.md')}

## 原始spike时间比较

真实spike按原始30kHz时钟、模拟按实际膜越阈步末时间评价，不平移或补spike。每区将观察spike以1/N观察权重汇集，以2/5/10/20ms指数核计算精确van Rossum型距离，包括评分窗之后的滤波尾部。所有同条件重复参与比较，没有挑最相似试次或按任意细胞索引配对。5ms作为执行前固定的TRAIN选择尺度。EID118与实际光学亮起的关系尚未核实；30kHz时间戳精度不等于刺激起始准确度。

这种群体读出不会证明某个真实细胞的每个spike已重现。主要有符号U分数是RS−(RR+SS)/2；无偏均值解释要求独立且同条件均值重复，实际导出组漂移使其仅作为描述性探索分数。另报告真实重复间距离与计数归一化形状距离及覆盖率，不能把相对真实重复的比值称为准确率百分比。模拟重复间距离低于真实重复间距离，说明变异结构仍未相同；一个较刻板的模型也可能较接近单次真实曲线的均值，因此RS接近/低于RR不是达到真实精度或超过真实重复性的证明。96条件用于分层评价，候选仍未加入逐slant/tilt/distance条件的驱动调谐；改善平均时序不等于重现全部条件反应。

| 外层指标 | 旧regional | 新同预算local | TRAIN所选结构 |
|---|---:|---:|---:|
{chr(10).join(table)}

归一化形状指标每例覆盖{min(coverage)}–{max(coverage)}/96个条件；双方非空的筛选与每条件有效配对数另保存，不能忽略这些覆盖差异来夸大小幅变化。真实–模拟距离接近或低于真实重复间距离也不等于“达到真实准确率”：模拟重复的变异明显不同，过于刻板的平均反应同样可能得到较小的交叉距离。

旧regional和新local要同时保留：本轮所有候选都采用相同的四自由度校准、两次96试次校正及最终576试次评价；新local也经历这一校准，不能把它的变化归因于跨区边。每类0.6/2.4nS强度按TRAIN选择，全局获胜者也按TRAIN选择，外层不挑最佳图或候选。所有外层折已在此前多轮探索，结果不是独立确认。

![原始spike时间与两区联合反应比较]({OUT/'heldout_crossarea_timing.png'})

![固定读出原始spike栅格]({OUT/'heldout_crossarea_rasters.png'})

图固定fold0、graph0、条件0/24/48/72及各自两个留出组；每面板8个真实与8个模拟试次，0–200ms。上下试次没有实际配对身份，隐藏spike不显示。这是预设样例，完整指标覆盖全部条件/试次。

![留出平均响应]({OUT/'heldout_crossarea_curves.png'})

![对照与所选结构的曲线和峰时间误差]({OUT/'heldout_crossarea_errors.png'})

群体峰时间按10ms箱计算；平均偏差小于10ms不代表亚毫秒精度，更不是单spike时间误差。原始时间核分数与峰时间是不同评价。

## 八类候选全部报告

| 模型通路，每类强度仅由TRAIN选择 | 留出5ms U分数 | 群体曲线RMSE | 两区联合RBF U分数 | 本类无合格候选 |
|---|---:|---:|---:|---:|
{chr(10).join(family_table)}

| 记录配对，曲线RMSE | 旧regional | 新local | TRAIN所选结构 |
|---|---:|---:|---:|
{chr(10).join(pairs)}

合格候选前两名TRAIN主要分数差的中位数为{np.median(gaps):.6f}，最小{np.min(gaps):.6f}；若干家族几乎并列，不能把单次最小值当成唯一结构识别。{link('全部选择差距',OUT/'selection_margins.csv')}

两区联合RBF诊断使用真实TRAIN同条件重复距离中位数固定带宽，不参与结构选择；它能反映联合分布差异，也会受到单区均值/率失配影响，不是独立的连接因果检验。跨区残差、协方差和时滞另完整保存，单靠边缘时序变好不能确定连接方向。

所选家族次数：{dict(choice_counts)}。全部240候选中率闭合失败{candidate_failure['rate']}例，Fano有限性失败{candidate_failure['fano']}例，相对Fano限制失败{candidate_failure['fano_guard']}例；失败条件可能重叠。有限校准预算的失败不等同生物学结构被排除。

| 配对／折 | TRAIN所选候选 | 合格数 | 状态 |
|---|---|---:|---|
{chr(10).join(choices)}

## 隐藏路径是否实际工作

下表为所选模型外层隐藏池平均率，包含E/I各类，不作为真实未记录细胞的率估计。实际突触到达电导增量、图目标覆盖与所有固定候选另保存；静默或弱驱动通路不能被解释为已充分否证该结构。

| 隐藏模型池 | 平均Hz/细胞 |
|---|---:|
{pool_rows}

{link('全部隐藏池率',OUT/'hidden_pool_rates.csv')} · {link('全部通路实际到达增量',OUT/'route_delivered_increments.csv')}

长程输出仅从模型E细胞发出，正电导可投向E/I，因此允许间接抑制。显式直接延迟6/10ms，间接两跳3+3/5+5ms，额外膜积分由中继实际产生；它们均为假设，不来自46/52ms文献输出延迟相减。两跳与一跳不是等增益通路。前/反向还同时具有不同假定延迟，家族排名依赖这些延迟、每跳增益和隐藏群设定，不能把差异全部归因于解剖方向。

## 多脉冲反事实和可复现性

固定fold0每类TRAIN所选强度，四组两图各24试次、六种已知指令，运行384个完整网络。两区按自身输入到达定义响应计数窗，所有物理状态跨OFF保留；全网因果前缀只在两区最早指令差异前保证。真实记录没有匹配的多脉冲实验，恢复曲线仍是模型预测。

![八类通路的脉冲恢复预测]({PULSES/'crossarea_pulse_recovery.png'})

图中首作用为首脉冲减空白，第二增量为双脉冲减仅首脉冲在第二响应窗的计数；采用跨四组/两图的平均作用比，不是逐个比值平均。个体非正首作用时比值未定义，原始有符号差和拟合失败全部保留。相同刺激指令不保证实际视觉或突触输入电荷相同。

本次各家族的汇总恢复曲线高度重叠，都能产生短间隔较弱、长间隔恢复的现象。因此，仅重现这个共有的配对刺激效应不足以区分直接、间接和共同输入结构。

新引擎在零输出情况下逐事件复现冻结regional观察电路；生产零输出32次运行保存断言日志和指纹，独立原始缓存审计不把这些日志当成另存的原始事件。240候选的最终TRAIN和外层共960个完整网络原始事件、阈前电压、状态及有效权重保存，独立重算观察读出计数/适应/路由/选择。前两校准点各2图96试次另有固定参数及率日志。

{link('独立原始网络审计',audit_path)} · {link('原始MAT核对',OUT/'raw_data_audit.json')} · {link('精确时间评价清单',TIMING/'manifest.json')} · {link('多脉冲原始审计',PULSES/'raw_validation.json')} · {link('全部外层指标',OUT/'outer_metrics.csv')} · {link('群体及跨区独立诊断',OUT/'independent_validation_summary.csv')}

## 相似输出能区分哪种结构吗

将各类已知生成模型的观察spike计数交给同一个固定最近中心分类器，仅用TRAIN估计特征标准化/类别中心，再在新图上辨认通路。八类共{recovery['predictions']}个外层分类条目，命中比例{100*recovery['accuracy']:.1f}%，未定义{recovery['undefined']}例；八类均衡时随机标签的期望12.5%只作参照，不作显著性判断。它是受限模拟家族的区分能力，不是识别真实脑结构的准确率；电流/强度等拟合参数也可能留下可分类信息。四折复用图，只有八张外层潜在图，不能当成{recovery['predictions']}个独立回路。

![已知模拟通路的混淆]({recovery_dir/'synthetic_route_confusion.png'})

{link('结构可辨识性补充协议',ROOT/'simulation_network/mechanistic_crossarea_recovery_protocol_zh.md')} · {link('完整模拟类别预测',recovery_dir/'predictions.csv')}

即使某个家族更接近，也只能支持它在当前假设、输入和稀疏读出下与观测更相容。要进一步提出真实结构，还需要隐藏输入替代模型及新的源区扰动或刺激时序预测检验。
'''
    REPORT.write_text(text);print(str(REPORT))


if __name__=='__main__':main()
