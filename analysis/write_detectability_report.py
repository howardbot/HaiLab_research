"""Render narrative tables only after both simulation scenarios have completed."""
import csv
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1]


def main():
    for name,primary in [('prediction_detectability',False),('prediction_detectability_mean_background',True)]:
        out=ROOT/'results'/name
        with (out/'calibrated_summary.csv').open() as f:rows=list(csv.DictReader(f))
        assert len(rows)==48,'Incomplete calibrated simulation'
        levels=[0.,.005,.01,.03,.05,.1]
        ranges={f:(min(float(r['detection_rate']) for r in rows if float(r['fraction'])==f),
                   max(float(r['detection_rate']) for r in rows if float(r['fraction'])==f)) for f in levels}
        def span(f):return f'{100*ranges[f][0]:.1f}–{100*ranges[f][1]:.1f}%'
        lines=['# 群体预测流程的条件性检测能力', '',
               '主要情景：保留拟合的跨区群体均值共变。' if primary else '对照情景：独立残差背景，未保留原有跨区群体均值共变。主要情景见 ../prediction_detectability_mean_background/report_zh.md。','',
               f'固定实际 775 试次、各区实际单元数及刺激设计，并在固定的经验噪声模板中注入已知形式的线性 rank-1 信号。独立零效应验证的误报比例为 {span(0.)}；注入名义 0.5% 剩余残差方差预算时，检测率为 {span(.005)}，1% 时为 {span(.01)}，3% 时为 {span(.03)}。', '',
               '**这些是特定生成模型下的条件检测率，不是对真实生理效应的上限，也不能把阴性真实结果反推成“真实关系低于 1%”。** 100/100 次检测也不代表检测概率必定为 100%。', '',
               '## 完整结果', '',
               '| 同步记录 | 预测方向 | 零效应误报率 | 注入0.5% | 注入1% | 注入3% | 注入5% | 注入10% |',
               '|---|---|---:|---:|---:|---:|---:|---:|']
        for i in range(0,len(rows),6):
            group=rows[i:i+6]
            direction='CIP 预测 V3A' if group[0]['direction']=='CIP predicts V3A' else 'V3A 预测 CIP'
            lines.append('| '+group[0]['pair']+' | '+direction+' | '+' | '.join(f"{100*float(r['detection_rate']):.1f}%" for r in group)+' |')
        lines += ['',
          '零效应每方向用 1,000 个独立模拟确定阈值、另用 500 个独立模拟验证误报率；每个非零强度用 100 个模拟。阈值为零效应分布的上侧经验 95% 分位数与零的较大者；超过阈值才记为检出。各方向单独校准，没有做家族多重比较校正，这些检测率不是对真实结果重新计算的 p 值。', '',
          'calibrated_summary.csv 包含每个比例的 Wilson 95% Monte Carlo 区间。非零强度每格仅 100 次，估计可能有数个百分点至约十个百分点波动；区间条件于已估计的阈值，不包含校准阈值的不确定性。不要给出精确的最低可检测效应值。', '',
          '## 信号与背景如何构造', '',
          '1. 对实际放电率拟合原来的条件、慢漂移及两区基线模型，得到固定的均值与残差生成模板。实际源区响应保持不变。该全数据拟合用于生成模拟世界，不用于替代交叉验证中的训练。',
          '2. 在主要情景中，把目标残差对源区原始 Hz 平均残差的线性拟合项 m·b 保留在每次模拟中。仅对剩余残差 η 做独立的 25 试次循环块重采样；同一行的全部目标单元始终一起采样。对照情景没有保留 m·b，完整留存以显示生成假设。',
          '3. 每次生成一个实际源区标准化残差的随机线性组合，并在全数据构造中令它与原始 Hz 群体均值正交。归一化为单位方差，再通过目标单元的随机正负载荷形成 rank-1 模式。全数据正交不保证每个训练折都完全正交。',
          '4. η 噪声乘 sqrt(1−f)，模式项乘 sqrt(f) 与各目标单元 η 的原标准差。f 是所有标准化目标单元的名义剩余方差预算，不是原始总放电率方差、单一潜在轴的解释率或交叉验证误差增益。每次实际方差还包含重采样误差及噪声与信号交叉项。',
          '5. 对每个模拟数据集完整重做原来的外层五折、内层三折、目标协变量拟合、标准化、秩/正则选择与预测。最终统计量仍是群体模式相对群体均值的留出误差降低。模型候选和时间窗不随模拟表现改变。', '',
          '为提速，缓存固定设计与实际源区的线性代数部分；八个实际数据方向与原实现的结果误差都小于 3.2×10⁻¹⁵。另有独立数值测试验证缓存与直接完整嵌套流程一致。', '',
          '## 审查触发的修正与记录', '',
          '初版独立背景仅用 100 次零效应校准，独立验证误报率为 4–17%，精度不足。因此对所有方向统一增加为 1,000 校准与 500 验证，保留旧表和原来各效应的 100 次模拟，使用新独立阈值重评分。没有根据真实数据显著性改变阈值。',
          '独立代码审查进一步指出：打乱全部目标残差也删除了原本存在的均值共变。因此新增保留 m·b 的主要情景；两种情景使用相同效应级别和校准规则。主情景仍只代表拟合到的这一类背景，不是任意均值共享结构的复合零假设。', '',
          '## 不能据此得出的结论', '',
          '- 不能推导真实耦合的置信上限，不能宣称已排除所有大于某百分比的关系；没有做检验反演或等效性分析。',
          '- 模拟保留经验残差的单元间结构与部分短期时间结构，但块重采样会改变条件依赖异方差和非平稳性。全数据拟合出的经验残差可能低估未观察到的噪声；这不是严格的脉冲计数生成模型。',
          '- 模式随机、线性、rank-1，且每个目标单元都有同等标准化载荷幅度；检测率可能优于稀疏、非线性、非稳定或较差采样情况下的实际检测率。',
          '- 只评估固定 0–500 ms 窗和完整控制后的额外群体预测，不评估慢状态本身，不校准此前的调谐相似性—残差相关检验。',
          '- 单动物和可能重复神经元仍限制推广；模拟重复不是新的实验或动物。', '',
          '本轮更稳妥的结论是：流程能够在这类背景下恢复中等强度的额外线性模式，但对很弱的模式会漏检。真实数据中的弱增益不能简单归因于“程序完全测不出来”，也不能解释成完全不存在跨区关系。', '',
          '## 文件与复现', '',
          '主结果用 calibrated_summary.csv 与 calibrated_summary.png/pdf；summary.csv/png/pdf 为先导校准结果，不应用其代替主结果。replicates.csv 保存各强度样本，recalibration_draws.csv 保存新零样本，checks.csv 保存缓存复现误差、噪声方差与一阶自相关诊断；两个 manifest 保存参数和代码指纹。', '',
          '```bash',
          ('HAILAB_SIM_BACKGROUND=mean ' if primary else '')+'PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 /opt/homebrew/Caskroom/miniforge/base/envs/HatLab/bin/python analysis/prediction_detectability.py',
          ('HAILAB_SIM_BACKGROUND=mean ' if primary else '')+'PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 /opt/homebrew/Caskroom/miniforge/base/envs/HatLab/bin/python analysis/recalibrate_detectability.py',
          'python analysis/write_detectability_report.py','```','']
        (out/'report_zh.md').write_text('\n'.join(lines))


if __name__=='__main__':main()
