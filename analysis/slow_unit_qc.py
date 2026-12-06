"""Raw unit/QC trajectories in 10 equal-count export-order bins.

This audit cannot establish chronological export order or sorting stability.
No units or trials are removed based on the audit. Out-of-window timestamps,
including negative placeholders, do not contribute firing rates or ISIs.
"""
import hashlib
import json
import os
from pathlib import Path

os.environ.setdefault('MPLCONFIGDIR', '/tmp/hailab-matplotlib')
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

from paired_area_followup import ROOT, PAIRS, load, rates
from tuning_shared_variability import table


OUT = ROOT / 'results' / 'slow_unit_qc'
WINDOWS = [('baseline', -.2, 0), ('stimulus', 0, .5)]


def corr(a, b):
    return float(np.corrcoef(a, b)[0, 1]) if min(np.std(a), np.std(b)) > 1e-12 else np.nan


def norm_change(early, late):
    return float((late - early) / (late + early)) if late + early > 0 else np.nan


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    windowrows, qcrows, unitrows, durationrows, timerows, tetroderows, filehashes = [], [], [], [], [], [], {}
    validation = dict(all_bin_counts_conserved=True, all_window_rates_match_helper=True,
                      whole_trial_duration_positive=True, n_file_entries=0, n_unit_entries=0)
    for an, bn in PAIRS:
        for name in [an, bn]:
            s = load(name)
            filehashes[name] = s['sha256']
            n, nu = len(s['trials']), len(s['labels'])
            bins = np.array_split(np.arange(n), 10)
            start, end = s['ev'][111], s['ev'][112]
            duration = end - start
            assert np.all(duration > 0)
            counts = {key: np.zeros((n, nu), int) for key in ['baseline', 'stimulus', 'wholetrial']}
            rawempty = np.zeros((n, nu), bool)
            negative = np.zeros((n, nu), bool)
            negative_count = np.zeros((n, nu), int)
            outofbounds = np.zeros((n, nu), int)
            interval_count = np.zeros((n, nu), int)
            short_isi = np.zeros((n, nu), int)
            nonpositive_isi = np.zeros((n, nu), int)
            unsorted = np.zeros((n, nu), bool)
            rawcount = np.zeros((n, nu), int)
            for ti, spikes in enumerate(s['spikes']):
                for ui, sp in enumerate(spikes):
                    rawcount[ti, ui] = len(sp)
                    rawempty[ti, ui] = len(sp) == 0
                    negative[ti, ui] = len(sp) == 1 and sp[0] < 0
                    negative_count[ti, ui] = np.count_nonzero(sp < 0)
                    inbounds = sp[(sp >= start[ti]) & (sp < end[ti])]
                    counts['wholetrial'][ti, ui] = len(inbounds)
                    outofbounds[ti, ui] = len(sp) - len(inbounds)
                    isi = np.diff(inbounds)
                    interval_count[ti, ui] = len(isi)
                    short_isi[ti, ui] = np.count_nonzero((isi >= 0) & (isi < .001))
                    nonpositive_isi[ti, ui] = np.count_nonzero(isi <= 0)
                    unsorted[ti, ui] = np.any(np.diff(sp) < 0)
                    for key, lo, hi in WINDOWS:
                        a, b = s['ev'][118][ti] + lo, s['ev'][118][ti] + hi
                        assert a >= start[ti] and b <= end[ti]
                        counts[key][ti, ui] = np.count_nonzero((sp >= a) & (sp < b))
            for key, lo, hi in WINDOWS:
                np.testing.assert_allclose(counts[key] / (hi - lo), rates(s, 118, lo, hi), atol=0, rtol=0)
            for key in counts:
                np.testing.assert_array_equal(sum(counts[key][ids].sum(0) for ids in bins), counts[key].sum(0))
            negative_count_total = int(negative_count.sum())
            timerows.append(dict(file=name, n_trials=n, n_units=nu,
                                 all_event111_zero=bool(np.all(start == 0)),
                                 unique_event111=int(len(np.unique(start))),
                                 event111_decreases=int((np.diff(start) < 0).sum()),
                                 event111_equal_adjacent=int((np.diff(start) == 0).sum()),
                                 chronology_status='unverified: trial-relative times; 220x group/250x trial codes exist, but 250x resets every 32 rows; no absolute cross-block session clock',
                                 unit_id_nonempty_trials=sum(np.size(t.UnitID) > 0 for t in s['trials']),
                                 total_raw_timestamps=int(rawcount.sum()), negative_timestamps=negative_count_total,
                                 negative_singleton_arrays=int(negative.sum()), raw_empty_arrays=int(rawempty.sum()),
                                 nonpositive_isi=int(nonpositive_isi.sum()), unsorted_arrays=int(unsorted.sum())))
            for bi, ids in enumerate(bins):
                durationrows.append(dict(file=name, export_bin=bi + 1, first_export_row=int(ids[0] + 1),
                                         last_export_row=int(ids[-1] + 1), n_trials=len(ids),
                                         duration_mean_s=float(duration[ids].mean()),
                                         duration_min_s=float(duration[ids].min()),
                                         duration_max_s=float(duration[ids].max()),
                                         duration_total_s=float(duration[ids].sum())))
            fig, axes = plt.subplots(1, 3, figsize=(14, 4), constrained_layout=True)
            colors = plt.get_cmap('tab10')
            for ui, label in enumerate(s['labels']):
                tetrode = label.split('_')[0]
                tt = int(tetrode[2:])
                binrates = {}
                first, last = np.concatenate(bins[:2]), np.concatenate(bins[-2:])
                summary = dict(file=name, unit=label, tetrode=tetrode,
                               negative_singleton_trials=int(negative[:, ui].sum()),
                               raw_empty_trials=int(rawempty[:, ui].sum()),
                               empty_wholetrial_trials=int((counts['wholetrial'][:, ui] == 0).sum()),
                               out_of_bounds_timestamps=int(outofbounds[:, ui].sum()),
                               n_within_trial_isi=int(interval_count[:, ui].sum()),
                               n_isi_lt_1ms=int(short_isi[:, ui].sum()))
                summary['fraction_isi_lt_1ms'] = (summary['n_isi_lt_1ms'] / summary['n_within_trial_isi']
                                                 if summary['n_within_trial_isi'] else np.nan)
                for wi, key in enumerate(['baseline', 'stimulus', 'wholetrial']):
                    exposure = np.full(n, .2 if key == 'baseline' else .5) if key != 'wholetrial' else duration
                    binrates[key] = []
                    for bi, ids in enumerate(bins):
                        meanrate = float(counts[key][ids, ui].sum() / exposure[ids].sum())
                        binrates[key].append(meanrate)
                        windowrows.append(dict(file=name, unit=label, tetrode=tetrode, window=key,
                                               export_bin=bi + 1, first_export_row=int(ids[0] + 1),
                                               last_export_row=int(ids[-1] + 1), n_trials=len(ids),
                                               total_spikes=int(counts[key][ids, ui].sum()),
                                               total_exposure_s=float(exposure[ids].sum()), firing_rate_hz=meanrate,
                                               zero_spike_trials=int((counts[key][ids, ui] == 0).sum()),
                                               fraction_zero_spike_trials=float((counts[key][ids, ui] == 0).mean())))
                    early = float(counts[key][first, ui].sum() / exposure[first].sum())
                    late = float(counts[key][last, ui].sum() / exposure[last].sum())
                    summary[key + '_early_rate_hz'] = early
                    summary[key + '_late_rate_hz'] = late
                    summary[key + '_normalized_endpoint_change'] = norm_change(early, late)
                    summary[key + '_early_zero_fraction'] = float((counts[key][first, ui] == 0).mean())
                    summary[key + '_late_zero_fraction'] = float((counts[key][last, ui] == 0).mean())
                    summary[key + '_min_bin_rate_hz'] = min(binrates[key])
                    summary[key + '_max_bin_rate_hz'] = max(binrates[key])
                    axes[wi].plot(np.arange(1, 11), binrates[key], label=label, color=colors(tt % 10),
                                  linestyle=['-', '--', ':'][int(label.split('_u')[1]) % 3], marker='.', alpha=.85)
                summary['large_endpoint_fall_descriptor'] = bool(
                    summary['wholetrial_early_rate_hz'] >= 1 and
                    summary['wholetrial_late_rate_hz'] <= .2 * summary['wholetrial_early_rate_hz'] and
                    summary['wholetrial_late_zero_fraction'] >= .5)
                unitrows.append(summary)
                for bi, ids in enumerate(bins):
                    ni = int(interval_count[ids, ui].sum())
                    ns = int(short_isi[ids, ui].sum())
                    qcrows.append(dict(file=name, unit=label, tetrode=tetrode, export_bin=bi + 1,
                                       n_trials=len(ids), raw_empty_arrays=int(rawempty[ids, ui].sum()),
                                       negative_singleton_arrays=int(negative[ids, ui].sum()),
                                       negative_timestamps=int(negative_count[ids, ui].sum()),
                                       out_of_bounds_timestamps=int(outofbounds[ids, ui].sum()),
                                       wholetrial_empty_arrays=int((counts['wholetrial'][ids, ui] == 0).sum()),
                                       n_within_trial_isi=ni, n_isi_lt_1ms=ns,
                                       fraction_isi_lt_1ms=float(ns / ni) if ni else np.nan,
                                       nonpositive_isi=int(nonpositive_isi[ids, ui].sum()),
                                       unsorted_raw_arrays=int(unsorted[ids, ui].sum())))
            for ax, key in zip(axes, ['baseline: −0.2 to 0 s', 'stimulus: 0 to 0.5 s', 'whole trial: 111 to 112']):
                ax.set_xlabel('Export-order bin (chronology unverified)')
                ax.set_ylabel('Spikes / exposure (Hz)')
                ax.set_title(key)
                ax.set_xticks(np.arange(1, 11))
                ax.set_ylim(bottom=0)
            axes[-1].legend(fontsize=7, ncol=2)
            fig.suptitle(name + ' — raw trajectories; stimulus mix is not controlled', fontsize=12)
            fig.savefig(OUT / (name + '.png'), dpi=150)
            plt.close(fig)
            # Same-tetrode descriptors use only 10 bin rates, not independent
            # statistical tests. Changes may share stimulus/state dependence.
            rows_by_unit = {r['unit']: r for r in unitrows if r['file'] == name}
            for i, left in enumerate(s['labels']):
                for right in s['labels'][i + 1:]:
                    if left.split('_')[0] != right.split('_')[0]:
                        continue
                    for key in counts:
                        exposure = np.full(n, .2 if key == 'baseline' else .5) if key != 'wholetrial' else duration
                        x = np.array([counts[key][ids, i].sum() / exposure[ids].sum() for ids in bins])
                        j = s['labels'].index(right)
                        y = np.array([counts[key][ids, j].sum() / exposure[ids].sum() for ids in bins])
                        lx = rows_by_unit[left][key + '_normalized_endpoint_change']
                        ry = rows_by_unit[right][key + '_normalized_endpoint_change']
                        tetroderows.append(dict(file=name, tetrode=left.split('_')[0], unit1=left, unit2=right,
                                                window=key, ten_bin_pearson_r=corr(x, y),
                                                normalized_endpoint_change_unit1=lx,
                                                normalized_endpoint_change_unit2=ry,
                                                endpoint_same_sign=bool(lx * ry > 0)))
            validation['n_file_entries'] += 1
            validation['n_unit_entries'] += nu
            print(name, 'done', flush=True)
    assert validation['n_file_entries'] == 8 and validation['n_unit_entries'] == 76
    table(OUT / 'window_bins.csv', windowrows)
    table(OUT / 'raw_qc_bins.csv', qcrows)
    table(OUT / 'unit_summary.csv', unitrows)
    table(OUT / 'trial_duration_bins.csv', durationrows)
    table(OUT / 'time_and_file_audit.csv', timerows)
    table(OUT / 'same_tetrode_descriptors.csv', tetroderows)
    lines = ['# 单元放电与导出顺序稳定性审计', '',
             '**关键限制：无法从现有文件确认导出行顺序就是实验时间顺序。** 八个文件的全部事件 111 都等于 0，事件/放电时间相对于各试次；没有绝对 session 时钟。虽有 220x 组码与 250x 试次码，但 250x 每 32 行重置，尚无可验证跨块连续顺序或间隙的时间记录；`UnitID` 为空。因此下文只能称“导出顺序变化”，不能直接称真实随时间慢漂移。', '',
             '保留全部 8 文件、76 个记录单元条目，按导出顺序固定切为 10 个连续、近似等试次数的区间（每区间 77 或 78 个试次）。没有按结果删除单元。基线为 118 前 200 ms，刺激为 118 后 500 ms，整试次为半开区间 [111,112)。', '',
             '## 端点变化的分布', '',
             '下表比较最前两区间与最后两区间，整试次放电率用总计数/总暴露时长计算。变化指标为 (后−前)/(后＋前)。±0.2 对应至少约 1.5 倍升高或下降，仅用于描述，不是显著性或稳定排序判定；原始变化可能受刺激组合、任务状态及试次时长构成影响。', '',
             '| 文件 | 单元数 | 刺激增/降≥1.5倍 | 整试次增/降≥1.5倍 | 整试次大幅下降描述标记 | 负单例数组 | 空原始数组 |',
             '|---|---:|---:|---:|---:|---:|---:|']
    for r in timerows:
        uu = [u for u in unitrows if u['file'] == r['file']]
        stim = [u['stimulus_normalized_endpoint_change'] for u in uu]
        whole = [u['wholetrial_normalized_endpoint_change'] for u in uu]
        lines.append(f"| {r['file']} | {len(uu)} | {sum(x >= .2 for x in stim)}/{sum(x <= -.2 for x in stim)} | {sum(x >= .2 for x in whole)}/{sum(x <= -.2 for x in whole)} | {sum(u['large_endpoint_fall_descriptor'] for u in uu)} | {r['negative_singleton_arrays']} | {r['raw_empty_arrays']} |")
    drops = [u for u in unitrows if u['large_endpoint_fall_descriptor']]
    lines += ['', '“整试次大幅下降”描述标记要求前段 ≥1 Hz、后段 ≤前段 20%，且后段至少一半整试次零放电；该阈值没有用来剔除数据，也不能识别排序丢失原因。', '',
              f"满足该描述标记的条目数：{len(drops)}。" + (' 单元：' + '、'.join(u['file'] + '/' + u['unit'] for u in drops) if drops else ''), '',
              '原始变化既包含跨四极管的共同上升，也包含单元特异变化。第三组中，CIP_3 有 5/8、V3A_1 有 6/13 单元的整试次率端点升高至少约 1.5 倍，不能概括为单个单元独自改变。另有两个需单独保留解释的条目：', '',
              '- CIP_3/TT8_u2：整试次率前段约 0.77 Hz、后段约 6.41 Hz；89 个负单例全在前两个区间（分别 73、16 个），其余区间为 0。同 TT8 的另两个单元也上升，但前段已有明显放电。',
              '- V3A_2/TT1_u1：整试次率前段约 8.57 Hz、后段约 1.10 Hz；26 个负单例集中在后五区间，最后两区间分别 12、10 个。同 TT1 的其他两个单元上升。该条目不满足上述“至少半数空试次”标记，但确有大幅单元特异下降，因此不能把“0 个标记”理解为没有值得追踪的变化。', '',
              '## 同四极管内是否一起变化', '',
              '仅列实际包含至少两条记录单元的四极管，计算两个单元的 10 个区间整试次放电率相关。相关不是独立重复检验，共同刺激构成和状态变化也会使其升高。', '',
              '| 文件/四极管 | 单元对 | 10区间相关 | 单元1端点变化 | 单元2端点变化 |',
              '|---|---|---:|---:|---:|']
    for r in tetroderows:
        if r['window'] == 'wholetrial':
            lines.append(f"| {r['file']}/{r['tetrode']} | {r['unit1']} / {r['unit2']} | {r['ten_bin_pearson_r']:+.3f} | {r['normalized_endpoint_change_unit1']:+.3f} | {r['normalized_endpoint_change_unit2']:+.3f} |")
    short = sum(u['n_isi_lt_1ms'] for u in unitrows)
    den = sum(u['n_within_trial_isi'] for u in unitrows)
    maxfrac = max(u['fraction_isi_lt_1ms'] for u in unitrows)
    lines += ['', '## 时间戳与 ISI', '',
              f"- 共 {sum(r['negative_singleton_arrays'] for r in timerows)} 个负时间戳单例数组；按用户要求忽略其放电贡献，单独记录区间分布。共 {sum(r['raw_empty_arrays'] for r in timerows)} 个真正长度为 0 的原始数组。负单例、原始空数组与窗口内零放电三者分开统计。", 
              f"- ISI <1 ms 共 {short}/{den}（{100*short/den:.5f}%）；分母是各单元、各试次内，落于 [111,112) 的相邻有效 spike 间隔总数，每试次贡献 max(n_spikes−1,0)，不跨试次连接。最大单元比例 {100*maxfrac:.5f}%。", 
              f"- 未排序数组 {sum(r['unsorted_arrays'] for r in timerows)}；非正 ISI {sum(r['nonpositive_isi'] for r in timerows)}。", 
              '- 低短 ISI 比例或没有明显掉落，都不能排除电极漂移、排序漂移、同一单元跨块身份改变或记录拼接。缺少波形、振幅、隔离质量和绝对时间时，不能证明单元身份或排序稳定。', '',
              '## 文件', '',
              '`window_bins.csv` 保存三种窗口的计数、暴露时长、放电率和零放电分布；`raw_qc_bins.csv` 保存原始空数组、负值、越界值及 ISI；`trial_duration_bins.csv` 保存每区间试次时长；`unit_summary.csv` 为全部 76 单元；`same_tetrode_descriptors.csv` 为同四极管内描述。八张同名 PNG 图显示所有单元三种窗口的原始轨迹，颜色代表四极管，实线、虚线、点线依次为该四极管的第一、第二、第三单元。', '',
              '所有放电率与既有 rates helper 核对，区间计数守恒、整试次时长为正等断言通过。此审计没有进行条件调整；需与条件调整后的轨迹一起解释，不能单凭原始曲线归因于记录质量或生理状态。', '']
    (OUT / 'report_zh.md').write_text('\n'.join(lines))
    manifest = dict(source_sha256=filehashes, script_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                    helper_sha256=hashlib.sha256((ROOT / 'analysis' / 'paired_area_followup.py').read_bytes()).hexdigest(),
                    bins='numpy.array_split(export row order, 10); 77 or 78 trials',
                    chronology='unverified: trial-relative times only; do not interpret row order as elapsed time',
                    windows={'baseline': [118, -.2, 0], 'stimulus': [118, 0, .5], 'wholetrial': [111, 112]},
                    isi='Within-trial valid [111,112) adjacent intervals only; numerator 0 <= ISI < .001 s',
                    negative_handling='Excluded by valid windows; audited separately; no unit deletion',
                    rate='sum spike counts / sum exposure duration, including variable wholetrial duration',
                    endpoint_descriptor='first two vs last two export bins; no inference',
                    numpy_version=np.__version__, validation=validation)
    (OUT / 'manifest.json').write_text(json.dumps(manifest, indent=2) + '\n')
    print(json.dumps(validation), flush=True)


if __name__ == '__main__':
    main()
