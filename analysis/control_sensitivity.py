"""Bounded nuisance-control sensitivity of the existing population prediction.

The time window, outer/inner folds, pair-specific seeds, candidates, scaling,
and prediction functions are unchanged. All three prespecified control sets
are reported; this analysis does not choose a preferred model from the result.
Run with PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 python analysis/control_sensitivity.py.
"""
import csv
import hashlib
import json
import os
from pathlib import Path

os.environ.setdefault('MPLCONFIGDIR', '/tmp/hailab-matplotlib')
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

from paired_area_followup import ROOT, PAIRS, load, rates, design
import population_prediction as pp
from tuning_shared_variability import table


OUT = ROOT / 'results' / 'control_sensitivity'
CONTROL_SETS = [('condition', 96), ('condition_drift', 106), ('full', 108)]
METRICS = ['pattern_vs_nuisance', 'mean_vs_nuisance', 'pattern_vs_mean']


def metrics(losses):
    total = losses.sum(axis=0)
    return dict(pattern_vs_nuisance=float(1 - total[2] / total[0]),
                mean_vs_nuisance=float(1 - total[1] / total[0]),
                pattern_vs_mean=float(1 - total[2] / total[1]))


def fit_direction(y, d, groups, pi, source, target):
    """Use the exact original nested selection and error calculation."""
    losses = np.zeros((len(y), 3))
    foldid = np.full(len(y), -1)
    rows = []
    for fold, train, test in pp.outer_folds(len(y)):
        splits = list(pp.inner_folds(train, groups, pp.SEED + pi * 10 + fold))
        parts = [pp.prepared(y, d, tr, te, source, target) for tr, te in splits]
        rank, alpha = pp.choose_model(parts, 'pattern')
        mr, ma = pp.choose_model(parts, 'mean')
        x, xt, yy, yt, m, mt = pp.prepared(y, d, train, test, source, target)
        pred_pattern = xt @ pp.coefficients(x, yy, rank, alpha)
        pred_mean = mt @ pp.coefficients(m, yy, mr, ma)
        losses[test] = np.column_stack([np.sum(yt ** 2, 1),
                                      np.sum((yt - pred_mean) ** 2, 1),
                                      np.sum((yt - pred_pattern) ** 2, 1)])
        foldid[test] = fold
        rows.append(dict(fold=fold, n_train=int(train.sum()), n_test=int(test.sum()),
                         pattern_rank=rank, pattern_alpha=alpha,
                         mean_rank=mr, mean_alpha=ma, **metrics(losses[test])))
    assert np.all(foldid >= 0)
    summary = dict(**metrics(losses),
                   folds_pattern_beats_mean=sum(r['pattern_vs_mean'] > 0 for r in rows),
                   folds_pattern_beats_nuisance=sum(r['pattern_vs_nuisance'] > 0 for r in rows),
                   selected_ranks=';'.join(str(r['pattern_rank']) for r in rows))
    return summary, rows, losses, foldid


def audit_design(d, groups, pi, pair, control):
    rows = []
    for fold, train, test in pp.outer_folds(len(d)):
        # Categories are encoded once on stimulus metadata, then indexed with
        # each split; no category can change column between train and test.
        assert np.array_equal(d[:, :96], np.eye(96)[groups])
        rank = int(np.linalg.matrix_rank(d[train]))
        inner = list(pp.inner_folds(train, groups, pp.SEED + pi * 10 + fold))
        min_inner_count = min(int(d[tr, :96].sum(0).min()) for tr, _ in inner)
        min_inner_df = min(int(tr.sum()) - int(np.linalg.matrix_rank(d[tr])) for tr, _ in inner)
        row = dict(pair=pair, control=control, fold=fold,
                   n_train=int(train.sum()), n_test=int(test.sum()),
                   n_columns=d.shape[1], design_rank=rank, residual_df=int(train.sum()) - rank,
                   training_condition_min_count=int(d[train, :96].sum(0).min()),
                   training_condition_max_count=int(d[train, :96].sum(0).max()),
                   missing_training_conditions=int((d[train, :96].sum(0) == 0).sum()),
                   min_inner_training_condition_count=min_inner_count,
                   min_inner_training_residual_df=min_inner_df,
                   same_condition_encoding=True)
        assert row['missing_training_conditions'] == 0 and min_inner_count > 0
        rows.append(row)
    return rows


def report(summaries, audits, checks):
    labels = {'condition': '仅条件', 'condition_drift': '条件＋慢漂移', 'full': '条件＋慢漂移＋两区基线'}
    lines = ['# 群体预测：控制变量敏感性复核', '',
             '固定使用事件 118 后 0–500 ms；仅比较预先列出的三套控制变量。沿用原分析的全部候选模型、嵌套交叉验证、随机种子和训练集标准化，不增加时间窗或显著性检验。', '',
             '这轮最清楚的现象是结果依赖于是否控制慢漂移：仅控制刺激条件时，四组双方向的群体模式均比群体平均预测更好。第二、三组的模式额外降低误差约 3.6–5.0%，均为 5/5 外层折方向一致；加入慢漂移后，这两组增益均变为略负。第四组在完整控制后仍有很小的正增益，第一组没有一致增益。', '',
             '因此，原结论应限定为“控制条件、慢漂移和刺激前基线之后，尚无稳定的额外群体模式预测优势”。不能表述为“数据完全没有群体结构”；也不能把未控制漂移时的增益直接称为区域间信息传递。', '',
             '## 留出预测结果', '',
             '数值为误差降低百分比（%），正值表示优于对应参照。`模式比平均`直接回答复杂群体模式是否优于简单群体平均值；另两列分别以该控制方案下的 nuisance-only 模型为参照。', '',
             '| 记录 | 方向 | 控制 | 模式比平均 (%) | 模式比仅控制 (%) | 平均比仅控制 (%) | 模式胜平均的折数 |',
             '|---|---|---|---:|---:|---:|---:|']
    for r in summaries:
        direction = 'CIP→V3A' if r['direction'] == 'CIP predicts V3A' else 'V3A→CIP'
        lines.append(f"| {r['pair']} | {direction} | {labels[r['control']]} | {100*r['pattern_vs_mean']:+.3f} | {100*r['pattern_vs_nuisance']:+.3f} | {100*r['mean_vs_nuisance']:+.3f} | {r['folds_pattern_beats_mean']}/5 |")
    lines += ['', '## 如何解释', '',
              '- 移除慢漂移控制，检验的问题变成：包含随试次缓慢变化的状态在内，源区活动能否预测目标区。若预测增大，不能自动解释为更强的跨区通信；共同漂移也可产生增益。',
              '- 移除刺激前基线控制，会保留与刺激前状态相关的共同活动。这可能保留真实生理变化，也可能保留非特异共同状态。该比较能显示结果对估计对象的依赖，不能仅凭哪一项更大来断定“过度控制”。',
              '- 三套方案的目标残差、训练标准差和误差分母均有变化，因此不同方案的百分比不能解释为被删除生物学信号的百分比。应优先比较每套方案内部“模式比平均”的留出表现。',
              '- 全部结果为描述性敏感性分析，不从中筛选最有利的控制方案；没有新增 p 值或可发表性判定。单只动物、可能跨日重复单元、样本量小的限制仍然存在。', '',
              '## 编码、自由度和数值复核', '',
              '条件的 96 列由全记录的已知刺激标签固定编码，训练与测试使用相同列。所有 neural nuisance 回归系数、神经活动缩放和模型选择均在各自训练集估计。原函数使用全记录基线的仿射标准化；由于未惩罚 nuisance OLS 含完整条件截距，非零仿射缩放不改变预测所用列空间。', '',
              '| 控制 | 列数 | 外层设计秩 | 外层残差自由度 | 外层每条件最少训练试次 | 内层最少训练试次 |',
              '|---|---:|---|---|---|---|']
    for control, ncols in CONTROL_SETS:
        rows = [r for r in audits if r['control'] == control]
        def span(key):
            lo, hi = min(r[key] for r in rows), max(r[key] for r in rows)
            return str(lo) if lo == hi else f'{lo}–{hi}'
        lines.append(f"| {labels[control]} | {ncols} | {span('design_rank')} | {span('residual_df')} | {span('training_condition_min_count')} | {span('min_inner_training_condition_count')} |")
    lines += ['',
              f"完整控制方案的 8 个方向结果、40 个外层折及逐试次损失均已与原保存结果核对。最大汇总差值 {checks['max_summary_absolute_error']:.3g}；最大逐试次损失差值 {checks['max_loss_absolute_error']:.3g}；容差检查通过。", '',
              '外层留出验证具有 5 试次缓冲；内层沿用原来的条件平衡分折，没有时间缓冲。这里报告线性 nuisance 回归的 n−rank 自由度，不能将其当作存在时间相关时的有效独立样本数，也不含后续 ridge 预测模型的有效自由度。', '',
              '数据与脚本哈希、候选集及完整方法见 `manifest.json`；逐折结果见 `folds.csv`；设计矩阵审计见 `design_audit.csv`；完整控制复现差值见 `equality_checks.json`。', '']
    (OUT / 'report_zh.md').write_text('\n'.join(lines))


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    summaries, folds, audits, hashes = [], [], [], {}
    with (pp.OUT / 'summary.csv').open() as f:
        original_summary = {(r['pair'], r['direction']): r for r in csv.DictReader(f)}
    with (pp.OUT / 'folds.csv').open() as f:
        original_folds = {(r['pair'], r['direction'], int(r['fold'])): r for r in csv.DictReader(f)}
    max_summary_error = max_loss_error = max_fold_error = 0.
    fig, axes = plt.subplots(2, 2, figsize=(11, 7), constrained_layout=True)
    for pi, (an, bn) in enumerate(PAIRS):
        a, b = load(an), load(bn)
        pair = an + '/' + bn
        assert np.array_equal(a['cond'], b['cond'])
        assert np.allclose(a['ev'][118], b['ev'][118], atol=1e-9, rtol=0)
        hashes.update({an: a['sha256'], bn: b['sha256']})
        y = np.column_stack([rates(a, 118, 0, .5), rates(b, 118, 0, .5)])
        baseline = np.column_stack([rates(s, 118, -.2, 0).mean(1) for s in [a, b]])
        full = design(a['cond'], np.arange(len(y)), True, baseline)
        assert full.shape[1] == 108 and np.all(np.isfinite(y)) and np.all(np.isfinite(full))
        _, groups = np.unique(a['cond'], axis=0, return_inverse=True)
        na = len(a['labels'])
        stored = {}
        original = np.load(pp.OUT / (an + '_' + bn + '.npz'))
        for control, ncols in CONTROL_SETS:
            d = full[:, :ncols]
            audits.extend(audit_design(d, groups, pi, pair, control))
            for di, (source, target, direction) in enumerate([
                    (slice(0, na), slice(na, None), 'CIP predicts V3A'),
                    (slice(na, None), slice(0, na), 'V3A predicts CIP')]):
                summary, foldrows, losses, foldid = fit_direction(y, d, groups, pi, source, target)
                row = dict(pair=pair, direction=direction, control=control, **summary)
                summaries.append(row)
                folds.extend(dict(pair=pair, direction=direction, control=control, **r) for r in foldrows)
                stored[control + '_losses_' + str(di)] = losses
                stored[control + '_folds_' + str(di)] = foldid
                if control == 'full':
                    old = original_summary[(pair, direction)]
                    for key in METRICS:
                        err = abs(summary[key] - float(old[key]))
                        max_summary_error = max(max_summary_error, err)
                        assert err < 1e-10, (pair, direction, key, err)
                    assert summary['selected_ranks'] == old['selected_ranks']
                    for r in foldrows:
                        oldfold = original_folds[(pair, direction, r['fold'])]
                        for key in METRICS + ['pattern_rank', 'pattern_alpha', 'mean_rank', 'mean_alpha']:
                            err = abs(r[key] - float(oldfold[key]))
                            max_fold_error = max(max_fold_error, err)
                            assert err < 1e-10, (pair, direction, r['fold'], key, err)
                    oldloss = original['losses_' + str(di)]
                    max_loss_error = max(max_loss_error, float(np.max(np.abs(losses - oldloss))))
                    np.testing.assert_allclose(losses, oldloss, atol=1e-9, rtol=1e-10)
                    np.testing.assert_array_equal(foldid, original['folds_' + str(di)])
                print(json.dumps(row), flush=True)
        np.savez_compressed(OUT / (an + '_' + bn + '.npz'), **stored)
        ax = axes.flat[pi]
        for di, label in enumerate(['CIP predicts V3A', 'V3A predicts CIP']):
            vals = [100 * r['pattern_vs_mean'] for r in summaries if r['pair'] == pair and r['direction'] == label]
            ax.plot(np.arange(3), vals, marker='o', label=label)
        ax.axhline(0, color='black', lw=.8)
        ax.set_xticks(np.arange(3), ['Condition', '+ Drift', '+ Baselines'])
        ax.set_ylabel('Pattern vs mean error reduction (%)')
        ax.set_title(pair)
        if pi == 0:
            ax.legend(fontsize=8)
    checks = dict(full_summary_rows_checked=8, full_outer_folds_checked=40,
                  max_summary_absolute_error=max_summary_error,
                  max_fold_absolute_error=max_fold_error, max_loss_absolute_error=max_loss_error,
                  summary_absolute_tolerance=1e-10, loss_absolute_tolerance=1e-9,
                  loss_relative_tolerance=1e-10, all_checks_passed=True)
    table(OUT / 'summary.csv', summaries)
    table(OUT / 'folds.csv', folds)
    table(OUT / 'design_audit.csv', audits)
    (OUT / 'equality_checks.json').write_text(json.dumps(checks, indent=2) + '\n')
    fig.savefig(OUT / 'summary.png', dpi=180)
    fig.savefig(OUT / 'summary.pdf')
    plt.close(fig)
    manifest = dict(seed=pp.SEED, source_sha256=hashes,
                    script_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                    original_pipeline_sha256=hashlib.sha256(Path(pp.__file__).read_bytes()).hexdigest(),
                    control_sets=CONTROL_SETS, anchor=118, window=[0, .5], baseline_window=[-.2, 0],
                    outer='Original: 5 folds, cyclic 25-trial blocks, 5-trial buffer',
                    inner='Original: 3 condition-balanced folds, no temporal buffer; same seed by pair/fold',
                    pattern_candidates=pp.CANDIDATES, mean_candidates=pp.MEAN_CANDIDATES,
                    comparison='Descriptive; all three specified control sets reported; no new p values',
                    preprocessing='Original prepared/coefficients/choose_model reused; train-only neural fits and SDs',
                    metric='Original per-unit standardized target SSE; model-specific nuisance reference',
                    numpy_version=np.__version__, checks=checks)
    (OUT / 'manifest.json').write_text(json.dumps(manifest, indent=2) + '\n')
    report(summaries, audits, checks)
    print(json.dumps(checks), flush=True)


if __name__ == '__main__':
    main()
