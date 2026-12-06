"""Small exploratory comparison: -200..0 versus 0..200 ms at stimulus onset.

Same trials, windows and controls in all four pairs; no window search.
Run: python analysis/early_phase_comparison.py
"""
import csv
import json
import numpy as np
import matplotlib.pyplot as plt
from paired_area_followup import ROOT, PAIRS, load, rates, corr
from publication_validation import covariates, weighted_residual, weighted_corr

OUT = ROOT / "results" / "early_phase_comparison"
SEED, DRAWS, BLOCK = 20260916, 2000, 25


def phase_stats(res, weights):
    pre = weighted_corr(res[:,0], res[:,1], weights)
    post = weighted_corr(res[:,2], res[:,3], weights)
    return np.array([pre, post, post-pre])


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    rows, sources = [], {}
    for pi, (a,b) in enumerate(PAIRS):
        sa,sb = load(a),load(b)
        assert np.array_equal(sa["cond"],sb["cond"])
        assert all(np.array_equal(x.EID,y.EID) and np.array_equal(x.EventT,y.EventT)
                   for x,y in zip(sa["trials"],sb["trials"]))
        for s in [sa,sb]: sources[s["name"]]=s["sha256"]
        y = np.column_stack([rates(s,118,lo,hi).mean(axis=1)
                             for lo,hi in [(-.2,0),(0,.2)] for s in [sa,sb]])
        # A separate earlier baseline avoids regressing the pre-phase on itself.
        base = np.column_stack([rates(s,118,-.5,-.2).mean(axis=1) for s in [sa,sb]])
        assert np.isfinite(y).all() and np.isfinite(base).all()
        groups,w = covariates(sa,base)
        n = len(y)
        for model,ww in [("condition_drift_earlier_baseline",w),("condition_drift",w[:,:-2])]:
            res = weighted_residual(y,groups,ww)
            d = np.column_stack([np.eye(groups.max()+1)[groups],ww])
            assert np.allclose(res,y-d@np.linalg.lstsq(d,y,rcond=None)[0],atol=1e-8)
            estimate = phase_stats(res,np.ones(n))
            assert np.isclose(estimate[2],corr(res[:,2],res[:,3])-corr(res[:,0],res[:,1]))
            rng = np.random.default_rng(SEED+pi)
            boot = np.zeros((DRAWS,3))
            for k in range(DRAWS):
                starts = rng.integers(n,size=int(np.ceil(n/BLOCK)))
                ids = ((starts[:,None]+np.arange(BLOCK)) % n).ravel()[:n]
                weight = np.bincount(ids,minlength=n)
                rr = weighted_residual(y,groups,ww,weight)
                boot[k] = phase_stats(rr,weight)
            lo,hi = np.quantile(boot[:,2],[.025,.975])
            flo,fhi = np.quantile(boot[:,2],[.00625,.99375])
            rows.append(dict(CIP=a,V3A=b,model=model,n_trials=n,r_pre=float(estimate[0]),
                             r_early=float(estimate[1]),delta_r=float(estimate[2]),
                             delta_ci95_low=float(lo),delta_ci95_high=float(hi),
                             delta_ci98_75_low=float(flo),delta_ci98_75_high=float(fhi)))
            print(json.dumps(rows[-1]),flush=True)
    with (OUT/"phase_comparison.csv").open("w",newline="") as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)
    mainrows=[r for r in rows if r["model"]=="condition_drift_earlier_baseline"]
    fig,axes=plt.subplots(1,2,figsize=(10,4.5),layout="constrained")
    labels=[a+" / "+b for a,b in PAIRS]
    for i,r in enumerate(mainrows):
        axes[0].plot([0,1],[r["r_pre"],r["r_early"]],"o-",label=labels[i])
    axes[0].set(xticks=[0,1],xticklabels=["Before: -200 to 0 ms","Early: 0 to 200 ms"],
                ylabel="Controlled cross-area correlation (r)",title="A  Equal-duration phases")
    axes[0].legend(fontsize=8)
    for i,r in enumerate(mainrows):
        axes[1].plot([r["delta_ci98_75_low"],r["delta_ci98_75_high"]],[i,i],color="#aaa",lw=2)
        axes[1].plot([r["delta_ci95_low"],r["delta_ci95_high"]],[i,i],color="#27699e",lw=5)
        axes[1].plot(r["delta_r"],i,"o",color="#111")
    axes[1].axvline(0,color="gray",ls="--",lw=1)
    axes[1].set(yticks=range(4),yticklabels=labels,xlabel="Change in r: early minus before",
                title="B  Paired, refitted block bootstrap",xticks=[-.1,0,.1,.2])
    axes[1].invert_yaxis()
    fig.suptitle("Stimulus onset comparison | blue: 95% CI; gray: 98.75% CI",fontsize=12)
    fig.savefig(OUT/"phase_comparison.png",dpi=180)
    plt.close(fig)
    manifest=dict(seed=SEED,draws=DRAWS,block_length=BLOCK,source_sha256=sources,
                  windows_seconds={"before":[-.2,0],"early":[0,.2],"separate_baseline":[-.5,-.2]},
                  notes=["Exploratory fixed two-window comparison; no window search.",
                         "Same paired block resamples for both areas and both phases; nuisance model refit each draw.",
                         "Primary controls: full stimulus condition, piecewise-linear drift, separate earlier baseline in both areas.",
                         "98.75% marginal percentile intervals are an approximate Bonferroni adjustment across four primary comparisons.",
                         "Condition+drift-only rows are sensitivity estimates, not an additional confirmatory family.",
                         "One animal; recording independence unknown. Intervals describe within-recording uncertainty.",
                         "Correlation changes can reflect firing-rate/variance changes as well as shared activity; not evidence of causal coupling.",
                         "Previously identified negative singleton semantics remain unresolved; values outside windows contribute zero counts."])
    (OUT/"manifest.json").write_text(json.dumps(manifest,indent=2)+"\n")
    lines=["# 刺激开始前后的跨区域相关性：小范围探索\n",
           "固定比较刺激前 −200–0 ms 与刺激后 0–200 ms，四组都纳入，无窗口扫描。控制完整刺激条件、慢漂移及两区域更早的 −500–−200 ms 基线；较早基线与两段待比较窗口不重叠。\n",
           "| 同步记录对 | 刺激前 r | 刺激后 r | Δr | 95% 区间 | 98.75% 区间 |",
           "|---|---:|---:|---:|---|---|"]
    for r in mainrows:
        lines.append(f"| {r['CIP']} / {r['V3A']} | {r['r_pre']:.3f} | {r['r_early']:.3f} | {r['delta_r']:+.3f} | [{r['delta_ci95_low']:.3f}, {r['delta_ci95_high']:.3f}] | [{r['delta_ci98_75_low']:.3f}, {r['delta_ci98_75_high']:.3f}] |")
    lines += ["\nΔr 是同一批试次中两段相关性的直接差值。2,000 次、块长 25 的配对分块 bootstrap，每次重拟合控制模型。98.75% 区间用于四个主比较的近似 Bonferroni 校正；不是逐个阶段的显著性检验。\n",
              "仅控制条件和漂移的敏感性结果：\n"]
    if all(r["delta_ci95_low"]<=0<=r["delta_ci95_high"] for r in mainrows):
        lines.insert(2,"**结论：四组变化的 95% 区间均包含零。当前未得到刺激开始后相关性明确改变的证据；这不等于证明两阶段相同。**\n")
    for r in rows:
        if r["model"]=="condition_drift":
            lines.append(f"- {r['CIP']}/{r['V3A']}: Δr = {r['delta_r']:+.3f}，95% 区间 [{r['delta_ci95_low']:.3f}, {r['delta_ci95_high']:.3f}]。")
    lines += ["\n这是一只猴的数据，区间不表示跨动物推广性。变化的相关系数也可能受放电率、响应变异和测量可靠性变化影响，不等同于连接强度变化。原有负时间戳占位值语义仍待核实。本结果暂未写入论文主结论。\n",
              f"![阶段比较]({OUT/'phase_comparison.png'})\n",
              "复现：`python analysis/early_phase_comparison.py`。主数据和此前结果未修改。\n"]
    (OUT/"report_zh.md").write_text("\n".join(lines))


if __name__=="__main__":main()
