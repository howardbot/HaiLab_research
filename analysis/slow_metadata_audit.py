"""Read-only audit of exported trial ordering and raw task markers.

All output is descriptive. Event labels are not used to infer choice, accuracy,
absolute elapsed time, or the physical meaning of undocumented parameter codes.
"""
import os
os.environ.setdefault('MPLCONFIGDIR', '/tmp/hailab-matplotlib')
import csv
import hashlib
import json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from paired_area_followup import ROOT, PAIRS, load, event

OUT = ROOT / 'results' / 'slow_metadata_audit'
LOW_CODES = [111,112,113,114,115,116,117,118,119,120,121,122,123,124,130,131,140,141,190,191]


def table(name, rows, fields=None):
    with (OUT / name).open('w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=fields or list(rows[0]))
        w.writeheader(); w.writerows(rows)


def stats(x, prefix):
    x = np.asarray(x); x = x[np.isfinite(x)]
    return {prefix+k: float(v) if len(x) else None for k,v in zip(
        ['min','p25','median','p75','max'],
        np.quantile(x,[0,.25,.5,.75,1]) if len(x) else [0]*5)}


def one_code(ids, lo, hi):
    x = ids[(ids >= lo) & (ids < hi)]
    assert len(x) == 1, (lo,hi,x)
    return int(x[0])


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    summary, trials, bins, condcounts, markerrows, counterrows, anomalies, rawrows = [],[],[],[],[],[],[],[]
    hashes = {}; plot_data = []
    for an,bn in PAIRS:
        a,b = load(an),load(bn); pair = an+'/'+bn; n = len(a['trials'])
        hashes.update({an:a['sha256'],bn:b['sha256']})
        assert np.array_equal(a['cond'],b['cond'])
        same = [np.array_equal(x.EID,y.EID) and np.array_equal(x.EventT,y.EventT)
                for x,y in zip(a['trials'],b['trials'])]
        assert all(same)
        ids = [np.asarray(t.EID,int) for t in a['trials']]
        times = [np.asarray(t.EventT,float) for t in a['trials']]
        low = {c:np.array([event(t,c) for t in a['trials']]) for c in LOW_CODES}
        c2200 = np.array([one_code(e,2200,2500) for e in ids])
        c2500 = np.array([one_code(e,2500,3000) for e in ids])
        segment = np.cumsum(np.r_[True,np.diff(c2200)!=0])
        counterblock = np.cumsum(np.r_[True,(np.diff(c2500)<0)|(np.diff(c2200)!=0)])
        binid = np.arange(n)*10//n+1
        interval = (low[190]-low[120])*1000
        onset = (low[118]-low[111])*1000
        duration = low[112]-low[111]
        post121 = []
        for e in ids:
            loc=np.flatnonzero(e==121)
            post121.append(int(e[loc[0]+1]) if len(loc)==1 and loc[0]+1<len(e) else -1)
        post121=np.array(post121)
        row=dict(pair=pair,n_trials=n,paired_EventT_and_EID_exact_matches=sum(same),
                 event111_all_zero=bool(np.all(low[111]==0)),
                 event111_unique=int(len(np.unique(low[111]))),
                 event118_decreases_between_rows=int(np.sum(np.diff(low[118])<0)),
                 within_trial_core_order_valid=int(np.sum((low[111]<=low[118])&(low[118]<low[120])&(low[120]<low[190])&(low[190]<low[112]))),
                 raw_EventT_nonmonotonic_trials=int(sum(np.any(np.diff(t)<-1e-9) for t in times)),
                 raw_EventT_negative_trials=int(sum(np.any(t<-1e-9) for t in times)),
                 absolute_clock_available=False,absolute_session_span_seconds=None,intertrial_gap_seconds=None,
                 raw2200_unique=int(len(np.unique(c2200))),raw2200_decreases=int(np.sum(np.diff(c2200)<0)),
                 raw2500_decreases=int(np.sum(np.diff(c2500)<0)),raw2500_equal_adjacent=int(np.sum(np.diff(c2500)==0)),
                 raw2200_position_min=min(int(np.flatnonzero(e==v)[0]+1) for e,v in zip(ids,c2200)),
                 raw2200_position_max=max(int(np.flatnonzero(e==v)[0]+1) for e,v in zip(ids,c2200)),
                 raw2500_position_min=min(int(np.flatnonzero(e==v)[0]+1) for e,v in zip(ids,c2500)),
                 raw2500_position_max=max(int(np.flatnonzero(e==v)[0]+1) for e,v in zip(ids,c2500)),
                 counter_blocks=int(counterblock.max()),reward140_count=int(np.isfinite(low[140]).sum()),
                 raw_code_after121_values=';'.join(map(str,np.unique(post121))),
                 after121_in_3000_3999_trials=int(np.sum((post121>=3000)&(post121<4000))))
        row.update(stats(duration,'within_trial_112_minus111_s_'))
        summary.append(row)
        for i in range(n):
            r=dict(pair=pair,stored_row_1based=i+1,fixed_bin=int(binid[i]),marker_segment=int(segment[i]),
                   counter_block=int(counterblock[i]),raw2200_code=int(c2200[i]),raw2500_code=int(c2500[i]),
                   slant=float(a['cond'][i,0]),tilt=float(a['cond'][i,1]),FixDistance=float(a['cond'][i,2]),
                   event118_minus111_ms=float(onset[i]),event190_minus120_ms=float(interval[i]),
                   event112_minus111_s=float(duration[i]),raw_code_after121=int(post121[i]))
            for c in LOW_CODES:
                r['EID'+str(c)+'_count']=int(np.sum(ids[i]==c))
                r['EID'+str(c)+'_time_s']=float(low[c][i]) if np.isfinite(low[c][i]) else None
            trials.append(r)
        allcond=np.unique(a['cond'],axis=0)
        for j in range(1,11):
            take=binid==j; indices=np.flatnonzero(take)
            r=dict(pair=pair,fixed_bin=j,first_stored_row=int(indices[0]+1),last_stored_row=int(indices[-1]+1),
                   n_trials=int(take.sum()),n_unique_conditions=len(np.unique(a['cond'][take],axis=0)))
            for c in LOW_CODES:r['EID'+str(c)+'_present_fraction']=float(np.mean(np.isfinite(low[c][take])))
            r.update(stats(interval[take],'event190_minus120_ms_'))
            r.update(stats(onset[take],'event118_minus111_ms_'))
            r.update(stats(duration[take],'event112_minus111_s_'))
            bins.append(r)
            for sl,ti,fd in allcond:
                count=int(np.sum(take & np.all(a['cond']==[sl,ti,fd],axis=1)))
                condcounts.append(dict(pair=pair,fixed_bin=j,slant=sl,tilt=ti,FixDistance=fd,count=count))
        for j in np.unique(segment):
            ix=np.flatnonzero(segment==j); c=a['cond'][ix]
            markerrows.append(dict(pair=pair,marker_segment=int(j),raw2200_code=int(c2200[ix[0]]),
                                   first_stored_row=int(ix[0]+1),last_stored_row=int(ix[-1]+1),n_trials=len(ix),
                                   n_unique_conditions=len(np.unique(c,axis=0)),n_unique_distances=len(np.unique(c[:,2])),
                                   every_96_condition_exactly_once=bool(len(ix)==96 and len(np.unique(c,axis=0))==96)))
        for j in np.unique(counterblock):
            ix=np.flatnonzero(counterblock==j); c=a['cond'][ix];steps=np.diff(c2500[ix])
            counterrows.append(dict(pair=pair,counter_block=int(j),raw2200_code=int(c2200[ix[0]]),
                                    first_stored_row=int(ix[0]+1),last_stored_row=int(ix[-1]+1),n_trials=len(ix),
                                    raw2500_first=int(c2500[ix[0]]),raw2500_last=int(c2500[ix[-1]]),
                                    n_unique_slant_tilt=len(np.unique(c[:,:2],axis=0)),
                                    n_unique_distances=len(np.unique(c[:,2])),FixDistance_first=float(c[0,2]),
                                    repeated_adjacent_counter=int(np.sum(steps==0)),
                                    all_steps_increment_one=bool(np.all(steps==1))))
        for i in np.flatnonzero((np.diff(c2500)!=1)&(np.diff(c2500)>=0)):
            anomalies.append(dict(pair=pair,previous_stored_row=int(i+1),current_stored_row=int(i+2),
                                  previous_raw2500=int(c2500[i]),current_raw2500=int(c2500[i+1]),
                                  same_exported_condition=bool(np.array_equal(a['cond'][i],a['cond'][i+1])),
                                  same_EID=bool(np.array_equal(ids[i],ids[i+1])),
                                  same_EventT=bool(np.array_equal(times[i],times[i+1])),
                                  same_all_CIP_spikes=bool(all(np.array_equal(x,y) for x,y in zip(a['spikes'][i],a['spikes'][i+1]))),
                                  same_all_V3A_spikes=bool(all(np.array_equal(x,y) for x,y in zip(b['spikes'][i],b['spikes'][i+1]))),
                                  previous_has124=bool(124 in ids[i]),current_has124=bool(124 in ids[i+1])))
        for code in sorted(set(int(v) for e in ids for v in e)):
            occurrences=[(i,p) for i,e in enumerate(ids) for p in np.flatnonzero(e==code)]
            rawrows.append(dict(pair=pair,raw_code=code,occurrences=len(occurrences),
                                trials_with_code=len(set(i for i,p in occurrences)),
                                position_1based_min=min(int(p+1) for i,p in occurrences),
                                position_1based_max=max(int(p+1) for i,p in occurrences)))
        plot_data.append((pair,a['cond'][:,2],segment,[r for r in bins if r['pair']==pair]))
        print(json.dumps(row),flush=True)
    table('pair_summary.csv',summary);table('trial_metadata.csv',trials);table('fixed_bins.csv',bins)
    table('fixed_bin_condition_counts.csv',condcounts);table('marker_segments.csv',markerrows)
    table('counter_blocks.csv',counterrows);table('counter_anomalies.csv',anomalies);table('raw_code_inventory.csv',rawrows)
    fig,axes=plt.subplots(4,3,figsize=(13,10),constrained_layout=True)
    for ax,(pair,fd,segment,bb) in zip(axes,plot_data):
        ax[0].step(np.arange(len(fd))+1,fd,where='mid',lw=1)
        for x in np.flatnonzero(np.diff(segment)!=0)+1:ax[0].axvline(x+.5,color='gray',alpha=.3,lw=.8)
        ax[0].set(title=pair+' | exported distance',ylabel='FixDistance',yticks=[-1,0,1],xlabel='Stored row (not seconds)')
        centers=[(r['first_stored_row']+r['last_stored_row'])/2 for r in bb]
        ax[1].plot(centers,[r['EID140_present_fraction'] for r in bb],'o-')
        ax[1].set(title='Event 140 presence',ylim=(0,1),ylabel='Fraction of trials',xlabel='Stored row (10 fixed bins)')
        ax[2].plot(centers,[r['event190_minus120_ms_median'] for r in bb],'o-')
        ax[2].set(title='Event 190 minus 120',ylabel='Median interval (ms)',xlabel='Stored row (10 fixed bins)')
    fig.savefig(OUT/'summary.png',dpi=170);fig.savefig(OUT/'summary.pdf');plt.close(fig)
    lines=['# 原始任务标记与试次顺序审计','',
           '2026-09-29。仅使用原始 MAT 中的事件与导出刺激字段；四组分别描述，不进行显著性筛选。',
           '', '## 已核实的事实','',
           '**导出时间是每试次相对时间。** 四组各 775 试次，111 的时间全部为 0；111≤118<120<190<112 在每组全部试次成立。两区配对的 EID 和 EventT 逐元素完全一致。118 或 112 在相邻行之间有升有降，表示试次内延迟不同，不能解读为记录时钟倒退。',
           '', '**不能从这些 EventT 得到真实实验绝对时长、试次间隔、休息或重启。** 不对试次时长求和后称为实际记录时长，也不把 stored row 差当成秒数。',
           '', '**原始计数样式有序，但不足以独立证明真实采集先后。** EventID.m 把 2200、2500 标为 session/trial 参数；本审计只称它们为 raw2200/raw2500 标记。每试次恰有一个 2200–2499 码和一个 2500–2999 码；raw2200 为 2201…2209，沿存储顺序不回退。raw2500 通常 2501…2532，然后重置到2501。这里的 220x 不能当作不同实验日期。',
           '', '**导出序列中的距离按块排列。** 由 raw2500 重置和 raw2200 变更定义的块，完整块固定一个 FixDistance，通常 32 行覆盖全部 4 slant×8 tilt。每个完整 raw2200 段依次包含三个距离块，其顺序可改变；距离相同的相邻块会在距离曲线上合并成 64 行等长段。前三组前八个 raw2200 段均各 96 行、96 条件各一次；最后 raw2209 段仅 7 行。第四组前七段同样各96行，第八段98行但96个不同条件，最后一段5行。此排列强烈提示分块任务设计，但仍不能用导出序列本身独立验证真实采集先后。',
           '', '**第四组有两个计数重复，未发现是相邻试次重复复制。** 存储行 752→753 的码均2516，754→755均2517；相邻条件、事件时间与神经放电均不同。前一行均含124；这些事实与特殊任务计数/重试规则兼容，但不能据此确认规则，也不应删除这些行。',
           '', '**121 后还有未解码标记。** 每试次121后紧接一个3000–3999范围的码；原表仅泛称3000为Version check，没有足够规则把这些码认定为选择方向。保存原值供后续核实，不命名选择标签。',
           '', '## 固定十等份描述','',
           '按存储行划为10份，每份77或78行。下表仅给各份统计量的最小–最大范围，完整十份、全部低码与96条件的计数均保存。140比例不命名正确率，190−120不命名决策反应时间。','',
           '| 配对 | 140出现比例（十份范围） | 190−120 中位数（十份范围，ms） | 118−111 中位数（十份范围，ms） |','|---|---:|---:|---:|']
    for pair,fd,sg,bb in plot_data:
        reward=[r['EID140_present_fraction'] for r in bb];iv=[r['event190_minus120_ms_median'] for r in bb];on=[r['event118_minus111_ms_median'] for r in bb]
        lines.append(f'| {pair} | {min(reward):.3f}–{max(reward):.3f} | {min(iv):.1f}–{max(iv):.1f} | {min(on):.1f}–{max(on):.1f} |')
    lines+=['','## 对慢变化来源的解释','',
            '已确认有任务块结构；若神经活动沿存储行缓慢变化，距离块历史、块转换后的适应、共同状态以及信号稳定性均仍是候选解释。本审计没有测量它们对神经共变各自贡献，不能宣布任务分块已解释了慢变化。原先完整96条件控制已处理每种条件的静态均值，但不会自动消除前一块距离、块位置或适应效应。',
            '', '原始码与存储顺序相容，未见 raw2200 倒序或除上述重复外的 raw2500 非常规前进；没有独立绝对时钟，所以无法排除导出筛选、人工重排、间隙或跨段拼接。最准确术语是“沿导出试次顺序的慢变化”，不能称已确认的按实际时间漂移。',
            '', '后续若要检查分块解释，应固定少量已核实的任务块指标，并与原条件控制比较；不得按观察到的神经结果反复更改分块或时间窗。','',
            '## 文件与复现','',
            '- pair_summary.csv：配对、相对时钟及参数位置审计。',
            '- trial_metadata.csv：逐行条件、原始标记、低码及试次内时间间隔。',
            '- marker_segments.csv / counter_blocks.csv：两级原始标记段。',
            '- counter_anomalies.csv：两个重复计数及相邻数据比较。',
            '- fixed_bins.csv / fixed_bin_condition_counts.csv：固定十等份描述。',
            '- raw_code_inventory.csv：所有原始码数量与位置，无猜测解码。',
            '- summary.png/pdf：距离块、140出现比例、190−120间隔。','',
            '运行：`PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 /opt/homebrew/Caskroom/miniforge/base/envs/HatLab/bin/python analysis/slow_metadata_audit.py`。源数据未改动。']
    (OUT/'report_zh.md').write_text('\n'.join(lines)+'\n')
    manifest=dict(source_sha256=hashes,script_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                  event_dictionary_sha256=hashlib.sha256((ROOT/'EventID.m').read_bytes()).hexdigest(),
                  bin_definition='floor(zero_based_stored_row*10/n)+1',
                  raw_marker_definition={'raw2200':[2200,2500],'raw2500':[2500,3000]},
                  counter_block_definition='raw2500 decreases or raw2200 changes',
                  numpy_version=np.__version__,absolute_chronology_verified=False,
                  caveats=['stored order is not an independently verified clock','no choice or correctness decoding','descriptive only; no neural causal attribution'])
    (OUT/'manifest.json').write_text(json.dumps(manifest,indent=2)+'\n')


if __name__=='__main__':main()
