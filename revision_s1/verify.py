"""Check the supplied numerical summaries from their constituent rows."""
from pathlib import Path
import ast, json, shutil, tempfile
import numpy as np
import pandas as pd
from scipy.stats import t
from review_primary.aggregate import summarize

root = Path(__file__).resolve().parent
def get(path):
    return pd.read_csv(root/(path+'.csv'),float_precision='round_trip')

def close(a,b):
    np.testing.assert_allclose(a,b,rtol=0.,atol=1.e-9)

def interval(values):
    m = np.mean(values)
    d = t.ppf(.975,len(values)-1)*np.std(values,ddof=1)/np.sqrt(len(values))
    return m,m-d,m+d

def primary():
    path = root/'review_primary'/'results'
    with tempfile.TemporaryDirectory() as tmp:
        shutil.copy(path/'blocks.csv',tmp)
        summarize(Path(tmp))
        for name in ['summary.csv','contrasts.csv']:
            a,b = [pd.read_csv(x/name) for x in [path,Path(tmp)]]
            pd.testing.assert_frame_equal(a,b,rtol=0.,atol=1.e-9)
    rows = get('review_primary/results/blocks')
    assert len(rows)==120 and rows.max_steps.max()==2190
    close(rows[['p8','p4','p2','p1']].sum(axis=1),1)
    close(rows[['p8','p4','p2','p1']]@[8,4,2,1],1/rows.rho0)
    close(rows.N0/rows.ATS0,rows.rho0)
    for key in ['delay','assays']:
        close(rows.filter(regex='^'+key+'_').mean(axis=1),rows[key])

def controls():
    from subprocess import run
    import sys
    for test in ['primary/verify_precision.py','refits/verify_refits.py']:
        run([sys.executable,str(root/test)],check=True)
    for prefix,total in [('',19449437),('precision_',19204735)]:
        data=get('primary/'+prefix+'decision_counts')
        assert len(data)==120 and data.mismatches.sum()==0
        assert data.decisions.sum()==total
        close(data.units,4*data.c4+2*data.c2+data.c1)
        assert (data.changed<=data.decisions).all()
        counts=data.groupby(['block','case']).sum(numeric_only=True)
        a=get('primary/'+prefix+'blocks')
        for b in range(10):
            z=a[a.Block==b].set_index('Policy')
            for case in data.case.unique():
                measure='ATS0' if case=='Stable' else case
                n=20000 if case=='Stable' else (6000 if prefix else 8000)
                c=counts.loc[(b,case)]
                close(c.wait_sum/n+4,z.loc['Trend',measure])
                if prefix and case!='Drift':
                    close((c.units+c.cutoff_adjustment)/n,z.loc['Score',measure]-z.loc['Trend',measure])
        first=get('primary/'+prefix+'first_'+('' if prefix else 'wait_')+'blocks')
        close(first.First_wait_saving+first.Later_score_minus_trend,first.Score_minus_trend)
        close(first.Score_minus_startup+first.Startup_minus_trend,first.Score_minus_trend)
        d=a.pivot(index='Block',columns='Policy',values='Mean_delay')
        close(first.loc[first.Scenario=='Mean_delay','Score_minus_trend'],d.Score-d.Trend)
        s=get('primary/'+prefix+'first_'+('' if prefix else 'wait_')+'summary')
        for r in s.itertuples():
            close(interval(first.loc[first.Scenario==r.Scenario,r.Contrast]),[r.Mean,r.Low95,r.High95])
    x = get('primary/blocks')
    for row in get('primary/summary').itertuples():
        a = row.Comparison.split('-')
        v = x.loc[x.Policy==a[0],row.Metric].to_numpy()
        if len(a)==2:
            v = v-x.loc[x.Policy==a[1],row.Metric].to_numpy()
        close(interval(v),[row.Mean,row.Low95,row.High95])
    x = get('onset/onset_blocks')
    for row in get('onset/onset_summary').itertuples():
        close(interval(x.loc[x.method==row.method,row.metric]),[row.estimate,row.lower95,row.upper95])
    for row in get('onset/onset_contrasts').itertuples():
        v = x.pivot(index='block',columns='method',values=row.metric)
        close(interval(v[row.baseline]-v[row.subtract]),[row.estimate,row.lower95,row.upper95])

def secondary():
    keys = ['Solver','Family','Budget']
    a = get('secondary/eligible_runs').groupby(keys).criterion.agg(['count','mean','std','min','max'])
    b = get('secondary/search_summary').set_index(keys)
    close(a,b.loc[a.index])
    x = get('secondary/states')
    close(x[['mean_shift','sparse','dispersion','mixture','drift']].mean(axis=1),x.delay)
    close(x.L.iloc[-1],get('secondary/varying_memory_parameters').L.iloc[0])
    x = get('secondary/unseen')
    close(x[['cycle','shear','compound']].mean(axis=1),x.three_fault_mean)
    x = get('secondary/stress')
    y = get('secondary/rounded_zeros')
    close(x.tail(6)[['original_ATS0','L','ATS0','rho0','delay']],
          y[['Unadjusted_ATS0','Recalibrated_L','Recalibrated_ATS0','Recalibrated_rho0','Recalibrated_Mean_ATS1']])
    for row in get('secondary/particle').itertuples():
        trace = json.loads(row.Trace)
        assert trace==json.loads(row.Elapsed_trace)
        assert len(trace)==row.Replay_assays and trace[-1][0]==row.Signal_row
        assert min(trace[-1][1],1)==1 and max(a[1] for a in trace[:-1])<1
    for name in ['glass','glass_positive_subcomposition']:
        x = get('secondary/'+name)
        close(x.NonFloat_Type2_ATS1.iloc[0],4*x.NonFloat_Type2_N1.iloc[0])
        close(x.Specialty_ATS1.iloc[0],4*x.Specialty_N1.iloc[0])
    for name,n in [('waits',6),('workload',17),('glass_zero_counts',3),('censoring',2)]:
        assert len(get('secondary/'+name))==n

if __name__=='__main__':
    for p in root.rglob('*.py'):
        ast.parse(p.read_text(encoding='utf-8'))
    for p in root.rglob('*.json'):
        json.loads(p.read_text(encoding='utf-8'))
    for check in [primary,controls,secondary]:
        check()
        print(check.__name__, 'checks passed')
