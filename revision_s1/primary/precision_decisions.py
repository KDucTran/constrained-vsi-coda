"""Reconstruct every non-signalling action in the trend-aware test blocks.
Run python precision_decisions.py after precision.py. The optional observer in
comparison.py receives the very same values the scheduling rule sees.
"""
import json,csv
from pathlib import Path
import numpy as np
from comparison import (ACTIONS,FAULTS,LABELS,
                        W,tape,decisions,stable,postchange)

from precision import BLOCKS,N_FAULT,N_STABLE,TEST_SEED
OUT=Path(__file__).resolve().parent
def explain(level,rise,wait,cuts):
    """Inputs are Q/L, positive within-scale rise divided by L and elapsed time."""
    growth=rise/wait
    index=level+W*rise/wait
    without=ACTIONS[np.searchsorted(cuts,level,side='right')]
    # Derive the new wait by adding each crossed boundary's change in units.
    crosses=[(level<c)&(c<=index) for c in cuts]
    saved=4*crosses[0]+2*crosses[1]+crosses[2]
    return without, saved, crosses

def main():
    params=json.loads((OUT/'parameters.json').read_text())
    limit=json.loads((OUT/'precision_limits.json').read_text())
    limits=np.array([limit[k] for k in LABELS])
    cuts=[np.array(params[k]['values']) for k in LABELS]
    with (OUT/'precision_blocks.csv').open() as f:
        rows={int(r['Block']):r for r in csv.DictReader(f) if r['Policy']=='Trend'}
    records=[]
    for b in range(BLOCKS):
        for j,case in enumerate(('Stable',*FAULTS)):
            count=np.zeros((2,9),dtype=np.int64)
            def observe(step,s,d,h,actual):
                assert np.all((s>=0)&(s<1)&(d>=0)&(d<=s+1.e-14))
                if step==1:
                    assert np.allclose(d,s) and np.all(h==4)
                base,saved,cross=explain(s,d,h,cuts[2])
                mismatch=np.count_nonzero(actual!=base-saved)
                assert mismatch==0
                count[int(step>1)] += [len(s),np.count_nonzero(saved),saved.sum(),
                                        *map(np.count_nonzero,cross),mismatch,actual.sum(),
                                        (ACTIONS[np.searchsorted(cuts[0],s,side='right')]-base).sum()]
            seed=TEST_SEED+10*b+j
            if j==0:
                paths=tape(seed,N_STABLE,max(limits))
                result=stable(decisions(paths,N_STABLE,limits[2]),N_STABLE,2,cuts,observer=observe)
                del paths
                np.testing.assert_allclose(result[:3],[float(rows[b][k]) for k in ('N0','ATS0','Rate')])
                n=N_STABLE
                mean=result[1]
                assays=result[0]
            else:
                times,ns=postchange(seed,N_FAULT,case,limits,cuts,observer=observe)
                mean,assays=times[2],ns[2]
                n=N_FAULT
                assert mean==float(rows[b][case]) and assays==float(rows[b]['n_'+case])
            assert count[:,0].sum()==round(n*(assays-1))
            assert count[:,7].sum()+4*n==round(n*mean)
            if case!='Drift':
                with (OUT/'precision_blocks.csv').open() as f:
                    score=next(r for r in csv.DictReader(f) if r['Policy']=='Score' and int(r['Block'])==b)
                elapsed_score=float(score['ATS0' if not j else case])
                assert count[:,2].sum()+count[:,8].sum()==round(n*(elapsed_score-mean))
            for phase,a in zip(['first','later'],count):
                records.append([b,case,phase,*a])
        print('Block',b,'verified',flush=True)
    with (OUT/'precision_decision_counts.csv').open('w',newline='') as f:
        w=csv.writer(f)
        w.writerow(['block','case','phase','decisions','changed','units','c4','c2','c1','mismatches','wait_sum','cutoff_adjustment'])
        w.writerows(records)
    for cases in [('Stable',),FAULTS]:
        for phase in ('first','later'):
            a=np.sum([r[3:] for r in records if r[1] in cases and r[2]==phase],axis=0)
            print(cases,phase,a,100*a[1]/a[0],a[2]/a[0])

if __name__=='__main__':
    main()
