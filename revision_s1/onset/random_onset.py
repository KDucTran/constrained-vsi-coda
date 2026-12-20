"""Finite-warm-up sensitivity study for five calibrated sampling schedules.

Run with Python 3.10+ and NumPy. Files are written beside the script.
A NumPy PCG64 stream is labelled by a base seed and a tuple of indices.
The detector and sampling policies are fixed throughout the experiment.
"""
from pathlib import Path
import csv
import os
os.environ['OPENBLAS_NUM_THREADS'] = '1'
os.environ['MKL_NUM_THREADS'] = '1'
os.environ['OMP_NUM_THREADS'] = '1'
import numpy as np

HERE = Path(__file__).resolve().parent
SEED = 940002
BLOCKS, N = 10, 10000
T_CRIT = 2.2621571628540993  # 97.5th percentile of Student's t, 9 degrees of freedom
ALPHA = np.array([8., 12., 15., 10., 9., 11.])
LAM = np.array([.05, .15, .35])
FAULTS = ('mean_shift', 'sparse', 'dispersion', 'mixture', 'gradual')
import json
params = json.loads((HERE.parent/'primary'/'parameters.json').read_text())
limits = json.loads((HERE.parent/'primary'/'precision_limits.json').read_text())
RULES = [(name, limits[key], np.array(params[key]['values']), weight)
         for name,key,weight in [('fixed','Fixed',0),('two_interval','Two',0),
                                 ('score_only','Score',0),('trend','Trend',5.5),
                                 ('matched','First',0)]]

def stream(*indices):
    return np.random.Generator(np.random.PCG64(np.random.SeedSequence([SEED,*indices])))

B = np.zeros((5,6))
for j in range(1,6):
    B[j-1,:j] = 1/np.sqrt(j*(j+1))
    B[j-1,j] = -j/np.sqrt(j*(j+1))

Y0 = np.log(np.random.default_rng(7).dirichlet(ALPHA,size=30000)) @ B.T
MU = Y0.mean(axis=0)
COV = np.cov(Y0,rowvar=False) + 1e-8*np.eye(5)
INV = np.array([np.linalg.inv(COV*l/(2-l)+1e-8*np.eye(5)) for l in LAM])

def draw(rng, fault, time):
    n = len(time)
    if fault == 'mean_shift':
        x = rng.dirichlet(ALPHA * [1.9,.55,1,1,1,1],size=n)
    elif fault == 'dispersion':
        x = rng.dirichlet(ALPHA * .28,size=n)
    elif fault == 'gradual':
        g = np.minimum(time/50.,1.)
        params = np.tile(ALPHA,(n,1))
        params[:,0] *= 1+.9*g
        params[:,1] *= 1-.4*g
        x = rng.gamma(params)
        x /= x.sum(axis=1,keepdims=True)
    else:
        x = rng.dirichlet(ALPHA,size=n)
        if fault == 'sparse':
            x *= [2.3,.45,1,1,1,1]
            x /= x.sum(axis=1,keepdims=True)
        elif fault == 'mixture':
            selected = rng.random(n)<.45
            x[selected,2] *= 2.
            x[selected,3] *= .5
            x /= x.sum(axis=1,keepdims=True)
        else:
            assert fault == 'normal'
    return np.log(x) @ B.T - MU

def step(rule, x, z, q, h):
    """Update all three scales. h covers the entire preceding interval."""
    name, limit, cuts, weight = rule
    new_z = z + LAM[None,:,None]*(x[:,None,:]-z)
    new_q = np.einsum('nki,kij,nkj->nk',new_z,INV,new_z)
    level = new_q.max(axis=1)
    if name=='fixed':
        next_h = np.full(len(h),4.)
    elif name=='two_interval':
        next_h = np.where(level/limit < cuts[0],8.,1.)
    else:
        rise = np.maximum(0.,(new_q-q).max(axis=1))
        risk = level/limit + weight * (rise/(h*limit))
        next_h = np.take([8.,4.,2.,1.],np.searchsorted(cuts,risk,side='right'))
    return new_z,new_q,level>=limit,next_h

def warm(rule,onset,rng):
    # A clock stores the time of the next, already scheduled, assay.
    # A false alarm restarts the independent simulation at zero with the
    # SAME prescribed onset. No observation on or beyond onset is used here.
    n = len(onset)
    z = np.zeros((n,3,5))
    q = np.zeros((n,3))
    h = np.full(n,4.)
    clock = h.copy()
    rejected = 0
    for _ in range(10000):
        i = np.flatnonzero(clock<onset)
        if len(i)==0:
            wait = clock-onset
            assert np.all((wait>=0)&(wait<h)) and np.all(q<rule[1])
            return z,q,h,wait,rejected
        obs = draw(rng,'normal',clock[i])
        z[i],q[i],alarm,h[i] = step(rule,obs,z[i],q[i],h[i])
        if rule[0]=='matched':
            # Before the first update the clock is four, including after any reset.
            first = i[clock[i] == 4.]
            score = q[first].max(axis=1)/rule[1]
            h[first] = np.take([8.,4.,2.,1.],np.searchsorted(
                params['Trend']['values'], score*(1+5.5/4), side='right'))
        clock[i] += h[i]
        j = i[alarm]
        rejected += len(j)
        z[j],q[j],h[j],clock[j] = 0.,0.,4.,4.
    raise ArithmeticError('Pre-change path guard reached')

def detect(rule,history,fault,rng):
    z,q,h,t = [a.copy() for a in history[:4]]
    alive = np.ones(len(t),dtype=bool)
    assays = np.zeros(len(t),dtype=int)
    for _ in range(8000):
        i = np.flatnonzero(alive)
        if len(i)==0:
            assert (t>=history[3]).all() and (assays>0).all()
            if rule[0]=='fixed':
                assert np.allclose(t,history[3]+4*(assays-1))
            return t,assays
        x = draw(rng,fault,t[i])
        z[i],q[i],signal,h[i] = step(rule,x,z[i],q[i],h[i])
        assays[i] += 1
        alive[i[signal]] = False
        j = i[~signal]
        t[j] += h[j]
    raise ArithmeticError('Post-change path guard reached')

def estimate(values):
    mean = np.mean(values)
    margin = T_CRIT * np.std(values,ddof=1)/np.sqrt(BLOCKS)
    return dict(estimate=mean,lower95=mean-margin,upper95=mean+margin)

def write_rows(filename,rows):
    with (HERE/filename).open('w',newline='',encoding='utf-8') as out:
        writer = csv.DictWriter(out,fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)

def main():
    rows = []
    for b in range(1,BLOCKS+1):
        onset = stream(b,0,0).uniform(200.,208.,N)
        for k,rule in enumerate(RULES,1):
            history = warm(rule,onset,stream(b,k,0))
            residual = history[3]
            if rule[0]=='fixed':
                assert np.allclose(residual,np.ceil(onset/4)*4-onset)
            rec = dict(block=b,method=rule[0],retained=N,restaged=history[4],
                       onset_mean=onset.mean(),residual=residual.mean())
            for j,fault in enumerate(FAULTS,1):
                times,counts = detect(rule,history,fault,stream(b,k,j))
                rec[fault] = times.mean()
                rec['assays_'+fault] = counts.mean()
            rec['delay'] = np.mean([rec[f] for f in FAULTS])
            rec['assays'] = np.mean([rec['assays_'+f] for f in FAULTS])
            rows.append(rec)
        print('Block',b,'complete',flush=True)
    write_rows('onset_blocks.csv',rows)
    summary = []
    contrast = []
    for metric in ('residual',*FAULTS,'delay','assays'):
        grouped = {r[0]:np.array([row[metric] for row in rows if row['method']==r[0]]) for r in RULES}
        for name,values in grouped.items():
            summary.append(dict(method=name,metric=metric,**estimate(values)))
            if name!='trend':
                delta = values-grouped['trend']
                contrast.append(dict(baseline=name,subtract='trend',metric=metric,**estimate(delta)))
    write_rows('onset_summary.csv',summary)
    write_rows('onset_contrasts.csv',contrast)

if __name__=='__main__':
    main()
