"""Simulate twelve fixed monitoring rules on independent evaluation blocks."""
from pathlib import Path
import argparse, csv, json, os
from concurrent.futures import ProcessPoolExecutor
for key in ('OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS'):
    os.environ[key]='1'

import numpy as np
from sklearn.svm import OneClassSVM

ROOT = Path(__file__).resolve().parent
RULES = json.loads((ROOT/'policies.json').read_text())
FAULTS = ('mean_shift','sparse','dispersion','mixture','gradual')
ALPHA = np.array([8.,12.,15.,10.,9.,11.])
LAM = np.array([.05,.15,.35])
ACTIONS = np.array([8.,4.,2.,1.])

# Orthonormal log contrasts, then reference mean and regularized covariance.
B = np.zeros((5,6))
for j in range(1,6):
    B[j-1,:j] = 1/np.sqrt(j*(j+1))
    B[j-1,j] = -j/np.sqrt(j*(j+1))
Y0 = np.log(np.random.default_rng(7).dirichlet(ALPHA,size=30000)) @ B.T
MU = Y0.mean(axis=0)
EPS = 1e-8*np.eye(5)
COV = np.cov(Y0,rowvar=False)+EPS
INV = np.array([np.linalg.inv(COV*l/(2-l)+EPS) for l in LAM])
INSTANT = np.linalg.inv(COV+EPS)

def train_kernel():
    """Return a Gaussian kernel chart shifted by its training minimum."""
    from scipy.spatial.distance import cdist
    from scipy.signal import lfilter
    raw = np.random.default_rng(42).dirichlet(ALPHA,size=1950)
    z = lfilter([.15],[1,-.85],np.log(raw)@B.T-MU,axis=0)[150:]
    width = max(1e-4,np.median(cdist(z[:350],z[:350],'sqeuclidean')))
    fit = OneClassSVM(kernel='rbf',gamma=1/width,nu=.05).fit(z)
    def density(a):
        return np.exp(-cdist(a,fit.support_vectors_,'sqeuclidean')/width) @ fit.dual_coef_[0]
    peak = density(z).max()
    return lambda a: peak-density(a)+1.e-6

KERNEL = train_kernel()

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

def schedule(p,level,rise,wait):
    s = level/p['limit']
    rate = rise/(wait*p['limit'])
    if 'fixed' in p:
        return np.full_like(wait,p['fixed'])
    if 'lookup' in p:
        return np.asarray(p['lookup'])[(16*s).astype(int),np.minimum(7,(32*rate).astype(int))]
    if 'logits' in p:
        features = np.column_stack([np.ones_like(s),s,rate])
        return ACTIONS[np.argmax(features@np.asarray(p['logits']).T,axis=1)]
    if len(p['cuts'])==1:
        return np.where(s<p['cuts'][0],8.,1.)
    return ACTIONS[np.searchsorted(p['cuts'],s+p['weight']*rate,side='right')]

def run(method,fault,seed):
    """Keep live paths in original order. Never impute a terminal outcome."""
    p = RULES[method]
    kernel = method.startswith('kernel')
    n = (12000 if kernel else 15000) if fault=='normal' else (4000 if kernel else 5000)
    rng = np.random.default_rng(seed)
    wait = np.full(n,float(p.get('fixed',4)))
    clock = np.zeros(n)
    z = np.zeros((n,5)) if kernel else np.zeros((n,3,5))
    prev = np.zeros((n,1 if kernel or method=='instant' else 3))
    occupancy = np.zeros(9,dtype=np.int64)
    elapsed = 0.
    for step in range(8000):
        occupancy += np.bincount(wait.astype(int),minlength=9)
        clock += wait
        residual = draw(rng,fault,clock)
        if kernel:
            z = .85*z+.15*residual
            scores = KERNEL(z)[:,None]
        elif method=='instant':
            scores = np.einsum('ni,ij,nj->n',residual,INSTANT,residual)[:,None]
        else:
            z += LAM[None,:,None]*(residual[:,None,:]-z)
            scores = np.einsum('nki,kij,nkj->nk',z,INV,z)
        level = scores.max(axis=1)
        keep = level<p['limit']
        elapsed += clock[~keep].sum()
        if not keep.any():
            break
        rise = np.maximum(0.,(scores-prev).max(axis=1))
        wait = schedule(p,level[keep],rise[keep],wait[keep])
        prev = scores[keep]
        z, clock = z[keep],clock[keep]
    else:
        raise ArithmeticError('A path exceeded the observation guard')
    assert elapsed==occupancy@np.arange(9)
    return elapsed/n, occupancy.sum()/n, occupancy[ACTIONS.astype(int)]/occupancy.sum(),step+1

def block(job):
    name,b = job
    seed = 101*b
    t,n,occ,maxstep = run(name,'normal',seed)
    data = dict(method=name,block=b,seed=seed,ATS0=t,N0=n,rho0=n/t,
                p8=occ[0],p4=occ[1],p2=occ[2],p1=occ[3])
    for j,fault in enumerate(FAULTS,1):
        t,n,_,steps = run(name,fault,seed+10000*j)
        data['delay_'+fault] = t
        data['assays_'+fault] = n
        maxstep = max(steps,maxstep)
    data['delay'] = np.mean([data['delay_'+f] for f in FAULTS])
    data['assays'] = np.mean([data['assays_'+f] for f in FAULTS])
    data['adjusted'] = data['delay']-RULES[name]['sensitivity']*(data['ATS0']-370.4)
    data['max_steps'] = maxstep
    return data

def write(path,rows):
    with path.open('w',newline='',encoding='utf-8') as stream:
        writer = csv.DictWriter(stream,fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--blocks',type=int,choices=range(1,11),default=10)
    parser.add_argument('--workers',type=int,default=2)
    parser.add_argument('--output',type=Path,default=ROOT/'replayed')
    args = parser.parse_args()
    args.output.mkdir(parents=True,exist_ok=True)
    jobs = [(m,b) for b in range(1,args.blocks+1) for m in RULES]
    with ProcessPoolExecutor(args.workers) as pool:
        rows = []
        for i,row in enumerate(pool.map(block,jobs),1):
            rows.append(row)
            if i%len(RULES)==0:
                print('Finished block',row['block'],flush=True)
                write(args.output/'blocks.csv',rows)
    from aggregate import summarize
    summarize(args.output)

if __name__=='__main__':
    main()
