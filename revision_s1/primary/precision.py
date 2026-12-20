"""Re-estimate only the alarm limits for the six fixed schedules.

Run python precision.py --workers 4 in the directory containing comparison.py
and parameters.json. All test draws are independent of calibration draws.
The --workers argument affects only the number of concurrent jobs.
"""
import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import comparison as c
import numpy as np
from scipy.stats import t

ROOT = Path(__file__).resolve().parent
PARAMETERS = json.loads((ROOT/'parameters.json').read_text())
CUTS = [np.array(PARAMETERS[name]['values']) for name in c.LABELS]
GRID = np.array([15.17, 15.19, 15.21, 15.23, 15.25])
N_CAL, CHUNKS = 50000, 12
N_STABLE, N_FAULT, BLOCKS = 20000, 6000, 10
CAL_SEED, TEST_SEED = 1470200, 1470300
assert c.LABELS == ('Score', 'First', 'Trend', 'Two', 'Linear', 'Fixed')


def calibration_chunk(chunk):
    paths = c.tape(CAL_SEED+chunk, N_CAL, GRID[-1])
    rows = []
    for limit in GRID:
        visits = list(c.decisions(paths, N_CAL, limit))
        stats = np.array([c.stable(visits, N_CAL, j, CUTS, calibration=True)[:3]
                          for j in (0,1,2)])
        del visits
        assert np.ptp(stats[:,0]) == 0.
        # With the same chart limit the fixed time is exactly four times
        # the shared in-control number of assays.
        rows.append([chunk, limit, *stats[:,1], stats[:,1].mean(), 4*stats[0,0]])
    print('Calibration chunk',chunk,'complete',flush=True)
    return rows


def limits_from_grid(chunks):
    observations = np.array(chunks)
    c.write_csv('precision_grid.csv',
                ['Chunk','Limit','Score_ATS0','First_ATS0','Trend_ATS0',
                 'Average_ATS0','Fixed_ATS0'], observations.reshape(-1,7))
    response = observations[:,:,-2:].mean(axis=0)
    roots = []
    for y in response.T:
        assert np.all(np.diff(y)>0) and y[0] < c.ATS_TARGET < y[-1]
        roots.append(float(np.interp(c.ATS_TARGET, y, GRID)))
    limits = np.array([roots[0]]*5+[roots[1]])
    (ROOT/'precision_limits.json').write_text(json.dumps(
        {name:limits[j] for j,name in enumerate(c.LABELS)}, indent=2))
    print('Training averages',response,'limits',roots,flush=True)
    return limits


def evaluate(job):
    block, limits = job
    seed = TEST_SEED + 10*block
    paths = c.tape(seed, N_STABLE, max(limits))
    visits = list(c.decisions(paths, N_STABLE, limits[0]))
    stats = [c.stable(visits, N_STABLE, j, CUTS, seed+1000000)
             for j in range(5)]
    del visits
    stats.append(c.stable(c.decisions(paths,N_STABLE,limits[5]),N_STABLE,5,CUTS))
    del paths
    delays, counts = np.transpose(
        [c.postchange(seed+k, N_FAULT, fault, limits, CUTS)
         for k,fault in enumerate(c.FAULTS,1)], (1,2,0))
    assert np.all(counts[:5,:4] == counts[0,:4])
    print('Independent evaluation block',block,'complete',flush=True)
    return [[*stats[j], *delays[j], delays[j].mean(), *counts[j], counts[j].mean()]
            for j in range(c.M)]


def interval(x):
    m = x.mean()
    d = t.ppf(.975,BLOCKS-1)*x.std(ddof=1)/np.sqrt(BLOCKS)
    return [m,m-d,m+d]


def fieller(x,y):
    # Inversion of the paired t test for mean(x - r*y) = 0.
    vx,cov,_,vy = (np.cov(x,y)*t.ppf(.975,BLOCKS-1)**2/BLOCKS).ravel()
    x,y = x.mean(),y.mean()
    a,b,d = y*y-vy, -2*(x*y-cov), x*x-vx
    assert a>0 and b*b>=4*a*d
    return 100*np.array([x/y,*np.sort(np.roots([a,b,d]))])


def summarize(vals):
    metrics = ['N0','ATS0','Rate','p8','p4','p2','p1',*c.FAULTS,'Mean_delay',
               *['n_'+f for f in c.FAULTS],'Mean_assays']
    rows = [[b,name,*vals[b,j]] for b in range(BLOCKS)
            for j,name in enumerate(c.LABELS)]
    c.write_csv('precision_blocks.csv', ['Block','Policy',*metrics], rows)
    checks = [(name, vals[:,j]) for j,name in enumerate(c.LABELS)]
    checks.append(('Score-First', vals[:,0]-vals[:,1]))
    checks.extend((c.LABELS[j]+'-Trend', vals[:,j]-vals[:,2]) for j in (0,1,3,4,5))
    summary = [[name,metric,*interval(col)] for name,est in checks
               for metric,col in zip(metrics,est.T)]
    score,first,trend = vals[:,:3,metrics.index('Mean_delay')].T
    summary.append(['Score-First','Recovered_percent',*fieller(score-first,score-trend)])
    summary.append(['First-Trend','Relative_percent',*fieller(first-trend,first)])
    c.write_csv('precision_summary.csv', ['Comparison','Metric','Mean','Low95','High95'],summary)
    for name,key,m,lo,hi in summary:
        if key in ['ATS0','Rate','Mean_delay','Mean_assays','Recovered_percent','Relative_percent']:
            print(name,key,f'{m:.7f} [{lo:.7f}, {hi:.7f}]')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--workers', type=int, default=1)
    args = parser.parse_args()
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        limits = limits_from_grid(list(pool.map(calibration_chunk, range(CHUNKS))))
        summaries = list(pool.map(evaluate, [(b,limits) for b in range(BLOCKS)]))
    summarize(np.array(summaries))
