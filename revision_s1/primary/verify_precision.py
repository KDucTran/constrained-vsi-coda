"""Reconstruct the alarm limits and the paired summaries from the CSV files."""
import json
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import t

root = Path(__file__).resolve().parent
grid = pd.read_csv(root/'precision_grid.csv')
assert len(grid)==60 and len(grid.Chunk.unique())==12
np.testing.assert_allclose(grid.Average_ATS0,grid[['Score_ATS0','First_ATS0','Trend_ATS0']].mean(axis=1))
mean = grid.groupby('Limit').mean()
params = json.loads((root/'precision_limits.json').read_text())
for name,limit in params.items():
    values = mean['Fixed_ATS0' if name=='Fixed' else 'Average_ATS0']
    assert np.all(np.diff(values)>0)
    assert values.min()<370.4<values.max()
    np.testing.assert_allclose(limit,np.interp(370.4,values,mean.index),rtol=0.,atol=1.e-10)
blocks = pd.read_csv(root/'precision_blocks.csv')
assert len(blocks)==60 and blocks.groupby('Block').Policy.nunique().eq(6).all()
np.testing.assert_allclose(blocks.N0/blocks.ATS0,blocks.Rate)
np.testing.assert_allclose(blocks[['p8','p4','p2','p1']]@[8,4,2,1],1/blocks.Rate)
faults = ['Mean','Sparse','Dispersion','Mixture','Drift']
np.testing.assert_allclose(blocks[faults].mean(axis=1),blocks.Mean_delay)
np.testing.assert_allclose(blocks[['n_'+key for key in faults]].mean(axis=1),blocks.Mean_assays)
adaptive = blocks[blocks.Policy!='Fixed']
for metric in ['N0',*['n_'+key for key in faults[:4]]]:
    assert adaptive.groupby('Block')[metric].nunique().eq(1).all()
summary = pd.read_csv(root/'precision_summary.csv')
assert len(summary)==12*(len(blocks.columns)-2)+2
for r in summary.itertuples():
    if r.Metric.endswith('_percent'):
        y = blocks.pivot(index='Block',columns='Policy',values='Mean_delay')
        if r.Metric=='Recovered_percent':
            a,b = y.Score-y.First,y.Score-y.Trend
        else:
            assert r.Metric=='Relative_percent'
            a,b = y.First-y.Trend,y.First
        np.testing.assert_allclose(100*a.mean()/b.mean(),r.Mean)
        for endpoint in (r.Low95,r.High95):
            z = a-b*endpoint/100
            np.testing.assert_allclose(abs(z.mean())/z.sem(),t.ppf(.975,9))
    else:
        vals = blocks.pivot(index='Block', columns='Policy', values=r.Metric)
        methods = r.Comparison.split('-')
        col = vals[methods[0]] if len(methods)==1 else vals[methods[0]]-vals[methods[1]]
        bounds = col.mean()+t.ppf(.975,9)*col.sem()*np.array([0,-1,1])
        np.testing.assert_allclose(bounds,[r.Mean,r.Low95,r.High95],atol=1.e-9,rtol=0.)
print('Alarm limits, rate identities, assay counts, paired intervals and percentages verified.')
