"""Reproduce the two components of the delay difference after a finite warm-up."""
from pathlib import Path
import pandas as pd
from scipy.stats import t
root = Path(__file__).resolve().parent
data = pd.read_csv(root / 'onset_blocks.csv')
def contrast(name):
    table = data.pivot(index='block', columns='method', values=name)
    return table['score_only'] - table['trend']
before = contrast('residual')
total = contrast('delay')
for name, x in [('Residual wait', before), ('After first assay', total-before), ('Total', total)]:
    error = t.ppf(.975, len(x)-1) * x.sem()
    print(name, x.mean(), x.mean()-error, x.mean()+error)
print('Residual share (%)',100 * before.mean()/total.mean())
