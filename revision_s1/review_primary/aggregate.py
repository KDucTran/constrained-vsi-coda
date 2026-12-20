"""Recompute grouped estimates and paired uncertainty from a block file."""
import csv
from pathlib import Path
import numpy as np
from scipy.stats import t

PAIRS = [('fixed4','score_only')]+[(a,'rate') for a in
        ('score_only','two_interval','rate_off','gradient','grid','fixed4')]+[('kernel_fixed','kernel_rate')]

def write(path,rows):
    with path.open('w',newline='',encoding='utf-8') as stream:
        writer = csv.DictWriter(stream,fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)

def summarize(folder):
    with (folder/'blocks.csv').open(encoding='utf-8') as stream:
        rows = list(csv.DictReader(stream))
    data = {}
    for row in rows:
        rec = data.setdefault(row['method'],{})
        for key,x in row.items():
            if key!='method':
                rec.setdefault(key,[]).append(float(x))
    n = len(data['fixed4']['seed'])
    for item in data.values():
        np.testing.assert_array_equal(item['seed'],101*np.arange(1,n+1))
        for key,x in item.items():
            item[key] = np.asarray(x)
    def interval(x):
        if n<2:
            return ['','']
        gap = t.ppf(.975,n-1)*x.std(ddof=1)/np.sqrt(n)
        return x.mean()-gap,x.mean()+gap
    summary = []
    for name,item in data.items():
        rec = dict(method=name)
        for key,arr in item.items():
            if key in ['block','seed','max_steps']:
                continue
            rec[key] = arr.mean()
            if key in ['ATS0','delay','rho0','adjusted']:
                rec[key+'_lower95'],rec[key+'_upper95'] = interval(arr)
        rec['relative'] = np.mean([x.mean()/data['fixed4'][key].mean()
                                   for key,x in item.items() if key.startswith('delay_')])
        rec['max_steps'] = int(item['max_steps'].max())
        summary.append(rec)
    contrasts = []
    for a,b in PAIRS:
        rec = dict(baseline=a,subtract=b)
        for key in ['delay','adjusted']:
            diff = data[a][key]-data[b][key]
            rec[key] = diff.mean()
            rec[key+'_lower95'],rec[key+'_upper95'] = interval(diff)
            rec[key+'_percent'] = 100*diff.mean()/data[a][key].mean()
        contrasts.append(rec)
    write(folder/'summary.csv',summary)
    write(folder/'contrasts.csv',contrasts)

if __name__=='__main__':
    import sys
    summarize(Path(sys.argv[1]) if len(sys.argv)>1 else Path(__file__).resolve().parent/'results')
