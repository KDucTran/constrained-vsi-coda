"""Fieller confidence limits from paired blocks. Each ratio uses block means."""
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import t
here = Path(__file__).resolve().parent
def read(name, block, key, metric):
    return pd.read_csv(here/name).pivot(index=block,columns=key,values=metric)
def report(label,x,y):
    # Invert the two-sided paired t-test for a zero mean of x - r*y.
    n=len(x)
    vx,cov,_,vy=(np.cov(x,y)*t.ppf(.975,n-1)**2/n).ravel()
    x,y=x.mean(),y.mean()
    aa=y*y-vy
    bb=-2*(x*y-cov)
    cc=x*x-vx
    assert aa>0 and bb*bb>=4*aa*cc
    bounds=np.sort(np.roots([aa,bb,cc]))
    print(label,100*x/y,100*bounds[0],100*bounds[1])
a=read('primary/precision_blocks.csv','Block','Policy','Mean_delay')
report('Share recovered at startup (%)',a.Score-a.First,a.Score-a.Trend)
report('Change against startup control (%)',a.First-a.Trend,a.First)
b=read('onset/onset_blocks.csv','block','method','delay')
report('Change with random onset (%)',b.score_only-b.trend,b.score_only)
