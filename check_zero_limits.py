"""Repeat the rounded-zero recalibration with an explicit bracket."""
from replay_robustness import archive, cases, controls, summary, simulate_online
import pandas as pd

def verify_limit(i):
    row=archive.iloc[i]
    p,d,_=controls(summary.iloc[[0,9,11][i%3]])
    kwargs=cases[i//3]
    lo,hi=12.,20.
    for _ in range(10):
        x=(lo+hi)/2
        y,_,_=simulate_online(p,d,"normal",x,3500,6602,**kwargs)
        if y.mean()<370.4:
            lo=x
        else:
            hi=x
    return dict(case=row.Condition,method=row.Method,limit=x,reference_limit=row.Recalibrated_L,error=abs(x-row.Recalibrated_L))

if __name__=="__main__":
    df=pd.DataFrame([verify_limit(i) for i in range(24,30)])
    print(df.to_string(index=False))
    df.to_csv("zero_limits.csv",index=False)
    assert df.error.max()<1.e-10
