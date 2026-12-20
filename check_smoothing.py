"""Refit the interval-dependent smoothing rule using only stable observations.

Estimate a local plane for stable time and workload jointly. No fault outcomes
enter the two fitting steps. The test seed is disjoint from both fitting seeds.
"""
import numpy as np
import pandas as pd
from replay_locked import summary, controls
from src.core import DET_CT_MEWMA, PolicySpec, simulate_online, TRAIN_FAULTS

trend = controls(summary.iloc[11])[0]
def policy(c):
    return PolicySpec(c,c+(trend.c2-trend.c4),c+(trend.c1-trend.c4),trend.w,mode="time_norm")

def fit_step(x,step,n,seed):
    stencil=np.array([[-1,-1],[-1,1],[1,-1],[1,1],[0,0]],dtype=float)
    residuals=[]
    for L,c in x+stencil*step:
        t,a,_=simulate_online(policy(c),DET_CT_MEWMA,"normal",L,n,seed)
        residuals.append([t.mean()-370.4,a.mean()/t.mean()-.250])
        print("Trial",seed,L,c,t.mean(),a.mean()/t.mean(),flush=True)
    coef=np.linalg.lstsq(np.c_[np.ones(len(stencil)),stencil],residuals,rcond=None)[0]
    change=np.linalg.solve(coef[1:].T,-coef[0])
    y=x+step*np.clip(change,-1.5,1.5)
    print("New stable fit",y,flush=True)
    return y

if __name__=="__main__":
    x=fit_step(np.array([16.80,.520]),np.array([.15,.016]),12000,6203)
    L,c=fit_step(x,np.array([.07,.008]),24000,6204)
    p=policy(c)
    t,a,_=simulate_online(p,DET_CT_MEWMA,"normal",L,50000,6261)
    vals=[simulate_online(p,DET_CT_MEWMA,f,L,12000,6262+j)[0].mean() for j,f in enumerate(TRAIN_FAULTS)]
    fixed=np.array([summary.iloc[0][f"ATS1_{f}"] for f in TRAIN_FAULTS])
    r=dict(L=L,c4=c,c2=p.c2,c1=p.c1,w=p.w,ATS0=t.mean(),rho0=a.mean()/t.mean(),
           **{f"ATS1_{f}":v for f,v in zip(TRAIN_FAULTS,vals)},
           Mean_ATS1=np.mean(vals),Rel_Delay_Index=np.mean(vals/fixed))
    print(r)
    pd.DataFrame([r]).to_csv("smoothing_refit.csv",index=False)
