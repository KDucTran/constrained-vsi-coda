"""Generate ten finite Phase I samples, recalibrate all three limits and replay."""
import numpy as np
import pandas as pd
from replay_locked import summary, REF, controls, simulate_online, TRAIN_FAULTS
from src.core import fit_phase1, build_inv_covs, build_score_tape, calibrate_on_tape, MultiScaleDetector, MEWMA_LAMBDAS

def experiment(b):
    ref=fit_phase1(seed=3100+b, n_obs=500)
    detector=MultiScaleDetector("MEWMA",MEWMA_LAMBDAS, build_inv_covs(ref.cov,MEWMA_LAMBDAS),ref)
    tape=build_score_tape(detector,"normal",n_traj=5000,t_max=1100,seed=4100+b)
    group=[]
    for i in [0,9,11]:
        row=summary.iloc[i]
        p,_,_=controls(row)
        L=calibrate_on_tape(tape,p,lo=12.5,hi=19.5,tol=.10,max_iter=15)[0]
        t,n,_=simulate_online(p,detector,"normal",L,6000,5100+b)
        faults=[simulate_online(p,detector,f,L,2500,5200+10*b+j)[0].mean() for j,f in enumerate(TRAIN_FAULTS)]
        group.append(dict(Replicate=b,Method=row.Method,L_b=L,Realized_ATS0=t.mean(),Realized_rho0=n.mean()/t.mean(),Mean_ATS1=np.mean(faults)))
    print("Completed replicate",b,flush=True)
    return group
if __name__=="__main__":
    df=pd.DataFrame([row for b in range(10) for row in experiment(b)])
    df.to_csv("finite_phase1.csv",index=False)
    print(df.groupby("Method")[["Realized_ATS0","Realized_rho0","Mean_ATS1"]].agg(["mean","std"]).to_string())
    pd.testing.assert_frame_equal(df,pd.read_csv(REF/"study2_finite_phase1_bootstrap.csv"),atol=1.e-10,rtol=0.)
