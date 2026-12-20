"""Audit Study 6 using archived thresholds, without re-running noisy threshold selection."""
from pathlib import Path
import numpy as np
import pandas as pd
from concurrent.futures import ProcessPoolExecutor
from replay_locked import summary, REF, controls, simulate_online, TRAIN_FAULTS
cases = [
    dict(), dict(ar_phi=.3), dict(ar_phi=.6), dict(ar_phi=.6,ar_prewhiten=True),
    dict(meas_noise_ratio=.25), dict(meas_noise_ratio=.50),
    dict(miss_prob=.10),dict(miss_prob=.20),
    dict(zero_dl=.065,zero_method="mult"),dict(zero_dl=.065,zero_method="add"),
]
archive = pd.read_csv(REF/'study6_robustness.csv',float_precision="round_trip")
def trial(i):
    row=archive.iloc[i]
    p,d,l=controls(summary.iloc[[0,9,11][i%3]])
    kwargs=cases[i//3]
    x,_,_=simulate_online(p,d,"normal",l,6000,6601,**kwargs)
    y,n,_=simulate_online(p,d,"normal",row.Recalibrated_L,8000,6603,**kwargs)
    z=[simulate_online(p,d,f,row.Recalibrated_L,4000,6700+j,**kwargs)[0].mean() for j,f in enumerate(TRAIN_FAULTS,1)]
    out=dict(condition=row.Condition.replace(" (fallback h=2)",""),method=row.Method,original_ats0=x.mean(),recalibrated_L=row.Recalibrated_L,recalibrated_ats0=y.mean(),recalibrated_rho0=n.mean()/y.mean(),recalibrated_mean_ats1=np.mean(z))
    out['max_error']=max(abs(x.mean()-row.Unadjusted_ATS0), abs(y.mean()-row.Recalibrated_ATS0), abs(n.mean()/y.mean()-row.Recalibrated_rho0), abs(np.mean(z)-row.Recalibrated_Mean_ATS1))
    print(i, list(out.values()), flush=True)
    return out
if __name__=="__main__":
    with ProcessPoolExecutor(max_workers=2) as pool:
        out=list(pool.map(trial,[*range(24,30),*range(24)]))
    df=pd.DataFrame(out[6:]+out[:6]); df.to_csv("replayed_robustness.csv",index=False)
    if df.max_error.max()>1e-10: raise SystemExit("Some archive rows did not reproduce. Inspect output.")
