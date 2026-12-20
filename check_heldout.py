"""Reproduce the six shift magnitudes and three held-out fault types."""
import numpy as np
import pandas as pd
from replay_locked import summary, REF, controls, simulate_online
from src.core import HELDOUT_FAULTS

def experiment(i):
    row=summary.iloc[i]
    p,d,L=controls(row)
    result=dict(Method=row.Method)
    for delta in [.25,.5,.75,1.,1.5,2.]:
        t,_,_=simulate_online(p,d,"oc_shift",L,6000,7700+int(100*delta),delta_shift=delta)
        result[f"delta_{delta:.2f}"]=t.mean()
    for j,fault in enumerate(HELDOUT_FAULTS):
        t,_,_=simulate_online(p,d,fault,L,6000,7900+j)
        result[f"heldout_{fault}"]=t.mean()
    result["Heldout_Mean"]=np.mean([result[f"heldout_{f}"] for f in HELDOUT_FAULTS])
    print("Completed",row.Method,flush=True)
    return result

if __name__=="__main__":
    df=pd.DataFrame([experiment(i) for i in [0,2,4,6,9,11]])
    df.to_csv("heldout.csv",index=False)
    print(df.to_string())
    pd.testing.assert_frame_equal(df,pd.read_csv(REF/"study5_oc_and_heldout.csv"),atol=1.e-10,rtol=0.)
