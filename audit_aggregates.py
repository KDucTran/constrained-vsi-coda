"""Recompute the aggregate statistics, block confidence intervals, and contrasts.
The 16 x 8 grid is an occupancy heuristic. Path pairing is by seed block.
"""
from pathlib import Path
import numpy as np
import pandas as pd

HOME=Path(__file__).resolve().parent
REF=HOME/"results"/"reference_paper_outputs"
f=pd.read_csv(REF/"study2_primary_per_seed.csv",float_precision="round_trip")
g=pd.read_csv(REF/"study2_primary_summary.csv",float_precision="round_trip")
c=pd.read_csv(REF/"study2_paired_contrasts.csv",float_precision="round_trip")
T=2.262 # t(9), rounded as in public archive
faults=["mean","sparse","variance","local_mix","gradual"]
def compare(x,y):
    np.testing.assert_allclose(x,y,atol=1e-10,rtol=0.)
def stats(x):
    return [x.mean(), x.mean()-T*x.sem(),x.mean()+T*x.sem()]
assert len(f)==120 and f.groupby("Method").seed.nunique().eq(10).all()
A=["ATS1_"+s for s in faults]
N=["N1_"+s for s in faults]
compare(f[A].mean(axis=1),f.Mean_ATS1)
compare(f[N].mean(axis=1),f.Mean_N1)
compare(f.N0/f.ATS0,f.rho0)
compare(f.Mean_N1/f.Mean_ATS1,f.rho1)
f["adj"]=f.Mean_ATS1-f.kappa*(f.ATS0-370.4)
fixed=f[f.Method==g.Method.iloc[0]][A].mean()
new=[]
for i,row in g.iterrows():
    b=f[f.Method==row.Method]
    a0=stats(b.ATS0)
    compare(a0,[row.ATS0,row.ATS0_CI_lo,row.ATS0_CI_hi])
    compare(b[A].mean().to_numpy(),row[A].astype(float).to_numpy())
    compare([b.rho0.mean(),b.N0.mean(),b.rho1.mean(),b.Mean_N1.mean()],
            [row.rho0,row.N0,row.rho1,row.Mean_N1])
    compare([b.Mean_ATS1.mean(),b.Mean_ATS1.sem(),(b[A].mean()/fixed).mean(),b.adj.mean()],
            [row.Mean_ATS1,row.Mean_ATS1_SE,row.Rel_Delay_Index,row.Adj_Mean_ATS1])
    shares=row[["P_h8","P_h4","P_h2","P_h1"]].to_numpy(dtype=float)
    compare(shares.sum(),1.0)
    assert abs(1/(shares@np.array([8.,4.,2.,1.]))-b.rho0.mean())<1.e-5
    new.append([row.Method,*stats(b.rho0),*a0,*stats(b.Mean_ATS1),*stats(b.adj)])
new=pd.DataFrame(new,columns=["Method"]+[lab+suffix for lab in ["rho0","ATS0","Mean_ATS1","Adjusted_Mean_ATS1"] for suffix in ["","_lo","_hi"]])
new.to_csv("summary_check.csv",index=False)
for idx,(i,j) in enumerate([(0,9),(9,11),(10,11),(4,11),(7,11),(8,11),(0,11),(5,6)]):
    a=f[f.Method==g.Method.iloc[i]].set_index("seed")
    b=f[f.Method==g.Method.iloc[j]].set_index("seed")
    for item,label in [("Mean_ATS1","Raw"),("adj","CalAdj")]:
        d=a[item]-b[item]
        compare([*stats(d),100*d.mean()/a[item].mean()],
                [c.loc[idx,label+k] for k in ["_Diff","_CI_lo","_CI_hi","_Pct"]])
print("Checked all 12 aggregate rows and all 8 paired contrasts, both raw and adjusted.")
s=pd.read_csv(REF/"study1_solver_10seeds.csv")
s["feasible"]=(s.RelObj<1.01)
valid=s[s.feasible].groupby(["Solver","Family","Budget"]).RelObj.agg(["size","mean","std","min","max"])
valid.to_csv("solver_feasible.csv")
print("REINFORCE checkpoints excluding unavailable scores (sentinel 1.01):")
print(valid.loc["Episodic REINFORCE"].to_string())
