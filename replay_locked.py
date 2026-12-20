"""Replay archived primary evaluation blocks from fixed limits and policy coefficients.

Run from repository root with Python 3 and the project requirements installed.
The default uses the first two blocks and all policies with coefficients in the
public CSV. Add --blocks 10 to run every block, and --weights to include the
two policies in locked_weights.json. No selection, search, or recalibration.
"""
from pathlib import Path
import argparse, csv, json
from concurrent.futures import ProcessPoolExecutor
import numpy as np
import pandas as pd
from src.core import PolicySpec, DET_HOT, DET_MEWMA3, DET_SVDD, simulate_online, EVAL_SEEDS, TRAIN_FAULTS

HOME = Path(__file__).resolve().parent
REF = HOME / "results" / "reference_paper_outputs"
summary = pd.read_csv(REF / "study2_primary_summary.csv", float_precision="round_trip")
seeds = pd.read_csv(REF / "study2_primary_per_seed.csv", float_precision="round_trip").set_index(["Method","seed"])

def controls(r):
    name = r["Method"]
    det = DET_HOT if "Hotelling" in name else (DET_SVDD if "SVDD" in name else DET_MEWMA3)
    if "(h=" in name:
        pol = PolicySpec(0,0,0,0,mode="fixed",fixed_h=2.0 if "(h=2)" in name else 4.0)
    elif name.startswith("Two-interval"):
        pol = PolicySpec(r["c4"],.99,.999,0,mode="two_int")
    elif name.startswith("Discretized") or "REINFORCE" in name:
        extras=json.loads((HOME / "locked_weights.json").read_text())
        if "REINFORCE" in name:
            pol=PolicySpec(.3,.5,.7,1.,mode="stoch_pg",pg_weights=np.array(extras["pg_weights"]))
        else:
            pol=PolicySpec(.3,.5,.7,1.,mode="mdp",mdp_table=np.array(extras["mdp_table"]))
    else:
        pol = PolicySpec(r["c4"],r["c2"],r["c1"],r["w"],mode="time_norm" if r["w"] else "score_only")
    return pol,det,r["L"]

def replay(job):
    idx,sd = job
    r = summary.iloc[idx]
    pol,det,L = controls(r)
    ref = seeds.loc[(r.Method,sd)]
    rows=[]
    for j,fault in enumerate(["normal",*TRAIN_FAULTS]):
        n = (12000 if det is DET_SVDD else 15000) if j==0 else (4000 if det is DET_SVDD else 5000)
        t,a,_ = simulate_online(pol,det,fault,L,n,sd+10000*j)
        tau = ref["ATS0" if j==0 else f"ATS1_{fault}"]
        assays = ref["N0" if j==0 else f"N1_{fault}"]
        rows.append(dict(method=r.Method,block=sd,case=fault,paths=n,ATS=t.mean(),ref_ATS=tau,
            N=a.mean(),ref_N=assays,absolute_error=max(abs(t.mean()-tau),abs(a.mean()-assays)),
            hit_limit=int(np.sum(a>=8000))))
    print(f"{sd} {r.Method} max absolute error {max(q['absolute_error'] for q in rows):.6g}", flush=True)
    return rows

if __name__ == "__main__":
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--blocks",type=int,choices=range(1,11),default=2)
    ap.add_argument("--workers",type=int,default=2)
    ap.add_argument("--weights",action="store_true")
    ap.add_argument("--output",default="replay.csv")
    args=ap.parse_args()
    jobs = [(i, s) for s in EVAL_SEEDS[:args.blocks] for i,r in summary.iterrows()
            if args.weights or not ("Discretized" in r.Method or "REINFORCE" in r.Method)]
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        out=[row for block in pool.map(replay,jobs) for row in block]
    df=pd.DataFrame(out)
    df.to_csv(args.output,index=False)
    print(f"{int(df.paths.sum())} paths, {len(df)} checks of delay and counts, {df.hit_limit.sum()} hit the observation cap.")
    if df.absolute_error.max()>1e-10: raise SystemExit("Some archived values did not reproduce. Inspect output.")
