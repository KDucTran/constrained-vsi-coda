"""Recompute the state, workload and interval-set comparisons from locked rules."""
import argparse
import numpy as np
import pandas as pd
from replay_locked import summary, REF
from src.core import (PolicySpec, DET_MEWMA3, TRAIN_FAULTS, simulate_online,
                      calibrate_on_tape, OUT_DIR, _LIB_TAPE)
if _LIB_TAPE is None:
    raise SystemExit("Install gcc or clang to rerun the calibration steps.")
from src.extra_designs import (TAPE_M3, u2_sc, u1_sc, u2_tr, u1_tr, w_tr,
     match_rho_and_cal, state_designs, eval_hotelling_augmented_scheduler)

base=np.array([summary.iloc[0][f"ATS1_{f}"] for f in TRAIN_FAULTS])

def evaluate(p,d,L,n0,n1,hot=None):
    def one(case,n,seed):
        if hot is not None:
            return eval_hotelling_augmented_scheduler(hot,L,case,n,seed)
        return simulate_online(p,d,case,L,n,seed)[:2]
    t,a=one("normal",n0,101)
    pairs=[one(f,n1,101+1000*j) for j,f in enumerate(TRAIN_FAULTS,1)]
    delay=np.array([tt.mean() for tt,_ in pairs])
    return t.mean(),a.mean()/t.mean(),delay,np.mean([aa.mean() for _,aa in pairs])

def state():
    variants,cut=state_designs()
    for name,p,d,L in variants:
        n0,n1,hot=(25000,10000,cut) if p is None else (30000,12000,None)
        t,r,v,_=evaluate(p,d,L,n0,n1,hot)
        yield dict(Variant=name,L=L,ATS0=t,rho0=r,
                   **{f"ATS1_{f}":x for f,x in zip(TRAIN_FAULTS,v)},
                   Mean_ATS1=v.mean(),Rel_Delay_Index=np.mean(v/base))

def designs():
    for b in [.180,.220,.250,.320,.400,.465]:
        for label,gaps,weight,mode in [
            ("Constrained score-only VSI",(u2_sc,u1_sc),0.,"score_only"),
            ("Constrained trend-aware VSI",(u2_tr,u1_tr),w_tr,"time_norm")]:
            p,L=match_rho_and_cal(*gaps,weight,mode,target_rho=b)
            yield label,b,p,L
    for wait in [6.,5.,4.,3.,2.]:
        p=PolicySpec(.2,.4,.7,0.,mode="fixed",fixed_h=wait)
        L=calibrate_on_tape(TAPE_M3,p,lo=11.5,hi=19.,tol=.06,max_iter=18)[0]
        yield "Fixed-interval MEWMA",1/wait,p,L

def budget():
    for label,b,p,L in designs():
        t,r,v,n=evaluate(p,DET_MEWMA3,L,25000,8000)
        yield dict(Family=label,Target_rho0=b,Realized_rho0=r,ATS0=t,
                   Mean_ATS1=v.mean(),Mean_N1=n,Rel_Delay_Index=np.mean(v/base))

def actions():
    for waits in [(8.,4.,2.,1.),(6.,4.,2.,1.),(6.,3.,1.)]:
        for label,w,mode in [("Score-only",0.,"score_only"),("Trend-aware",w_tr,"time_norm")]:
            p,L=match_rho_and_cal(.16,.18,w,mode,intervals=waits)
            t,r,v,_=evaluate(p,DET_MEWMA3,L,20000,6000)
            yield dict(ActionSet="{"+", ".join(str(int(x)) for x in waits)+"}",
                       Family=label,ATS0=t,rho0=r,ZeroState_Mean_ATS1=v.mean())

if __name__=="__main__":
    jobs={"state":(state,"study3_state_ablation.csv"),
          "budget":(budget,"study4_pareto_frontier.csv"),
          "actions":(actions,"study5_action_set_sensitivity.csv")}
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--part",choices=jobs)
    requested=ap.parse_args().part
    for name,(fn,file) in jobs.items():
        if requested and name!=requested:
            continue
        result=pd.DataFrame(fn())
        result.to_csv(OUT_DIR/file,index=False)
        archived=pd.read_csv(REF/file)[result.columns]
        cols=result.select_dtypes(include="number").columns
        deviations=(result[cols]-archived[cols]).abs().max(axis=1)
        print(name,"rows differing from original archive (one-based):",list(deviations[deviations>1.e-10].index+1))
        pd.testing.assert_frame_equal(result,pd.read_csv(REF.parent.parent/"checks"/file),atol=1.e-10,rtol=0.)
        print(name,"matches the revision.")
