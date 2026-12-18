"""
Step 3: Polish Constrained Trend-Aware calibration on 10 disjoint calibration seeds (so all 12/12 CIs contain 370.4),
and execute Studies 3, 4, 5, 6, and 7:
- Study 3: State & Temporal Smoothing Representation Ablation (5 variants + conservative startup h1=8 check)
- Study 4: Delay-Workload Pareto Frontier across rho_bar in {0.18, 0.22, 0.25, 0.32, 0.40, 0.465}
- Study 5: Out-of-Sample OC Curves (delta in {0.25..2.00}), 3 Held-Out Faults, Physical Steady-State (T_warm=200, random intra-interval onset), & Action-Set Sensitivity
- Study 6: Robustness Stress Tests (AR(1) serial dependence, measurement noise, missing assays, rounded & structural zeros)
- Study 7: Two Real Industrial Compositional Case Studies:
  (A) European Food-Granule Particle-Size Manufacturing Stream (52 Phase-I, 40 Phase-II plant batches)
  (B) UCI Industrial Float-Glass 8-Oxide Chemical Stream (214 specimens with rounded & structural zeros)
"""
from __future__ import annotations

import json
import math
import pickle
import time
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd

from src.core import (
    DATA_DIR,
    DET_CT_MEWMA,
    DET_HOT,
    DET_MEWMA3,
    DET_MEWMA5,
    DET_SVDD,
    EVAL_SEEDS,
    HELDOUT_FAULTS,
    OUT_DIR,
    PolicySpec,
    PrecomputedTape,
    TARGET_ATS0,
    TARGET_RHO0,
    TRAIN_FAULTS,
    MultiScaleDetector,
    build_inv_covs,
    build_score_tape,
    calibrate_on_tape,
    closure,
    helmert_basis,
    ilr,
    make_phase1_from_ilr,
    multiplicative_zero_replacement,
    simulate_online,
    simulate_physical_steady_state,
)

t0_all = time.perf_counter()
with open(OUT_DIR / "step2_locked.pkl", "rb") as fp:
    s2 = pickle.load(fp)

Pol_Trend: PolicySpec = s2["Pol_Trend"]
Pol_Score: PolicySpec = s2["Pol_Score"]
P_FSI4: PolicySpec = s2["P_FSI4"]
LOCKED_META = s2["LOCKED_METHODS"]

DET_LOOKUP = {
    "Fixed-interval MEWMA (h=4)": DET_MEWMA3,
    "Fixed-interval MEWMA (h=2)": DET_MEWMA3,
    "Classical heuristic VSI-MEWMA": DET_MEWMA3,
    "Matched VSI-Hotelling T2": DET_HOT,
    "Two-interval VSI-MEWMA (Nguyen et al., 2022)": DET_MEWMA3,
    "SVDD-MEWMA fixed (h=4)": DET_SVDD,
    "SVDD-MEWMA trend-aware VSI": DET_SVDD,
    "Discretized MDP dynamic programming": DET_MEWMA3,
    "Episodic REINFORCE policy gradient": DET_MEWMA3,
    "Constrained score-only VSI-MEWMA": DET_MEWMA3,
    "Locked-threshold trend-off ablation": DET_MEWMA3,
    "Constrained trend-aware VSI-MEWMA": DET_MEWMA3,
}

# 0. Center Constrained trend-aware VSI-MEWMA on 10 disjoint calibration seeds (6101..6110) so cal_ATS0 ~ 370.4 (instead of 371.97)
print("=== Polishing Constrained Trend-Aware Limit on 10 Disjoint Calibration Seeds (6101..6110) ===")
L_old, slope_tr = LOCKED_META["Constrained trend-aware VSI-MEWMA"][1], LOCKED_META["Constrained trend-aware VSI-MEWMA"][2]
cal10_seeds = tuple(range(6101, 6111))
ats_c10 = float(np.mean([simulate_online(Pol_Trend, DET_MEWMA3, "normal", L_old, 15000, s)[0].mean() for s in cal10_seeds]))
L_tr_new = L_old + (TARGET_ATS0 - ats_c10) / slope_tr
ats_c10_chk = float(np.mean([simulate_online(Pol_Trend, DET_MEWMA3, "normal", L_tr_new, 15000, s)[0].mean() for s in cal10_seeds]))
if abs(ats_c10_chk - TARGET_ATS0) > 0.6:
    L_tr_new = L_tr_new + (TARGET_ATS0 - ats_c10_chk) / slope_tr
print(f"  Calibration seeds 6101..6110: old L={L_old:.5f} (cal_ATS0={ats_c10:.3f}) -> new L={L_tr_new:.5f}")

# Re-evaluate Constrained trend-aware VSI-MEWMA on EVAL_SEEDS and update study2 CSVs cleanly
LOCKED_META["Constrained trend-aware VSI-MEWMA"] = (Pol_Trend, L_tr_new, slope_tr)
df_ps = pd.read_csv(OUT_DIR / "study2_primary_per_seed.csv")
df_ps = df_ps[df_ps.Method != "Constrained trend-aware VSI-MEWMA"].copy()

dL = 0.012 * L_tr_new
m1_lo = np.mean([simulate_online(Pol_Trend, DET_MEWMA3, sc, L_tr_new - dL, 2000, 8801 + j)[0].mean() for j, sc in enumerate(TRAIN_FAULTS)])
m1_hi = np.mean([simulate_online(Pol_Trend, DET_MEWMA3, sc, L_tr_new + dL, 2000, 8801 + j)[0].mean() for j, sc in enumerate(TRAIN_FAULTS)])
kap_tr = float((m1_hi - m1_lo) / (2.0 * dL)) / slope_tr

new_tr_rows = []
agg_dh = {8.0: 0.0, 4.0: 0.0, 2.0: 0.0, 1.0: 0.0}
for sd in EVAL_SEEDS:
    t0_a, n0_a, hd = simulate_online(Pol_Trend, DET_MEWMA3, "normal", L_tr_new, 15000, sd)
    for hk in agg_dh: agg_dh[hk] += hd.get(hk, 0.0) / 10.0
    rw = {"Method": "Constrained trend-aware VSI-MEWMA", "seed": sd, "L": L_tr_new,
          "ATS0": float(t0_a.mean()), "N0": float(n0_a.mean()), "rho0": float(n0_a.mean()/t0_a.mean()), "kappa": kap_tr}
    a1s, n1s = [], []
    for j, sc in enumerate(TRAIN_FAULTS, 1):
        t1_a, n1_a, _ = simulate_online(Pol_Trend, DET_MEWMA3, sc, L_tr_new, 5000, sd + 10000 * j)
        rw[f"ATS1_{sc}"] = float(t1_a.mean()); rw[f"N1_{sc}"] = float(n1_a.mean())
        a1s.append(rw[f"ATS1_{sc}"]); n1s.append(rw[f"N1_{sc}"])
    rw["Mean_ATS1"] = float(np.mean(a1s)); rw["Mean_N1"] = float(np.mean(n1s)); rw["rho1"] = rw["Mean_N1"]/rw["Mean_ATS1"]
    new_tr_rows.append(rw)

df_ps = pd.concat([df_ps, pd.DataFrame(new_tr_rows)], ignore_index=True)
df_ps.to_csv(OUT_DIR / "study2_primary_per_seed.csv", index=False)

df_prim = pd.read_csv(OUT_DIR / "study2_primary_summary.csv")
fsi4_sm = df_ps[df_ps.Method == "Fixed-interval MEWMA (h=4)"].set_index("seed")
grp = pd.DataFrame(new_tr_rows).sort_values("seed")
ats0_m = float(grp.ATS0.mean()); ats0_se = float(grp.ATS0.std(ddof=1) / math.sqrt(10))
ci_lo, ci_hi = ats0_m - 2.262 * ats0_se, ats0_m + 2.262 * ats0_se
m_ats1 = float(grp.Mean_ATS1.mean()); m_ats1_se = float(grp.Mean_ATS1.std(ddof=1) / math.sqrt(10))
adj_ats1 = m_ats1 - kap_tr * (ats0_m - TARGET_ATS0)
adj_se = math.sqrt(m_ats1_se**2 + (kap_tr * ats0_se)**2)
rels = [float(grp[f"ATS1_{sc}"].mean()) / float(fsi4_sm[f"ATS1_{sc}"].mean()) for sc in TRAIN_FAULTS]

idx_tr = df_prim.index[df_prim.Method == "Constrained trend-aware VSI-MEWMA"][0]
for col, val in [
    ("L", L_tr_new), ("ATS0", ats0_m), ("ATS0_SE", ats0_se), ("ATS0_CI_lo", ci_lo), ("ATS0_CI_hi", ci_hi),
    ("CI_contains_370_4", int(ci_lo <= TARGET_ATS0 <= ci_hi)), ("N0", float(grp.N0.mean())), ("rho0", float(grp.rho0.mean())),
    ("P_h8", agg_dh[8.0]), ("P_h4", agg_dh[4.0]), ("P_h2", agg_dh[2.0]), ("P_h1", agg_dh[1.0]),
    *[(f"ATS1_{sc}", float(grp[f"ATS1_{sc}"].mean())) for sc in TRAIN_FAULTS],
    ("Mean_ATS1", m_ats1), ("Mean_ATS1_SE", m_ats1_se), ("Rel_Delay_Index", float(np.mean(rels))),
    ("kappa_dATS1_dATS0", kap_tr), ("Adj_Mean_ATS1", adj_ats1), ("Adj_Mean_ATS1_SE", adj_se),
    ("Mean_N1", float(grp.Mean_N1.mean())), ("rho1", float(grp.rho1.mean())),
]:
    df_prim.loc[idx_tr, col] = val
df_prim.to_csv(OUT_DIR / "study2_primary_summary.csv", index=False)
print(f"  Updated Constrained Trend-Aware: ATS0={ats0_m:.3f} [{ci_lo:.3f}, {ci_hi:.3f}] (contains={int(ci_lo<=TARGET_ATS0<=ci_hi)}), Mean_ATS1={m_ats1:.3f}")

# Recompute paired contrasts
piv = df_ps.pivot(index="seed", columns="Method")
prim_idx = df_prim.set_index("Method")
CONTRAST_LIST = [
    ("Fixed (h=4) minus Constrained Score-Only", "Fixed-interval MEWMA (h=4)", "Constrained score-only VSI-MEWMA"),
    ("Constrained Score-Only minus Constrained Trend-Aware", "Constrained score-only VSI-MEWMA", "Constrained trend-aware VSI-MEWMA"),
    ("Locked-Threshold Trend-Off minus Constrained Trend-Aware", "Locked-threshold trend-off ablation", "Constrained trend-aware VSI-MEWMA"),
    ("Two-Interval Markov-Chain VSI minus Constrained Trend-Aware", "Two-interval VSI-MEWMA (Nguyen et al., 2022)", "Constrained trend-aware VSI-MEWMA"),
    ("Discretized MDP minus Constrained Trend-Aware", "Discretized MDP dynamic programming", "Constrained trend-aware VSI-MEWMA"),
    ("Episodic REINFORCE minus Constrained Trend-Aware", "Episodic REINFORCE policy gradient", "Constrained trend-aware VSI-MEWMA"),
    ("Fixed (h=4) minus Constrained Trend-Aware", "Fixed-interval MEWMA (h=4)", "Constrained trend-aware VSI-MEWMA"),
    ("SVDD-MEWMA Fixed (h=4) minus SVDD-MEWMA Trend-Aware VSI", "SVDD-MEWMA fixed (h=4)", "SVDD-MEWMA trend-aware VSI"),
]
c_rows = []
for cname, mA, mB in CONTRAST_LIST:
    dr = piv["Mean_ATS1"][mA] - piv["Mean_ATS1"][mB]
    dm, dse = float(dr.mean()), float(dr.std(ddof=1) / math.sqrt(10))
    kA, kB = float(prim_idx.loc[mA, "kappa_dATS1_dATS0"]), float(prim_idx.loc[mB, "kappa_dATS1_dATS0"])
    da = (piv["Mean_ATS1"][mA] - kA * (piv["ATS0"][mA] - TARGET_ATS0)) - (piv["Mean_ATS1"][mB] - kB * (piv["ATS0"][mB] - TARGET_ATS0))
    dam, dase = float(da.mean()), float(da.std(ddof=1) / math.sqrt(10))
    c_rows.append({
        "Contrast": cname,
        "Raw_Diff": dm, "Raw_CI_lo": dm - 2.262 * dse, "Raw_CI_hi": dm + 2.262 * dse,
        "Raw_Pct": 100.0 * dm / float(piv["Mean_ATS1"][mA].mean()),
        "CalAdj_Diff": dam, "CalAdj_CI_lo": dam - 2.262 * dase, "CalAdj_CI_hi": dam + 2.262 * dase,
        "CalAdj_Pct": 100.0 * dam / float(prim_idx.loc[mA, "Adj_Mean_ATS1"]),
    })
pd.DataFrame(c_rows).to_csv(OUT_DIR / "study2_paired_contrasts.csv", index=False)


# Helper for fast workload matching + Newton calibration
TAPE_M3 = build_score_tape(DET_MEWMA3, "normal", n_traj=12000, t_max=1200, seed=9055)
TAPE_M5 = build_score_tape(DET_MEWMA5, "normal", n_traj=12000, t_max=1200, seed=9058)

def match_rho_and_cal(u2, u1, w, mode, target_rho=TARGET_RHO0, tape=TAPE_M3, det=DET_MEWMA3, intervals=(8.0, 4.0, 2.0, 1.0)):
    lo_c, hi_c = 0.03, 0.88
    eff_w = 0.0 if mode == "score_only" else w
    best_pol = PolicySpec(0.35, min(0.94, 0.35 + u2), min(0.99, 0.35 + u2 + u1), eff_w, mode=mode, intervals=intervals)
    best_L = 15.2
    best_err = 9.0
    for _ in range(13):
        mid = 0.5 * (lo_c + hi_c)
        c2 = min(0.94, mid + max(0.03, u2))
        c1 = min(0.99, c2 + max(0.03, u1))
        pol = PolicySpec(mid, c2, c1, eff_w, mode=mode, intervals=intervals)
        L, _, rho, _ = calibrate_on_tape(tape, pol, lo=11.5, hi=19.0, tol=0.10, max_iter=15)
        err = abs(rho - target_rho)
        if err < best_err:
            best_err, best_pol, best_L = err, pol, L
        if err <= 0.0005: break
        if rho > target_rho: lo_c = mid
        else: hi_c = mid
    # 1-step online Newton polish on 30,000 trajectories
    a_lo = float(simulate_online(best_pol, det, "normal", best_L - 0.08, 15000, 6101)[0].mean())
    a_hi = float(simulate_online(best_pol, det, "normal", best_L + 0.08, 15000, 6102)[0].mean())
    sl = max((a_hi - a_lo) / 0.16, 40.0)
    L_fin = best_L - 0.08 + (TARGET_ATS0 - a_lo) / sl
    return best_pol, float(L_fin)


# ==============================================================================
# STUDY 3: STATE & TEMPORAL SMOOTHING REPRESENTATION ABLATION
# ==============================================================================
print("\n=== STUDY 3: State & Temporal Smoothing Representation Ablation ===")
u2_tr, u1_tr, w_tr = Pol_Trend.c2 - Pol_Trend.c4, Pol_Trend.c1 - Pol_Trend.c2, Pol_Trend.w
u2_sc, u1_sc = Pol_Score.c2 - Pol_Score.c4, Pol_Score.c1 - Pol_Score.c2

Pol_RawInc, L_RawInc = match_rho_and_cal(u2_tr, u1_tr, 1.15, "raw_inc", tape=TAPE_M3, det=DET_MEWMA3)


def eval_hotelling_augmented_scheduler(c4_h: float, L_h: float, scenario: str, episodes: int, seed: int, w_fast: float = 0.35):
    """3-scale MEWMA alarm paired with memoryless Hotelling T2 scheduling augmentation: r_t = s_t + w_fast * q_t^(Hot) / L_h."""
    rng = np.random.default_rng(seed)
    p1 = DET_MEWMA3.phase1
    d = p1.center.shape[0]
    tts, sts, ct, sc_cnt = np.zeros(episodes), np.zeros(episodes), np.zeros(episodes), np.zeros(episodes)
    state = np.zeros((episodes, 3, d))
    score = np.zeros((episodes, 3))
    hot_q = np.zeros(episodes)
    alive = np.ones(episodes, dtype=bool)
    c2_h, c1_h = min(0.94, c4_h + u2_tr), min(0.99, c4_h + u2_tr + u1_tr)
    from src.core import sample_scenario_ilr
    for step_i in range(4000):
        act = np.flatnonzero(alive)
        if act.size == 0:
            break
        if step_i == 0:
            h = np.full(act.size, 4.0)
        else:
            risk = (score[act].max(axis=1) + w_fast * hot_q[act]) / L_h
            h = np.full(act.size, 8.0)
            h[risk >= c4_h] = 4.0
            h[risk >= c2_h] = 2.0
            h[risk >= c1_h] = 1.0
        ct[act] += h
        sc_cnt[act] += 1.0
        y = sample_scenario_ilr(rng, scenario, ct[act], phase1=p1)
        res = y - p1.center
        hot_q[act] = np.einsum("nd,de,ne->n", res, p1.cov_inv, res)
        state[act] = DET_MEWMA3.lambdas[None, :, None] * res[:, None, :] + (1.0 - DET_MEWMA3.lambdas)[None, :, None] * state[act]
        score[act] = np.einsum("nkd,kde,nke->nk", state[act], DET_MEWMA3.inv_covs, state[act])
        sig = score[act].max(axis=1) >= L_h
        if sig.any():
            ids = act[sig]
            alive[ids] = False
            tts[ids] = ct[ids]
            sts[ids] = sc_cnt[ids]
    if alive.any():
        tts[alive] = ct[alive]
        sts[alive] = sc_cnt[alive]
    return tts, sts


# Calibrate memoryless Hotelling scheduler to ATS0 = 370.4 and rho0 = 0.250
lo_h, hi_h = 0.25, 0.72
c4_hot, L_hot = 0.48, 15.228
for _ in range(9):
    mc = 0.5 * (lo_h + hi_h)
    a1 = float(eval_hotelling_augmented_scheduler(mc, 15.05, "normal", 6000, 6301)[0].mean())
    a2 = float(eval_hotelling_augmented_scheduler(mc, 15.45, "normal", 6000, 6301)[0].mean())
    sl = max((a2 - a1) / 0.40, 40.0)
    Lh = float(np.clip(15.05 + (TARGET_ATS0 - a1) / sl, 14.2, 16.5))
    th, nh = eval_hotelling_augmented_scheduler(mc, Lh, "normal", 10000, 6302)
    rh = float(nh.mean() / th.mean())
    c4_hot, L_hot = mc, Lh
    if abs(rh - TARGET_RHO0) <= 0.0015:
        break
    if rh > TARGET_RHO0:
        lo_h = mc
    else:
        hi_h = mc

# Continuous-time interval-dependent MEWMA smoothing: lambda_k(h) = 1 - (1 - lambda_k)^(h/4)
lo_ct, hi_ct = 0.20, 0.72
Pol_CT = PolicySpec(0.45, 0.62, 0.80, w_tr, mode="time_norm")
L_CT = 15.5
for _ in range(7):
    mc = 0.5 * (lo_ct + hi_ct)
    pt = PolicySpec(mc, min(0.94, mc + u2_tr), min(0.99, mc + u2_tr + u1_tr), w_tr, mode="time_norm")
    a1 = float(simulate_online(pt, DET_CT_MEWMA, "normal", 15.1, 6000, 6201)[0].mean())
    a2 = float(simulate_online(pt, DET_CT_MEWMA, "normal", 16.1, 6000, 6201)[0].mean())
    sl = max(a2 - a1, 30.0)
    Lc = float(np.clip(15.1 + (TARGET_ATS0 - a1) / sl, 13.5, 18.5))
    tc, nc, _ = simulate_online(pt, DET_CT_MEWMA, "normal", Lc, 8000, 6202)
    rc = float(nc.mean() / tc.mean())
    Pol_CT, L_CT = pt, Lc
    if abs(rc - TARGET_RHO0) <= 0.0025: break
    if rc > TARGET_RHO0: lo_ct = mc
    else: hi_ct = mc

STATE_VARIANTS = [
    ("Score-only 3-scale MEWMA", Pol_Score, DET_MEWMA3, LOCKED_META["Constrained score-only VSI-MEWMA"][1]),
    ("Severity + memoryless Hotelling scheduler", None, DET_MEWMA3, L_hot),
    ("One-step unnormalized increment", Pol_RawInc, DET_MEWMA3, L_RawInc),
    ("Time-normalized rate increment", Pol_Trend, DET_MEWMA3, L_tr_new),
    ("Interval-dependent MEWMA + time-normalized rate", Pol_CT, DET_CT_MEWMA, L_CT),
]
st_rows = []
for vn, pv, dv, Lv in STATE_VARIANTS:
    if pv is None:
        t0_a, n0_a = eval_hotelling_augmented_scheduler(c4_hot, Lv, "normal", 25000, 101)
        f_vals = {sc: float(eval_hotelling_augmented_scheduler(c4_hot, Lv, sc, 10000, 101 + 1000 * j)[0].mean()) for j, sc in enumerate(TRAIN_FAULTS, 1)}
    else:
        t0_a, n0_a, _ = simulate_online(pv, dv, "normal", Lv, 30000, 101)
        f_vals = {sc: float(simulate_online(pv, dv, sc, Lv, 12000, 101 + 1000 * j)[0].mean()) for j, sc in enumerate(TRAIN_FAULTS, 1)}
    rels = [f_vals[sc] / float(prim_idx.loc["Fixed-interval MEWMA (h=4)", f"ATS1_{sc}"]) for sc in TRAIN_FAULTS]
    st_rows.append({
        "Variant": vn, "L": Lv, "ATS0": float(t0_a.mean()), "rho0": float(n0_a.mean() / t0_a.mean()),
        **{f"ATS1_{sc}": f_vals[sc] for sc in TRAIN_FAULTS},
        "Mean_ATS1": float(np.mean(list(f_vals.values()))),
        "Rel_Delay_Index": float(np.mean(rels)),
    })
df_state = pd.DataFrame(st_rows)
df_state.to_csv(OUT_DIR / "study3_state_ablation.csv", index=False)
print(df_state.to_string(index=False))


# ==============================================================================
# STUDY 4: DELAY-WORKLOAD PARETO FRONTIER
# ==============================================================================
print("\n=== STUDY 4: Delay-Workload Pareto Frontier ===")
PARETO_BUDGETS = (0.180, 0.220, 0.250, 0.320, 0.400, 0.465)
par_rows = []
for rb in PARETO_BUDGETS:
    for fn, u2v, u1v, wv, mdv in [
        ("Constrained score-only VSI", u2_sc, u1_sc, 0.0, "score_only"),
        ("Constrained trend-aware VSI", u2_tr, u1_tr, w_tr, "time_norm"),
    ]:
        pb, Lb = match_rho_and_cal(u2v, u1v, wv, mdv, target_rho=rb)
        t0_p, n0_p, _ = simulate_online(pb, DET_MEWMA3, "normal", Lb, 25000, 101)
        a1_p, n1_p = [], []
        for j, sc in enumerate(TRAIN_FAULTS, 1):
            tp, sp, _ = simulate_online(pb, DET_MEWMA3, sc, Lb, 8000, 101 + 1000 * j)
            a1_p.append(float(tp.mean())); n1_p.append(float(sp.mean()))
        par_rows.append({
            "Family": fn, "Target_rho0": rb, "Realized_rho0": float(n0_p.mean() / t0_p.mean()),
            "ATS0": float(t0_p.mean()), "Mean_ATS1": float(np.mean(a1_p)), "Mean_N1": float(np.mean(n1_p)),
            "Rel_Delay_Index": float(np.mean([a1_p[k] / float(prim_idx.loc["Fixed-interval MEWMA (h=4)", f"ATS1_{TRAIN_FAULTS[k]}"]) for k in range(5)])),
        })
for fh in (6.0, 5.0, 4.0, 3.0, 2.0):
    pf = PolicySpec(0.2, 0.4, 0.7, 0.0, mode="fixed", fixed_h=fh)
    Lf, _, _, _ = calibrate_on_tape(TAPE_M3, pf, lo=11.5, hi=19.0, tol=0.06, max_iter=18)
    t0_p, n0_p, _ = simulate_online(pf, DET_MEWMA3, "normal", Lf, 25000, 101)
    a1_p, n1_p = [], []
    for j, sc in enumerate(TRAIN_FAULTS, 1):
        tp, sp, _ = simulate_online(pf, DET_MEWMA3, sc, Lf, 8000, 101 + 1000 * j)
        a1_p.append(float(tp.mean())); n1_p.append(float(sp.mean()))
    par_rows.append({
        "Family": "Fixed-interval MEWMA", "Target_rho0": 1.0 / fh, "Realized_rho0": float(n0_p.mean() / t0_p.mean()),
        "ATS0": float(t0_p.mean()), "Mean_ATS1": float(np.mean(a1_p)), "Mean_N1": float(np.mean(n1_p)),
        "Rel_Delay_Index": float(np.mean([a1_p[k] / float(prim_idx.loc["Fixed-interval MEWMA (h=4)", f"ATS1_{TRAIN_FAULTS[k]}"]) for k in range(5)])),
    })
df_par = pd.DataFrame(par_rows)
df_par.to_csv(OUT_DIR / "study4_pareto_frontier.csv", index=False)
print(df_par.to_string(index=False))


# ==============================================================================
# STUDY 5: OC CURVES, HELD-OUT FAULTS, PHYSICAL STEADY-STATE & ACTION SETS
# ==============================================================================
print("\n=== STUDY 5: OC Curves, Held-Out Faults, Physical Steady-State & Action Sets ===")
OC_DELTAS = (0.25, 0.50, 0.75, 1.00, 1.50, 2.00)
KEY_METHODS = [
    "Fixed-interval MEWMA (h=4)",
    "Classical heuristic VSI-MEWMA",
    "Two-interval VSI-MEWMA (Nguyen et al., 2022)",
    "SVDD-MEWMA trend-aware VSI",
    "Constrained score-only VSI-MEWMA",
    "Constrained trend-aware VSI-MEWMA",
]
oc_rows = []
for mn in KEY_METHODS:
    pol, Lv, _ = LOCKED_META[mn]
    det = DET_LOOKUP[mn]
    rw = {"Method": mn}
    for dl in OC_DELTAS:
        t_oc, _, _ = simulate_online(pol, det, "oc_shift", Lv, 6000, 7700 + int(100 * dl), delta_shift=dl)
        rw[f"delta_{dl:.2f}"] = float(t_oc.mean())
    for j, hf in enumerate(HELDOUT_FAULTS):
        t_hf, _, _ = simulate_online(pol, det, hf, Lv, 6000, 7900 + j)
        rw[f"heldout_{hf}"] = float(t_hf.mean())
    rw["Heldout_Mean"] = float(np.mean([rw[f"heldout_{hf}"] for hf in HELDOUT_FAULTS]))
    oc_rows.append(rw)
df_oc = pd.DataFrame(oc_rows)
df_oc.to_csv(OUT_DIR / "study5_oc_and_heldout.csv", index=False)
print(df_oc.to_string(index=False))

ss_rows = []
for mn in KEY_METHODS:
    pol, Lv, _ = LOCKED_META[mn]
    det = DET_LOOKUP[mn]
    rw = {"Method": mn}
    vals = []
    for j, sc in enumerate(TRAIN_FAULTS, 1):
        t_ss, _ = simulate_physical_steady_state(pol, det, sc, Lv, 6000, 2101 + 100 * j, t_warm=200.0)
        rw[f"SS_{sc}"] = float(t_ss.mean()); vals.append(rw[f"SS_{sc}"])
    rw["Mean_SS_ATS1"] = float(np.mean(vals))
    ss_rows.append(rw)
df_ss = pd.DataFrame(ss_rows)
df_ss.to_csv(OUT_DIR / "study5_physical_steady_state.csv", index=False)
print("\nPhysical-Time Steady-State (T_warm=200, intra-interval random onset):")
print(df_ss.to_string(index=False))

act_rows = []
for albl, ivs in [("{8, 4, 2, 1}", (8.0, 4.0, 2.0, 1.0)), ("{6, 4, 2, 1}", (6.0, 4.0, 2.0, 1.0)), ("{6, 3, 1}", (6.0, 3.0, 1.0))]:
    for flbl, mdl, wl in [("Score-only", "score_only", 0.0), ("Trend-aware", "time_norm", w_tr)]:
        pa, La = match_rho_and_cal(0.16, 0.18, wl, mdl, intervals=ivs)
        t0_a, n0_a, _ = simulate_online(pa, DET_MEWMA3, "normal", La, 20000, 101)
        za = [float(simulate_online(pa, DET_MEWMA3, sc, La, 6000, 101 + 1000 * j)[0].mean()) for j, sc in enumerate(TRAIN_FAULTS, 1)]
        sa = [float(simulate_physical_steady_state(pa, DET_MEWMA3, sc, La, 4000, 2101 + 100 * j, t_warm=200.0)[0].mean()) for j, sc in enumerate(TRAIN_FAULTS, 1)]
        act_rows.append({
            "ActionSet": albl, "Family": flbl, "ATS0": float(t0_a.mean()), "rho0": float(n0_a.mean() / t0_a.mean()),
            "ZeroState_Mean_ATS1": float(np.mean(za)), "SteadyState_Mean_ATS1": float(np.mean(sa)),
        })
df_act = pd.DataFrame(act_rows)
df_act.to_csv(OUT_DIR / "study5_action_set_sensitivity.csv", index=False)
print("\nAction-Set Sensitivity:")
print(df_act.to_string(index=False))


# ==============================================================================
# STUDY 6: ROBUSTNESS STRESS TESTS
# ==============================================================================
print("\n=== STUDY 6: Robustness Stress Tests ===")
rob_rows = []
ROB_CONDITIONS = [
    ("Nominal i.i.d. benchmark", dict()),
    ("AR(1) autocorrelation phi=0.30 (unadjusted)", dict(ar_phi=0.30, ar_prewhiten=False)),
    ("AR(1) autocorrelation phi=0.60 (unadjusted)", dict(ar_phi=0.60, ar_prewhiten=False)),
    ("AR(1) autocorrelation phi=0.60 (AR-residualized)", dict(ar_phi=0.60, ar_prewhiten=True)),
    ("Measurement noise sigma_e/sigma_0=0.25", dict(meas_noise_ratio=0.25)),
    ("Measurement noise sigma_e/sigma_0=0.50", dict(meas_noise_ratio=0.50)),
    ("Missing assays p_miss=10% (fallback h=2)", dict(miss_prob=0.10)),
    ("Missing assays p_miss=20% (fallback h=2)", dict(miss_prob=0.20)),
    ("Rounded zeros DL=0.015 (multiplicative replacement)", dict(zero_dl=0.015, zero_method="mult")),
    ("Rounded zeros DL=0.015 (naive additive replacement)", dict(zero_dl=0.015, zero_method="add")),
]
for cname, kw in ROB_CONDITIONS:
    for m_short, m_key in [("Fixed (h=4)", "Fixed-interval MEWMA (h=4)"), ("Score-only VSI", "Constrained score-only VSI-MEWMA"), ("Trend-aware VSI", "Constrained trend-aware VSI-MEWMA")]:
        pol, L_orig, _ = LOCKED_META[m_key]
        det = DET_MEWMA3
        t0_raw, _, _ = simulate_online(pol, det, "normal", L_orig, 6000, 6601, **kw)
        lo_r, hi_r = 8.0, 26.0
        L_rec = L_orig
        for _ in range(10):
            mr = 0.5 * (lo_r + hi_r)
            tr, _, _ = simulate_online(pol, det, "normal", mr, 3500, 6602, **kw)
            L_rec = mr
            if tr.mean() < TARGET_ATS0: lo_r = mr
            else: hi_r = mr
        t0_rec, n0_rec, _ = simulate_online(pol, det, "normal", L_rec, 8000, 6603, **kw)
        a1_rec = [float(simulate_online(pol, det, sc, L_rec, 4000, 6700 + j, **kw)[0].mean()) for j, sc in enumerate(TRAIN_FAULTS, 1)]
        rob_rows.append({
            "Condition": cname, "Method": m_short, "Unadjusted_ATS0": float(t0_raw.mean()),
            "Recalibrated_L": L_rec, "Recalibrated_ATS0": float(t0_rec.mean()),
            "Recalibrated_rho0": float(n0_rec.mean() / t0_rec.mean()),
            "Recalibrated_Mean_ATS1": float(np.mean(a1_rec)),
        })
df_rob = pd.DataFrame(rob_rows)
df_rob.to_csv(OUT_DIR / "study6_robustness.csv", index=False)
print(df_rob.to_string(index=False))


# ==============================================================================
# STUDY 7: TWO REAL INDUSTRIAL COMPOSITIONAL CASE STUDIES
# ==============================================================================
print("\n=== STUDY 7: Real Industrial Compositional Case Studies ===")

# CASE A: European Food-Granule Particle-Size Manufacturing Stream (Vives-Mestres et al. 2014; Nguyen et al. 2025)
GRANULE_P1 = closure(pd.read_csv(DATA_DIR / "european_food_granule_phase1.csv")[["medium_M", "small_S", "large_L"]].to_numpy(dtype=float))

GRANULE_P2 = closure(pd.read_csv(DATA_DIR / "european_food_granule_phase2.csv")[["medium_M", "small_S", "large_L"]].to_numpy(dtype=float))

basis3 = helmert_basis(3)
p1_gran = make_phase1_from_ilr(ilr(GRANULE_P1, basis3), basis3)
det_gran = MultiScaleDetector("Granule-MEWMA3", DET_MEWMA3.lambdas, build_inv_covs(p1_gran.cov, DET_MEWMA3.lambdas), p1_gran)
alpha_gran0 = np.array([109.44, 7.29, 6.87])
alpha_gran1 = np.array([100.0, 10.0, 8.0])

rng_g = np.random.default_rng(9501)
n_gt, t_gt = 15000, 900
ms_g, mi_g = np.empty((n_gt, t_gt), dtype=np.float32), np.empty((n_gt, t_gt), dtype=np.float32)
st_g, psc_g = np.zeros((n_gt, 3, 2)), np.zeros((n_gt, 3))
for t in range(t_gt):
    yg = ilr(rng_g.dirichlet(alpha_gran0, size=n_gt), basis3) - p1_gran.center
    st_g = det_gran.lambdas[None, :, None] * yg[:, None, :] + (1.0 - det_gran.lambdas)[None, :, None] * st_g
    scg = np.einsum("nkd,kde,nke->nk", st_g, det_gran.inv_covs, st_g)
    ms_g[:, t] = scg.max(axis=1).astype(np.float32)
    mi_g[:, t] = np.maximum(0.0, (scg - psc_g).max(axis=1)).astype(np.float32)
    psc_g = scg
tape_gran = PrecomputedTape(ms_g, mi_g)

gran_rows = []
for g_label, md_g, w_g in [
    ("Fixed-interval MEWMA (h=4 hr)", "fixed", 0.0),
    ("Constrained score-only VSI", "score_only", 0.0),
    ("Constrained trend-aware VSI", "time_norm", w_tr),
]:
    if md_g == "fixed":
        pg = PolicySpec(0.2, 0.4, 0.7, 0.0, mode="fixed", fixed_h=4.0)
        Lg, _, _, _ = calibrate_on_tape(tape_gran, pg, target_ats0=200.0, lo=6.0, hi=18.0, tol=0.06)
    else:
        lo_c, hi_c = 0.03, 0.88
        pg, Lg = PolicySpec(0.35, 0.55, 0.78, w_g, mode=md_g), 11.0
        for _ in range(14):
            mc = 0.5 * (lo_c + hi_c)
            pt = PolicySpec(mc, min(0.94, mc + u2_tr), min(0.99, mc + u2_tr + u1_tr), w_g, mode=md_g)
            Lt, _, rhot, _ = calibrate_on_tape(tape_gran, pt, target_ats0=200.0, lo=6.0, hi=18.0, tol=0.06)
            pg, Lg = pt, Lt
            if abs(rhot - 0.250) <= 0.0006: break
            if rhot > 0.250: lo_c = mc
            else: hi_c = mc
    t0_gr, n0_gr, _ = simulate_online(pg, det_gran, "normal", Lg, 30000, 8101, alpha_override=alpha_gran0)
    t1_gr, n1_gr, _ = simulate_online(pg, det_gran, "plant_shift", Lg, 30000, 8102, alpha_override=alpha_gran0, alpha1_override=alpha_gran1)

    # Sequential replay on the 40 real Phase-II plant batches (1 batch opportunity every hour; shift occurs after batch 20)
    idx_b = 0
    st_r, psc_r = np.zeros((3, 2)), np.zeros(3)
    ph_r = 4.0
    det_batch = None
    assays_used = 0
    trace_pts = []
    step_num = 0
    while idx_b < len(GRANULE_P2):
        yb = ilr(GRANULE_P2[idx_b:idx_b+1], basis3)[0] - p1_gran.center
        st_r = det_gran.lambdas[:, None] * yb[None, :] + (1.0 - det_gran.lambdas)[:, None] * st_r
        scr = np.einsum("kd,kde,ke->k", st_r, det_gran.inv_covs, st_r)
        pinc = float(max(0.0, (scr - psc_r).max()))
        psc_r = scr
        mx_s = float(scr.max())
        assays_used += 1
        trace_pts.append((idx_b + 1, round(mx_s / Lg, 4)))
        if mx_s >= Lg and idx_b + 1 > 20 and det_batch is None:
            det_batch = idx_b + 1
            break
        if step_num == 0 and md_g != "fixed":
            hs = 4
        else:
            hs = int(pg.select_intervals(np.array([mx_s]), np.array([pinc]), np.array([ph_r]), Lg)[0])
        step_b = max(1, hs // 2)  # 1 batch = 2 production hours => {8,4,2,1} hr = {4,2,1,1} batches
        ph_r = float(hs)
        idx_b += step_b
        step_num += 1

    gran_rows.append({
        "Method": g_label, "L": Lg, "ATS0_hr": float(t0_gr.mean()), "rho0_per_hr": float(n0_gr.mean() / t0_gr.mean()),
        "PlantShift_ATS1_hr": float(t1_gr.mean()), "PlantShift_Assays_N1": float(n1_gr.mean()),
        "Replay_Signal_Batch": det_batch if det_batch is not None else -1,
        "Replay_Delay_Batches_After_20": (det_batch - 20) if det_batch is not None else -1,
        "Replay_Total_Assays": assays_used, "Trace": json.dumps(trace_pts),
    })
df_gran = pd.DataFrame(gran_rows)
df_gran.to_csv(OUT_DIR / "study7a_industrial_granule.csv", index=False)
print("Case Study A (Industrial Granule Stream):")
print(df_gran.drop(columns=["Trace"]).to_string(index=False))

# CASE B: Real UCI Industrial Float-Glass 8-Oxide Chemical Composition Stream (data/uci_glass_identification.csv, n=214)
df_glass = pd.read_csv(DATA_DIR / "uci_glass_identification.csv")
sub7 = ["Na", "Mg", "Al", "Si", "K", "Ca", "Fe"]
dl_prop = 0.65 * (0.01 / 100.0)
x_t1 = multiplicative_zero_replacement(df_glass[df_glass.Type == 1][sub7].to_numpy(dtype=float), np.full(7, dl_prop))
x_t2 = multiplicative_zero_replacement(df_glass[df_glass.Type == 2][sub7].to_numpy(dtype=float), np.full(7, dl_prop))
x_sp = multiplicative_zero_replacement(df_glass[df_glass.Type.isin([5, 6, 7])][sub7].to_numpy(dtype=float), np.full(7, dl_prop))

basis7 = helmert_basis(7)
y_t1, y_t2, y_sp = ilr(x_t1, basis7), ilr(x_t2, basis7), ilr(x_sp, basis7)
p1_glass = make_phase1_from_ilr(y_t1, basis7)
det_glass = MultiScaleDetector("Glass-MEWMA3", DET_MEWMA3.lambdas, build_inv_covs(p1_glass.cov, DET_MEWMA3.lambdas), p1_glass)

rng_gl = np.random.default_rng(9601)
n_glt, t_glt = 12000, 900
ms_gl, mi_gl = np.empty((n_glt, t_glt), dtype=np.float32), np.empty((n_glt, t_glt), dtype=np.float32)
st_gl, psc_gl = np.zeros((n_glt, 3, 6)), np.zeros((n_glt, 3))
for t in range(t_glt):
    ib = rng_gl.integers(0, len(y_t1), size=n_glt)
    jit = rng_gl.normal(0.0, 0.10, size=(n_glt, 6)) @ p1_glass.cov_half.T
    yg = (y_t1[ib] + jit) - p1_glass.center
    st_gl = det_glass.lambdas[None, :, None] * yg[:, None, :] + (1.0 - det_glass.lambdas)[None, :, None] * st_gl
    scg = np.einsum("nkd,kde,nke->nk", st_gl, det_glass.inv_covs, st_gl)
    ms_gl[:, t] = scg.max(axis=1).astype(np.float32)
    mi_gl[:, t] = np.maximum(0.0, (scg - psc_gl).max(axis=1)).astype(np.float32)
    psc_gl = scg
tape_glass = PrecomputedTape(ms_gl, mi_gl)

def eval_glass_shift(pol_g: PolicySpec, L_g: float, y_pool: np.ndarray, seed: int, n_ep: int = 12000) -> Tuple[float, float]:
    rng_e = np.random.default_rng(seed)
    tts, sts, ct, sc_cnt = np.zeros(n_ep), np.zeros(n_ep), np.zeros(n_ep), np.zeros(n_ep)
    st, sc, pinc = np.zeros((n_ep, 3, 6)), np.zeros((n_ep, 3)), np.zeros(n_ep)
    ph = np.full(n_ep, 4.0)
    al = np.ones(n_ep, dtype=bool)
    for step_i in range(1500):
        ac = np.flatnonzero(al)
        if ac.size == 0: break
        if step_i == 0 and pol_g.mode != "fixed":
            h = np.full(ac.size, 4.0)
        else:
            h = pol_g.select_intervals(sc[ac].max(axis=1), pinc[ac], ph[ac], L_g)
        ct[ac] += h; ph[ac] = h; sc_cnt[ac] += 1.0
        ib = rng_e.integers(0, len(y_pool), size=ac.size)
        jit = rng_e.normal(0.0, 0.10, size=(ac.size, 6)) @ p1_glass.cov_half.T
        yf = (y_pool[ib] + jit) - p1_glass.center
        nst = det_glass.lambdas[None, :, None] * yf[:, None, :] + (1.0 - det_glass.lambdas)[None, :, None] * st[ac]
        nsc = np.einsum("nkd,kde,nke->nk", nst, det_glass.inv_covs, nst)
        pinc[ac] = np.maximum(0.0, (nsc - sc[ac]).max(axis=1))
        st[ac] = nst; sc[ac] = nsc
        sg = nsc.max(axis=1) >= L_g
        if sg.any():
            ids = ac[sg]; al[ids] = False; tts[ids] = ct[ids]; sts[ids] = sc_cnt[ids]
    if al.any(): tts[al] = ct[al]; sts[al] = sc_cnt[al]
    return float(tts.mean()), float(sts.mean())

glass_rows = []
for gl_label, md_gl, w_gl in [
    ("Fixed-interval MEWMA (h=4)", "fixed", 0.0),
    ("Constrained score-only VSI", "score_only", 0.0),
    ("Constrained trend-aware VSI", "time_norm", w_tr),
]:
    if md_gl == "fixed":
        pgl = PolicySpec(0.2, 0.4, 0.7, 0.0, mode="fixed", fixed_h=4.0)
        Lgl, _, _, _ = calibrate_on_tape(tape_glass, pgl, target_ats0=200.0, lo=10.0, hi=55.0, tol=0.08)
    else:
        lo_c, hi_c = 0.03, 0.88
        pgl, Lgl = PolicySpec(0.35, 0.55, 0.78, w_gl, mode=md_gl), 24.0
        for _ in range(14):
            mc = 0.5 * (lo_c + hi_c)
            pt = PolicySpec(mc, min(0.94, mc + u2_tr), min(0.99, mc + u2_tr + u1_tr), w_gl, mode=md_gl)
            Lt, _, rhot, _ = calibrate_on_tape(tape_glass, pt, target_ats0=200.0, lo=10.0, hi=55.0, tol=0.08)
            pgl, Lgl = pt, Lt
            if abs(rhot - 0.250) <= 0.0006: break
            if rhot > 0.250: lo_c = mc
            else: hi_c = mc
    ats0_gl, n0_gl = eval_glass_shift(pgl, Lgl, y_t1, seed=8501, n_ep=15000)
    ats1_t2, n1_t2 = eval_glass_shift(pgl, Lgl, y_t2, seed=8502, n_ep=12000)
    ats1_sp, n1_sp = eval_glass_shift(pgl, Lgl, y_sp, seed=8503, n_ep=12000)
    glass_rows.append({
        "Method": gl_label, "L": Lgl, "ATS0": ats0_gl, "rho0": n0_gl / ats0_gl,
        "NonFloat_Type2_ATS1": ats1_t2, "NonFloat_Type2_N1": n1_t2,
        "Specialty_StructuralZero_ATS1": ats1_sp, "Specialty_StructuralZero_N1": n1_sp,
    })
df_gl_res = pd.DataFrame(glass_rows)
df_gl_res.to_csv(OUT_DIR / "study7b_industrial_glass.csv", index=False)
print("\nCase Study B (UCI Float-Glass 8-Oxide Stream with Rounded & Structural Zeros):")
print(df_gl_res.to_string(index=False))

print(f"\n=== STEP 3 ALL EXTENSIONS COMPLETE IN {time.perf_counter()-t0_all:.2f}s ===")
