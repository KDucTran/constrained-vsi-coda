"""
Step 2: Uncensored Fine Calibration, Independent 10-Seed Evaluation (150,000 in-control & 50,000 per-fault trajectories),
In-Control Interval Allocations, Calibration-Uncertainty Propagation, and Finite Phase-I (N_I=500) Outer Bootstrap.
"""
from __future__ import annotations

import math
import pickle
import time
from concurrent.futures import ThreadPoolExecutor
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd

from src.core import (
    DET_HOT,
    DET_MEWMA3,
    DET_SVDD,
    EVAL_SEEDS,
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
    fit_phase1,
    simulate_online,
)

t0 = time.perf_counter()
with open(OUT_DIR / "step1_winners.pkl", "rb") as fp:
    w_data = pickle.load(fp)

raw_tr: PolicySpec = w_data["raw_tr"]
raw_sc: PolicySpec = w_data["raw_sc"]
Pol_PG: PolicySpec = w_data["Pol_PG"]
Pol_MDP: PolicySpec = w_data["Pol_MDP"]

print("Building high-precision 20,000-trajectory CRN tapes (t_max=1350, zero tail censoring)...")
FINE_TAPE_NORM = build_score_tape(DET_MEWMA3, "normal", n_traj=20000, t_max=1350, seed=9055)
FINE_TAPE_HOT = build_score_tape(DET_HOT, "normal", n_traj=16000, t_max=1350, seed=9056)
FINE_TAPE_SVDD = build_score_tape(DET_SVDD, "normal", n_traj=12000, t_max=1200, seed=9057)


def match_exact_workload(
    u2: float, u1: float, w: float, mode: str,
    target_rho: float = TARGET_RHO0,
    norm_tape: PrecomputedTape = FINE_TAPE_NORM,
    is_svdd: bool = False,
    intervals: Tuple[float, ...] = (8.0, 4.0, 2.0, 1.0),
) -> Tuple[PolicySpec, float, float]:
    lo_c, hi_c = 0.03, 0.88
    lo_L, hi_L = (0.03, 0.85) if is_svdd else (13.0, 18.8)
    eff_w = 0.0 if mode == "score_only" else w
    best_pol = PolicySpec(0.35, min(0.94, 0.35 + u2), min(0.99, 0.35 + u2 + u1), eff_w, mode=mode, intervals=intervals)
    best_L, _, best_rho, _ = calibrate_on_tape(norm_tape, best_pol, lo=lo_L, hi=hi_L, tol=0.08, max_iter=16)
    best_err = abs(best_rho - target_rho)
    for _ in range(14):
        mid = 0.5 * (lo_c + hi_c)
        c2 = min(0.94, mid + max(0.03, u2))
        c1 = min(0.99, c2 + max(0.03, u1))
        pol = PolicySpec(mid, c2, c1, eff_w, mode=mode, intervals=intervals)
        L, _, rho, _ = calibrate_on_tape(norm_tape, pol, lo=lo_L, hi=hi_L, tol=0.08, max_iter=16)
        err = abs(rho - target_rho)
        if err < best_err:
            best_err, best_pol, best_L, best_rho = err, pol, L, rho
        if err <= 0.0004:
            break
        if rho > target_rho: lo_c = mid
        else: hi_c = mid
    return best_pol, best_L, best_rho


P_FSI4 = PolicySpec(0.2, 0.4, 0.7, 0.0, mode="fixed", fixed_h=4.0)
Pol_FSI2 = PolicySpec(0.2, 0.4, 0.7, 0.0, mode="fixed", fixed_h=2.0)
Pol_Classical = PolicySpec(0.20, 0.40, 0.70, 0.0, mode="score_only")

Pol_Trend, _, _ = match_exact_workload(raw_tr.c2 - raw_tr.c4, raw_tr.c1 - raw_tr.c2, raw_tr.w, mode="time_norm")
Pol_Score, _, _ = match_exact_workload(raw_sc.c2 - raw_sc.c4, raw_sc.c1 - raw_sc.c2, 0.0, mode="score_only")
Pol_TrendOff_Locked = PolicySpec(Pol_Trend.c4, Pol_Trend.c2, Pol_Trend.c1, 0.0, mode="score_only")

# Two-interval Markov-chain VSI-MEWMA (Nguyen et al., 2022) matched to rho0 = 0.250
lo_rw, hi_rw = 0.05, 0.92
Pol_MC2 = PolicySpec(0.45, 0.99, 0.999, 0.0, mode="two_int", h_L=8.0, h_S=1.0)
for _ in range(14):
    mrw = 0.5 * (lo_rw + hi_rw)
    pt = PolicySpec(mrw, 0.99, 0.999, 0.0, mode="two_int", h_L=8.0, h_S=1.0)
    _, _, rhot, _ = calibrate_on_tape(FINE_TAPE_NORM, pt, lo=13.0, hi=18.5, tol=0.08, max_iter=16)
    Pol_MC2 = pt
    if abs(rhot - TARGET_RHO0) <= 0.0004: break
    if rhot > TARGET_RHO0: lo_rw = mrw
    else: hi_rw = mrw

Pol_Hot, _, _ = match_exact_workload(0.18, 0.22, 0.0, mode="score_only", norm_tape=FINE_TAPE_HOT)
Pol_SVDD_Fix4 = PolicySpec(0.2, 0.4, 0.7, 0.0, mode="fixed", fixed_h=4.0)
Pol_SVDD_Trend, _, _ = match_exact_workload(
    Pol_Trend.c2 - Pol_Trend.c4, Pol_Trend.c1 - Pol_Trend.c2, Pol_Trend.w,
    mode="time_norm", norm_tape=FINE_TAPE_SVDD, is_svdd=True
)


def fine_calibrate_uncensored(
    policy: PolicySpec, detector, L_init: float,
    cal_seeds: Tuple[int, ...] = (6101, 6102, 6103, 6104, 6105),
    ep_per_seed: int = 16000,
) -> Tuple[float, float, float]:
    """Uncensored 80,000-trajectory Newton calibration on disjoint calibration seeds."""
    delta_L = max(0.015 * L_init, 0.0015)
    L_a, L_b = L_init - 0.5 * delta_L, L_init + 0.5 * delta_L

    def eval_L(Lv: float, seeds_sub: Tuple[int, ...]) -> float:
        return float(np.mean([simulate_online(policy, detector, "normal", Lv, ep_per_seed, s)[0].mean() for s in seeds_sub]))

    ats_a = eval_L(L_a, cal_seeds[:2])
    ats_b = eval_L(L_b, cal_seeds[:2])
    slope0 = max((ats_b - ats_a) / (L_b - L_a), 5.0 if L_init > 2.0 else 60.0)
    L_mid = float(np.clip(L_a + (TARGET_ATS0 - ats_a) / slope0, 0.80 * L_init, 1.25 * L_init))
    ats_mid = eval_L(L_mid, cal_seeds)
    L_final = L_mid + 0.92 * (TARGET_ATS0 - ats_mid) / slope0
    ats_final = eval_L(L_final, cal_seeds)
    if abs(ats_final - TARGET_ATS0) > abs(ats_mid - TARGET_ATS0):
        L_final, ats_final = L_mid, ats_mid
    return float(L_final), float(ats_final), float(slope0)


PRIMARY_CONFIGS = [
    ("Fixed-interval MEWMA (h=4)", P_FSI4, DET_MEWMA3),
    ("Fixed-interval MEWMA (h=2)", Pol_FSI2, DET_MEWMA3),
    ("Classical heuristic VSI-MEWMA", Pol_Classical, DET_MEWMA3),
    ("Matched VSI-Hotelling T2", Pol_Hot, DET_HOT),
    ("Two-interval VSI-MEWMA (Nguyen et al., 2022)", Pol_MC2, DET_MEWMA3),
    ("SVDD-MEWMA fixed (h=4)", Pol_SVDD_Fix4, DET_SVDD),
    ("SVDD-MEWMA trend-aware VSI", Pol_SVDD_Trend, DET_SVDD),
    ("Discretized MDP dynamic programming", Pol_MDP, DET_MEWMA3),
    ("Episodic REINFORCE policy gradient", Pol_PG, DET_MEWMA3),
    ("Constrained score-only VSI-MEWMA", Pol_Score, DET_MEWMA3),
    ("Locked-threshold trend-off ablation", Pol_TrendOff_Locked, DET_MEWMA3),
    ("Constrained trend-aware VSI-MEWMA", Pol_Trend, DET_MEWMA3),
]

print("\n=== Fine-Calibrating All 12 Primary Configurations ===")
LOCKED_METHODS: Dict[str, Tuple[PolicySpec, object, float, float]] = {}
for m_name, pol, det in PRIMARY_CONFIGS:
    tp = FINE_TAPE_HOT if det is DET_HOT else (FINE_TAPE_SVDD if det is DET_SVDD else FINE_TAPE_NORM)
    lo_b, hi_b = (0.03, 0.85) if det is DET_SVDD else (12.0, 19.0)
    L_init, _, _, _ = calibrate_on_tape(tp, pol, lo=lo_b, hi=hi_b, tol=0.06, max_iter=18)
    ep_c = 12000 if det is DET_SVDD else 16000
    L_fin, ats_cal, slope0 = fine_calibrate_uncensored(pol, det, L_init, ep_per_seed=ep_c)
    LOCKED_METHODS[m_name] = (pol, det, L_fin, slope0)
    print(f"  {m_name:44s} | L={L_fin:.5f} | cal_ATS0={ats_cal:.3f} | dATS0/dL={slope0:.1f}")


def eval_primary_method(m_name: str) -> Tuple[List[Dict], Dict]:
    pol, det, L_fin, slope0 = LOCKED_METHODS[m_name]
    ep_n = 12000 if det is DET_SVDD else 15000  # 120k to 150k independent test trajectories
    ep_f = 4000 if det is DET_SVDD else 5000    # 40k to 50k per fault
    seed_rows = []
    agg_dist = {8.0: 0.0, 4.0: 0.0, 2.0: 0.0, 1.0: 0.0}

    dL = max(0.012 * L_fin, 0.0012)
    m1_lo = np.mean([simulate_online(pol, det, sc, L_fin - dL, 2000, 8801 + j)[0].mean() for j, sc in enumerate(TRAIN_FAULTS)])
    m1_hi = np.mean([simulate_online(pol, det, sc, L_fin + dL, 2000, 8801 + j)[0].mean() for j, sc in enumerate(TRAIN_FAULTS)])
    slope1 = float((m1_hi - m1_lo) / (2.0 * dL))
    kappa = slope1 / max(slope0, 1e-6)

    for sd in EVAL_SEEDS:
        t0_arr, n0_arr, h_dist = simulate_online(pol, det, "normal", L_fin, ep_n, sd)
        for hk in agg_dist:
            agg_dist[hk] += h_dist.get(hk, 0.0) / len(EVAL_SEEDS)
        row = {
            "Method": m_name, "seed": sd, "L": L_fin,
            "ATS0": float(t0_arr.mean()), "N0": float(n0_arr.mean()),
            "rho0": float(n0_arr.mean() / t0_arr.mean()), "kappa": kappa,
        }
        a1s, n1s = [], []
        for j, sc in enumerate(TRAIN_FAULTS, start=1):
            t1_arr, n1_arr, _ = simulate_online(pol, det, sc, L_fin, ep_f, sd + 10000 * j)
            row[f"ATS1_{sc}"] = float(t1_arr.mean())
            row[f"N1_{sc}"] = float(n1_arr.mean())
            a1s.append(row[f"ATS1_{sc}"]); n1s.append(row[f"N1_{sc}"])
        row["Mean_ATS1"] = float(np.mean(a1s))
        row["Mean_N1"] = float(np.mean(n1s))
        row["rho1"] = row["Mean_N1"] / row["Mean_ATS1"]
        seed_rows.append(row)
    return seed_rows, agg_dist


print("\n=== Evaluating All 12 Configurations on 10 Independent Outer Seeds ===")
all_seed_rows, interval_dists = [], {}
with ThreadPoolExecutor(max_workers=2) as ex:
    names = [c[0] for c in PRIMARY_CONFIGS]
    for mn, (sr, ad) in zip(names, ex.map(eval_primary_method, names)):
        all_seed_rows.extend(sr)
        interval_dists[mn] = ad

df_per_seed = pd.DataFrame(all_seed_rows)
df_per_seed.to_csv(OUT_DIR / "study2_primary_per_seed.csv", index=False)

fsi4_sm = df_per_seed[df_per_seed.Method == "Fixed-interval MEWMA (h=4)"].set_index("seed")
prim_rows = []
for m_name, _, _ in PRIMARY_CONFIGS:
    pol, _, L_fin, _ = LOCKED_METHODS[m_name]
    grp = df_per_seed[df_per_seed.Method == m_name].sort_values("seed")
    ats0_m = float(grp.ATS0.mean())
    ats0_se = float(grp.ATS0.std(ddof=1) / math.sqrt(10))
    ci_lo, ci_hi = ats0_m - 2.262 * ats0_se, ats0_m + 2.262 * ats0_se
    m_ats1 = float(grp.Mean_ATS1.mean())
    m_ats1_se = float(grp.Mean_ATS1.std(ddof=1) / math.sqrt(10))
    kap = float(grp.kappa.iloc[0])
    adj_ats1 = m_ats1 - kap * (ats0_m - TARGET_ATS0)
    adj_se = math.sqrt(m_ats1_se ** 2 + (kap * ats0_se) ** 2)
    rels = [float(grp[f"ATS1_{sc}"].mean()) / float(fsi4_sm[f"ATS1_{sc}"].mean()) for sc in TRAIN_FAULTS]
    dh = interval_dists[m_name]
    prim_rows.append({
        "Method": m_name,
        "c4": pol.c4 if pol.mode not in ("fixed", "mdp", "stoch_pg") else np.nan,
        "c2": pol.c2 if pol.mode not in ("fixed", "two_int", "mdp", "stoch_pg") else np.nan,
        "c1": pol.c1 if pol.mode not in ("fixed", "two_int", "mdp", "stoch_pg") else np.nan,
        "w": pol.w if pol.mode == "time_norm" else (0.0 if pol.mode in ("score_only", "two_int") else np.nan),
        "L": L_fin, "ATS0": ats0_m, "ATS0_SE": ats0_se,
        "ATS0_CI_lo": ci_lo, "ATS0_CI_hi": ci_hi,
        "CI_contains_370_4": int(ci_lo <= TARGET_ATS0 <= ci_hi),
        "N0": float(grp.N0.mean()), "rho0": float(grp.rho0.mean()),
        "P_h8": dh[8.0], "P_h4": dh[4.0], "P_h2": dh[2.0], "P_h1": dh[1.0],
        **{f"ATS1_{sc}": float(grp[f"ATS1_{sc}"].mean()) for sc in TRAIN_FAULTS},
        "Mean_ATS1": m_ats1, "Mean_ATS1_SE": m_ats1_se,
        "Rel_Delay_Index": float(np.mean(rels)),
        "kappa_dATS1_dATS0": kap, "Adj_Mean_ATS1": adj_ats1, "Adj_Mean_ATS1_SE": adj_se,
        "Mean_N1": float(grp.Mean_N1.mean()), "rho1": float(grp.rho1.mean()),
    })
df_prim = pd.DataFrame(prim_rows)
df_prim.to_csv(OUT_DIR / "study2_primary_summary.csv", index=False)
print("\n=== STUDY 2 PRIMARY SUMMARY ===")
print(df_prim[["Method", "L", "ATS0", "ATS0_CI_lo", "ATS0_CI_hi", "CI_contains_370_4", "rho0", "Mean_ATS1", "Adj_Mean_ATS1", "Rel_Delay_Index"]].to_string(index=False))
print("\n=== STUDY 2 FAULT BREAKDOWN & IN-CONTROL INTERVAL ALLOCATION ===")
print(df_prim[["Method", "P_h8", "P_h4", "P_h2", "P_h1", "ATS1_mean", "ATS1_sparse", "ATS1_variance", "ATS1_local_mix", "ATS1_gradual", "Mean_N1"]].to_string(index=False))

piv = df_per_seed.pivot(index="seed", columns="Method")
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
df_con = pd.DataFrame(c_rows)
df_con.to_csv(OUT_DIR / "study2_paired_contrasts.csv", index=False)
print("\n=== STUDY 2 PAIRED CONTRASTS ===")
print(df_con.to_string(index=False))

# Outer 10-replicate Finite Phase-I (N_I = 500) + calibration bootstrap
boot_rows = []
for b_rep in range(10):
    p1_b = fit_phase1(seed=3100 + b_rep, n_obs=500)
    det_b = MultiScaleDetector(f"M3_b{b_rep}", DET_MEWMA3.lambdas, build_inv_covs(p1_b.cov, DET_MEWMA3.lambdas), p1_b)
    tp_b = build_score_tape(det_b, "normal", n_traj=5000, t_max=1100, seed=4100 + b_rep)
    for label, pol_b in [
        ("Fixed-interval MEWMA (h=4)", P_FSI4),
        ("Constrained score-only VSI-MEWMA", Pol_Score),
        ("Constrained trend-aware VSI-MEWMA", Pol_Trend),
    ]:
        Lb, _, _, _ = calibrate_on_tape(tp_b, pol_b, lo=12.5, hi=19.5, tol=0.10, max_iter=15)
        t0_b, n0_b, _ = simulate_online(pol_b, det_b, "normal", Lb, 6000, 5100 + b_rep)
        a1_b = [float(simulate_online(pol_b, det_b, sc, Lb, 2500, 5200 + 10 * b_rep + j)[0].mean())
                for j, sc in enumerate(TRAIN_FAULTS)]
        boot_rows.append({
            "Replicate": b_rep, "Method": label, "L_b": Lb,
            "Realized_ATS0": float(t0_b.mean()),
            "Realized_rho0": float(n0_b.mean() / t0_b.mean()),
            "Mean_ATS1": float(np.mean(a1_b)),
        })
df_boot = pd.DataFrame(boot_rows)
df_boot.to_csv(OUT_DIR / "study2_finite_phase1_bootstrap.csv", index=False)
print("\nFinite Phase-I (N_I=500) Bootstrap:")
print(df_boot.groupby("Method")[["Realized_ATS0", "Realized_rho0", "Mean_ATS1"]].agg(["mean", "std"]).to_string())

with open(OUT_DIR / "step2_locked.pkl", "wb") as fp:
    pickle.dump({
        "Pol_Trend": Pol_Trend, "Pol_Score": Pol_Score, "P_FSI4": P_FSI4,
        "LOCKED_METHODS": {k: (v[0], v[2], v[3]) for k, v in LOCKED_METHODS.items()},
    }, fp)
print(f"\n=== STEP 2 COMPLETE IN {time.perf_counter()-t0:.2f}s ===")
