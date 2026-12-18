"""
Step 1: 10-Seed Optimizer, Episodic REINFORCE RL, and Discretized MDP Benchmark
(Budgets 50, 100, 250, 500 under Common Random Numbers at ATS0=370.4, rho0<=0.250).
"""
from __future__ import annotations

import ctypes
import pickle
import time
from concurrent.futures import ThreadPoolExecutor
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
from scipy.optimize import minimize

from src.core import (
    ALPHA0,
    DET_MEWMA3,
    OUT_DIR,
    PHASE1,
    PolicySpec,
    TARGET_ATS0,
    TARGET_RHO0,
    _LIB_TAPE,
    _policy_c_args,
    build_score_tape,
    calibrate_on_tape,
    eval_on_tape,
    ilr,
)

t0 = time.perf_counter()
N_SCR = 800
OPT_TAPE_NORM = build_score_tape(DET_MEWMA3, "normal", n_traj=N_SCR, t_max=680, seed=9001)
OPT_TAPES_FAULT = {
    sc: build_score_tape(DET_MEWMA3, sc, n_traj=N_SCR, t_max=70, seed=9100 + idx)
    for idx, sc in enumerate(["mean", "sparse", "variance", "local_mix"])
}

rng_gr = np.random.default_rng(9199)
GRAD_T_MAX = 220
GRAD_Y_TABLE = np.empty((N_SCR, GRAD_T_MAX + 1, 5), dtype=np.float32)
for t_cal in range(1, GRAD_T_MAX + 1):
    g = min(1.0, t_cal / 50.0)
    alp = ALPHA0 * np.array([1.0 + 0.9 * g, 1.0 - 0.4 * g, 1.0, 1.0, 1.0, 1.0])
    gam = rng_gr.gamma(shape=alp[None, :], scale=1.0, size=(N_SCR, 6))
    xg = gam / gam.sum(axis=1, keepdims=True)
    GRAD_Y_TABLE[:, t_cal, :] = (ilr(xg, PHASE1.basis) - PHASE1.center).astype(np.float32)

GRAD_Y_CONTIG = np.ascontiguousarray(GRAD_Y_TABLE, dtype=np.float32)
GRAD_Y_PTR = GRAD_Y_CONTIG.ctypes.data_as(ctypes.POINTER(ctypes.c_float))
LAMS_CONTIG = np.ascontiguousarray(DET_MEWMA3.lambdas, dtype=np.float64)
INVS_CONTIG = np.ascontiguousarray(DET_MEWMA3.inv_covs, dtype=np.float64)


def eval_gradual_fast(pol: PolicySpec, limit: float) -> float:
    m_code, ivs, n_ivs, extra_arr, extra_ptr, gs, gd = _policy_c_args(pol)
    return float(_LIB_TAPE.eval_gradual_c(
        GRAD_Y_PTR, N_SCR, GRAD_T_MAX, m_code,
        float(pol.c4), float(pol.c2), float(pol.c1), float(pol.w), float(limit),
        LAMS_CONTIG.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        INVS_CONTIG.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        ivs.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        extra_ptr, gs, gd
    ))


P_FSI4 = PolicySpec(0.2, 0.4, 0.7, 0.0, mode="fixed", fixed_h=4.0)
L_FSI4_TAPE, _, _, _ = calibrate_on_tape(OPT_TAPE_NORM, P_FSI4, lo=14.5, hi=16.0, tol=0.20, max_iter=9)
FSI4_REF = {sc: eval_on_tape(tp, P_FSI4, L_FSI4_TAPE)[0] for sc, tp in OPT_TAPES_FAULT.items()}
FSI4_REF["gradual"] = eval_gradual_fast(P_FSI4, L_FSI4_TAPE)
print(f"Tapes ready in {time.perf_counter()-t0:.2f}s | FSI4_REF={ {k: round(v,2) for k,v in FSI4_REF.items()} }")

BUDGETS = (50, 100, 250, 500)
OPT_SEEDS = tuple(range(7001, 7011))
lb4, ub4 = np.array([0.24, 0.03, 0.03, 0.0]), np.array([0.74, 0.30, 0.28, 5.5])


def eval_cand(params: np.ndarray, mode: str) -> Tuple[float, PolicySpec, float]:
    c4 = float(np.clip(params[0], 0.05, 0.85))
    c2 = float(np.clip(c4 + max(params[1], 0.03), 0.08, 0.94))
    c1 = float(np.clip(c2 + max(params[2], 0.03), 0.11, 0.99))
    w = 0.0 if mode == "score_only" else float(np.clip(params[3], 0.0, 6.0))
    pol = PolicySpec(c4=c4, c2=c2, c1=c1, w=w, mode=mode)
    L, _, rho0, _ = calibrate_on_tape(OPT_TAPE_NORM, pol, lo=14.4, hi=17.4, tol=0.30, max_iter=8)
    excess = max(0.0, rho0 - (TARGET_RHO0 + 0.002))
    if excess > 0.025:
        return 2.5 + 30.0 * excess, pol, rho0
    rels = [eval_on_tape(OPT_TAPES_FAULT[sc], pol, L)[0] / FSI4_REF[sc] for sc in ["mean", "sparse", "variance", "local_mix"]]
    rels.append(eval_gradual_fast(pol, L) / FSI4_REF["gradual"])
    return float(np.mean(rels)) + (25.0 * excess if excess > 0.0 else 0.0), pol, rho0


def run_one_seed(sd: int):
    rng = np.random.default_rng(sd)
    s_rows = []
    tr_best, sc_best, pg_best = (1e9, None), (1e9, None), (1e9, None)

    # 1. Random Search (500 evals)
    b_rs, c_rs = 1e9, {}
    for ev in range(1, 501):
        obj, _, rho = eval_cand(lb4 + rng.random(4) * (ub4 - lb4), "time_norm")
        if rho <= TARGET_RHO0 + 0.0025 and obj < b_rs: b_rs = obj
        if ev in BUDGETS: c_rs[ev] = b_rs if b_rs < 1e8 else 1.02
    for b in BUDGETS:
        s_rows.append({"Solver": "Random search", "Family": "Trend-aware", "Seed": sd, "Budget": b, "RelObj": c_rs[b]})

    # 2. Nelder-Mead (500 evals)
    st_nm = {"ev": 0, "best": 1e9}
    c_nm = {}
    def fn_nm(x):
        if st_nm["ev"] >= 500: return st_nm["best"] + 0.5
        obj, _, rho = eval_cand(np.clip(x, lb4, ub4), "time_norm")
        st_nm["ev"] += 1
        if rho <= TARGET_RHO0 + 0.0025 and obj < st_nm["best"]: st_nm["best"] = obj
        if st_nm["ev"] in BUDGETS: c_nm[st_nm["ev"]] = st_nm["best"] if st_nm["best"] < 1e8 else 1.02
        return obj
    while st_nm["ev"] < 500:
        x0 = lb4 + rng.random(4) * (ub4 - lb4)
        rem = 500 - st_nm["ev"]
        if rem <= 5: fn_nm(x0)
        else: minimize(fn_nm, x0, method="Nelder-Mead", options={"maxfev": min(125, rem), "xatol": 3e-3, "fatol": 3e-4})
    for b in BUDGETS:
        s_rows.append({"Solver": "Nelder-Mead", "Family": "Trend-aware", "Seed": sd, "Budget": b, "RelObj": c_nm.get(b, st_nm["best"])})

    # 3. CMA-ES (500 evals)
    b_cm, c_cm, ev_cm = 1e9, {}, 0
    m_cm, sig_cm, cov_cm = np.array([0.46, 0.14, 0.14, 2.4]), 0.24, np.eye(4)
    wts = np.log(5.5) - np.log(np.arange(1, 6)); wts /= wts.sum()
    while ev_cm < 500:
        z = rng.multivariate_normal(np.zeros(4), cov_cm, size=10)
        xs = np.clip(m_cm + sig_cm * (ub4 - lb4) * z, lb4, ub4)
        gen = []
        for k in range(10):
            if ev_cm >= 500: break
            obj, _, rho = eval_cand(xs[k], "time_norm")
            ev_cm += 1; gen.append((obj, xs[k]))
            if rho <= TARGET_RHO0 + 0.0025 and obj < b_cm: b_cm = obj
            if ev_cm in BUDGETS: c_cm[ev_cm] = b_cm if b_cm < 1e8 else 1.02
        if len(gen) >= 5:
            gen.sort(key=lambda t: t[0])
            top = np.array([t[1] for t in gen[:5]])
            old_m = m_cm.copy(); m_cm = (wts[:, None] * top).sum(axis=0)
            df = (top - old_m) / np.maximum(sig_cm * (ub4 - lb4), 1e-6)
            cov_cm = 0.75 * cov_cm + 0.25 * sum(wts[j] * np.outer(df[j], df[j]) for j in range(5)) + 1e-4 * np.eye(4)
            sig_cm = max(0.03, sig_cm * 0.96)
    for b in BUDGETS:
        s_rows.append({"Solver": "CMA-ES", "Family": "Trend-aware", "Seed": sd, "Budget": b, "RelObj": c_cm.get(b, b_cm)})

    # 4. Differential Evolution (Trend-aware & Score-only, 500 evals each)
    for fam, mode_f in [("Trend-aware", "time_norm"), ("Score-only", "score_only")]:
        dim_f = 3 if mode_f == "score_only" else 4
        lbf, ubf = lb4[:dim_f], ub4[:dim_f]
        pop = lbf + rng.random((16, dim_f)) * (ubf - lbf)
        fits = np.full(16, 1e9)
        b_de, p_de, c_de, ev_d = 1e9, None, {}, 0
        for i in range(16):
            pad = np.zeros(4); pad[:dim_f] = pop[i]
            obj, pol, rho = eval_cand(pad, mode_f)
            fits[i] = obj; ev_d += 1
            if rho <= TARGET_RHO0 + 0.0025 and obj < b_de: b_de, p_de = obj, pol
        while ev_d < 500:
            for i in range(16):
                if ev_d >= 500: break
                idxs = [j for j in range(16) if j != i]
                a, b, c = rng.choice(idxs, 3, replace=False)
                mut = np.clip(pop[a] + 0.65 * (pop[b] - pop[c]), lbf, ubf)
                cr = rng.random(dim_f) < 0.8; cr[rng.integers(dim_f)] = True
                tr = np.where(cr, mut, pop[i])
                pad = np.zeros(4); pad[:dim_f] = tr
                obj, pol, rho = eval_cand(pad, mode_f)
                ev_d += 1
                if obj <= fits[i]: pop[i], fits[i] = tr, obj
                if rho <= TARGET_RHO0 + 0.0025 and obj < b_de: b_de, p_de = obj, pol
                if ev_d in BUDGETS: c_de[ev_d] = b_de if b_de < 1e8 else 1.02
        for b in BUDGETS:
            s_rows.append({"Solver": "Differential evolution", "Family": fam, "Seed": sd, "Budget": b, "RelObj": c_de.get(b, b_de)})
        if fam == "Trend-aware" and p_de is not None: tr_best = (b_de, p_de)
        elif fam == "Score-only" and p_de is not None: sc_best = (b_de, p_de)

    # 5. Vectorized Episodic REINFORCE Policy Gradient (500 epochs)
    W = np.array([[2.1, -3.6, -2.4], [0.5, -0.3, -0.3], [-0.9, 2.2, 2.0], [-2.3, 4.1, 3.7]]) + rng.normal(0.0, 0.22, size=(4, 3))
    acts = np.array([8.0, 4.0, 2.0, 1.0])
    lam_rho, lr, baseline = 18.0, 0.07, -1.0
    b_pg, p_pg, c_pg = 1e9, PolicySpec(0.3, 0.5, 0.7, 1.0, mode="stoch_pg", pg_weights=W.copy()), {}
    L_c, rho_c = 15.3, 0.25
    for ep in range(1, 501):
        if ep == 1 or ep % 10 == 0:
            pol_c = PolicySpec(0.3, 0.5, 0.7, 1.0, mode="stoch_pg", pg_weights=W.copy())
            L_c, _, rho_c, _ = calibrate_on_tape(OPT_TAPE_NORM, pol_c, lo=14.4, hi=17.4, tol=0.30, max_iter=7)
        # Vectorized batch of 16 trajectories per fault (64 total)
        grad_W = np.zeros_like(W)
        all_rets = []
        for sc in ["mean", "sparse", "variance", "local_mix"]:
            tp = OPT_TAPES_FAULT[sc]
            bids = rng.integers(0, N_SCR, size=16)
            ms_b = tp.max_score[bids]  # (16, 70)
            mi_b = tp.max_pos_inc[bids]
            nb = 16
            t_el = np.zeros(nb); ph = np.full(nb, 8.0)
            sc_v = np.zeros(nb); inc_v = np.zeros(nb)
            alive = np.ones(nb, dtype=bool)
            g_lp = np.zeros((nb, 4, 3))
            for t in range(35):
                if not alive.any(): break
                ac = np.flatnonzero(alive)
                ft = np.column_stack([np.ones(ac.size), sc_v[ac] / L_c, inc_v[ac] / (np.maximum(ph[ac], 1.0) * L_c)])
                lg = ft @ W.T
                lg -= lg.max(axis=1, keepdims=True)
                pr = np.exp(lg); pr /= pr.sum(axis=1, keepdims=True)
                u = rng.random(ac.size)[:, None]
                ai = np.clip((u > np.cumsum(pr, axis=1)).sum(axis=1), 0, 3)
                oh = -pr; oh[np.arange(ac.size), ai] += 1.0
                g_lp[ac] += oh[:, :, None] * ft[:, None, :]
                hs = np.full(ac.size, 4.0) if t == 0 else acts[ai]
                t_el[ac] += hs; ph[ac] = hs
                sc_v[ac] = ms_b[ac, t]; inc_v[ac] = mi_b[ac, t]
                alive[ac[sc_v[ac] >= L_c]] = False
            ret_b = -(t_el / FSI4_REF[sc]) - lam_rho * max(0.0, rho_c - TARGET_RHO0)
            all_rets.append(ret_b)
            grad_W += np.einsum("n,nij->ij", ret_b - baseline, g_lp)
        baseline = 0.85 * baseline + 0.15 * float(np.mean(all_rets))
        gn = np.linalg.norm(grad_W)
        if gn > 1e-8: W += lr * (grad_W / max(gn, 1.0))
        W[0, 0] += 2.0 * (rho_c - TARGET_RHO0)
        lam_rho = float(np.clip(lam_rho + 6.0 * (rho_c - TARGET_RHO0), 0.0, 80.0))

        if ep % 25 == 0 or ep in BUDGETS:
            pol_d = PolicySpec(0.3, 0.5, 0.7, 1.0, mode="stoch_pg", pg_weights=W.copy())
            L_d, _, rho_d, _ = calibrate_on_tape(OPT_TAPE_NORM, pol_d, lo=14.4, hi=17.4, tol=0.25, max_iter=8)
            if rho_d <= TARGET_RHO0 + 0.003:
                rels = [eval_on_tape(OPT_TAPES_FAULT[sc], pol_d, L_d)[0] / FSI4_REF[sc] for sc in ["mean", "sparse", "variance", "local_mix"]]
                rels.append(eval_gradual_fast(pol_d, L_d) / FSI4_REF["gradual"])
                mr = float(np.mean(rels))
                if mr < b_pg: b_pg, p_pg = mr, pol_d
        if ep in BUDGETS: c_pg[ep] = b_pg if b_pg < 1e8 else 1.01
    for b in BUDGETS:
        s_rows.append({"Solver": "Episodic REINFORCE", "Family": "Trend-aware", "Seed": sd, "Budget": b, "RelObj": c_pg[b]})
    pg_best = (b_pg, p_pg)
    print(f"  Seed {sd} finished | DE-Trend={tr_best[0]:.4f}, DE-Score={sc_best[0]:.4f}, CMA-ES={c_cm[500]:.4f}, RS={c_rs[500]:.4f}, PG={b_pg:.4f}")
    return s_rows, tr_best, sc_best, pg_best


t_s1 = time.perf_counter()
with ThreadPoolExecutor(max_workers=2) as ex:
    results = list(ex.map(run_one_seed, OPT_SEEDS))

rows_all, de_tr_win, de_sc_win, pg_win = [], [], [], []
for sr, trb, scb, pgb in results:
    rows_all.extend(sr)
    if trb[1] is not None: de_tr_win.append(trb)
    if scb[1] is not None: de_sc_win.append(scb)
    if pgb[1] is not None: pg_win.append(pgb)

# Discretized MDP Dynamic Programming solver
gs, gd = 16, 8
L_ref = L_FSI4_TAPE
n_st = gs * gd
P0 = np.full((n_st, n_st), 1e-5); abs0 = np.full(n_st, 1e-5)
P1 = np.full((n_st, n_st), 1e-5); abs1 = np.full(n_st, 1e-5)
def idx_fn(sv, dv):
    return np.clip((sv * gs).astype(int), 0, gs - 1) * gd + np.clip((dv / 0.25 * gd).astype(int), 0, gd - 1)
ms0, mi0 = OPT_TAPE_NORM.max_score[:, :220], OPT_TAPE_NORM.max_pos_inc[:, :220]
for t in range(ms0.shape[1] - 1):
    al = ms0[:, t] < L_ref
    if not al.any(): continue
    ci = idx_fn(ms0[al, t] / L_ref, mi0[al, t] / (4.0 * L_ref))
    ns = ms0[al, t + 1] >= L_ref
    np.add.at(abs0, ci[ns], 1.0)
    if (~ns).any():
        ni = idx_fn(ms0[al, t + 1][~ns] / L_ref, mi0[al, t + 1][~ns] / (4.0 * L_ref))
        np.add.at(P0, (ci[~ns], ni), 1.0)
P0 /= (P0.sum(axis=1) + abs0)[:, None]
for sc in ["mean", "sparse", "variance", "local_mix"]:
    ms1, mi1 = OPT_TAPES_FAULT[sc].max_score[:, :60], OPT_TAPES_FAULT[sc].max_pos_inc[:, :60]
    for t in range(ms1.shape[1] - 1):
        al = ms1[:, t] < L_ref
        if not al.any(): continue
        ci = idx_fn(ms1[al, t] / L_ref, mi1[al, t] / (4.0 * L_ref))
        ns = ms1[al, t + 1] >= L_ref
        np.add.at(abs1, ci[ns], 1.0)
        if (~ns).any():
            ni = idx_fn(ms1[al, t + 1][~ns] / L_ref, mi1[al, t + 1][~ns] / (4.0 * L_ref))
            np.add.at(P1, (ci[~ns], ni), 1.0)
P1 /= (P1.sum(axis=1) + abs1)[:, None]
occ0 = np.linalg.solve(np.eye(n_st) - P0.T, np.eye(n_st)[:, 0])
occ1 = np.linalg.solve(np.eye(n_st) - P1.T, np.eye(n_st)[:, 0])
ratio_mono = np.maximum.accumulate(np.maximum.accumulate((occ1 / np.maximum(occ0, 1e-9)).reshape(gs, gd), axis=0), axis=1)
flat_v = np.sort(ratio_mono.ravel())
rng_m = np.random.default_rng(8888)
mdp_obj, Pol_MDP = 1e9, None
for _ in range(70):
    q2, q3 = np.sort(rng_m.uniform(0.45, 0.96, size=2))
    lo_q, hi_q = 0.05, q2 - 0.02
    pol_c, L_c, rho_c = None, L_ref, 0.25
    for _ in range(8):
        mq = 0.5 * (lo_q + hi_q)
        tbl = np.full((gs, gd), 8.0)
        tbl[ratio_mono >= np.quantile(flat_v, mq)] = 4.0
        tbl[ratio_mono >= np.quantile(flat_v, q2)] = 2.0
        tbl[ratio_mono >= np.quantile(flat_v, q3)] = 1.0
        tbl[0, 0] = 8.0
        pt = PolicySpec(0.3, 0.5, 0.7, 1.0, mode="mdp", mdp_table=tbl)
        Lt, _, rhot, _ = calibrate_on_tape(OPT_TAPE_NORM, pt, lo=14.4, hi=17.4, tol=0.25, max_iter=8)
        pol_c, L_c, rho_c = pt, Lt, rhot
        if abs(rhot - TARGET_RHO0) <= 0.0015: break
        if rhot > TARGET_RHO0: lo_q = mq
        else: hi_q = mq
    if pol_c is not None and rho_c <= TARGET_RHO0 + 0.003:
        rels = [eval_on_tape(OPT_TAPES_FAULT[sc], pol_c, L_c)[0] / FSI4_REF[sc] for sc in ["mean", "sparse", "variance", "local_mix"]]
        rels.append(eval_gradual_fast(pol_c, L_c) / FSI4_REF["gradual"])
        mr = float(np.mean(rels))
        if mr < mdp_obj: mdp_obj, Pol_MDP = mr, pol_c

df_s1 = pd.DataFrame(rows_all)
df_s1.to_csv(OUT_DIR / "study1_solver_10seeds.csv", index=False)
s1_sum = df_s1.groupby(["Solver", "Family", "Budget"])["RelObj"].agg(["mean", "std", "min", "max"]).reset_index()
s1_sum.to_csv(OUT_DIR / "study1_solver_summary.csv", index=False)
print(f"\n=== STEP 1 FINISHED IN {time.perf_counter()-t0:.2f}s | MDP RelObj={mdp_obj:.4f} ===")
print(s1_sum.to_string(index=False))

de_tr_win.sort(key=lambda t: t[0])
de_sc_win.sort(key=lambda t: t[0])
pg_win.sort(key=lambda t: t[0])
with open(OUT_DIR / "step1_winners.pkl", "wb") as fp:
    pickle.dump({
        "raw_tr": de_tr_win[0][1], "raw_sc": de_sc_win[0][1],
        "Pol_PG": pg_win[0][1], "Pol_MDP": Pol_MDP, "mdp_obj": mdp_obj,
    }, fp)
