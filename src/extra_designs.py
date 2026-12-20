"""Calibration for the ablation, workload and interval-set comparisons.
The methods follow the original routines in src/study3_7_extensions.py at
the commit cited in README.md, adapted to start from archived policies.
"""
import numpy as np
from src.core import (PolicySpec, DET_CT_MEWMA, DET_MEWMA3, build_score_tape,
                      calibrate_on_tape, simulate_online, TARGET_RHO0, TARGET_ATS0)
from replay_locked import summary, controls
Pol_Trend, _, L_tr_new = controls(summary.iloc[11])
Pol_Score, _, L_sc = controls(summary.iloc[9])
u2_tr, u1_tr, w_tr = Pol_Trend.c2 - Pol_Trend.c4, Pol_Trend.c1 - Pol_Trend.c2, Pol_Trend.w
u2_sc, u1_sc = Pol_Score.c2 - Pol_Score.c4, Pol_Score.c1 - Pol_Score.c2

TAPE_M3 = build_score_tape(DET_MEWMA3, "normal", n_traj=12000, t_max=1200, seed=9055)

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


def state_designs():
    """Calibrate the three auxiliary variants, retaining both primary rules."""
    Pol_RawInc, L_RawInc = match_rho_and_cal(u2_tr, u1_tr, 1.15, "raw_inc", tape=TAPE_M3, det=DET_MEWMA3)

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
        ("Score-only 3-scale MEWMA", Pol_Score, DET_MEWMA3, L_sc),
        ("Severity + memoryless Hotelling scheduler", None, DET_MEWMA3, L_hot),
        ("One-step unnormalized increment", Pol_RawInc, DET_MEWMA3, L_RawInc),
        ("Time-normalized rate increment", Pol_Trend, DET_MEWMA3, L_tr_new),
        ("Interval-dependent MEWMA + time-normalized rate", Pol_CT, DET_CT_MEWMA, L_CT),
    ]
    return STATE_VARIANTS, c4_hot
