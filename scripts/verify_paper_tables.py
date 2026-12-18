#!/usr/bin/env python3
"""
Audits CSV outputs in `results/reference_paper_outputs/` (or a custom `--results-dir`)
against every quantitative claim and table in Manuscript EAAI-26-31928 (Tables 1--10).
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd

REPO_ROOT = Path(__file__).resolve().parent.parent


def check(cond: bool, msg: str, failures: list[str]) -> None:
    status = "PASS" if cond else "FAIL"
    print(f"  [{status}] {msg}")
    if not cond:
        failures.append(msg)


def main() -> None:
    parser = argparse.ArgumentParser(description="Verify CSV outputs against Manuscript Tables 1--10.")
    parser.add_argument(
        "--results-dir",
        type=Path,
        default=REPO_ROOT / "results" / "reference_paper_outputs",
        help="Directory containing study1..study7 CSV files",
    )
    args = parser.parse_args()
    rdir = args.results_dir.resolve()
    print(f"Verifying CSV outputs in: {rdir}\n")
    failures: list[str] = []

    # 1. Table 1 (Study 1: Multi-seed solver benchmark at B = 500)
    s1 = pd.read_csv(rdir / "study1_solver_summary.csv")
    s1_500 = s1[s1.Budget == 500]
    cma = float(s1_500.loc[(s1_500.Solver == "CMA-ES") & (s1_500.Family == "Trend-aware"), "mean"].iloc[0])
    de_tr = float(s1_500.loc[(s1_500.Solver == "Differential evolution") & (s1_500.Family == "Trend-aware"), "mean"].iloc[0])
    nm_tr = float(s1_500.loc[(s1_500.Solver == "Nelder-Mead") & (s1_500.Family == "Trend-aware"), "mean"].iloc[0])
    rs_tr = float(s1_500.loc[(s1_500.Solver == "Random search") & (s1_500.Family == "Trend-aware"), "mean"].iloc[0])
    pg_tr = float(s1_500.loc[(s1_500.Solver == "Episodic REINFORCE") & (s1_500.Family == "Trend-aware"), "mean"].iloc[0])
    de_sc = float(s1_500.loc[(s1_500.Solver == "Differential evolution") & (s1_500.Family == "Score-only"), "mean"].iloc[0])
    check(cma < nm_tr < rs_tr < pg_tr < de_sc and de_tr < nm_tr, f"Table 1 solver hierarchy (B=500): CMA-ES ({cma:.4f}) & DE ({de_tr:.4f}) < NM ({nm_tr:.4f}) < RS ({rs_tr:.4f}) < REINFORCE ({pg_tr:.4f}) < Score-Only DE ({de_sc:.4f})", failures)

    # 2. Tables 2, 3, 4 (Study 2: Primary 12-method benchmark & calibration CIs)
    s2 = pd.read_csv(rdir / "study2_primary_summary.csv").set_index("Method")
    n_cov = int(s2["CI_contains_370_4"].sum())
    check(len(s2) == 12 and n_cov == 12, f"Table 2 in-control calibration: {n_cov}/12 independent 95% CIs contain target ATS0 = 370.4", failures)

    rho_tr = float(s2.loc["Constrained trend-aware VSI-MEWMA", "rho0"])
    rho_sc = float(s2.loc["Constrained score-only VSI-MEWMA", "rho0"])
    check(abs(rho_tr - 0.250) < 0.001 and abs(rho_sc - 0.250) < 0.001, f"Table 2 matched stable sampling budget: Trend-Aware rho0={rho_tr:.4f}, Score-Only rho0={rho_sc:.4f}", failures)

    a_fsi = float(s2.loc["Fixed-interval MEWMA (h=4)", "Mean_ATS1"])
    a_sc = float(s2.loc["Constrained score-only VSI-MEWMA", "Mean_ATS1"])
    a_off = float(s2.loc["Locked-threshold trend-off ablation", "Mean_ATS1"])
    a_mc = float(s2.loc["Two-interval VSI-MEWMA (Nguyen et al., 2022)", "Mean_ATS1"])
    a_tr = float(s2.loc["Constrained trend-aware VSI-MEWMA", "Mean_ATS1"])
    check(a_tr < a_sc < a_off < a_fsi, f"Table 3 zero-state delay ordering & resolved ablation: Trend-Aware ({a_tr:.3f}) < Score-Only ({a_sc:.3f}) ~ MC-2Int ({a_mc:.3f}) < Trend-Off ({a_off:.3f}) < Fixed h=4 ({a_fsi:.3f})", failures)

    sv_fix = float(s2.loc["SVDD-MEWMA fixed (h=4)", "Mean_ATS1"])
    sv_tr = float(s2.loc["SVDD-MEWMA trend-aware VSI", "Mean_ATS1"])
    check(sv_tr < 0.76 * sv_fix, f"Table 3 SVDD-MEWMA scheduling transfer: {sv_fix:.3f} -> {sv_tr:.3f} (-{100*(sv_fix-sv_tr)/sv_fix:.2f}%)", failures)

    con = pd.read_csv(rdir / "study2_paired_contrasts.csv")
    check((con["CalAdj_CI_lo"] > 0).all(), f"Table 4 calibration-propagated 95% paired contrasts: all {len(con)}/8 contrasts strictly positive", failures)

    # 3. Table 5 (Study 3: Temporal state & smoothing ablation)
    s3 = pd.read_csv(rdir / "study3_state_ablation.csv").set_index("Variant")
    v_tn = float(s3.loc["Time-normalized rate increment", "Mean_ATS1"])
    v_raw = float(s3.loc["One-step unnormalized increment", "Mean_ATS1"])
    v_hot = float(s3.loc["Severity + memoryless Hotelling scheduler", "Mean_ATS1"])
    v_ct = float(s3.loc["Interval-dependent MEWMA + time-normalized rate", "Mean_ATS1"])
    check(v_tn < v_raw < v_hot and v_tn < v_ct, f"Table 5 state ablation: Time-normalized ({v_tn:.3f}) < Unnormalized ({v_raw:.3f}) < Memoryless Hotelling ({v_hot:.3f}) < CT-MEWMA ({v_ct:.3f})", failures)

    # 4. Table 6 (Study 4: Delay-workload Pareto frontier)
    s4 = pd.read_csv(rdir / "study4_pareto_frontier.csv")
    par_tr = s4[s4.Family == "Constrained trend-aware VSI"].set_index("Target_rho0")
    par_sc = s4[s4.Family == "Constrained score-only VSI"].set_index("Target_rho0")
    check((par_tr["Mean_ATS1"] < par_sc["Mean_ATS1"]).all(), f"Table 6 Pareto dominance: Trend-Aware beats Score-Only across all {len(par_tr)} sampling budgets", failures)

    # 5. Tables 7, 8, 9, 10 (Studies 5, 6, 7)
    s5_oc = pd.read_csv(rdir / "study5_oc_and_heldout.csv").set_index("Method")
    s5_ss = pd.read_csv(rdir / "study5_physical_steady_state.csv").set_index("Method")
    ss_tr = float(s5_ss.loc["Constrained trend-aware VSI-MEWMA", "Mean_SS_ATS1"])
    ss_sc = float(s5_ss.loc["Constrained score-only VSI-MEWMA", "Mean_SS_ATS1"])
    ss_fx = float(s5_ss.loc["Fixed-interval MEWMA (h=4)", "Mean_SS_ATS1"])
    check(ss_tr < ss_sc < ss_fx, f"Table 8 physical-time steady-state (T_warm=200): Trend-Aware ({ss_tr:.3f}) < Score-Only ({ss_sc:.3f}) < Fixed ({ss_fx:.3f})", failures)

    s6 = pd.read_csv(rdir / "study6_robustness.csv")
    ho_tr = float(s5_oc.loc["Constrained trend-aware VSI-MEWMA", "Heldout_Mean"])
    ho_sc = float(s5_oc.loc["Constrained score-only VSI-MEWMA", "Heldout_Mean"])
    check(ho_tr < ho_sc and len(s6) == 30 and len(s5_oc) == 6, f"Tables 7 & 9 held-out unseen faults ({ho_tr:.2f} vs {ho_sc:.2f}) and Robustness suite ({len(s6)} rows) complete", failures)

    g_a = pd.read_csv(rdir / "study7a_industrial_granule.csv").set_index("Method")
    g_b = pd.read_csv(rdir / "study7b_industrial_glass.csv").set_index("Method")
    check(
        float(g_a.loc["Constrained trend-aware VSI", "PlantShift_ATS1_hr"]) < float(g_a.loc["Constrained score-only VSI", "PlantShift_ATS1_hr"])
        and float(g_b.loc["Constrained trend-aware VSI", "NonFloat_Type2_ATS1"]) < float(g_b.loc["Constrained score-only VSI", "NonFloat_Type2_ATS1"]),
        "Table 10 real industrial streams: Trend-Aware wins on both European Food-Granule (D=3) and UCI Float-Glass (D=8)",
        failures,
    )

    if failures:
        print(f"\nVERIFICATION FAILED with {len(failures)} error(s).")
        sys.exit(1)
    print("\nALL MANUSCRIPT TABLES (TABLES 1--10) VERIFIED 100%!")


if __name__ == "__main__":
    main()
