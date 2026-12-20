#!/usr/bin/env python3
"""Unified verification, simulation, and manuscript-table export CLI.

Repository: https://github.com/KDucTran/constrained-vsi-coda
Paper: Constrained differential evolution for explainable adaptive sampling
       in compositional process monitoring (EAAI-26-31928)

Commands:
  python run_pipeline.py verify
      Compile the C backend (if gcc/clang is available) and verify all numerical
      identities, alarm-limit interpolations, 19.2M threshold explanations,
      paired t and Fieller intervals, Phase-I refits, random-onset contrasts,
      and case-study replays from the block outputs in seconds.

  python run_pipeline.py export-tables
      Generate standardized CSV tables matching Tables 2--14 and Figure 1 of
      the revised manuscript under results/manuscript_tables/.

  python run_pipeline.py run --suite <name> [--workers N]
      Re-run the Monte Carlo simulations from scratch to recompute and update
      the archived block/summary CSVs, then verify and re-export tables.
"""
from __future__ import annotations

import argparse
import os
import subprocess
import sys
import tempfile
from pathlib import Path

for _env_key in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[_env_key] = "1"

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
S1 = ROOT / "revision_s1"
TABLES_OUT = ROOT / "results" / "manuscript_tables"


def _run_py(script: Path, args: list[str] | None = None, cwd: Path | None = None) -> None:
    cmd = [sys.executable, "-B", str(script), *(args or [])]
    env = {**os.environ, "OPENBLAS_NUM_THREADS": "1", "OMP_NUM_THREADS": "1", "MKL_NUM_THREADS": "1"}
    print(f"==> Running: {' '.join(str(x) for x in cmd)}", flush=True)
    res = subprocess.run(cmd, cwd=str(cwd or script.parent), env=env)
    if res.returncode != 0:
        raise SystemExit(f"Failed ({res.returncode}): {' '.join(str(x) for x in cmd)}")


def cmd_verify() -> None:
    """Run deterministic fast verification checks across all revised analyses."""
    sys.path.insert(0, str(ROOT))
    from src.core import _load_or_compile_fast_tape

    c_lib = _load_or_compile_fast_tape()
    c_status = "compiled and loaded (build/libfasttape)" if c_lib is not None else "unavailable (NumPy fallback)"
    print(f"[1/5] C tape acceleration backend: {c_status}")

    print("[2/5] Verifying primary common-limit calibration, 19.2M decision explanations, Phase-I refits, random onset & secondary tables...")
    _run_py(S1 / "verify.py", cwd=S1)

    print("[3/5] Verifying Fieller ratio confidence intervals & random-onset residual-wait decomposition...")
    _run_py(S1 / "percentages.py", cwd=S1)
    _run_py(S1 / "onset" / "decompose.py", cwd=S1 / "onset")

    print("[4/5] Verifying 12-policy aggregate block contrasts...")
    _run_py(ROOT / "audit_aggregates.py", cwd=ROOT)

    print("[5/5] Verifying particle-size 40-row replay conventions against archived trace...")
    from revision_s1.particle.particle_followup import experiment as particle_experiment

    observed_pf = particle_experiment(ROOT / "data", S1 / "secondary" / "particle.csv")
    expected_pf = pd.read_csv(S1 / "particle" / "particle_followup.csv")
    pd.testing.assert_frame_equal(observed_pf, expected_pf)
    print("Particle 40-row replay check passed (12/12 configurations exact).")
    print("\nALL VERIFICATION CHECKS PASSED.")


def cmd_export_tables() -> None:
    """Export standardized CSVs for Tables 2--14 and Figure 1 into results/manuscript_tables/."""
    TABLES_OUT.mkdir(parents=True, exist_ok=True)

    # Table 2: Solver screening by search budget
    ss = pd.read_csv(S1 / "secondary" / "search_summary.csv")
    fam_map = {"Rate": "Trend-aware", "Score only": "Score-only"}
    ss["Policy_family"] = ss["Family"].map(lambda x: fam_map.get(x, x))
    piv = ss.pivot(index=["Solver", "Policy_family"], columns="Budget", values="mean")
    disp = ss[ss["Budget"] == 500].set_index(["Solver", "Policy_family"])["standard_deviation"]
    t2 = piv[[50, 100, 250, 500]].copy()
    t2.columns = ["Budget_50", "Budget_100", "Budget_250", "Budget_500"]
    t2["Dispersion_SD_at_500"] = disp
    t2 = t2.reset_index().rename(columns={"Solver": "Search"})
    order_t2 = [
        ("Covariance adaptation", "Trend-aware"),
        ("Differential evolution", "Trend-aware"),
        ("Nelder-Mead", "Trend-aware"),
        ("Random search", "Trend-aware"),
        ("Differential evolution", "Score-only"),
        ("Policy gradient", "Trend-aware"),
    ]
    t2["_ord"] = t2.apply(
        lambda r: next((i for i, (s, f) in enumerate(order_t2) if s[:6] == r["Search"][:6] and f == r["Policy_family"]), 99),
        axis=1,
    )
    t2 = t2.sort_values("_ord").drop(columns="_ord")
    t2.to_csv(TABLES_OUT / "Table_02_solver_screening.csv", index=False)

    # Table 3 & Table 4: Primary common-limit in-control validation & startup detection delay
    ps = pd.read_csv(S1 / "primary" / "precision_summary.csv")
    pol_names = {
        "Fixed": "Fixed 4",
        "Two": "Two-interval",
        "Score": "Score-only",
        "Linear": "Linear program",
        "First": "Startup-matched",
        "Trend": "Trend-aware",
    }
    pol_order = ["Fixed", "Two", "Score", "Linear", "First", "Trend"]

    def _metric(pol: str, met: str) -> tuple[float, float, float]:
        row = ps[(ps["Comparison"] == pol) & (ps["Metric"] == met)].iloc[0]
        return float(row["Mean"]), float(row["Low95"]), float(row["High95"])

    t3_rows = []
    for key in pol_order:
        ats, ats_lo, ats_hi = _metric(key, "ATS0")
        rho, rho_lo, rho_hi = _metric(key, "Rate")
        p8, _, _ = _metric(key, "p8")
        p4, _, _ = _metric(key, "p4")
        p2, _, _ = _metric(key, "p2")
        p1, _, _ = _metric(key, "p1")
        t3_rows.append({
            "Policy": pol_names[key],
            "ATS0": ats,
            "ATS0_CI95_low": ats_lo,
            "ATS0_CI95_high": ats_hi,
            "rho0": rho,
            "rho0_CI95_low": 0.25 if key == "Fixed" else rho_lo,
            "rho0_CI95_high": 0.25 if key == "Fixed" else rho_hi,
            "p8_pct": 100.0 * p8,
            "p4_pct": 100.0 * p4,
            "p2_pct": 100.0 * p2,
            "p1_pct": 100.0 * p1,
        })
    pd.DataFrame(t3_rows).to_csv(TABLES_OUT / "Table_03_in_control_validation.csv", index=False)

    fixed_faults = {f: _metric("Fixed", f)[0] for f in ("Mean", "Sparse", "Dispersion", "Mixture", "Drift")}
    t4_rows = []
    for key in pol_order:
        fvals = {f: _metric(key, f)[0] for f in ("Mean", "Sparse", "Dispersion", "Mixture", "Drift")}
        dbar, _, _ = _metric(key, "Mean_delay")
        nbar, _, _ = _metric(key, "Mean_assays")
        j_rel = float(np.mean([fvals[f] / fixed_faults[f] for f in fixed_faults]))
        t4_rows.append({
            "Policy": pol_names[key],
            "Shift": fvals["Mean"],
            "Sparse": fvals["Sparse"],
            "Dispersion": fvals["Dispersion"],
            "Mixture": fvals["Mixture"],
            "Drift": fvals["Drift"],
            "D_bar": dbar,
            "J_rel": j_rel,
            "N_bar": nbar,
        })
    pd.DataFrame(t4_rows).to_csv(TABLES_OUT / "Table_04_startup_detection_delay.csv", index=False)

    # Table 5: Threshold explanations and decision counts
    dc = pd.read_csv(S1 / "primary" / "precision_decision_counts.csv")
    dc["Regime"] = np.where(dc["case"] == "Stable", "Stable", "Faults")
    dc["Wait"] = np.where(dc["phase"] == "first", "h_2", "h_3 onward")
    t5_rows = []
    for regime in ("Stable", "Faults"):
        for wait in ("h_2", "h_3 onward"):
            sub = dc[(dc["Regime"] == regime) & (dc["Wait"] == wait)]
            decs = int(sub["decisions"].sum())
            chg = int(sub["changed"].sum())
            units = int(sub["units"].sum())
            t5_rows.append({
                "Regime": regime,
                "Wait": wait,
                "Decisions": decs,
                "Crossed_c4": int(sub["c4"].sum()),
                "Crossed_c2": int(sub["c2"].sum()),
                "Crossed_c1": int(sub["c1"].sum()),
                "Changed_pct": 100.0 * chg / decs,
                "Mean_a_t": units / decs,
            })
    pd.DataFrame(t5_rows).to_csv(TABLES_OUT / "Table_05_growth_term_decisions.csv", index=False)

    # Table 6: Startup delay decomposition
    pfs = pd.read_csv(S1 / "primary" / "precision_first_summary.csv")
    scen_map = {
        "Mean": "Mean shift",
        "Sparse": "Sparse",
        "Dispersion": "Dispersion",
        "Mixture": "Mixture",
        "Drift": "Drift",
        "Mean_delay": "Average",
    }
    t6_rows = []
    for sc_key, sc_label in scen_map.items():
        sub = pfs[pfs["Scenario"] == sc_key].set_index("Contrast")["Mean"]
        t6_rows.append({
            "Fault": sc_label,
            "First_followup_B_j": float(sub["First_wait_saving"]),
            "Later_waits": float(sub["Later_score_minus_trend"]),
            "D_S_minus_D_T": float(sub["Score_minus_trend"]),
            "D_C_minus_D_T": float(sub["Startup_minus_trend"]),
        })
    pd.DataFrame(t6_rows).to_csv(TABLES_OUT / "Table_06_startup_time_decomposition.csv", index=False)

    # Table 7: Phase-I reference refits
    rf = pd.read_csv(S1 / "refits" / "refit_summary.csv")
    c_map = {
        "Score_minus_trend": "D_bar^S - D_bar^T",
        "Score_minus_startup": "D_bar^S - D_bar^C",
        "Startup_minus_trend": "D_bar^C - D_bar^T",
        "Recovered_percent": "Recovered share (%)",
    }
    t7 = rf[rf["Contrast"].isin(c_map)].copy()
    t7["Contrast"] = t7["Contrast"].map(c_map)
    t7 = t7.rename(columns={"SD": "Standard_deviation"})[
        ["Contrast", "Mean", "Standard_deviation", "Minimum", "Median", "Maximum"]
    ]
    t7.to_csv(TABLES_OUT / "Table_07_phase1_reference_refits.csv", index=False)

    # Table 8: Random onset during ongoing production
    ons = pd.read_csv(S1 / "onset" / "onset_summary.csv")
    on_map = [
        ("fixed", "Fixed 4"),
        ("two_interval", "Two-interval"),
        ("score_only", "Score-only"),
        ("matched", "Startup-matched"),
        ("trend", "Trend-aware"),
    ]
    t8_rows = []
    for m_key, m_label in on_map:
        sub = ons[ons["method"] == m_key].set_index("metric")["estimate"]
        t8_rows.append({
            "Policy": m_label,
            "Residual": float(sub["residual"]),
            "Shift": float(sub["mean_shift"]),
            "Sparse": float(sub["sparse"]),
            "Dispersion": float(sub["dispersion"]),
            "Mixture": float(sub["mixture"]),
            "Drift": float(sub["gradual"]),
            "D_bar": float(sub["delay"]),
            "N_bar": float(sub["assays"]),
        })
    pd.DataFrame(t8_rows).to_csv(TABLES_OUT / "Table_08_ongoing_random_onset.csv", index=False)

    # Table 9: Additional policies with individually fitted limits
    rps = pd.read_csv(S1 / "review_primary" / "results" / "summary.csv").set_index("method")
    t9_map = [
        ("fixed2", "Fixed 2"),
        ("zones", "Heuristic thresholds"),
        ("instant", "Hotelling"),
        ("grid", "Transition grid"),
        ("gradient", "Policy gradient"),
        ("rate_off", "Growth switched off"),
        ("kernel_fixed", "Kernel, fixed 4"),
        ("kernel_rate", "Kernel, trend-aware"),
    ]
    t9_rows = []
    for k, label in t9_map:
        r = rps.loc[k]
        t9_rows.append({
            "Policy": label,
            "ATS0": float(r["ATS0"]),
            "ATS0_CI95_low": float(r["ATS0_lower95"]),
            "ATS0_CI95_high": float(r["ATS0_upper95"]),
            "rho0": float(r["rho0"]),
            "D_bar": float(r["delay"]),
            "D_bar_CI95_low": float(r["delay_lower95"]),
            "D_bar_CI95_high": float(r["delay_upper95"]),
            "N_bar": float(r["assays"]),
        })
    pd.DataFrame(t9_rows).to_csv(TABLES_OUT / "Table_09_additional_detectors.csv", index=False)

    # Table 10: Sensitivity to scheduling variable and filter
    st = pd.read_csv(S1 / "secondary" / "states.csv")
    v_map = {
        "Score only": "Score-only",
        "Instantaneous term": "Hotelling term",
        "Raw rise": "Raw rise",
        "Rate": "Trend-aware",
        "Varying memory": "Varying memory",
    }
    st["Variant"] = st["Variant"].map(lambda x: v_map.get(x, x))
    st = st.rename(columns={
        "mean_shift": "Shift",
        "sparse": "Sparse",
        "dispersion": "Dispersion",
        "mixture": "Mixture",
        "drift": "Drift",
        "delay": "D_bar",
    })[["Variant", "ATS0", "rho0", "Shift", "Sparse", "Dispersion", "Mixture", "Drift", "D_bar"]]
    st.to_csv(TABLES_OUT / "Table_10_state_and_filter_variants.csv", index=False)

    # Table 11 & Figure 1: Empirical delay-workload trade-off
    wk = pd.read_csv(S1 / "secondary" / "workload.csv")
    wk_clean = wk.copy()
    wk_clean["Policy"] = wk_clean["Family"].map({"Score only": "Score-only", "Rate": "Trend-aware", "Fixed": "Fixed interval"}).fillna(wk_clean["Family"])
    wk_clean.to_csv(TABLES_OUT / "Figure_01_delay_workload_curves.csv", index=False)

    ad = wk[wk["Family"].isin(["Score only", "Rate"])]
    t11_rows = []
    for target in sorted(ad["target"].unique()):
        sc = ad[(ad["target"] == target) & (ad["Family"] == "Score only")].iloc[0]
        tr = ad[(ad["target"] == target) & (ad["Family"] == "Rate")].iloc[0]
        t11_rows.append({
            "Target_rho0": float(target),
            "Score_only_rho0": float(sc["rho0"]),
            "Score_only_ATS0": float(sc["ATS0"]),
            "Score_only_D_bar": float(sc["delay"]),
            "Trend_aware_rho0": float(tr["rho0"]),
            "Trend_aware_ATS0": float(tr["ATS0"]),
            "Trend_aware_D_bar": float(tr["delay"]),
        })
    pd.DataFrame(t11_rows).to_csv(TABLES_OUT / "Table_11_delay_workload_calibration.csv", index=False)

    # Table 12: Held-out standardized shifts and unseen mechanisms (standardized V3 labels!)
    un = pd.read_csv(S1 / "secondary" / "unseen.csv")
    m12_map = {
        "Fixed 4": "Fixed 4",
        "Heuristic": "Heuristic",
        "Two intervals": "Two-interval",
        "Kernel rate": "Kernel, trend-aware",
        "Score only": "Score-only",
        "Rate": "Trend-aware",
    }
    un["Policy"] = un["Method"].map(lambda x: m12_map.get(x, x))
    t12 = un.rename(columns={
        "cycle": "Cycle",
        "shear": "Covariance",
        "compound": "Compound",
        "three_fault_mean": "Mean_three_mechanisms",
    })[[
        "Policy", "delta_0.25", "delta_0.50", "delta_0.75", "delta_1.00",
        "delta_1.50", "delta_2.00", "Cycle", "Covariance", "Compound", "Mean_three_mechanisms",
    ]]
    t12.to_csv(TABLES_OUT / "Table_12_heldout_shifts_and_mechanisms.csv", index=False)

    # Table 13: Departures from the stable model (standardized superscripts rho_0^S, rho_0^T, D_bar^F, D_bar^S, D_bar^T)
    sr = pd.read_csv(S1 / "secondary" / "stress.csv")
    t13_rows = []
    for cond in sr["condition"].unique():
        sub = sr[sr["condition"] == cond].set_index("method")
        t13_rows.append({
            "Condition": cond,
            "Unadjusted_ATS0_T": float(sub.loc["Rate", "original_ATS0"]),
            "Refitted_ATS0_min": float(sub["ATS0"].min()),
            "Refitted_ATS0_max": float(sub["ATS0"].max()),
            "rho0^S": float(sub.loc["Score only", "rho0"]),
            "rho0^T": float(sub.loc["Rate", "rho0"]),
            "D_bar^F": float(sub.loc["Fixed 4", "delay"]),
            "D_bar^S": float(sub.loc["Score only", "delay"]),
            "D_bar^T": float(sub.loc["Rate", "delay"]),
        })
    pd.DataFrame(t13_rows).to_csv(TABLES_OUT / "Table_13_model_departure_stress.csv", index=False)

    # Table 14: Particle-size and glass composition experiments
    pa_df = pd.read_csv(S1 / "secondary" / "particle.csv")
    gl7_df = pd.read_csv(S1 / "secondary" / "glass.csv")
    gl4_df = pd.read_csv(S1 / "secondary" / "glass_positive_subcomposition.csv")
    p14_map = {"Fixed 4": "Fixed 4", "Score only": "Score-only", "Rate": "Trend-aware"}
    t14_rows = []
    for r in pa_df.itertuples():
        t14_rows.append({
            "Example": "Particle sizes",
            "Policy": p14_map.get(r.Method, r.Method),
            "L": r.L,
            "ATS0": r.ATS0_hr,
            "rho0": r.rho0_per_hr,
            "Primary_delay": r.Shift_ATS1_hr,
            "Secondary_result": f"{int(r.Replay_assays)} assays, row {int(r.Signal_row)}",
        })
    for label, gdf in [("Glass, seven parts", gl7_df), ("Glass, four parts", gl4_df)]:
        for r in gdf.itertuples():
            t14_rows.append({
                "Example": label,
                "Policy": p14_map.get(r.Method, r.Method),
                "L": r.L,
                "ATS0": r.ATS0,
                "rho0": r.rho0,
                "Primary_delay": r.NonFloat_Type2_ATS1,
                "Secondary_result": f"{r.Specialty_ATS1:.3f}",
            })
    pd.DataFrame(t14_rows).to_csv(TABLES_OUT / "Table_14_particle_and_glass_cases.csv", index=False)

    exported = sorted(TABLES_OUT.glob("*.csv"))
    print(f"Exported {len(exported)} standardized manuscript table CSVs to {TABLES_OUT.relative_to(ROOT)}/:")
    for f in exported:
        print(f"  - {f.name}")


def cmd_run(suite: str, workers: int) -> None:
    """Recompute selected simulation suite(s) from scratch, then verify and re-export tables."""
    w_str = str(max(1, workers))

    def run_primary_stage1():
        _run_py(S1 / "primary" / "comparison.py", cwd=S1 / "primary")
        _run_py(S1 / "primary" / "first_wait.py", cwd=S1 / "primary")
        _run_py(S1 / "primary" / "decisions.py", cwd=S1 / "primary")

    def run_primary_stage2():
        _run_py(S1 / "primary" / "precision.py", ["--workers", w_str], cwd=S1 / "primary")
        _run_py(S1 / "primary" / "precision_first.py", cwd=S1 / "primary")
        _run_py(S1 / "primary" / "precision_decisions.py", cwd=S1 / "primary")

    def run_refits():
        _run_py(S1 / "refits" / "refits.py", ["--workers", w_str], cwd=S1 / "refits")

    def run_onset():
        _run_py(S1 / "onset" / "random_onset.py", cwd=S1 / "onset")

    def run_particle_replay():
        _run_py(
            S1 / "particle" / "particle_followup.py",
            [str(ROOT / "data"), str(S1 / "secondary" / "particle.csv")],
            cwd=S1 / "particle",
        )

    def run_cases():
        out_dir = ROOT / "extensions" / "checks"
        _run_py(
            ROOT / "extensions" / "check_cases.py",
            ["--repo", str(ROOT), "--out", str(out_dir), "--case", "all"],
            cwd=ROOT / "extensions",
        )

    def run_zero_limits():
        _run_py(ROOT / "check_zero_limits.py", cwd=ROOT)

    def run_heldout():
        _run_py(ROOT / "check_heldout.py", cwd=ROOT)

    def run_phase1_bootstrap():
        _run_py(ROOT / "check_phase1.py", cwd=ROOT)

    def run_smoothing():
        _run_py(ROOT / "check_smoothing.py", cwd=ROOT)

    def run_ablations():
        _run_py(ROOT / "check_ablations.py", cwd=ROOT)

    def run_robustness():
        _run_py(ROOT / "replay_robustness.py", cwd=ROOT)

    def run_detectors_12():
        _run_py(S1 / "review_primary" / "replay.py", ["--workers", w_str], cwd=S1 / "review_primary")

    def run_search():
        _run_py(ROOT / "check_search.py", cwd=ROOT)

    suites = {
        "primary-stage1": [run_primary_stage1],
        "primary-stage2": [run_primary_stage2],
        "refits": [run_refits],
        "onset": [run_onset],
        "particle-replay": [run_particle_replay],
        "cases": [run_cases],
        "zero-limits": [run_zero_limits],
        "heldout": [run_heldout],
        "phase1-bootstrap": [run_phase1_bootstrap],
        "smoothing": [run_smoothing],
        "ablations": [run_ablations],
        "robustness": [run_robustness],
        "detectors-12": [run_detectors_12],
        "search": [run_search],
    }

    if suite == "all":
        ordered = [
            run_primary_stage1,
            run_primary_stage2,
            run_refits,
            run_onset,
            run_particle_replay,
            run_cases,
            run_zero_limits,
            run_heldout,
            run_phase1_bootstrap,
            run_smoothing,
            run_ablations,
            run_robustness,
            run_detectors_12,
            run_search,
        ]
        for fn in ordered:
            fn()
    else:
        for fn in suites[suite]:
            fn()

    cmd_verify()
    cmd_export_tables()


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)

    sub.add_parser("verify", help="Verify all numerical identities, intervals, and replays")
    sub.add_parser("export-tables", help="Export standardized CSVs for Tables 2--14 and Figure 1")

    p_run = sub.add_parser("run", help="Recompute simulations from scratch and update outputs")
    p_run.add_argument(
        "--suite",
        required=True,
        choices=[
            "primary-stage1",
            "primary-stage2",
            "refits",
            "onset",
            "particle-replay",
            "cases",
            "zero-limits",
            "heldout",
            "phase1-bootstrap",
            "smoothing",
            "ablations",
            "robustness",
            "detectors-12",
            "search",
            "all",
        ],
        help="Simulation suite to recompute",
    )
    p_run.add_argument("--workers", type=int, default=2, help="Number of parallel worker processes (default: 2)")

    args = parser.parse_args()
    if args.command == "verify":
        cmd_verify()
    elif args.command == "export-tables":
        cmd_export_tables()
    elif args.command == "run":
        cmd_run(args.suite, args.workers)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
