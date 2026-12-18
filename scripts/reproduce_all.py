#!/usr/bin/env python3
"""
Master Reproducibility CLI for Constrained Evolutionary VSI Compositional Monitoring.

Usage:
  # Fast ~20-second end-to-end smoke test of all pipeline components & datasets:
  python scripts/reproduce_all.py --mode quick

  # Full 10-seed exact paper reproduction (Studies 1 through 7, Tables 1 through 10):
  python scripts/reproduce_all.py --mode full

  # Run a specific study stage (1, 2, or 3_7):
  python scripts/reproduce_all.py --mode full --stage 1
"""
from __future__ import annotations

import argparse
import os
import subprocess
import sys
import time
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))


def run_quick_smoke_pipeline(out_dir: Path) -> None:
    """Fast end-to-end verification across CRN calibration, DE optimization, and both industrial datasets."""
    os.environ["VSI_CODA_RESULTS_DIR"] = str(out_dir)
    import numpy as np
    import pandas as pd
    from src.core import (
        DATA_DIR,
        DET_MEWMA3,
        DET_SVDD,
        EVAL_SEEDS,
        PolicySpec,
        PrecomputedTape,
        TRAIN_FAULTS,
        MultiScaleDetector,
        _LIB_TAPE,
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

    t0 = time.perf_counter()
    print(f"[Quick Mode] Kernel backend: {'Compiled ANSI C99 (libfasttape)' if _LIB_TAPE is not None else 'Vectorized NumPy fallback'}")
    print(f"[Quick Mode] Output directory: {out_dir}")

    # 1. CRN tape & workload-matched comparison
    tape0 = build_score_tape(DET_MEWMA3, "normal", n_traj=6000, t_max=900, seed=9001)
    p_fsi = PolicySpec(0.2, 0.4, 0.7, 0.0, mode="fixed", fixed_h=4.0)
    p_score = PolicySpec(0.2981, 0.3281, 0.3604, 0.0, mode="score_only")
    p_trend = PolicySpec(0.3305, 0.4085, 0.4976, 5.50, mode="time_norm")

    rows = []
    for name, pol in [
        ("Fixed-interval MEWMA (h=4)", p_fsi),
        ("Constrained score-only VSI", p_score),
        ("Constrained trend-aware VSI", p_trend),
    ]:
        L_cal, ats0_tape, rho0_tape, _ = calibrate_on_tape(tape0, pol, target_ats0=370.4, lo=12.0, hi=18.5, tol=0.15)
        t0_v, n0_v, _ = simulate_online(pol, DET_MEWMA3, "normal", L_cal, episodes=4000, seed=EVAL_SEEDS[0])
        f_means = [
            float(simulate_online(pol, DET_MEWMA3, sc, L_cal, episodes=1500, seed=EVAL_SEEDS[0] + 100 * j)[0].mean())
            for j, sc in enumerate(TRAIN_FAULTS, 1)
        ]
        rows.append({
            "Method": name,
            "L": round(L_cal, 4),
            "ATS0": round(float(t0_v.mean()), 2),
            "rho0": round(float(n0_v.mean() / t0_v.mean()), 4),
            "Mean_ATS1": round(float(np.mean(f_means)), 3),
        })
    df_q = pd.DataFrame(rows)
    df_q.to_csv(out_dir / "quick_primary_check.csv", index=False)
    print("\n[1/3] Primary Workload-Matched Smoke Check:")
    print(df_q.to_string(index=False))

    # 2. Physical steady-state check & SVDD-MEWMA check
    ss_fsi = float(simulate_physical_steady_state(p_fsi, DET_MEWMA3, "mean", rows[0]["L"], episodes=1200, seed=2101)[0].mean())
    ss_tr = float(simulate_physical_steady_state(p_trend, DET_MEWMA3, "mean", rows[2]["L"], episodes=1200, seed=2101)[0].mean())
    tape_svdd = build_score_tape(DET_SVDD, "normal", n_traj=3000, t_max=800, seed=9111)
    p_svdd_tr = PolicySpec(0.3006, 0.3786, 0.4677, 5.50, mode="time_norm")
    L_sv, _, rho_sv, _ = calibrate_on_tape(tape_svdd, p_svdd_tr, lo=7.0, hi=15.0, tol=0.2)
    print(f"\n[2/3] Physical Steady-State (Mean shift, T_warm=200): Fixed={ss_fsi:.3f} vs Trend-Aware={ss_tr:.3f}")
    print(f"      SVDD-MEWMA Trend-Aware Calibration: L={L_sv:.4f}, rho0={rho_sv:.4f}")

    # 3. Both Real Industrial Datasets from data/
    df_gp1 = pd.read_csv(DATA_DIR / "european_food_granule_phase1.csv")
    df_gp2 = pd.read_csv(DATA_DIR / "european_food_granule_phase2.csv")
    df_gl = pd.read_csv(DATA_DIR / "uci_glass_identification.csv")
    b3 = helmert_basis(3)
    p1_g = make_phase1_from_ilr(ilr(closure(df_gp1[["medium_M", "small_S", "large_L"]].to_numpy()), b3), b3)
    det_g = MultiScaleDetector("Granule", DET_MEWMA3.lambdas, build_inv_covs(p1_g.cov, DET_MEWMA3.lambdas), p1_g)
    assert len(df_gp1) == 52 and len(df_gp2) == 40 and len(df_gl) == 214
    sub7 = ["Na", "Mg", "Al", "Si", "K", "Ca", "Fe"]
    x_t1 = multiplicative_zero_replacement(df_gl[df_gl.Type == 1][sub7].to_numpy(dtype=float), np.full(7, 0.65e-4))
    assert np.allclose(x_t1.sum(axis=1), 1.0) and (x_t1 > 0).all()
    print(f"\n[3/3] Industrial Datasets Loaded & Verified: Granule ({len(df_gp1)} Phase-I / {len(df_gp2)} Phase-II batches, det={det_g.name}), UCI Glass ({len(df_gl)} specimens).")
    print(f"\nQuick smoke reproduction completed cleanly in {time.perf_counter() - t0:.2f}s.")


def run_full_pipeline(out_dir: Path, stage: str) -> None:
    env = {**os.environ, "PYTHONPATH": str(REPO_ROOT), "VSI_CODA_RESULTS_DIR": str(out_dir)}
    stages = {
        "1": REPO_ROOT / "src" / "study1_solvers.py",
        "2": REPO_ROOT / "src" / "study2_primary.py",
        "3_7": REPO_ROOT / "src" / "study3_7_extensions.py",
    }
    order = ["1", "2", "3_7"] if stage == "all" else [stage]
    t0 = time.perf_counter()
    for st in order:
        script = stages[st]
        print(f"\n{'=' * 74}\nRunning Stage {st}: {script.name}\n{'=' * 74}")
        subprocess.run([sys.executable, str(script)], cwd=str(REPO_ROOT), env=env, check=True)
    print(f"\nFull pipeline ({', '.join(order)}) completed in {(time.perf_counter() - t0)/60.0:.2f} minutes.")


def main() -> None:
    parser = argparse.ArgumentParser(description="Reproduce experiments for EAAI-26-31928.")
    parser.add_argument("--mode", choices=["quick", "full"], default="quick", help="'quick' (~20s smoke check) or 'full' (exact 10-seed paper run)")
    parser.add_argument("--stage", choices=["all", "1", "2", "3_7"], default="all", help="Stage to execute in full mode")
    parser.add_argument("--output-dir", type=Path, default=None, help="Target directory for CSV outputs")
    args = parser.parse_args()

    default_sub = "quick_smoke_run" if args.mode == "quick" else "latest_full_run"
    out_dir = (args.output_dir or (REPO_ROOT / "results" / default_sub)).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    if args.mode == "quick":
        run_quick_smoke_pipeline(out_dir)
    else:
        run_full_pipeline(out_dir, args.stage)


if __name__ == "__main__":
    main()
