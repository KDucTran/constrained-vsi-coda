"""Reproduce the particle replay with both fixed and adaptive first follow-ups.

Pass the directory of the two european_food_granule_phase*.csv files and the
path of secondary/particle.csv. Rows represent opportunities two hours apart.
Run e.g. python particle_followup.py path/to/data path/to/secondary/particle.csv
"""
from __future__ import annotations

import argparse
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.linalg import helmert

ACTIONS = (8, 4, 2, 1)


def _replay_single_policy(
    x2: np.ndarray,
    mean: np.ndarray,
    weights: np.ndarray,
    inv: np.ndarray,
    row,
    common: bool,
    actual: bool,
) -> dict:
    """Simulate a single deterministic 40-row replay under specified timing rules."""
    state = np.zeros((3, 2))
    q = np.zeros(3)
    h, idx = 4, 0
    indices: list[int] = []
    signal = None
    cutoffs = [row.c4, row.c2, row.c1]

    while idx < len(x2):
        indices.append(idx + 1)
        state = state * (1.0 - weights[:, None]) + weights[:, None] * (x2[idx] - mean)
        prev_q = q
        q = np.einsum("kd,kde,ke->k", state, inv, state)
        if q.max() >= row.L:
            signal = idx + 1
            break
        if row.Method == "Fixed 4" or (idx == 0 and common):
            h = 4
        else:
            growth = max(0.0, float(np.max(q - prev_q))) / h
            sched_index = (float(q.max()) + row.w * growth) / row.L
            h = ACTIONS[int(np.searchsorted(cutoffs, sched_index, "right"))]
        stride = max(1, h // 2)
        if actual:
            h = stride * 2
        idx += stride

    if common:
        assert signal == row.Signal_row and len(indices) == row.Replay_assays
    return {
        "method": row.Method,
        "forced_four_hours": common,
        "elapsed_denominator": actual,
        "signal_row": signal,
        "assays": len(indices),
        "sampled_rows": " ".join(map(str, indices)),
    }


def experiment(folder: Path, parameters: Path) -> pd.DataFrame:
    """Evaluate all particle policies across initial-wait and clock conventions."""
    names = ["medium_M", "small_S", "large_L"]
    x1, x2 = [
        np.log(pd.read_csv(folder / f"european_food_granule_phase{i}.csv")[names].to_numpy(float))
        @ helmert(3).T
        for i in (1, 2)
    ]
    mean = x1.mean(axis=0)
    weights = np.array([0.05, 0.15, 0.35])
    cov = np.cov(x1.T) + 1.0e-8 * np.eye(2)
    inv = np.array([np.linalg.inv(cov * w / (2.0 - w) + 1.0e-8 * np.eye(2)) for w in weights])

    rows = [
        _replay_single_policy(x2, mean, weights, inv, row, common, actual)
        for row in pd.read_csv(parameters).itertuples()
        for common in (True, False)
        for actual in (True, False)
    ]
    return pd.DataFrame(rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("parameters", type=Path)
    args = parser.parse_args()
    result = experiment(args.folder, args.parameters)
    result.to_csv(Path(__file__).with_suffix(".csv"), index=False)
    print(result.to_string(index=False))
