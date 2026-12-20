"""Recompute the original optimizer runs and compare their results with the archive."""
import json
from pathlib import Path
import numpy as np
import pandas as pd
from src.core import _LIB_TAPE, OUT_DIR

if _LIB_TAPE is None:
    raise SystemExit("Install gcc or clang before repeating the solver search.")
import src.study1_solvers as stage

ROOT = Path(__file__).resolve().parent
archive = ROOT / "results" / "reference_paper_outputs"
for name in ["study1_solver_10seeds.csv", "study1_solver_summary.csv"]:
    pd.testing.assert_frame_equal(pd.read_csv(OUT_DIR / name), pd.read_csv(archive / name), atol=1e-10,rtol=0.)
params=json.loads((ROOT / "locked_weights.json").read_text())
np.testing.assert_allclose(stage.Pol_MDP.mdp_table,params["mdp_table"],atol=1.e-10,rtol=0.)
np.testing.assert_allclose(stage.pg_win[0][1].pg_weights,params["pg_weights"],atol=1.e-10,rtol=0.)
print("Reproduced search checkpoints, grid policy and greedy REINFORCE weights.")
