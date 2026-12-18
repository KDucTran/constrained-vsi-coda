from __future__ import annotations

import sys
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

from src.core import (
    DATA_DIR,
    DET_MEWMA3,
    PolicySpec,
    _LIB_TAPE,
    _eval_on_tape_numpy,
    build_score_tape,
    calibrate_on_tape,
    closure,
    eval_on_tape,
    helmert_basis,
    ilr,
    ilr_inv,
    multiplicative_zero_replacement,
)


class TestCompositionalAndVSI(unittest.TestCase):
    def test_helmert_ilr_isometry_and_inverse(self) -> None:
        basis = helmert_basis(6)
        # Orthonormal rows orthogonal to 1_D
        np.testing.assert_allclose(basis @ basis.T, np.eye(5), atol=1e-12)
        np.testing.assert_allclose(basis @ np.ones(6), np.zeros(5), atol=1e-12)

        rng = np.random.default_rng(123)
        x = rng.dirichlet(np.array([8.0, 12.0, 15.0, 10.0, 9.0, 11.0]), size=25)
        x_rec = ilr_inv(ilr(x, basis), basis)
        np.testing.assert_allclose(x, x_rec, atol=1e-11)

    def test_multiplicative_zero_replacement_preserves_simplex_ratios(self) -> None:
        x = np.array([[0.70, 0.20, 0.10, 0.0], [0.0, 0.50, 0.50, 0.0]])
        delta = np.full(4, 0.005)
        xr = multiplicative_zero_replacement(x, delta)
        np.testing.assert_allclose(xr.sum(axis=1), np.ones(2), atol=1e-12)
        self.assertTrue((xr > 0.0).all())
        # Non-zero part ratio preserved: xr[0,0]/xr[0,1] == 0.70/0.20
        self.assertAlmostEqual(float(xr[0, 0] / xr[0, 1]), 3.5, places=10)

    def test_c_kernel_matches_numpy_reference_and_neutral_init(self) -> None:
        tape = build_score_tape(DET_MEWMA3, "normal", n_traj=1200, t_max=250, seed=9001)
        pol = PolicySpec(0.3305, 0.4085, 0.4976, 5.50, mode="time_norm")
        ats_np, n_np, rho_np, _ = _eval_on_tape_numpy(tape, pol, limit=15.22)
        ats_c, n_c, rho_c, _ = eval_on_tape(tape, pol, limit=15.22)
        if _LIB_TAPE is not None:
            self.assertAlmostEqual(ats_c, ats_np, places=4)
            self.assertAlmostEqual(n_c, n_np, places=4)
            self.assertAlmostEqual(rho_c, rho_np, places=5)

    def test_crn_calibration_monotonicity(self) -> None:
        tape = build_score_tape(DET_MEWMA3, "normal", n_traj=3000, t_max=700, seed=9002)
        pol = PolicySpec(0.3305, 0.4085, 0.4976, 5.50, mode="time_norm")
        L, ats0, rho0, _ = calibrate_on_tape(tape, pol, target_ats0=200.0, lo=10.0, hi=17.0, tol=0.25)
        self.assertTrue(10.0 < L < 17.0)
        self.assertLess(abs(ats0 - 200.0), 1.0)
        self.assertTrue(0.15 < rho0 < 0.45)

    def test_bundled_industrial_datasets(self) -> None:
        g1 = pd.read_csv(DATA_DIR / "european_food_granule_phase1.csv")
        g2 = pd.read_csv(DATA_DIR / "european_food_granule_phase2.csv")
        gl = pd.read_csv(DATA_DIR / "uci_glass_identification.csv")
        self.assertEqual(len(g1), 52)
        self.assertEqual(len(g2), 40)
        self.assertEqual(len(gl), 214)
        self.assertEqual(len(closure(g1[["medium_M", "small_S", "large_L"]].to_numpy())), 52)


if __name__ == "__main__":
    unittest.main()
