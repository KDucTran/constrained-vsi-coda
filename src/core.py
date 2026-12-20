from __future__ import annotations

import ctypes
import json
import math
import os
import platform
import shutil
import subprocess
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
from scipy.optimize import differential_evolution, minimize
try:
    from sklearn.svm import OneClassSVM
except ImportError:
    OneClassSVM = None  # type: ignore[assignment]

REPO_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = REPO_ROOT / "data"
BUILD_DIR = REPO_ROOT / "build"
OUT_DIR = Path(os.environ.get("VSI_CODA_RESULTS_DIR", str(REPO_ROOT / "results" / "latest_run")))
OUT_DIR.mkdir(parents=True, exist_ok=True)
QUICK_SCALE = float(os.environ.get("VSI_CODA_QUICK_SCALE", "1.0"))


def _load_or_compile_fast_tape() -> Optional[ctypes.CDLL]:
    """Auto-compile src/fast_tape.c with gcc/clang if available; return None for NumPy fallback."""
    c_src = Path(__file__).resolve().parent / "fast_tape.c"
    ext = ".dylib" if platform.system() == "Darwin" else (".dll" if platform.system() == "Windows" else ".so")
    BUILD_DIR.mkdir(parents=True, exist_ok=True)
    lib_path = BUILD_DIR / f"libfasttape{ext}"

    if not lib_path.exists() or c_src.stat().st_mtime > lib_path.stat().st_mtime:
        compiler = shutil.which("gcc") or shutil.which("clang") or shutil.which("cc")
        if compiler is None:
            return None
        cmd = [compiler, "-O3", "-shared", str(c_src), "-o", str(lib_path), "-lm"]
        if platform.system() != "Windows":
            cmd.insert(3, "-fPIC")
        res = subprocess.run(cmd, capture_output=True, text=True)
        if res.returncode != 0 or not lib_path.exists():
            return None

    lib = ctypes.CDLL(str(lib_path))
    lib.eval_tape_c.argtypes = [
        ctypes.POINTER(ctypes.c_float), ctypes.POINTER(ctypes.c_float),
        ctypes.c_int, ctypes.c_int, ctypes.c_int,
        ctypes.c_double, ctypes.c_double, ctypes.c_double, ctypes.c_double, ctypes.c_double,
        ctypes.POINTER(ctypes.c_double), ctypes.c_int,
        ctypes.POINTER(ctypes.c_double), ctypes.c_int, ctypes.c_int,
        ctypes.POINTER(ctypes.c_double),
    ]
    lib.eval_tape_c.restype = None
    lib.calibrate_tape_c.argtypes = [
        ctypes.POINTER(ctypes.c_float), ctypes.POINTER(ctypes.c_float),
        ctypes.c_int, ctypes.c_int, ctypes.c_int,
        ctypes.c_double, ctypes.c_double, ctypes.c_double, ctypes.c_double,
        ctypes.c_double, ctypes.c_double, ctypes.c_double, ctypes.c_double, ctypes.c_int,
        ctypes.POINTER(ctypes.c_double), ctypes.c_int,
        ctypes.POINTER(ctypes.c_double), ctypes.c_int, ctypes.c_int,
        ctypes.POINTER(ctypes.c_double),
    ]
    lib.calibrate_tape_c.restype = None
    lib.eval_gradual_c.argtypes = [
        ctypes.POINTER(ctypes.c_float), ctypes.c_int, ctypes.c_int, ctypes.c_int,
        ctypes.c_double, ctypes.c_double, ctypes.c_double, ctypes.c_double, ctypes.c_double,
        ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double),
        ctypes.POINTER(ctypes.c_double), ctypes.c_int, ctypes.c_int,
    ]
    lib.eval_gradual_c.restype = ctypes.c_double
    return lib


_LIB_TAPE = _load_or_compile_fast_tape()


TARGET_ATS0 = 370.4
TARGET_RHO0 = 0.250
ALPHA0 = np.array([8.0, 12.0, 15.0, 10.0, 9.0, 11.0], dtype=float)
MEWMA_LAMBDAS = np.array([0.05, 0.15, 0.35], dtype=float)
FAST_LAMBDAS = np.array([0.05, 0.15, 0.35, 0.70, 1.00], dtype=float)

TRAIN_FAULTS = ("mean", "sparse", "variance", "local_mix", "gradual")
HELDOUT_FAULTS = ("cyclic", "cov_rot", "compound")
EVAL_SEEDS = (101, 202, 303, 404, 505, 606, 707, 808, 909, 1010)
SS_SEEDS = (2101, 2202, 2303, 2404, 2505, 2606, 2707, 2808, 2909, 3010)


def helmert_basis(parts: int) -> np.ndarray:
    basis = np.zeros((parts - 1, parts), dtype=float)
    for i in range(1, parts):
        basis[i - 1, :i] = 1.0 / math.sqrt(i * (i + 1))
        basis[i - 1, i] = -i / math.sqrt(i * (i + 1))
    return basis


BASIS6 = helmert_basis(6)


def closure(x: np.ndarray) -> np.ndarray:
    x = np.maximum(np.asarray(x, dtype=float), 1e-12)
    return x / x.sum(axis=-1, keepdims=True)


def multiplicative_zero_replacement(x: np.ndarray, delta: np.ndarray) -> np.ndarray:
    """Martin-Fernandez et al. (2003) multiplicative nonparametric replacement."""
    x_c = np.asarray(x, dtype=float)
    x_c = x_c / np.maximum(x_c.sum(axis=-1, keepdims=True), 1e-12)
    is_z = x_c <= 0.0
    z_pen = (is_z * delta).sum(axis=-1, keepdims=True)
    res = np.where(is_z, delta, x_c * np.maximum(1.0 - z_pen, 1e-6))
    return closure(res)


def ilr(x: np.ndarray, basis: np.ndarray = BASIS6) -> np.ndarray:
    return np.log(np.maximum(x, 1e-12)) @ basis.T


def ilr_inv(y: np.ndarray, basis: np.ndarray = BASIS6) -> np.ndarray:
    clr_c = y @ basis
    clr_c = clr_c - clr_c.max(axis=-1, keepdims=True)
    e = np.exp(clr_c)
    return e / e.sum(axis=-1, keepdims=True)


@dataclass(frozen=True)
class Phase1Model:
    center: np.ndarray
    cov: np.ndarray
    cov_inv: np.ndarray
    cov_half: np.ndarray
    cov_inv_half: np.ndarray
    basis: np.ndarray


def fit_phase1(seed: int = 7, n_obs: int = 30000, alpha: np.ndarray = ALPHA0) -> Phase1Model:
    rng = np.random.default_rng(seed)
    basis = helmert_basis(len(alpha))
    x = rng.dirichlet(alpha, size=n_obs)
    y = ilr(x, basis)
    return make_phase1_from_ilr(y, basis)


def make_phase1_from_ilr(y: np.ndarray, basis: np.ndarray) -> Phase1Model:
    center = y.mean(axis=0)
    cov = np.cov(y, rowvar=False) + 1e-8 * np.eye(y.shape[1])
    cov_inv = np.linalg.inv(cov)
    eigvals, eigvecs = np.linalg.eigh(cov)
    eigvals = np.maximum(eigvals, 1e-10)
    cov_half = eigvecs @ np.diag(np.sqrt(eigvals)) @ eigvecs.T
    cov_inv_half = eigvecs @ np.diag(1.0 / np.sqrt(eigvals)) @ eigvecs.T
    return Phase1Model(
        center=center, cov=cov, cov_inv=cov_inv,
        cov_half=cov_half, cov_inv_half=cov_inv_half, basis=basis
    )


PHASE1 = fit_phase1()


def build_inv_covs(cov: np.ndarray, lambdas: np.ndarray) -> np.ndarray:
    return np.asarray([
        np.linalg.inv((lam / (2.0 - lam)) * cov + 1e-8 * np.eye(cov.shape[0]))
        for lam in lambdas
    ])


@dataclass(frozen=True)
class MultiScaleDetector:
    name: str
    lambdas: np.ndarray
    inv_covs: np.ndarray
    phase1: Phase1Model
    continuous_time: bool = False
    h_ref: float = 4.0


@dataclass(frozen=True)
class SVDDDetector:
    name: str
    sv: np.ndarray
    sv_sq: np.ndarray
    alpha_sv: np.ndarray
    gamma: float
    lam: float
    phase1: Phase1Model
    offset: float

    def score_batch(self, state: np.ndarray) -> np.ndarray:
        st_sq = np.sum(state * state, axis=1, keepdims=True)
        dist_sq = np.maximum(0.0, st_sq + self.sv_sq[None, :] - 2.0 * (state @ self.sv.T))
        k_mat = np.exp(-self.gamma * dist_sq)
        return -(k_mat @ self.alpha_sv) - self.offset


def fit_svdd_mewma(phase1: Phase1Model, lam: float = 0.15, seed: int = 42, n_train: int = 1800) -> SVDDDetector:
    rng = np.random.default_rng(seed)
    x = rng.dirichlet(ALPHA0, size=n_train + 150)
    y = ilr(x, phase1.basis) - phase1.center
    w = np.zeros_like(y)
    cur = np.zeros(y.shape[1])
    for t in range(len(y)):
        cur = lam * y[t] + (1.0 - lam) * cur
        w[t] = cur
    w_tr = w[150:]
    med_sq = float(np.median(np.sum((w_tr[:350, None, :] - w_tr[None, :350, :]) ** 2, axis=-1)))
    gamma = 1.0 / max(med_sq, 1e-4)
    if OneClassSVM is None:
        raise ImportError("scikit-learn is required for SVDD/OneClassSVM. Run: pip install -r requirements.txt")
    oc = OneClassSVM(kernel="rbf", gamma=gamma, nu=0.05)
    oc.fit(w_tr)
    sv = np.ascontiguousarray(oc.support_vectors_, dtype=float)
    sv_sq = np.sum(sv * sv, axis=1)
    alpha_sv = np.ascontiguousarray(oc.dual_coef_[0], dtype=float)
    det_tmp = SVDDDetector("SVDD-MEWMA", sv, sv_sq, alpha_sv, gamma, lam, phase1, 0.0)
    raw = det_tmp.score_batch(w_tr)
    return SVDDDetector("SVDD-MEWMA", sv, sv_sq, alpha_sv, gamma, lam, phase1, float(raw.min()) - 1e-6)


DET_MEWMA3 = MultiScaleDetector("MEWMA-3", MEWMA_LAMBDAS, build_inv_covs(PHASE1.cov, MEWMA_LAMBDAS), PHASE1)
DET_MEWMA5 = MultiScaleDetector("MEWMA-5-Fast", FAST_LAMBDAS, build_inv_covs(PHASE1.cov, FAST_LAMBDAS), PHASE1)
DET_CT_MEWMA = MultiScaleDetector("CT-MEWMA-3", MEWMA_LAMBDAS, build_inv_covs(PHASE1.cov, MEWMA_LAMBDAS), PHASE1, continuous_time=True)
DET_HOT = MultiScaleDetector("Hotelling-T2", np.array([1.0]), build_inv_covs(PHASE1.cov, np.array([1.0])), PHASE1)
DET_SVDD = fit_svdd_mewma(PHASE1) if OneClassSVM is not None else None


@dataclass(frozen=True)
class PolicySpec:
    c4: float
    c2: float
    c1: float
    w: float
    mode: str = "time_norm"  # "fixed", "score_only", "raw_inc", "time_norm", "two_int", "mdp", "stoch_pg"
    fixed_h: float = 4.0
    intervals: Tuple[float, ...] = (8.0, 4.0, 2.0, 1.0)
    h_L: float = 8.0
    h_S: float = 1.0
    mdp_table: Optional[np.ndarray] = None  # shape (G_s, G_d) -> interval
    pg_weights: Optional[np.ndarray] = None  # shape (4, 3) -> logits over [1, s, d_norm]

    def select_intervals(
        self,
        max_score: np.ndarray,
        max_pos_inc: np.ndarray,
        prev_h: np.ndarray,
        limit: float,
        rng: Optional[np.random.Generator] = None,
    ) -> np.ndarray:
        n = len(max_score)
        if self.mode == "fixed":
            return np.full(n, self.fixed_h, dtype=float)
        sev = max_score / limit
        if self.mode == "two_int":
            return np.where(sev < self.c4, self.h_L, self.h_S).astype(float)
        if self.mode == "mdp" and self.mdp_table is not None:
            gs, gd = self.mdp_table.shape
            d_rate = max_pos_inc / (np.maximum(prev_h, 1.0) * limit)
            idx_s = np.clip((sev * gs).astype(int), 0, gs - 1)
            idx_d = np.clip((d_rate / 0.25 * gd).astype(int), 0, gd - 1)
            return self.mdp_table[idx_s, idx_d].astype(float)
        if self.mode == "stoch_pg" and self.pg_weights is not None:
            d_rate = max_pos_inc / (np.maximum(prev_h, 1.0) * limit)
            feats = np.column_stack([np.ones(n), sev, d_rate])  # (n, 3)
            logits = feats @ self.pg_weights.T  # (n, 4)
            logits = logits - logits.max(axis=1, keepdims=True)
            probs = np.exp(logits)
            probs = probs / probs.sum(axis=1, keepdims=True)
            acts = np.asarray(self.intervals, dtype=float)
            if rng is None:
                # Deterministic greedy mode at deployment, or expected/argmax
                return acts[np.argmax(probs, axis=1)]
            u = rng.random(n)[:, None]
            cdf = np.cumsum(probs, axis=1)
            choice = np.clip((u > cdf).sum(axis=1), 0, len(acts) - 1)
            return acts[choice]

        if self.mode == "score_only" or self.w == 0.0:
            risk = sev
        elif self.mode == "raw_inc":
            risk = sev + self.w * (max_pos_inc / limit)
        elif self.mode == "time_norm":
            risk = sev + self.w * (max_pos_inc / (np.maximum(prev_h, 1.0) * limit))
        else:
            raise ValueError(f"Unknown mode: {self.mode}")

        if len(self.intervals) == 4:
            h0, h1, h2, h3 = self.intervals
            out = np.full(n, h0, dtype=float)
            out[risk >= self.c4] = h1
            out[risk >= self.c2] = h2
            out[risk >= self.c1] = h3
            return out
        elif len(self.intervals) == 3:
            h0, h1, h2 = self.intervals
            out = np.full(n, h0, dtype=float)
            out[risk >= self.c4] = h1
            out[risk >= self.c2] = h2
            return out
        raise ValueError("Unsupported intervals length")


# ==============================================================================
# FAST PRE-COMPUTED CRN SCORE TAPE FOR EXACT CALIBRATION & OPTIMIZATION
# ==============================================================================
class PrecomputedTape:
    def __init__(self, max_score: np.ndarray, max_pos_inc: np.ndarray):
        self.max_score = np.ascontiguousarray(max_score, dtype=np.float32)
        self.max_pos_inc = np.ascontiguousarray(max_pos_inc, dtype=np.float32)
        self.ms_ptr = self.max_score.ctypes.data_as(ctypes.POINTER(ctypes.c_float))
        self.mi_ptr = self.max_pos_inc.ctypes.data_as(ctypes.POINTER(ctypes.c_float))


def build_score_tape(
    detector,
    scenario: str,
    n_traj: int,
    t_max: int,
    seed: int,
) -> PrecomputedTape:
    """Precompute exact detector scores for time-invariant scenarios."""
    rng = np.random.default_rng(seed)
    p1 = detector.phase1
    d = p1.center.shape[0]
    max_s = np.empty((n_traj, t_max), dtype=np.float32)
    max_inc = np.empty((n_traj, t_max), dtype=np.float32)

    if isinstance(detector, SVDDDetector):
        state = np.zeros((n_traj, d), dtype=float)
        prev_sc = np.zeros(n_traj, dtype=float)
        for t in range(t_max):
            y = sample_scenario_ilr(rng, scenario, np.zeros(n_traj), phase1=p1)
            state = detector.lam * (y - p1.center) + (1.0 - detector.lam) * state
            sc = detector.score_batch(state)
            inc = np.maximum(0.0, sc - prev_sc)
            max_s[:, t] = sc.astype(np.float32)
            max_inc[:, t] = inc.astype(np.float32)
            prev_sc = sc
    else:
        k_len = len(detector.lambdas)
        state = np.zeros((n_traj, k_len, d), dtype=float)
        prev_sc = np.zeros((n_traj, k_len), dtype=float)
        for t in range(t_max):
            y = sample_scenario_ilr(rng, scenario, np.zeros(n_traj), phase1=p1)
            res = y - p1.center
            state = (
                detector.lambdas[None, :, None] * res[:, None, :]
                + (1.0 - detector.lambdas)[None, :, None] * state
            )
            sc = np.einsum("nkd,kde,nke->nk", state, detector.inv_covs, state)
            inc = np.maximum(0.0, (sc - prev_sc).max(axis=1))
            max_s[:, t] = sc.max(axis=1).astype(np.float32)
            max_inc[:, t] = inc.astype(np.float32)
            prev_sc = sc
    return PrecomputedTape(max_score=max_s, max_pos_inc=max_inc)


def _policy_c_args(policy: PolicySpec):
    mode_map = {"fixed": 0, "score_only": 1, "raw_inc": 2, "time_norm": 3, "two_int": 4, "mdp": 5, "stoch_pg": 6}
    m_code = mode_map[policy.mode]
    if policy.mode == "score_only" or (policy.mode in ("raw_inc", "time_norm") and policy.w == 0.0):
        m_code = 1
    if policy.mode == "fixed":
        ivs = np.array([policy.fixed_h, 0.0, 0.0, 0.0], dtype=np.float64); n_ivs = 1
    elif policy.mode == "two_int":
        ivs = np.array([policy.h_L, policy.h_S, 0.0, 0.0], dtype=np.float64); n_ivs = 2
    else:
        n_ivs = len(policy.intervals)
        ivs = np.zeros(4, dtype=np.float64); ivs[:n_ivs] = policy.intervals
    extra_ptr = ctypes.POINTER(ctypes.c_double)()
    gs, gd, extra_arr = 0, 0, None
    if m_code == 5 and policy.mdp_table is not None:
        gs, gd = policy.mdp_table.shape
        extra_arr = np.ascontiguousarray(policy.mdp_table, dtype=np.float64)
        extra_ptr = extra_arr.ctypes.data_as(ctypes.POINTER(ctypes.c_double))
    elif m_code == 6 and policy.pg_weights is not None:
        extra_arr = np.ascontiguousarray(policy.pg_weights, dtype=np.float64)
        extra_ptr = extra_arr.ctypes.data_as(ctypes.POINTER(ctypes.c_double))
    return m_code, ivs, n_ivs, extra_arr, extra_ptr, gs, gd


def _eval_on_tape_numpy(tape: PrecomputedTape, policy: PolicySpec, limit: float):
    ms, mi = tape.max_score, tape.max_pos_inc
    n_traj, t_max = ms.shape
    tts = np.zeros(n_traj, dtype=float)
    sts = np.zeros(n_traj, dtype=float)
    ct = np.zeros(n_traj, dtype=float)
    prev_h = np.full(n_traj, policy.intervals[0] if policy.mode != "fixed" else policy.fixed_h, dtype=float)
    alive = np.ones(n_traj, dtype=bool)
    h_counts: Dict[float, int] = {}
    for t in range(t_max):
        act = np.flatnonzero(alive)
        if act.size == 0:
            break
        if t == 0:
            h = np.full(act.size, policy.fixed_h if policy.mode == "fixed" else 4.0, dtype=float)
        else:
            h = policy.select_intervals(ms[act, t - 1].astype(float), mi[act, t - 1].astype(float), prev_h[act], limit)
        for hv in np.unique(h):
            h_counts[float(hv)] = h_counts.get(float(hv), 0) + int((h == hv).sum())
        ct[act] += h
        prev_h[act] = h
        sig = ms[act, t] >= limit
        if sig.any():
            ids = act[sig]
            alive[ids] = False
            tts[ids] = ct[ids]
            sts[ids] = float(t + 1)
    if alive.any():
        tts[alive] = ct[alive]
        sts[alive] = float(t_max)
    tot = max(sum(h_counts.values()), 1)
    mean_t = float(tts.mean())
    mean_n = float(sts.mean())
    return mean_t, mean_n, mean_n / max(mean_t, 1e-12), {k: v / tot for k, v in h_counts.items()}


def eval_on_tape(tape: PrecomputedTape, policy: PolicySpec, limit: float):
    if _LIB_TAPE is None:
        return _eval_on_tape_numpy(tape, policy, limit)
    n_traj, t_max = tape.max_score.shape
    m_code, ivs, n_ivs, extra_arr, extra_ptr, gs, gd = _policy_c_args(policy)
    out_stats = np.zeros(7, dtype=np.float64)
    _LIB_TAPE.eval_tape_c(
        tape.ms_ptr, tape.mi_ptr, n_traj, t_max, m_code,
        float(policy.c4), float(policy.c2), float(policy.c1), float(policy.w), float(limit),
        ivs.ctypes.data_as(ctypes.POINTER(ctypes.c_double)), n_ivs,
        extra_ptr, gs, gd, out_stats.ctypes.data_as(ctypes.POINTER(ctypes.c_double))
    )
    if policy.mode == "fixed": dist = {float(policy.fixed_h): 1.0}
    elif policy.mode == "two_int": dist = {float(policy.h_L): float(out_stats[3]), float(policy.h_S): float(out_stats[6])}
    else: dist = {float(policy.intervals[k]): float(out_stats[3 + k]) for k in range(len(policy.intervals))}
    return float(out_stats[0]), float(out_stats[1]), float(out_stats[2]), dist


def calibrate_on_tape(
    tape: PrecomputedTape, policy: PolicySpec, target_ats0: float = TARGET_ATS0,
    lo: float = 8.0, hi: float = 22.0, tol: float = 0.08, max_iter: int = 20,
):
    if _LIB_TAPE is None:
        flo, _, rlo, dlo = _eval_on_tape_numpy(tape, policy, lo)
        fhi, _, rhi, dhi = _eval_on_tape_numpy(tape, policy, hi)
        best_L, best_ats, best_rho, best_d, best_e = lo, flo, rlo, dlo, abs(flo - target_ats0)
        if abs(fhi - target_ats0) < best_e:
            best_L, best_ats, best_rho, best_d, best_e = hi, fhi, rhi, dhi, abs(fhi - target_ats0)
        for it in range(max_iter):
            if it % 3 == 1 and abs(fhi - flo) > 1e-6:
                mid = float(np.clip(lo + (target_ats0 - flo) * (hi - lo) / (fhi - flo), lo + 0.05 * (hi - lo), hi - 0.05 * (hi - lo)))
            else:
                mid = 0.5 * (lo + hi)
            fm, _, rm, dm = _eval_on_tape_numpy(tape, policy, mid)
            if abs(fm - target_ats0) < best_e:
                best_L, best_ats, best_rho, best_d, best_e = mid, fm, rm, dm, abs(fm - target_ats0)
            if best_e <= tol:
                break
            if fm < target_ats0:
                lo, flo = mid, fm
            else:
                hi, fhi = mid, fm
        return best_L, best_ats, best_rho, best_d
    n_traj, t_max = tape.max_score.shape
    m_code, ivs, n_ivs, extra_arr, extra_ptr, gs, gd = _policy_c_args(policy)
    out_res = np.zeros(7, dtype=np.float64)
    _LIB_TAPE.calibrate_tape_c(
        tape.ms_ptr, tape.mi_ptr, n_traj, t_max, m_code,
        float(policy.c4), float(policy.c2), float(policy.c1), float(policy.w),
        float(target_ats0), float(lo), float(hi), float(tol), int(max_iter),
        ivs.ctypes.data_as(ctypes.POINTER(ctypes.c_double)), n_ivs,
        extra_ptr, gs, gd, out_res.ctypes.data_as(ctypes.POINTER(ctypes.c_double))
    )
    if policy.mode == "fixed": dist = {float(policy.fixed_h): 1.0}
    elif policy.mode == "two_int": dist = {float(policy.h_L): float(out_res[3]), float(policy.h_S): float(out_res[6])}
    else: dist = {float(policy.intervals[k]): float(out_res[3 + k]) for k in range(len(policy.intervals))}
    return float(out_res[0]), float(out_res[1]), float(out_res[2]), dist


def sample_scenario_ilr(
    rng: np.random.Generator,
    scenario: str,
    elapsed_time: np.ndarray,
    phase1: Phase1Model = PHASE1,
    delta_shift: float = 0.0,
    prev_y: Optional[np.ndarray] = None,
    ar_phi: float = 0.0,
    meas_noise_ratio: float = 0.0,
    zero_dl: float = 0.0,
    zero_method: str = "mult",
    alpha_override: Optional[np.ndarray] = None,
    alpha1_override: Optional[np.ndarray] = None,
) -> np.ndarray:
    n = len(elapsed_time)
    a0 = alpha_override if alpha_override is not None else ALPHA0
    if scenario == "normal":
        x = rng.dirichlet(a0, size=n)
    elif scenario == "plant_shift" and alpha1_override is not None:
        x = rng.dirichlet(alpha1_override, size=n)
    elif scenario == "mean":
        x = rng.dirichlet(a0 * np.array([1.9, 0.55, 1.0, 1.0, 1.0, 1.0]), size=n)
    elif scenario == "sparse":
        x = closure(rng.dirichlet(a0, size=n) * np.array([2.3, 0.45, 1.0, 1.0, 1.0, 1.0]))
    elif scenario == "variance":
        x = rng.dirichlet(a0 * 0.28, size=n)
    elif scenario == "local_mix":
        x = rng.dirichlet(a0, size=n)
        m = rng.random(n) < 0.45
        x[m] *= np.array([1.0, 1.0, 2.0, 0.5, 1.0, 1.0])
        x = closure(x)
    elif scenario == "gradual":
        g = np.minimum(1.0, elapsed_time / 50.0)
        alphas = a0[None, :] * np.column_stack([1.0 + 0.9 * g, 1.0 - 0.4 * g, np.ones((n, 4))])
        gam = rng.gamma(shape=alphas, scale=1.0)
        x = gam / gam.sum(axis=1, keepdims=True)
    elif scenario == "oc_shift":
        x = rng.dirichlet(a0, size=n)
        yb = ilr(x, phase1.basis)
        d_vec = np.ones(yb.shape[1]) / math.sqrt(yb.shape[1])
        shift_vec = delta_shift * (phase1.cov_half @ d_vec)
        x = ilr_inv(yb + shift_vec[None, :], phase1.basis)
    elif scenario == "cyclic":
        x = rng.dirichlet(a0, size=n)
        osc = 0.55 * np.sin(2.0 * np.pi * elapsed_time / 24.0)
        mult = np.ones((n, 6))
        mult[:, 1] = np.exp(osc)
        mult[:, 4] = np.exp(-osc)
        x = closure(x * mult)
    elif scenario == "cov_rot":
        x = rng.dirichlet(a0, size=n)
        y0 = ilr(x, phase1.basis) - phase1.center
        z = y0 @ phase1.cov_inv_half.T
        rot = np.eye(5)
        rot[0, 1] = 0.85
        rot[2, 3] = -0.85
        rot[4, 4] = 1.45
        x = ilr_inv(phase1.center + (z @ rot.T) @ phase1.cov_half.T, phase1.basis)
    elif scenario == "compound":
        x = rng.dirichlet(a0, size=n)
        g = np.clip((elapsed_time - 8.0) / 35.0, 0.0, 1.0)
        mult = np.column_stack([
            np.ones(n), np.ones(n),
            1.0 + 0.85 * g, 1.0 - 0.38 * g,
            np.ones(n), 1.0 + 0.45 * (elapsed_time >= 12.0),
        ])
        x = closure(x * mult)
    else:
        raise ValueError(f"Unknown scenario: {scenario}")

    if zero_dl > 0.0:
        mz = x < zero_dl
        if mz.any():
            xz = np.where(mz, 0.0, x)
            if zero_method == "mult":
                x = multiplicative_zero_replacement(xz, np.full(x.shape[1], 0.65 * zero_dl))
            else:
                x = closure(np.where(mz, 0.65 * zero_dl, xz))

    y = ilr(x, phase1.basis)
    if ar_phi > 0.0 and prev_y is not None:
        y = phase1.center + ar_phi * (prev_y - phase1.center) + math.sqrt(1.0 - ar_phi ** 2) * (y - phase1.center)
    if meas_noise_ratio > 0.0:
        noise = rng.multivariate_normal(np.zeros(y.shape[1]), (meas_noise_ratio ** 2) * phase1.cov, size=n)
        y = y + noise
    return y


# ==============================================================================
# FULL UN-CENSORED ONLINE SIMULATOR (FOR GRADUAL/TIME-DEPENDENT & FINAL TEST)
# ==============================================================================
def simulate_online(
    policy: PolicySpec,
    detector,
    scenario: str,
    limit: float,
    episodes: int,
    seed: int,
    delta_shift: float = 0.0,
    ar_phi: float = 0.0,
    meas_noise_ratio: float = 0.0,
    miss_prob: float = 0.0,
    zero_dl: float = 0.0,
    zero_method: str = "mult",
    ar_prewhiten: bool = False,
    alpha_override: Optional[np.ndarray] = None,
    alpha1_override: Optional[np.ndarray] = None,
    max_obs: int = 8000,
) -> Tuple[np.ndarray, np.ndarray, Dict[float, float]]:
    """Simulate full uncensored trajectories step-by-step."""
    rng = np.random.default_rng(seed)
    p1 = detector.phase1
    d = p1.center.shape[0]

    tts = np.zeros(episodes, dtype=float)
    sts = np.zeros(episodes, dtype=float)
    cal_time = np.zeros(episodes, dtype=float)
    samp_cnt = np.zeros(episodes, dtype=float)

    is_svdd = isinstance(detector, SVDDDetector)
    k_len = 1 if is_svdd else len(detector.lambdas)
    state = np.zeros((episodes, d) if is_svdd else (episodes, k_len, d), dtype=float)
    # For continuous-time MEWMA, track per-trajectory, per-scale diagonal covariance scalar factor v_{t,k}
    ct_var_factor = np.zeros((episodes, k_len), dtype=float)
    score = np.zeros((episodes, k_len), dtype=float)
    pos_inc = np.zeros(episodes, dtype=float)
    prev_h = np.full(episodes, policy.intervals[0] if policy.mode != "fixed" else policy.fixed_h, dtype=float)
    prev_y = np.tile(p1.center, (episodes, 1))
    alive = np.ones(episodes, dtype=bool)
    h_counts: Dict[float, int] = {}

    for step_idx in range(max_obs):
        act = np.flatnonzero(alive)
        if act.size == 0:
            break
        if step_idx == 0 and policy.mode != "fixed":
            h = np.full(act.size, 4.0, dtype=float)
        else:
            h = policy.select_intervals(score[act].max(axis=1), pos_inc[act], prev_h[act], limit)
        for hv in np.unique(h):
            h_counts[float(hv)] = h_counts.get(float(hv), 0) + int((h == hv).sum())
        cal_time[act] += h
        prev_h[act] = h

        y_raw = sample_scenario_ilr(
            rng, scenario, cal_time[act], phase1=p1, delta_shift=delta_shift,
            prev_y=prev_y[act], ar_phi=ar_phi, meas_noise_ratio=meas_noise_ratio,
            zero_dl=zero_dl, zero_method=zero_method,
            alpha_override=alpha_override, alpha1_override=alpha1_override,
        )
        if ar_prewhiten and ar_phi > 0.0:
            y_eff = p1.center + ((y_raw - p1.center) - ar_phi * (prev_y[act] - p1.center)) / math.sqrt(1.0 - ar_phi ** 2)
        else:
            y_eff = y_raw
        prev_y[act] = y_raw

        if miss_prob > 0.0:
            missed = rng.random(act.size) < miss_prob
        else:
            missed = None

        if is_svdd:
            new_st = detector.lam * (y_eff - p1.center) + (1.0 - detector.lam) * state[act]
            new_sc = (detector.score_batch(new_st))[:, None]
            if missed is not None and missed.any():
                new_st[missed] = state[act[missed]]
                new_sc[missed] = score[act[missed]]
                prev_h[act[missed]] = 2.0  # safe fallback interval after missing assay
            samp_cnt[act] += (1.0 if missed is None else (~missed).astype(float))
            pos_inc[act] = np.maximum(0.0, (new_sc - score[act])[:, 0])
            if missed is not None and missed.any():
                pos_inc[act[missed]] = 0.0
            state[act] = new_st
            score[act] = new_sc
        else:
            res = y_eff - p1.center
            if detector.continuous_time:
                lam_eff = 1.0 - (1.0 - detector.lambdas[None, :]) ** (h[:, None] / detector.h_ref)
                new_st = lam_eff[:, :, None] * res[:, None, :] + (1.0 - lam_eff[:, :, None]) * state[act]
                new_vf = (1.0 - lam_eff) ** 2 * ct_var_factor[act] + lam_eff ** 2
                quad = np.einsum("nkd,de,nke->nk", new_st, p1.cov_inv, new_st)
                new_sc = quad / np.maximum(new_vf, 1e-8)
            else:
                new_st = (
                    detector.lambdas[None, :, None] * res[:, None, :]
                    + (1.0 - detector.lambdas)[None, :, None] * state[act]
                )
                new_sc = np.einsum("nkd,kde,nke->nk", new_st, detector.inv_covs, new_st)
                new_vf = ct_var_factor[act]

            if missed is not None and missed.any():
                new_st[missed] = state[act[missed]]
                new_sc[missed] = score[act[missed]]
                new_vf[missed] = ct_var_factor[act[missed]]
                prev_h[act[missed]] = 2.0
            samp_cnt[act] += (1.0 if missed is None else (~missed).astype(float))
            inc_val = np.maximum(0.0, (new_sc - score[act]).max(axis=1))
            if missed is not None and missed.any():
                inc_val[missed] = 0.0
            pos_inc[act] = inc_val
            state[act] = new_st
            ct_var_factor[act] = new_vf
            score[act] = new_sc

        sig = score[act].max(axis=1) >= limit
        if sig.any():
            ids = act[sig]
            alive[ids] = False
            tts[ids] = cal_time[ids]
            sts[ids] = samp_cnt[ids]

    if alive.any():
        # For extreme small shifts or high limits, assign conservative bound
        ids = np.flatnonzero(alive)
        tts[ids] = cal_time[ids]
        sts[ids] = samp_cnt[ids]
    tot_h = max(sum(h_counts.values()), 1)
    return tts, sts, {k: v / tot_h for k, v in h_counts.items()}


def simulate_physical_steady_state(
    policy: PolicySpec,
    detector,
    scenario: str,
    limit: float,
    episodes: int,
    seed: int,
    t_warm: float = 200.0,
    max_obs: int = 4000,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Physical-time steady-state protocol (answering Reviewer #3):
    Run in-control up to physical horizon T_warm = 200.0 (discarding false alarms before T_warm).
    At T_warm, the process is inside an ongoing interval [T_{k-1}, T_k) with T_{k-1} < T_warm <= T_k!
    The fault arrives at physical time T_warm, so the first post-fault observation is taken at T_k
    (residual wait T_k - T_warm), and subsequent observations continue until alarm!
    """
    rng = np.random.default_rng(seed)
    p1 = detector.phase1
    d = p1.center.shape[0]
    is_svdd = isinstance(detector, SVDDDetector)
    k_len = 1 if is_svdd else len(detector.lambdas)

    coll_t: List[np.ndarray] = []
    coll_n: List[np.ndarray] = []
    got = 0

    while got < episodes:
        rem = episodes - got
        batch = max(512, int(math.ceil(2.2 * rem)))
        state = np.zeros((batch, d) if is_svdd else (batch, k_len, d), dtype=float)
        score = np.zeros((batch, k_len), dtype=float)
        pos_inc = np.zeros(batch, dtype=float)
        prev_h = np.full(batch, policy.intervals[0] if policy.mode != "fixed" else policy.fixed_h, dtype=float)
        clock = np.zeros(batch, dtype=float)
        alive = np.ones(batch, dtype=bool)
        crossed_warm = np.zeros(batch, dtype=bool)

        # Advance until every alive trajectory schedules its next sample at clock >= t_warm
        for _ in range(max_obs):
            act = np.flatnonzero(alive & (~crossed_warm))
            if act.size == 0:
                break
            h = policy.select_intervals(score[act].max(axis=1), pos_inc[act], prev_h[act], limit)
            next_clock = clock[act] + h
            prev_h[act] = h
            clock[act] = next_clock

            will_cross = next_clock >= t_warm
            # Paths that have NOT reached t_warm take an in-control sample now
            in_ctrl = act[~will_cross]
            if in_ctrl.size > 0:
                y = sample_scenario_ilr(rng, "normal", clock[in_ctrl], phase1=p1)
                if is_svdd:
                    nst = detector.lam * (y - p1.center) + (1.0 - detector.lam) * state[in_ctrl]
                    nsc = (detector.score_batch(nst))[:, None]
                else:
                    res = y - p1.center
                    nst = detector.lambdas[None, :, None] * res[:, None, :] + (1.0 - detector.lambdas)[None, :, None] * state[in_ctrl]
                    nsc = np.einsum("nkd,kde,nke->nk", nst, detector.inv_covs, nst)
                pos_inc[in_ctrl] = np.maximum(0.0, (nsc - score[in_ctrl]).max(axis=1))
                state[in_ctrl] = nst
                score[in_ctrl] = nsc
                sig = nsc.max(axis=1) >= limit
                alive[in_ctrl[sig]] = False

            # Paths whose scheduled next sample is at next_clock >= t_warm enter post-fault phase!
            crossed_warm[act[will_cross]] = True

        surv = np.flatnonzero(alive & crossed_warm)
        if surv.size == 0:
            continue
        state = state[surv]
        score = score[surv]
        pos_inc = pos_inc[surv]
        prev_h = prev_h[surv]
        # Residual time from T_warm to already-scheduled sample T_k!
        post_time = clock[surv] - t_warm
        post_samples = np.zeros(surv.size, dtype=float)
        p_alive = np.ones(surv.size, dtype=bool)
        out_t = np.zeros(surv.size, dtype=float)
        out_n = np.zeros(surv.size, dtype=float)

        for step in range(max_obs):
            act = np.flatnonzero(p_alive)
            if act.size == 0:
                break
            if step > 0:
                h = policy.select_intervals(score[act].max(axis=1), pos_inc[act], prev_h[act], limit)
                post_time[act] += h
                prev_h[act] = h
            post_samples[act] += 1.0
            y = sample_scenario_ilr(rng, scenario, post_time[act], phase1=p1)
            if is_svdd:
                nst = detector.lam * (y - p1.center) + (1.0 - detector.lam) * state[act]
                nsc = (detector.score_batch(nst))[:, None]
            else:
                res = y - p1.center
                nst = detector.lambdas[None, :, None] * res[:, None, :] + (1.0 - detector.lambdas)[None, :, None] * state[act]
                nsc = np.einsum("nkd,kde,nke->nk", nst, detector.inv_covs, nst)
            pos_inc[act] = np.maximum(0.0, (nsc - score[act]).max(axis=1))
            state[act] = nst
            score[act] = nsc
            sig = nsc.max(axis=1) >= limit
            if sig.any():
                ids = act[sig]
                p_alive[ids] = False
                out_t[ids] = post_time[ids]
                out_n[ids] = post_samples[ids]

        take = min(rem, surv.size)
        coll_t.append(out_t[:take])
        coll_n.append(out_n[:take])
        got += take

    return np.concatenate(coll_t), np.concatenate(coll_n)


if __name__ == "__main__":
    t0 = time.perf_counter()
    print("Building high-precision CRN calibration tape (100,000 trajectories x 360 steps)...")
    cal_tape_m3 = build_score_tape(DET_MEWMA3, "normal", n_traj=100000, t_max=360, seed=5101)
    p_fix4 = PolicySpec(0.2, 0.4, 0.7, 0.0, mode="fixed", fixed_h=4.0)
    L_fix4, ats_cal, rho_cal, _ = calibrate_on_tape(cal_tape_m3, p_fix4, lo=12.0, hi=18.0)
    print(f"CRN Calibrated Fixed(h=4): L={L_fix4:.5f}, cal_ATS0={ats_cal:.3f}, rho0={rho_cal:.4f} in {time.perf_counter()-t0:.2f}s")
    # Check independent test seed 101..1010 (10 x 20,000 = 200,000 trajectories)
    t1 = time.perf_counter()
    test_ats0 = [simulate_online(p_fix4, DET_MEWMA3, "normal", L_fix4, 20000, s)[0].mean() for s in EVAL_SEEDS]
    m_ats0 = float(np.mean(test_ats0))
    se_ats0 = float(np.std(test_ats0, ddof=1) / math.sqrt(10))
    print(f"Independent 200k test ATS0={m_ats0:.3f} +/- {2.262*se_ats0:.3f} [{m_ats0-2.262*se_ats0:.3f}, {m_ats0+2.262*se_ats0:.3f}] in {time.perf_counter()-t1:.2f}s")
