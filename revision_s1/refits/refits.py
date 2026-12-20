"""Sensitivity of the startup comparison to fitting the reference distribution.

Run python refits.py with Python 3, NumPy and SciPy. Outputs are placed next
to this file. The sole optional argument, --workers, controls parallelism
across fits. Reproducibility does not depend on the number of workers.
"""
import os
for variable in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[variable] = "1"

import argparse
import csv
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np
from scipy.linalg import helmert
from scipy.special import gammaincinv

OUT = Path(__file__).resolve().parent
A = np.array([8., 12., 15., 10., 9., 11.])
B = helmert(len(A))
LAMBDA = np.array([.05, .15, .35])[:, None, None]
ACTIONS = np.array([8, 4, 2, 1])
LABELS = ("Score-only", "Startup-matched", "Trend-aware")
FAULTS = ("Shift", "Sparse", "Dispersion", "Mixture", "Drift")
W = 5.5
SCORE = np.array([0.2995806503295898, 0.32958065032958983, 0.36183330369334943])
TREND = np.array([0.33232837677001953, 0.4102977348298422, 0.4994664072891698])
OFFSETS = np.stack((SCORE, SCORE, TREND))
N_CAL, N_STABLE, N_FAULT, FITS = 120000, 100000, 20000, 10
ATS_TARGET, RATE_TARGET = 370.4, .2485


class Reference:
    def __init__(self, seed):
        phase = np.log(np.random.default_rng(seed).dirichlet(A, size=500)) @ B.T
        self.mu = phase.mean(axis=0)
        cov = np.cov(phase.T) + 1.e-8 * np.eye(5)
        self.inv = np.array([np.linalg.inv(k / (2.-k) * cov + 1.e-8 * np.eye(5))
                             for k in LAMBDA[:, 0, 0]])

    def update(self, state, log_gamma):
        # The common log closure term cancels under the Helmert contrasts.
        y = log_gamma @ B.T - self.mu
        z = (1.-LAMBDA) * state + LAMBDA * y
        q = np.einsum("kni,kni->kn", z @ self.inv, z)
        return z, q

    def tape(self, seed, n, upper):
        """Generate stable trajectories until each crosses the upper limit."""
        rng = np.random.default_rng(seed)
        ids = np.arange(n, dtype=np.int32)
        state, prev = np.zeros((3, n, 5)), np.zeros((3, n))
        out = []
        while len(ids):
            state, q = self.update(state, np.log(rng.gamma(A, size=(len(ids), 6))))
            top = q.max(axis=0)
            inc = np.maximum(0., (q - prev).max(axis=0))
            out.append((ids, top, inc))
            keep = top < upper
            ids, state, prev = ids[keep], state[:, keep], q[:, keep]
        return out


def common_limit(paths, n, lo=14.5, hi=16.5):
    """Match the in-control mean assay count to ATS_TARGET times RATE_TARGET."""
    events = []
    for j, (ids, top, _) in enumerate(paths, 1):
        m = top >= lo
        if m.any():
            events.append((ids[m], top[m], np.full(m.sum(), j, dtype=np.int32)))
    idx, tops, steps = [np.concatenate(v) for v in zip(*events)]

    def arl(limit):
        hit = np.full(n, len(paths)+1, dtype=np.int32)
        m = tops >= limit
        np.minimum.at(hit, idx[m], steps[m])
        assert hit.max() <= len(paths)
        return hit.mean()

    target = ATS_TARGET * RATE_TARGET
    assert arl(lo) < target < arl(hi)
    for _ in range(32):
        mid = (lo+hi)/2
        if arl(mid) < target:
            lo = mid
        else:
            hi = mid
    return min((lo, hi), key=lambda x: abs(arl(x)-target))


def decisions(paths, n, limit):
    """Retain the visits preceding the signal in order of observation."""
    alive = np.ones(n, dtype=bool)
    for ids, top, inc in paths:
        alive[ids[top >= limit]] = False
        keep = alive[ids]
        if not keep.any():
            break
        yield ids[keep], top[keep]/limit, inc[keep]/limit
    assert not alive.any()


def stable(visits, n, j, cuts, trend_cuts):
    """Return mean count and elapsed time, including the signalling assay."""
    h = np.full(n, 4, dtype=int)
    assays, elapsed = n, 4*n
    for step, (ids, severity, inc) in enumerate(visits, 1):
        if j == 2 or (j == 1 and step == 1):
            risk = severity + W * inc / h[ids]
            action = ACTIONS[np.searchsorted(trend_cuts, risk, side="right")]
            h[ids] = action
        else:
            action = ACTIONS[np.searchsorted(cuts, severity, side="right")]
        assays += len(ids)
        elapsed += int(action.sum())
    return assays/n, elapsed/n


def calibrate(ref, seed):
    paths = ref.tape(seed, N_CAL, 16.5)
    limit = common_limit(paths, N_CAL)
    visits = list(decisions(paths, N_CAL, limit))
    del paths
    cuts = OFFSETS.copy()
    # Fit the trend-aware schedule first so the startup control can copy h2.
    for j in (2, 1, 0):
        lo, hi = -.045, .045
        for _ in range(18):
            delta = (lo+hi)/2
            cuts[j] = OFFSETS[j] + delta
            arl, ats = stable(visits, N_CAL, j, cuts[j], cuts[2])
            if arl/ats > RATE_TARGET:
                lo = delta
            else:
                hi = delta
        assert abs(arl/ats-RATE_TARGET) < 1.e-5
    return limit, cuts


def innovation(rng, fault, elapsed):
    """Generate observations in common across policies at each assay index."""
    n = elapsed.shape[1]
    if fault == "Drift":
        # Identical uniforms under all policies, with policy-specific shapes.
        g = np.minimum(elapsed/50., 1.)
        shapes = np.stack((8*(1+.9*g), 12*(1-.4*g)), axis=2)
        obs = np.empty((3, n, 6))
        obs[:, :, :2] = gammaincinv(shapes, rng.random(size=(n, 2)))
        obs[:, :, 2:] = rng.gamma(A[2:], size=(n, 4))
        return np.log(obs)
    shape = A
    if fault == "Shift":
        shape = A * [1.9, .55, 1., 1., 1., 1.]
    if fault == "Dispersion":
        shape = .28*A
    obs = rng.gamma(shape, size=(n, 6))
    if fault == "Sparse":
        obs[:, :2] *= [2.3, .45]
    if fault == "Mixture":
        obs[rng.random(n) < .45, 2:4] *= [2., .5]
    return np.broadcast_to(np.log(obs), (3, n, 6))


def postchange(ref, seed, n, fault, limit, cuts):
    rng = np.random.default_rng(seed)
    h = np.full((3, n), 4, dtype=int)
    elapsed, count = np.zeros_like(h), np.zeros_like(h)
    alive = np.ones((3, n), dtype=bool)
    state = np.zeros((3, 3, n, 5))
    prev = np.zeros((3, 3, n))
    step = 0
    while alive.any():
        step += 1
        ids = np.flatnonzero(alive.any(axis=0))
        elapsed[:, ids] += h[:, ids] * alive[:, ids]
        count[:, ids] += alive[:, ids]
        obs = innovation(rng, fault, elapsed[:, ids])
        for j in range(3):
            z, q = ref.update(state[j][:, ids], obs[j])
            top = q.max(axis=0)
            inc = np.maximum(0., (q-prev[j][:, ids]).max(axis=0))
            state[j][:, ids], prev[j][:, ids] = z, q
            alive[j, ids] &= top < limit
            use_rate = j == 2 or (j == 1 and step == 1)
            risk = top/limit
            if use_rate:
                risk += W * (inc/limit) / h[j, ids]
            thresholds = cuts[2] if use_rate else cuts[j]
            h[j, ids] = ACTIONS[np.searchsorted(thresholds, risk, side="right")]
        if step == 1:
            assert np.array_equal(h[1], h[2])
    if fault != "Drift":
        assert np.all(count == count[0])
    return elapsed.mean(axis=1), count.mean(axis=1)


def write_csv(name, fields, rows):
    with (OUT/name).open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(fields)
        writer.writerows(rows)


def fit(b):
    ref = Reference(3100+b)
    seed = 963000 + 10*b
    limit, cuts = calibrate(ref, seed)
    print("Fit", b, "calibration complete", limit, flush=True)
    visits = list(decisions(ref.tape(seed+1, N_STABLE, limit), N_STABLE, limit))
    stable_means = np.array([stable(visits, N_STABLE, j, cuts[j], cuts[2])
                             for j in range(3)])
    del visits
    delays, counts = np.transpose(
        [postchange(ref, seed+k, N_FAULT, fault, limit, cuts)
         for k, fault in enumerate(FAULTS, 2)], (1, 2, 0))
    data = []
    assert np.ptp(stable_means[:, 0]) == 0.
    for j, label in enumerate(LABELS):
        arl, ats = stable_means[j]
        data.append([b, label, limit, *cuts[j], arl, ats, arl/ats,
                     *delays[j], delays[j].mean(), counts[j].mean()])
    diff_all = delays[0] - delays[2]
    diff_start = delays[0] - delays[1]
    diff_res = delays[1] - delays[2]
    assert np.allclose(diff_all, diff_start + diff_res)
    contrasts = [b, diff_all.mean(), diff_start.mean(), diff_res.mean(),
                 100.*diff_start.mean()/diff_all.mean(), *diff_res]
    print("Fit", b, "complete", contrasts[:5], flush=True)
    return data, contrasts


def run(workers):
    if workers == 1:
        results = list(map(fit, range(FITS)))
    else:
        with ProcessPoolExecutor(max_workers=workers) as pool:
            results = list(pool.map(fit, range(FITS)))
    data = [row for group, _ in results for row in group]
    contrasts = [x for _, x in results]
    write_csv("refits.csv", ["Fit","Policy","L","c4","c2","c1","ARL0","ATS0",
              "rho0",*FAULTS,"Mean_delay","Mean_assays"], data)
    fields = ["Score_minus_trend","Score_minus_startup","Startup_minus_trend",
              "Recovered_percent", *["Startup_minus_trend_"+f for f in FAULTS]]
    write_csv("refit_contrasts.csv", ["Fit",*fields], contrasts)
    vals = np.array(contrasts)[:, 1:]
    stats = []
    for field, column in zip(fields, vals.T):
        stats.append([field, column.mean(), column.std(ddof=1),
                      column.min(), np.median(column), column.max(),
                      int((column > 0).sum())])
    write_csv("refit_summary.csv", ["Contrast","Mean","SD","Minimum","Median",
              "Maximum","Positive"], stats)
    for row in stats:
        print(*row)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=1)
    run(parser.parse_args().workers)
