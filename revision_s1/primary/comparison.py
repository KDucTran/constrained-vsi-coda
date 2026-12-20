"""Calibrate and compare six sampling schedules with independent test blocks.
Run python comparison.py. Inputs are the model constants and fitted spacings
below. No external files required. All paths are simulated until alarm.
"""
import os
for env in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[env] = "1"

import csv
from pathlib import Path
import numpy as np
from scipy.linalg import helmert
from scipy.special import gammaincinv
from scipy.stats import t as student

OUT = Path(__file__).resolve().parent
A = np.array([8., 12., 15., 10., 9., 11.])
B = helmert(len(A))
LAMBDA = np.array([.05, .15, .35])[:, None, None]
PHASE = np.log(np.random.default_rng(7).dirichlet(A, size=30000)) @ B.T
MU = PHASE.mean(axis=0)
COV = np.cov(PHASE.T) + 1.e-8 * np.eye(5)
INV = np.array([np.linalg.inv(k / (2.-k) * COV + 1.e-8 * np.eye(5))
                for k in LAMBDA[:, 0, 0]])
ACTIONS = np.array([8, 4, 2, 1])
LABELS = ("Score", "First", "Trend", "Two", "Linear", "Fixed")
M = len(LABELS)
FAULTS = ("Mean", "Sparse", "Dispersion", "Mixture", "Drift")
W = 5.5
SCORE = np.array([0.298115234375, 0.328115234375, 0.3603678877387596])
TREND = np.array([0.33048828125, 0.4084576393098227, 0.4976263117691503])
OFFSETS = np.stack((SCORE, SCORE, TREND))
N_CAL, N_STABLE, N_FAULT, BLOCKS = 180000, 20000, 8000, 10
CAL_SEED = 912700
TEST_SEED = 912800
ATS_TARGET, RATE_TARGET = 370.4, .2485


def update(state, log_gamma):
    # The log of the normalizing constant cancels in each Helmert contrast.
    y = (log_gamma @ B.T) - MU
    z = (1.-LAMBDA) * state + LAMBDA * y
    q = np.einsum("kni,kij,knj->kn", z, INV, z)
    return z, q


def tape(seed, n, upper):
    """Stable iid paths stored in sample order until each crosses upper."""
    rng = np.random.default_rng(seed)
    ids = np.arange(n, dtype=np.int32)
    state, prev = np.zeros((3, n, 5)), np.zeros((3, n))
    out = []
    while len(ids):
        state, q = update(state, np.log(rng.gamma(A, size=(len(ids), 6))))
        top = q.max(axis=0)
        inc = np.maximum(0., (q - prev).max(axis=0))
        out.append((ids, top, inc))
        keep = top < upper
        ids, state, prev = ids[keep], state[:, keep], q[:, keep]
    return out


def common_limit(paths, n, rate, lo=15., hi=15.45):
    # Only observations at least lo can end a path anywhere in this bracket.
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

    target = ATS_TARGET * rate
    assert arl(lo) < target < arl(hi)
    for _ in range(32):
        mid = (lo+hi)/2
        if arl(mid) < target:
            lo = mid
        else:
            hi = mid
    return min((lo, hi), key=lambda x: abs(arl(x)-target))


def decisions(paths, n, limit):
    """Yield the non-signalling visits, retaining observation order and IDs."""
    alive = np.ones(n, dtype=bool)
    for ids, top, inc in paths:
        alive[ids[top >= limit]] = False
        keep = alive[ids]
        if not keep.any():
            break
        yield ids[keep], top[keep]/limit, inc[keep]/limit
    assert not alive.any()



def schedule(j, step, severity, inc, h, cuts, rng):
    if j == 5:
        return np.full(len(h), 4, dtype=int)
    if j == 4:
        p = (cuts[4][(severity*128).astype(int)]-1)/7
        return np.where(rng.random(len(h)) < p, 8, 1)
    if j == 3:
        return np.where(severity < cuts[3][0], 8, 1)
    if j == 2 or (j == 1 and step == 1):
        severity = severity + W*inc/h
        j = 2
    return ACTIONS[np.searchsorted(cuts[j], severity, side='right')]


def stable(visits, n, j, cuts, seed=0, calibration=False,observer=None):
    rng = np.random.default_rng(seed)
    h = np.full(n, 4, dtype=int)
    assays, elapsed = n, 4*n
    freq = np.bincount(h, minlength=9)
    for step, (ids, severity, inc) in enumerate(visits, 1):
        action = schedule(j, step, severity, inc, h[ids], cuts, rng)
        if observer is not None and j==2:
            observer(step,severity,inc,h[ids],action)
        if j == 2:
            h[ids] = action
        assays += len(ids)
        elapsed += int(action.sum())
        if not calibration:
            freq += np.bincount(action, minlength=9)
    if not calibration:
        assert freq @ np.arange(9) == elapsed and freq.sum() == assays
    return [assays/n, elapsed/n, assays/elapsed, *(freq[ACTIONS]/assays)]


def mass(visits, n):
    counts = np.zeros(128)
    for _, s, _ in visits:
        counts += np.bincount((s*128).astype(int), minlength=128)
    return counts/n


def fit_linear(m0, limit):
    from scipy.optimize import linprog
    costs = []
    for k, fault in enumerate(FAULTS[:4], 1):
        rng = np.random.default_rng(CAL_SEED+k)
        z = np.zeros((3, N_CAL, 5))
        counts = np.zeros(128)
        while z.shape[1]:
            obs = innovation(rng, fault, np.zeros((1, z.shape[1])))[0]
            z, q = update(z, obs)
            s = q.max(axis=0)/limit
            keep = s < 1
            counts += np.bincount((128*s[keep]).astype(int), minlength=128)
            z = z[:, keep]
        costs.append(counts/(4*(N_CAL+counts.sum())))
    result = linprog(np.mean(costs,axis=0), A_ub=np.diff(np.eye(128),axis=0),
             b_ub=np.zeros(127), A_eq=m0[None,:], b_eq=[ATS_TARGET-4],
             bounds=(1,8), method='highs')
    assert result.success and abs(4+m0@result.x-ATS_TARGET)<1.e-6
    return np.clip(result.x,1,8)


def calibrate():
    paths = tape(CAL_SEED, N_CAL, 15.45)
    limit = common_limit(paths, N_CAL, RATE_TARGET)
    fixed = common_limit(paths, N_CAL, .25)
    visits = list(decisions(paths, N_CAL, limit))
    del paths
    cuts = [SCORE.copy(), SCORE.copy(), TREND.copy(), np.array([.315]), None, np.array([])]
    # Only the locations are fitted here. The first follow-up in First uses TREND.
    for j in (2,1,0,3):
        base = cuts[j].copy()
        lo, hi = -.045, .045
        for _ in range(19):
            delta = (lo+hi)/2
            cuts[j] = base + delta
            arl, ats, rate = stable(visits, N_CAL, j, cuts, calibration=True)[:3]
            if rate > RATE_TARGET:
                lo = delta
            else:
                hi = delta
        assert abs(rate-RATE_TARGET) < 1.e-5
        print("Calibration", LABELS[j], limit, cuts[j], ats, rate, flush=True)
    m0 = mass(visits, N_CAL)
    del visits
    cuts[4] = fit_linear(m0, limit)
    return np.array([limit]*5+[fixed]), cuts


def innovation(rng, fault, elapsed):
    """Generate observations in common across policies at each assay index."""
    n = elapsed.shape[1]
    if fault == "Drift":
        # Identical uniforms under all policies, with policy-specific shapes.
        g = np.minimum(elapsed/50., 1.)
        shapes = np.stack((8*(1+.9*g), 12*(1-.4*g)), axis=2)
        obs = np.empty((M, n, 6))
        obs[:, :, :2] = gammaincinv(shapes, rng.random(size=(n, 2)))
        obs[:, :, 2:] = rng.gamma(A[2:], size=(n, 4))
        return np.log(obs)
    shape = A
    if fault == "Mean":
        shape = A * [1.9, .55, 1., 1., 1., 1.]
    if fault == "Dispersion":
        shape = .28*A
    obs = rng.gamma(shape, size=(n, 6))
    if fault == "Sparse":
        obs[:, :2] *= [2.3, .45]
    if fault == "Mixture":
        obs[rng.random(n) < .45, 2:4] *= [2., .5]
    return np.broadcast_to(np.log(obs), (M, n, 6))


def postchange(seed, n, fault, limit, cuts, observer=None):
    rng = np.random.default_rng(seed)
    choices = np.random.default_rng(seed+1000000)
    h = np.full((M, n), 4, dtype=int)
    elapsed, count = np.zeros_like(h), np.zeros_like(h)
    alive = np.ones((M, n), dtype=bool)
    state = np.zeros((M, 3, n, 5))
    prev = np.zeros((M, 3, n))
    step = 0
    while alive.any():
        step += 1
        ids = np.flatnonzero(alive.any(axis=0))
        elapsed[:, ids] += h[:, ids] * alive[:, ids]
        count[:, ids] += alive[:, ids]
        obs = innovation(rng, fault, elapsed[:, ids])
        for j in range(M):
            z, q = update(state[j][:, ids], obs[j])
            top = q.max(axis=0)
            inc = np.maximum(0., (q-prev[j][:, ids]).max(axis=0))
            state[j][:, ids], prev[j][:, ids] = z, q
            alive[j, ids] &= top < limit[j]
            # Do not evaluate a score-bin index on paths that have signalled.
            use = alive[j,ids]
            dst = ids[use]
            prior=h[j,dst]
            h[j,dst] = schedule(j, step, top[use]/limit[j], inc[use]/limit[j],
                                 prior, cuts, choices)
            if observer is not None and j==2:
                observer(step,top[use]/limit[j],inc[use]/limit[j],prior,h[j,dst])
        if step == 1:
            assert np.array_equal(h[1], h[2])
    if fault != "Drift":
        assert np.all(count[:5] == count[0])
    return elapsed.mean(axis=1), count.mean(axis=1)


def write_csv(name, fields, rows):
    with (OUT/name).open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(fields)
        writer.writerows(rows)



def run():
    import json
    limits, cuts = calibrate()
    params = {name:dict(limit=limits[j], values=cuts[j].tolist()) for j,name in enumerate(LABELS)}
    (OUT/'parameters.json').write_text(json.dumps(params, indent=2))
    rows = []
    for block in range(BLOCKS):
        seed = TEST_SEED + 10*block
        paths = tape(seed, N_STABLE, max(limits))
        visits = list(decisions(paths, N_STABLE, limits[0]))
        stats = [stable(visits, N_STABLE, j, cuts, seed+1000000) for j in range(5)]
        del visits
        stats.append(stable(decisions(paths,N_STABLE,limits[5]),N_STABLE,5,cuts))
        del paths
        delays, counts = np.transpose(
            [postchange(seed+k, N_FAULT, fault, limits, cuts)
             for k, fault in enumerate(FAULTS, 1)], (1, 2, 0))
        for j, label in enumerate(LABELS):
            rows.append([block, label, *stats[j], *delays[j], delays[j].mean(),
                         *counts[j], counts[j].mean()])
        print("Test block", block, delays.mean(axis=1), flush=True)
    metrics = ["N0","ATS0","Rate","p8","p4","p2","p1",*FAULTS,"Mean_delay",
               *["n_"+f for f in FAULTS],"Mean_assays"]
    write_csv("blocks.csv", ["Block","Policy",*metrics], rows)
    vals = np.array([r[2:] for r in rows]).reshape(BLOCKS, M, -1)
    summary = []
    for label, x in [(name, vals[:,j]) for j,name in enumerate(LABELS)] + [
            ("Score-First", vals[:,0]-vals[:,1])] + [
            (LABELS[j]+"-Trend",vals[:,j]-vals[:,2]) for j in [0,1,3,4,5]]:
        for metric, col in zip(metrics, x.T):
            mean = col.mean()
            hw = student.ppf(.975, BLOCKS-1)*col.std(ddof=1)/np.sqrt(BLOCKS)
            summary.append([label, metric, mean, mean-hw, mean+hw])
            if metric in ('Rate','ATS0','Mean_delay','Mean_assays'):
                print(label, metric, f"{mean:.6f} [{mean-hw:.6f}, {mean+hw:.6f}]")
    write_csv("summary.csv", ["Comparison","Metric","Mean","Low95","High95"], summary)


if __name__ == "__main__":
    run()
