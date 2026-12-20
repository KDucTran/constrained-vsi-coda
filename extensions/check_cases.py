"""Recompute the particle, glass and rounded-zero checks.

Use Python 3, the requirements in KDucTran/constrained-vsi-coda and a C compiler.
Example: python check_cases.py --repo ../primary_audit --out ./checks
Only public data, src/core.py, src/fast_tape.c and reference CSVs are required.
The simulation kernels are copied to a temporary directory to leave the checkout intact.
"""
import argparse
import json
import os
from pathlib import Path
import shutil
import sys
import tempfile

for variable in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS"):
    os.environ[variable] = "1"

import numpy as np
import pandas as pd
from scipy.special import betainc

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--repo", type=Path, required=True, help="Local repository root")
parser.add_argument("--out", type=Path, default=Path("checks"))
parser.add_argument("--case", choices=["all", "particle", "glass", "support", "zero"], default="all")
args = parser.parse_args()
out = args.out.resolve()
out.mkdir(parents=True, exist_ok=True)
data = args.repo / "data"
archive = args.repo / "results" / "reference_paper_outputs"
work = tempfile.TemporaryDirectory()
src = Path(work.name) / "src"
src.mkdir()
for name in ["core.py", "fast_tape.c"]:
    shutil.copyfile(args.repo / "src" / name, src / name)
sys.path.insert(0, str(src))
os.environ["VSI_CODA_RESULTS_DIR"] = str(Path(work.name) / "work")
import core as c

if c._LIB_TAPE is None:
    raise RuntimeError("The reference C backend could not be built. Install gcc or clang.")

primary = pd.read_csv(archive / "study2_primary_summary.csv").set_index("Method")
trend = primary.loc["Constrained trend-aware VSI-MEWMA"]
gap1, gap2 = trend.c2 - trend.c4, trend.c1 - trend.c2
fixed = c.PolicySpec(.2, .4, .7, 0., mode="fixed", fixed_h=4.)
modes = ("fixed", "score_only", "time_norm")
labels = ("Fixed", "Score only", "Rate")


def primary_policy(mode):
    names = ("Fixed-interval MEWMA (h=4)", "Constrained score-only VSI-MEWMA",
             "Constrained trend-aware VSI-MEWMA")
    row = primary.loc[names[modes.index(mode)]]
    policy = fixed if mode == "fixed" else c.PolicySpec(row.c4, row.c2, row.c1, row.w, mode=mode)
    return policy, row.L


def comparison(table, original, columns, name):
    """Report maximum absolute discrepancies before testing agreement."""
    assert len(table) == len(original)
    difference = (table[columns].to_numpy(float) - original[columns].to_numpy(float))
    discrepancy = np.abs(difference).max(axis=0)
    print(name, dict(zip(columns, discrepancy.tolist())), flush=True)
    pd.DataFrame({"field": columns, "max_absolute_difference": discrepancy}).to_csv(
        out / f"{name}_differences.csv", index=False)
    np.testing.assert_allclose(difference, 0., atol=1e-8, rtol=0.)


def detector(x):
    basis = c.helmert_basis(x.shape[1])
    y = c.ilr(x, basis)
    model = c.make_phase1_from_ilr(y, basis)
    weights = c.DET_MEWMA3.lambdas
    return c.MultiScaleDetector("Case", weights, c.build_inv_covs(model.cov, weights), model)


def calibration_tape(det, size, draw):
    """Compute maximum scores and positive within-scale increments once per simulated path."""
    levels = np.empty((size, 900), dtype=np.float32)
    jumps = np.empty_like(levels)
    state = np.zeros((size, 3, len(det.phase1.center)))
    prior = np.zeros((size, 3))
    lam = det.lambdas[None, :, None]
    for step in range(900):
        residuals = draw(size) - det.phase1.center
        state = lam * residuals[:, None, :] + (1.-lam) * state
        q = np.einsum("nkd,kde,nke->nk", state, det.inv_covs, state)
        levels[:, step] = q.max(axis=1)
        jumps[:, step] = np.maximum(0., (q-prior).max(axis=1))
        prior = q
    return c.PrecomputedTape(levels, jumps)


def fit_policy(tape, mode, particle):
    """Both adaptive variants use the rate policy's threshold gaps, as in the repository."""
    options = dict(target_ats0=200., lo=6., hi=18., tol=.06) if particle else dict(
        target_ats0=200., lo=10., hi=55., tol=.08)
    if mode == "fixed":
        return fixed, c.calibrate_on_tape(tape, fixed, **options)[0]
    lo, hi = .03, .88
    w = 0. if mode == "score_only" else trend.w
    for _ in range(14):
        first = (lo + hi) / 2
        policy = c.PolicySpec(first, min(.94, first+gap1), min(.99, first+gap1+gap2), w, mode=mode)
        limit, _, rate, _ = c.calibrate_on_tape(tape, policy, **options)
        if abs(rate - .25) <= .0006:
            break
        if rate > .25:
            lo = first
        else:
            hi = first
    return policy, limit


def params(policy):
    if policy.mode == "fixed":
        return {}
    return {name: getattr(policy, name) for name in ("c4", "c2", "c1", "w")}


def particle_replay(det, policy, limit, observations, use_actual_time=False):
    """Check all alarms, including pre-change ones. Rows 1 and 3 are common to each replay."""
    state = np.zeros((3, 2))
    q = np.zeros(3)
    previous = 4.
    index = 0
    trace = []
    while index < len(observations):
        y = c.ilr(observations[index:index+1], det.phase1.basis)[0] - det.phase1.center
        state = det.lambdas[:, None] * y + (1.-det.lambdas)[:, None] * state
        prior = q
        q = np.einsum("kd,kde,ke->k", state, det.inv_covs, state)
        maximum = float(q.max())
        increase = max(0., float((q-prior).max()))
        trace.append([index + 1, round(maximum / limit, 4)])
        if maximum >= limit:
            return index + 1, trace
        h = 4 if not index else int(policy.select_intervals(
            np.array([maximum]), np.array([increase]), np.array([previous]), limit)[0])
        stride = max(1, h//2)
        previous = float(2*stride if use_actual_time else h)
        index += stride
    return -1, trace


def check_particle():
    cols = ["medium_M", "small_S", "large_L"]
    x1, x2 = [c.closure(pd.read_csv(data / f"european_food_granule_phase{i}.csv")[cols].to_numpy(float))
              for i in [1, 2]]
    det = detector(x1)
    rng = np.random.default_rng(9501)
    stable = np.array([109.44, 7.29, 6.87])
    shifted = np.array([100., 10., 8.])
    tape = calibration_tape(det, 15000, lambda n: c.ilr(rng.dirichlet(stable, n), det.phase1.basis))
    results = []
    for mode, label in zip(modes, labels):
        policy, limit = fit_policy(tape, mode, True)
        t0, n0, _ = c.simulate_online(policy, det, "normal", limit, 30000, 8101, alpha_override=stable)
        t1, n1, _ = c.simulate_online(policy, det, "plant_shift", limit, 30000, 8102,
                                      alpha_override=stable, alpha1_override=shifted)
        signal, trace = particle_replay(det, policy, limit, x2)
        actual_signal, actual_trace = particle_replay(det, policy, limit, x2, True)
        results.append(dict(Method=label, L=limit, ATS0_hr=t0.mean(), rho0_per_hr=n0.mean()/t0.mean(),
                            PlantShift_ATS1_hr=t1.mean(), PlantShift_Assays_N1=n1.mean(),
                            Replay_Signal_Batch=signal, Replay_Total_Assays=len(trace),
                            Trace=json.dumps(trace), ActualTimeSignal=actual_signal,
                            ActualTimeAssays=len(actual_trace), ActualTimeTrace=json.dumps(actual_trace),
                            ATS0_SE=t0.std(ddof=1)/np.sqrt(len(t0)),
                            Shift_SE=t1.std(ddof=1)/np.sqrt(len(t1)),
                            **params(policy)))
    frame = pd.DataFrame(results)
    frame.to_csv(out / "particle.csv", index=False)
    ref = pd.read_csv(archive / "study7a_industrial_granule.csv")
    comparison(frame, ref, list(frame.columns[1:8]), "particle")
    assert frame.Trace.tolist() == ref.Trace.tolist(), "Replay paths differ"


def check_glass(common_support=False):
    raw = pd.read_csv(data / "uci_glass_identification.csv")
    parts = ["Na", "Mg", "Al", "Si", "K", "Ca", "Fe"]
    pools = [raw[raw.Type.isin(types)] for types in [[1], [2], [5, 6, 7]]]
    zero_counts = pd.DataFrame([dict(group=label, n=len(pool),
                                      **(pool[parts+["Ba"]] == 0).sum().to_dict())
                                for label, pool in zip(["1", "2", "5-7"], pools)])
    if common_support:
        # Diagnostic only. The intersection of positive supports uses all
        # specimen classes and is not an independently selected feature set.
        parts = ["Na", "Al", "Si", "Ca"]
        assert all((pool[parts] > 0).all().all() for pool in pools)
        clean = [c.closure(pool[parts].to_numpy(float)) for pool in pools]
    else:
        zero_counts.to_csv(out / "glass_zero_counts.csv", index=False)
        clean = [c.multiplicative_zero_replacement(pool[parts].to_numpy(float), np.full(7, .65 * (.01 / 100.)))
                 for pool in pools]
    dimension = len(parts) - 1
    det = detector(clean[0])
    model = det.phase1
    y0, y2, ys = [c.ilr(x, model.basis) for x in clean]

    def draw(pool, rng, n):
        indices = rng.integers(0, len(pool), n)
        return pool[indices] + rng.normal(0., .10, (n, dimension)) @ model.cov_half.T

    def evaluate(pool, seed, size, policy, limit):
        rng = np.random.default_rng(seed)
        state = np.zeros((size, 3, dimension))
        score = np.zeros((size, 3))
        increase = np.zeros(size)
        h = np.full(size, 4.)
        time = np.zeros(size)
        count = np.zeros(size)
        active = np.arange(size)
        lam = det.lambdas[None, :, None]
        for step in range(1500):
            if not active.size:
                break
            if step:
                h[active] = policy.select_intervals(score[active].max(axis=1), increase[active], h[active], limit)
            time[active] += h[active]
            count[active] += 1
            residual = draw(pool, rng, len(active)) - model.center
            new = lam * residual[:, None, :] + (1.-lam) * state[active]
            q = np.einsum("nkd,kde,nke->nk", new, det.inv_covs, new)
            increase[active] = np.maximum(0., (q-score[active]).max(axis=1))
            state[active] = new
            score[active] = q
            active = active[q.max(axis=1) < limit]
        assert not len(active), "Residual censoring at 1500 observations"
        return time.mean(), count.mean(), (count == 1).mean(), time.std(ddof=1)/np.sqrt(size)

    train_rng = np.random.default_rng(9601)
    tape = calibration_tape(det, 12000, lambda n: draw(y0, train_rng, n))
    results = []
    for mode, label in zip(modes, labels):
        policy, limit = fit_policy(tape, mode, False)
        t0, n0, _, se0 = evaluate(y0, 8501, 15000, policy, limit)
        t2, n2, p2, se2 = evaluate(y2, 8502, 12000, policy, limit)
        ts, ns, ps, ses = evaluate(ys, 8503, 12000, policy, limit)
        results.append(dict(Method=label, L=limit, ATS0=t0, rho0=n0/t0,
                            NonFloat_Type2_ATS1=t2, NonFloat_Type2_N1=n2,
                            Specialty_ATS1=ts, Specialty_N1=ns, Type2_first=p2, Specialty_first=ps,
                            ATS0_SE=se0, NonFloat_Type2_SE=se2, Specialty_SE=ses,
                            **params(policy)))
    frame = pd.DataFrame(results)
    if common_support:
        frame.to_csv(out / "glass_positive_subcomposition.csv", index=False)
        return
    frame.to_csv(out / "glass.csv", index=False)
    ref = pd.read_csv(archive / "study7b_industrial_glass.csv")
    ref.columns = [name.replace("Specialty_StructuralZero", "Specialty") for name in ref.columns]
    comparison(frame, ref, list(frame.columns[1:8]), "glass")


def check_zero():
    null_prob = []
    x = np.random.default_rng(975013).dirichlet(c.ALPHA0, size=1_000_000)
    for cutoff in [.015, .065]:
        p = betainc(c.ALPHA0, c.ALPHA0.sum()-c.ALPHA0, cutoff)
        censored = x < cutoff
        null_prob.append(dict(cutoff=cutoff, exact_per_entry=p.mean(),
                              empirical_per_entry=censored.mean(),
                              empirical_any_part=censored.any(axis=1).mean(),
                              **{f"part_{i+1}": v for i, v in enumerate(p)}))
    pd.DataFrame(null_prob).to_csv(out / "censoring.csv", index=False)
    results = []
    for replacement in ["mult", "add"]:
        for label, mode in zip(labels, modes):
            policy, limit = primary_policy(mode)

            def simulate(fault, alarm, size, seed, cutoff=.065):
                return c.simulate_online(policy, c.DET_MEWMA3, fault, alarm, size, seed,
                                         zero_dl=cutoff, zero_method=replacement)[:2]

            alternate = simulate("normal", limit, 6000, 6601, .015)[0].mean()
            unadjusted = simulate("normal", limit, 6000, 6601)[0].mean()
            # For this sensitivity analysis only, start the ten bisection
            # steps at [12, 20]. Compare the default stress-test grid
            # separately. Neither fit uses validation or post-change paths.
            def calibrate(lo, hi):
                for _ in range(10):
                    mid = (lo + hi) / 2.
                    if simulate("normal", mid, 3500, 6602)[0].mean() < 370.4:
                        lo = mid
                    else:
                        hi = mid
                return mid

            mid = calibrate(12., 20.)
            default = calibrate(8., 26.)
            td, nd = simulate("normal", default, 8000, 6603)
            fd = [simulate(fault, default, 4000, 6700 + j)[0].mean()
                  for j, fault in enumerate(c.TRAIN_FAULTS, 1)]
            t0, n0 = simulate("normal", mid, 8000, 6603)
            t1 = [simulate(fault, mid, 4000, 6700 + j)[0].mean()
                  for j, fault in enumerate(c.TRAIN_FAULTS, 1)]
            results.append(dict(Replacement=replacement, Method=label, Unadjusted_ATS0=unadjusted,
                                Recalibrated_L=mid, Recalibrated_ATS0=t0.mean(),
                                Recalibrated_rho0=n0.mean()/t0.mean(), Recalibrated_Mean_ATS1=np.mean(t1),
                                Unadjusted_ATS0_at_015=alternate,
                                Grid8to26_L=default, Grid8to26_ATS0=td.mean(),
                                Grid8to26_rho0=nd.mean()/td.mean(), Grid8to26_Mean_ATS1=np.mean(fd)))
            print(results[-1], flush=True)
    frame = pd.DataFrame(results)
    frame.to_csv(out / "rounded_zeros.csv", index=False)
    ref = pd.read_csv(archive / "study6_robustness.csv")
    ref = ref[ref.Condition.str.startswith("Rounded zeros DL=0.065")]
    comparison(frame, ref, list(frame.columns[2:7]), "rounded_zeros")


if args.case in ("all", "particle"):
    check_particle()
if args.case in ("all", "glass"):
    check_glass()
if args.case in ("all", "support"):
    check_glass(common_support=True)
if args.case in ("all", "zero"):
    check_zero()
