"""Recompute the paired summaries and check the reported calibration data."""
from pathlib import Path
import csv
from math import isclose
from statistics import mean, stdev, median

ROOT = Path(__file__).resolve().parent
FAULTS = ("Shift", "Sparse", "Dispersion", "Mixture", "Drift")


def read(name):
    with (ROOT / name).open(newline="") as stream:
        return list(csv.DictReader(stream))


def check(actual, expected):
    assert isclose(float(actual), float(expected), rel_tol=1e-10, abs_tol=1e-11), (
        actual, expected)


def run():
    data = read("refits.csv")
    pairs = read("refit_contrasts.csv")
    stats = read("refit_summary.csv")
    assert len(data) == 30 and len(pairs) == 10 and len(stats) == 9
    for b, row in enumerate(pairs):
        records = [d for d in data if int(d["Fit"]) == b]
        score, startup, trend = records
        assert [x["Policy"] for x in records] == [
            "Score-only", "Startup-matched", "Trend-aware"]
        assert int(row["Fit"]) == b
        for d in records:
            check(d["L"], score["L"])
            check(d["ARL0"], score["ARL0"])
            check(d["rho0"], float(d["ARL0"])/float(d["ATS0"]))
            check(d["Mean_delay"], mean(float(d[f]) for f in FAULTS))
            cuts = [float(d[c]) for c in ("c4", "c2", "c1")]
            assert 0 < cuts[0] < cuts[1] < cuts[2] < 1
            gaps = ((.0779693580598227, .0891686724593276) if d is trend
                    else (.03, .0322526533637596))
            for gap, a, z in zip(gaps, cuts, cuts[1:]):
                check(z-a, gap)
        s, c, t = [float(x["Mean_delay"]) for x in records]
        check(row["Score_minus_trend"], s-t)
        check(row["Score_minus_startup"], s-c)
        check(row["Startup_minus_trend"], c-t)
        check(row["Recovered_percent"], 100*(s-c)/(s-t))
        for f in FAULTS:
            check(row["Startup_minus_trend_"+f], float(startup[f])-float(trend[f]))
    for d in stats:
        x = [float(v[d["Contrast"]]) for v in pairs]
        for k, op in (("Mean", mean), ("SD", stdev), ("Minimum", min),
                      ("Median", median), ("Maximum", max)):
            check(d[k], op(x))
        check(d["Positive"], sum(v > 0 for v in x))
    print("All 30 records and ten paired comparisons agree with the summaries.")
    print("Largest estimated stable rate:", max(float(x["rho0"]) for x in data))


if __name__ == "__main__":
    run()
