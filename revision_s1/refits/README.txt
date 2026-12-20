Repeated reference fits for the startup comparison
==================================================

Run python refits.py in this directory with Python 3, NumPy and SciPy.
The optional flag --workers 3 evaluates three fits at a time. This uses
more memory. The reference run used NumPy 2.3.5 and SciPy 1.17.0.

Each fit b = 0,...,9 estimates the mean and covariance of five isometric
log-ratios from 500 independent six-part Dirichlet compositions (seed
3100 + b). The reference samples match those used for the earlier
finite-reference sensitivity check. All calibration and validation paths
here are fresh. The six concentrations are 8, 12, 15, 10, 9 and 11.

Each fit uses a new common alarm limit and separately recalibrated cutoff
locations for the score-only, startup-matched and trend-aware policies.
The target measurement rate is 0.2485 assays per time unit. The target
in-control average time to signal is 370.4. Bisection first targets
92.0444 assays to signal, then shifts each triplet of cutoffs to reach
the target measurement rate. Within one fit the same 120,000 stable paths
are reused for both steps. No validation path enters calibration.

The trend-aware policy retains its fitted weight of 5.5 time units.
The two gaps between thresholds are fixed within their respective families.
The startup-matched policy uses the trend-aware decision for the first
follow-up only. Its subsequent cutoffs retain the score-only spacings.
All three policies use an initial wait of four time units.

Each validation sample comprises 100,000 stable paths and 20,000 paths
per fault. The calibration seed is 963000 + 10*b, stable validation adds
one and the five fault seeds add two through six. Innovations are shared
at each assay index. For drift, common uniforms generate gamma variates
with shapes determined by each policy's elapsed time. All trajectories
continue to an alarm.

refits.csv contains the 30 policy-by-fit records. The startup-matched
cutoffs in this file apply after the first follow-up. ARL0 counts assays
through the signal, ATS0 measures elapsed time and rho0 is ARL0/ATS0.
Mean_delay and Mean_assays use equal weights across the five faults.

refit_contrasts.csv gives paired differences within each fit. Positive
values favor the policy being subtracted. Recovered_percent is 100 times
the score-only minus startup-matched mean delay divided by the score-only
minus trend-aware mean delay, computed separately for each fit.

refit_summary.csv gives descriptive summaries across the ten fits.
SD uses a denominator of nine. Positive counts fits with a value above
zero. Variation includes reference estimation, calibration and finite
validation samples. Neither the differential evolution search nor the
choice of chart parameters is repeated. The generating distribution of
the stable process is assumed known for the calibration simulations.

Run python verify_refits.py to check the stored paired differences,
summary statistics, rate calculations and threshold spacings.

Across the ten fits the mean delay difference between startup-matched
and trend-aware sampling ranged from 0.05153 to 0.07830 time units.
The startup-matched policy recovered between 93.03% and 95.29% of the
difference between score-only and trend-aware sampling. In every fit,
the startup-matched policy was faster for dispersion changes and the
trend-aware policy was faster for drift. Estimated stable measurement
rates across all thirty fitted schedules ranged from 0.24826 to 0.24890.
