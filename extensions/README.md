# Reproduction of the particle, glass and censoring analyses

Run the following command from this folder, with the dependencies in `../primary_audit/requirements.txt` installed and a C compiler available.

```sh
python check_cases.py --repo ../primary_audit --out ./checks
```

The required files are included in this package. Use `--case particle`, `--case glass`, `--case support` or `--case zero` for one analysis. The check reads the repository’s input data, the full-precision parameters in the primary summary and the archived results. It builds the reference simulation kernel in temporary storage. The checks were run with Python 3.12, NumPy 2.3.5, SciPy 1.17.0, pandas 2.2.3 and scikit-learn 1.8.0. Each comparison tests absolute agreement within 0.00000001 for the listed fields. Other software versions may change the simulated paths.

## Particle sizes

The 52 reference compositions estimate the mean and covariance of the isometric log-ratios. Two Dirichlet models generate the stable and shifted observations used to estimate delay. The separate 40-row replay starts at rows 1 and 3. The next waits of 8, 4, 2 and 1 map to strides of 4, 2, 1 and 1 rows. Each point in a trace lists the row and its maximum score divided by the alarm limit. The check stops at the first alarm, including any alarm before the designated change. The original clock uses the requested interval in the rate. The alternative clock uses twice the difference between successive row indices. The two clocks gave the same traces here. The standard errors describe simulation variability conditional on the fitted model and limits.

## Glass

The observed zero counts in each specimen pool are provided separately. The analysis excludes barium, replaces every zero in the remaining seven parts by 0.000065 of the closed composition and rescales positive parts proportionately. It samples with replacement and adds zero-mean Gaussian noise to the isometric log-ratios, using one hundredth of the estimated Type 1 covariance. The two fields ending in `_first` give the fractions of paths signalling at the first observation. These are experiments with resampled specimens. The original dataset does not identify a production sequence or determine why a component was recorded as zero.

The common-support diagnostic retains only the four parts positive in all three pools (sodium, aluminium, silicon and calcium), closes each row to unit sum, and repeats calibration and evaluation without zero replacement. Its choice of parts uses all pools. It tests sensitivity to removing zero-containing components and the associated signal jointly. It cannot isolate the effect of zero replacement alone. Fields ending in `_SE` give Monte Carlo standard errors for the mean elapsed times, conditional on the observed specimen pools and fitted limits.

## Rounded zeros

The reference results use 0.065 as the compositional cutoff. The check recreates the six sets of alarm limits by ten bisection steps on [12, 20], using 3,500 trajectories per step with seed 6602. The generic stress-test routine in the linked version specifies a cutoff of 0.015 and a search interval of [8, 26]. The supplementary results show the unadjusted times at 0.015 and the effect of using [8, 26] with the 0.065 cutoff. Calibration, in-control testing and fault evaluation use separate draws.

The censoring file compares exact marginal probabilities from the beta distribution of each Dirichlet part against a separate million-row simulation. The fraction of individual entries censored differs from the fraction of compositions with at least one censored part.
