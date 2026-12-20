# Replay of the twelve fixed policies

This study evaluates the selected policies on simulated six-part compositions. It conditions on the alarm limits, schedule parameters and sensitivity coefficients in `policies.json`. Search and calibration precede this analysis. The replay regenerates the Phase I sample and kernel training set and simulates each trajectory. No process record or network access is required.

## Running the simulation

Use Python 3.12.16 and the versions in `requirements.txt` to match the supplied run. From this directory, the following commands reproduce and compare the first block.

```bash
python -m pip install -r requirements.txt
python replay.py --blocks 1 --workers 2
python compare.py
```

For all ten blocks use the following commands.

```bash
python replay.py --blocks 10 --workers 3
python compare.py
```

The program writes to `replayed/` by default. To recompute the two summary tables from the supplied blocks alone, run `python aggregate.py results`. The latter command updates the summary files in place. Exact replication can depend on the random number and numerical libraries, particularly when a decision falls very close to a threshold.

## Files and definitions

- `policies.json` specifies the alarm limit for each method and the slope used for the local calibration adjustment. Entries include the fixed wait or the ordered scheduling cutoffs and growth weight, as applicable. Grid rows index severity, columns index rate, and the four rows of the policy-gradient coefficient matrix correspond to waits of 8, 4, 2 and 1.
- `results/blocks.csv` contains 120 rows. The stable simulation in block b uses seed 101b. The five fault simulations add 10,000 times the fault index, in the order mean shift, sparse perturbation, dispersion, mixture and gradual drift. Each block contains 15,000 stable paths and 5,000 per fault for the ten ordinary charts, or 12,000 stable paths and 4,000 per fault for the two kernel charts. This gives 4,640,000 paths. The simulation raises an error if any path survives 8,000 assays.
- `ATS0` is the mean elapsed time to a false alarm. `N0` is the mean number of assays to a false alarm and `rho0` is their ratio N0/ATS0. The columns `p8`, `p4`, `p2` and `p1` give the respective shares of all stable intervals, including the first. The clock starts at zero. The first wait is four except for the fixed two-unit comparator.
- `delay` and `assays` are arithmetic means across the five faults, with fault onset at time zero. `adjusted` subtracts sensitivity times (ATS0 − 370.4) from the delay within a block. This calculation conditions on the supplied sensitivity. `max_steps` is the largest number of assays observed on any path for that method and block.
- `results/summary.csv` averages the block estimates. The relative-delay index averages five ratios, each formed from the fault-specific mean delay divided by its fixed four-unit counterpart.
- `results/contrasts.csv` subtracts the second schedule from the first within each block. Percentages use the first schedule as denominator. Two-sided 95% intervals use the sample standard deviation of block estimates or paired differences, divided by the square root of the number of blocks and multiplied by the corresponding Student quantile. The one-block replay leaves interval endpoints empty. A shared seed pairs blocks without requiring individual trajectories to stay aligned after alarms.

The schedule labels are `fixed4` and `fixed2` for constant waits, `zones` for the heuristic score thresholds, `instant` for the unsmoothed quadratic score, `two_interval` for the two-wait rule, `kernel_fixed` and `kernel_rate` for the kernel chart, `grid` for the occupancy grid, `gradient` for the policy-gradient comparator, `score_only` for the separately fitted score rule, `rate_off` for the rate rule with its growth weight set to zero, and `rate` for the fitted growth-rate schedule.
