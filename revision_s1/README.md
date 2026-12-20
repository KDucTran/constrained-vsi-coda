# Supplementary material S1

## Reproducing the results

Use a writable copy with Python 3.12. The reference package versions are in requirements.txt. The summaries and numerical checks run without downloading data. The simulation scripts write their results beside the scripts, so keep an unchanged copy when comparing a new run.

    python -m pip install -r requirements.txt
    python verify.py
    python percentages.py
    python onset/decompose.py

The first check reconstructs the alarm-limit interpolation, checks paired and marginal intervals, verifies the wait and count identities, and checks secondary tables. The next two programs recover the percentage intervals and the two components of the random-onset comparison. Notation.pdf explains symbols in the article.

## Primary experiment

The initial comparison fits a shared limit and policy locations at 0.2485 assays per unit. It retains the gaps and weight found in threshold search. The refinement uses 600,000 separate in-control paths and keeps those policy parameters fixed. Use the files beginning with precision_ for the final results. The unprefixed files give the initial check described in Section 5.1. The refitted alarm limits in precision_limits.json supersede the limits in parameters.json for the final comparison.

Run these commands from the S1 directory to regenerate the two stages in order. The simulations can take several minutes. Fewer parallel workers reduce peak memory.

    python primary/comparison.py
    python primary/first_wait.py
    python primary/decisions.py
    python primary/precision.py --workers 2
    python primary/precision_first.py
    python primary/precision_decisions.py
    python refits/refits.py --workers 2
    python onset/random_onset.py
    python verify.py

| Article | Numerical records |
| --- | --- |
| Table 2 | secondary/eligible_runs.csv and search_summary.csv |
| Tables 3 and 4 | primary/precision_blocks.csv and precision_summary.csv |
| Table 5 | primary/precision_decision_counts.csv |
| Table 6 | primary/precision_first_blocks.csv and precision_first_summary.csv |
| Table 7 | refits/refits.csv, refit_contrasts.csv and refit_summary.csv |
| Table 8 | onset/onset_blocks.csv, onset_summary.csv and onset_contrasts.csv |
| Table 9 | review_primary/results/summary.csv and contrasts.csv |
| Table 10 | secondary/states.csv and varying_memory_parameters.csv |
| Figure 1 and Table 11 | secondary/workload.csv |
| Tables 12 and 13 | secondary/unseen.csv, stress.csv and rounded_zeros.csv |
| Table 14 | secondary/particle.csv, glass.csv, glass_positive_subcomposition.csv and particle/particle_followup.csv |

In the main tables, Score is score-only, First is startup-matched, Trend is trend-aware, Two is two-interval, Linear is the linear program and Fixed is the four-unit schedule. The Rate column measures completed assays per unit time. In the archived secondary data, Rate as a method name means trend-aware and Score only means score-only. Historical identifiers have been retained so that the original scripts can read the tables.

Table 4 uses the mean of the five ratios of fault-specific mean delays to the fixed schedule. For Table 5, pool by first versus later follow-ups and by stable versus the five faults. Divide the total number of changed waits and the total units advanced by the total number of decisions in the group. A single observation can cross several thresholds. Never sum their counts to obtain the number of changed waits. For schedule-independent paths, the total advance plus cutoff_adjustment equals the time difference against separately fitted score-only sampling. The code checks this identity on each block. It does not impose it on clock-dependent drift.

The three refitted policies share innovations within a reference fit. The refit draws repeat the reference and calibration steps while retaining the two cutoff spacings and the growth weight. The onset experiment draws separate conditional histories at shared onset times, using the final alarm limits. The primary percentages are ratios of paired means. Table 7 summarizes individual ratios over ten fits.

## Additional comparisons

The review_primary directory contains the separate twelve-policy experiment with individually calibrated limits and its own README. These schedules are used only for the additional comparisons. Several of their rates exceed the nominal target. The direct search records include ten starts per method with common screening paths. Optimizer settings and the eligibility rules are given in Sections 3.5 and 4.2.

For the particle-size replay, run the following command from the S1 directory.

    python particle/particle_followup.py particle secondary/particle.csv

The first particle file contains 52 historical measurements and the second contains 40 simulated observations. The script compares a common initial follow-up against an adaptive one and checks requested versus elapsed intervals. The glass records represent specimens classified by type. The original data are described in the cited UCI record, doi.org/10.24432/C5WW2P. The stress tests use 0.065 as the censoring threshold. The 0.015 row in censoring.csv is a separate sensitivity calculation. Additional source information appears in particle/SOURCES.txt.

S1 supplies executable code for the main comparisons and archived numerical results for the additional studies. It does not regenerate the original evolutionary search or every earlier calibration.
