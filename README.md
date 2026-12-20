# Constrained Differential Evolution for Explainable Adaptive Sampling in Compositional Process Monitoring

Official simulation, optimization, and verification repository for the study:

> **Constrained differential evolution for explainable adaptive sampling in compositional process monitoring**  
> Kim Duc Tran, Arne Johannssen, Zhenglei He, Sidharta Gautama, and Kim Phuc Tran  
> *Engineering Applications of Artificial Intelligence* (Manuscript `EAAI-26-31928`)

## Overview

This repository provides the complete simulation kernel (Python + optional C tape accelerator `src/fast_tape.c`), offline differential evolution search, monotone 128-bin linear-programming benchmark, exact waiting-time threshold explanation audit, repeated Phase-I reference-uncertainty refits, random intra-interval fault-onset simulations, and semi-synthetic / resampled compositional datasets (European food-granule particle fractions and UCI Glass Identification specimens).

All policies in the primary comparison are calibrated under simultaneous time-domain constraints on the in-control average time to signal ($\mathrm{ATS}_0 = 370.4$) and the routine measurement-rate ceiling ($\rho_0 \le 0.250$, using conservative design target $b_* = 0.2485$ so achieved rates and upper 95% confidence bounds strictly satisfy the ceiling).

## Repository Structure

```text
constrained-vsi-coda/
├── run_pipeline.py                 # Unified CLI: verify, export-tables, and run simulation suites
├── Makefile                        # Make shortcuts (make verify, make tables, make run-all)
├── requirements.txt                # Pinned Python 3.12 dependencies (compatible with Python >= 3.11)
├── CITATION.cff                    # Citation metadata
├── LICENSE                         # MIT License (code); see data/SOURCES.txt for dataset provenance
├── data/                           # Particle-size (Phase I & simulated Phase II) and UCI Glass CSVs
├── src/                            # Multiscale MEWMA/SVDD core simulator, solvers, and fast_tape.c
├── revision_s1/                    # Primary common-limit, LP benchmark, startup-matched, Phase-I refits, random onset
│   ├── verify.py                   # Instant numerical & statistical audit across all block outputs
│   ├── percentages.py              # Paired Fieller 95% confidence intervals
│   ├── primary/                    # Stage 1 (180k paths) & Stage 2 (600k paths) common-limit experiments
│   ├── refits/                     # 10 independent Phase-I (n = 500) reference estimations & recalibrations
│   ├── onset/                      # Ongoing production with random intra-interval fault onset U ~ Uniform[200, 208)
│   ├── particle/                   # 40-row particle replay under imposed vs. adaptive initial follow-up
│   ├── review_primary/             # Separate 12-policy individually calibrated detector comparison
│   └── secondary/                  # Archived outputs for solver budgets, state variants, workload curves, stress tests
├── extensions/                     # C-accelerated particle, 7-part/4-part glass, and rounded-zero checks
└── results/
    ├── manuscript_tables/          # Clean CSVs matching Tables 2--14 and Figure 1 (via export-tables)
    ├── checks/                     # Verified audit outputs (2D interval-dependent smoothing refit, zero limits)
    └── reference_paper_outputs/    # Historical baseline archive from initial snapshot (commit 11f51c7)
```

## Quick Start

### 1. Environment Setup

Use Python 3.12 (or Python 3.11+) on Linux/macOS with `gcc` or `clang` available on `PATH` for C tape acceleration:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

*(Note: `run_pipeline.py` automatically pins `OPENBLAS_NUM_THREADS=1`, `OMP_NUM_THREADS=1`, and `MKL_NUM_THREADS=1` for deterministic floating-point reductions.)*

### 2. Instant Verification & Standardized Table Export (~3 seconds)

Verify all alarm-limit interpolations, measurement-rate identities, all 19,204,735 threshold waiting-time explanations, paired $t$ and Fieller intervals, Phase-I refits, random-onset decompositions, and case-study traces without re-running multi-hour simulations:

```bash
python run_pipeline.py verify
python run_pipeline.py export-tables
```

All 13 empirical manuscript tables (`Table_02_...csv` through `Table_14_...csv`) and `Figure_01_delay_workload_curves.csv` are written to `results/manuscript_tables/` using the exact standardized policy and metric names of the revised paper.

### 3. Recomputing Simulations from Scratch

To recompute specific experimental suites or regenerate all results end-to-end:

```bash
# Primary common-limit comparison & 600,000-path limit refinement (Tables 3, 4, 5, 6)
python run_pipeline.py run --suite primary-stage1
python run_pipeline.py run --suite primary-stage2 --workers 4

# Ten independent Phase-I (n = 500) reference estimations & recalibrations (Table 7)
python run_pipeline.py run --suite refits --workers 4

# Ongoing production with uniform intra-interval fault onset on [200, 208) (Table 8)
python run_pipeline.py run --suite onset

# Particle-size & Glass composition experiments + 40-row replay (Table 14)
python run_pipeline.py run --suite particle-replay
python run_pipeline.py run --suite cases

# Additional detector, state/smoothing, workload trade-off, held-out & stress suites (Tables 2, 9--13, Figure 1)
python run_pipeline.py run --suite search
python run_pipeline.py run --suite detectors-12 --workers 4
python run_pipeline.py run --suite smoothing
python run_pipeline.py run --suite ablations
python run_pipeline.py run --suite heldout
python run_pipeline.py run --suite robustness
python run_pipeline.py run --suite zero-limits

# Or run the entire pipeline sequentially:
python run_pipeline.py run --suite all --workers 4
```

## Manuscript Table-to-Code Mapping

| Manuscript Item | Script(s) | Standardized Output Table |
| :--- | :--- | :--- |
| **Table 2** (Search budgets & dispersion) | `src/study1_solvers.py`, `check_search.py` | `results/manuscript_tables/Table_02_solver_screening.csv` |
| **Table 3** (In-control $\mathrm{ATS}_0$, $\rho_0$, interval shares) | `revision_s1/primary/comparison.py`, `precision.py` | `results/manuscript_tables/Table_03_in_control_validation.csv` |
| **Table 4** (Zero-state detection delays & LP benchmark) | `revision_s1/primary/comparison.py`, `precision.py` | `results/manuscript_tables/Table_04_startup_detection_delay.csv` |
| **Table 5** (Per-decision threshold advances $a_t$) | `revision_s1/primary/precision_decisions.py` | `results/manuscript_tables/Table_05_growth_term_decisions.csv` |
| **Table 6** (First follow-up $B_j$ vs. later waits) | `revision_s1/primary/precision_first.py` | `results/manuscript_tables/Table_06_startup_time_decomposition.csv` |
| **Table 7** (10 independent Phase-I reference refits) | `revision_s1/refits/refits.py` | `results/manuscript_tables/Table_07_phase1_reference_refits.csv` |
| **Table 8** (Random intra-interval fault onset) | `revision_s1/onset/random_onset.py`, `decompose.py` | `results/manuscript_tables/Table_08_ongoing_random_onset.csv` |
| **Table 9** (12-policy & Gaussian kernel detector) | `revision_s1/review_primary/replay.py`, `replay_locked.py` | `results/manuscript_tables/Table_09_additional_detectors.csv` |
| **Table 10** (Scheduling variables & varying memory) | `check_ablations.py`, `check_smoothing.py` | `results/manuscript_tables/Table_10_state_and_filter_variants.csv` |
| **Figure 1 & Table 11** (Delay--workload trade-off) | `check_ablations.py` (`--part budget`) | `results/manuscript_tables/Table_11_delay_workload_calibration.csv` |
| **Table 12** (Held-out shifts & unseen mechanisms) | `check_heldout.py` | `results/manuscript_tables/Table_12_heldout_shifts_and_mechanisms.csv` |
| **Table 13** (Autocorrelation, noise, loss, censoring) | `replay_robustness.py`, `check_zero_limits.py` | `results/manuscript_tables/Table_13_model_departure_stress.csv` |
| **Table 14** (Particle sizes & UCI Glass pools) | `extensions/check_cases.py`, `particle_followup.py` | `results/manuscript_tables/Table_14_particle_and_glass_cases.csv` |

## Data Provenance & Licensing

Code in this repository is released under the [MIT License](LICENSE). Source attributions and licences for the historical European food-granule measurements (`Vives-Mestres et al., 2014`; `Nguyen et al., 2025`) and the UCI Glass Identification dataset (`German, 1987`, CC BY 4.0) are documented in [`data/SOURCES.txt`](data/SOURCES.txt).
