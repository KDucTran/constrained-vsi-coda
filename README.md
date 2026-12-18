# Constrained Evolutionary Policy Optimization for Trend-Aware Adaptive Sampling of Compositional Process Streams

[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-3776AB.svg)](pyproject.toml)
[![C99 Accelerated](https://img.shields.io/badge/Kernel-ANSI%20C99%20%2B%20NumPy-00599C.svg)](src/fast_tape.c)
[![Reproducibility CI](https://img.shields.io/badge/Reproducibility-Verified%20Tables%201--10-2ea44f.svg)](scripts/verify_paper_tables.py)

Official reproducibility repository for **Manuscript EAAI-26-31928** submitted to *Engineering Applications of Artificial Intelligence*:

> **Constrained Evolutionary Policy Optimization for Trend-Aware Adaptive Sampling of Compositional Process Streams**
> Kim Duc Tran, Arne Johannssen, Zhenglei He, Sidharta Gautama, and Kim Phuc Tran

## Overview

Industrial chemical, metallurgical, food, and glass manufacturing lines monitor multi-part material proportions on the Aitchison simplex `$\mathcal{S}^D$` via laboratory or destructive assays. Standard variable sampling interval (VSI) control charts schedule the next measurement solely from the instantaneous scalar chart statistic, assigning identical waiting intervals to stagnant and rapidly climbing trajectories that cross the same sub-alarm level.

This repository provides a complete, deterministic Common-Random-Number (CRN) simulation, optimization, and industrial evaluation suite implementing:

- **Decoupled detector--scheduler architecture:** Deterministic alarm authority via multi-timescale isometric log-ratio (ilr) Multivariate Exponentially Weighted Moving Average (MEWMA) or Gaussian-kernel Support Vector Data Description (SVDD-MEWMA; Nguyen et al., 2025), paired with a four-parameter monotone scheduler driven by normalized severity `$s_t = Q_t / L_\pi$` and the **time-normalized positive score rate** `$\dot{\Delta}_t^+ = \max_k (q_t^{(k)} - q_{t-1}^{(k)})_+ / (h_t L_\pi)$`.
- **Exact workload-constrained policy optimization:** Enforces both in-control protection (`$ATS_0 = 370.4$`) and explicit stable sampling-rate budgets (`$\rho_0(\boldsymbol{\theta}, L_{\boldsymbol{\theta}}) \le \bar{\rho}_0 = 0.250$`) with classical neutral initialization (`$h_1 = 1/\bar{\rho}_0 = 4.0$`).
- **Multi-paradigm 10-seed solver benchmark:** Constrained Differential Evolution (DE), Covariance Matrix Adaptation Evolution Strategy (CMA-ES), Multi-start Nelder--Mead, Multi-seed Random Search, Discretized Markov Decision Process (`$16 \times 8$` MDP) value iteration, Episodic REINFORCE policy-gradient reinforcement learning, and analytical two-interval Markov-chain VSI-MEWMA (Nguyen et al., 2022).
- **Two real industrial compositional streams (`data/`):**
  1. **European food-granule particle-size manufacturing (`D = 3`):** `52` Phase-I and `40` Phase-II plant batches.
  2. **Industrial float-glass eight-oxide chemical compositions (`D = 8`):** `214` specimens exhibiting simultaneous **structural zeros** (`BaO`) and **rounded detection-limit zeros** (`Fe2O3`, `K2O`).

## Repository Structure

```text
constrained-vsi-coda/
├── .github/workflows/ci.yml           # Automated GitHub Actions CI (unit tests + table audit + smoke run)
├── CITATION.cff                       # Official GitHub citation metadata
├── LICENSE                            # MIT License
├── Makefile                           # One-command targets: test, verify, quick, reproduce, paper
├── README.md                          # Repository documentation and table-to-code mapping
├── pyproject.toml                     # Modern Python package configuration
├── requirements.txt                   # Pin-compatible scientific Python dependencies
├── data/
│   ├── DATA_PROVENANCE.md             # Citations, licenses, and zero-structure documentation
│   ├── european_food_granule_phase1.csv
│   ├── european_food_granule_phase2.csv
│   └── uci_glass_identification.csv
├── src/
│   ├── __init__.py
│   ├── fast_tape.c                    # ANSI C99 CRN bisection-secant & trajectory evaluation kernel
│   ├── core.py                        # Simplex ilr geometry, zero handling, MEWMA/SVDD, auto C compiler
│   ├── study1_solvers.py              # Study 1: 10-seed solver benchmark (Table 1, Figure 2)
│   ├── study2_primary.py              # Study 2: 12 primary methods & Phase-I bootstrap (Tables 2-4, Figs 3-4)
│   └── study3_7_extensions.py         # Studies 3-7: Ablation, Pareto, OC, Steady-State, Robustness, Industrial
├── scripts/
│   ├── reproduce_all.py               # Master CLI runner (--mode quick | --mode full)
│   └── verify_paper_tables.py         # Automated verifier auditing CSVs against Manuscript Tables 1-10
├── tests/
│   └── test_reproducibility.py        # Unit tests (ilr isometry, zero replacement, C vs NumPy equivalence)
├── results/
│   └── reference_paper_outputs/       # Pre-generated verified CSV outputs backing Tables 1-10 & Figures 2-6
└── paper/
    ├── Manuscript_Clean_EAAI_26_31928.tex
    ├── references.bib
    └── surnamefirstnat.bst
```

## Installation

Requires **Python 3.10+** and optionally `gcc` or `clang` (automatically detected on first run to compile `src/fast_tape.c` into `build/libfasttape.so` / `.dylib`; if no C compiler is present, `src/core.py` falls back automatically to vectorized NumPy).

```bash
git clone https://github.com/<your-org>/constrained-vsi-coda.git
cd constrained-vsi-coda
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## Reproducing the Results

### 1. Instant Audit & Fast Smoke Test (~20 seconds)

Run unit tests, audit all reference CSVs against **Tables 1--10** of the paper, and execute a scaled end-to-end smoke reproduction across CRN calibration, steady-state monitoring, SVDD-MEWMA, and both real industrial datasets:

```bash
# 1. Run unit tests (Helmert ilr isometry, zero replacement, C-vs-NumPy kernel equivalence)
python -m unittest discover -s tests -v

# 2. Verify every paper table (Tables 1--10) against reference CSV outputs
python scripts/verify_paper_tables.py

# 3. Run ~20-second end-to-end smoke pipeline
python scripts/reproduce_all.py --mode quick
```

### 2. Full 10-Seed Paper Reproduction (Exact Tables 1--10 & Figures 2--6)

Execute the complete multi-seed simulation and industrial validation pipeline (writes fresh CSVs to `results/latest_full_run/` and can then be audited with `verify_paper_tables.py`):

```bash
python scripts/reproduce_all.py --mode full
python scripts/verify_paper_tables.py --results-dir results/latest_full_run
```

Individual stages can also be executed independently:

```bash
python scripts/reproduce_all.py --mode full --stage 1     # Study 1: 10-seed solver benchmark
python scripts/reproduce_all.py --mode full --stage 2     # Study 2: 12-method primary benchmark & bootstrap
python scripts/reproduce_all.py --mode full --stage 3_7   # Studies 3-7: Ablations, Pareto, OC, Robustness, Industrial
```

### 3. Compiling the LaTeX Manuscript

```bash
cd paper
lualatex Manuscript_Clean_EAAI_26_31928.tex
bibtex Manuscript_Clean_EAAI_26_31928
lualatex Manuscript_Clean_EAAI_26_31928.tex
lualatex Manuscript_Clean_EAAI_26_31928.tex
```

## Mapping Manuscript Tables & Figures to Code and CSV Outputs

| Manuscript Artifact | Description | Source Script | Output CSV in `results/reference_paper_outputs/` |
| :--- | :--- | :--- | :--- |
| **Table 1 & Figure 2** | 10-seed solver benchmark (`B = 50..500`: CMA-ES, DE, Nelder--Mead, Random Search, REINFORCE, MDP) | `src/study1_solvers.py` | `study1_solver_summary.csv`, `study1_solver_10seeds.csv` |
| **Table 2, Figure 3, Figure 4** | Locked parameters, `12/12` independent `ATS_0` 95% CIs, `rho_0`, and interval occupancy `P_0(h)` | `src/study2_primary.py`, `src/study3_7_extensions.py` | `study2_primary_summary.csv`, `study2_primary_per_seed.csv` |
| **Table 3** | Zero-state `ATS_1`, calibration-adjusted `ATS_1^adj`, `J_rel`, and post-fault assays `E[N_1]` | `src/study2_primary.py`, `src/study3_7_extensions.py` | `study2_primary_summary.csv` |
| **Table 4 & Section 5.3** | Paired 10-seed contrasts (`kappa_pi` propagated CIs) & 10-replicate finite Phase-I (`N_I = 500`) bootstrap | `src/study2_primary.py`, `src/study3_7_extensions.py` | `study2_paired_contrasts.csv`, `study2_finite_phase1_bootstrap.csv` |
| **Table 5** | 5-way temporal state & continuous-time MEWMA smoothing ablation at matched `rho_0 = 0.250` | `src/study3_7_extensions.py` | `study3_state_ablation.csv` |
| **Table 6 & Figure 5** | Delay--workload Pareto frontier across `rho_bar_0 in {0.180, 0.220, 0.250, 0.320, 0.400, 0.465}` | `src/study3_7_extensions.py` | `study4_pareto_frontier.csv` |
| **Table 7 & Figure 6a** | Out-of-sample OC curves (`delta in [0.25, 2.00]`) & 3 held-out unseen fault structures | `src/study3_7_extensions.py` | `study5_oc_and_heldout.csv` |
| **Table 8** | Physical-time steady-state (`T_warm = 200`, intra-interval onset) & candidate action-set sensitivity | `src/study3_7_extensions.py` | `study5_physical_steady_state.csv`, `study5_action_set_sensitivity.csv` |
| **Table 9** | Robustness suite: AR(1) serial correlation, measurement noise, missing assays, rounded zeros | `src/study3_7_extensions.py` | `study6_robustness.csv` |
| **Table 10 & Figure 6b** | Real industrial streams: European food-granule (`D = 3`) & UCI float-glass oxides (`D = 8`) | `src/study3_7_extensions.py` | `study7a_industrial_granule.csv`, `study7b_industrial_glass.csv` |

## Strict Disjoint Random-Stream Partition

To prevent optimistic calibration or selection leakage, all random number generators (`numpy.random.default_rng`) use strictly non-overlapping seed blocks:

| Pipeline Stage | Seed Partition | Purpose |
| :--- | :--- | :--- |
| Phase-I Baseline Reference | `7` (`7501..7510` for finite `N_I = 500` outer bootstrap) | Estimate baseline ilr mean and covariance |
| SVDD-MEWMA Boundary Training | `42` | Fit Gaussian-kernel One-Class SVM support vectors |
| CRN Optimization Tapes | `9001..9199` | Pre-compute fixed CRN innovation streams for solver search |
| Multi-Seed Optimizer Initialization | `7001..7010` (`10` independent runs per solver) | Quantify inter-seed solver convergence and dispersion |
| Uncensored Fine Calibration | `6101..6110` (`max_obs = 8000`, zero censoring) | Lock final alarm thresholds `L_pi` and local slopes `kappa_pi` |
| Independent Zero-State Test Evaluation | `101, 202, ..., 1010` (`10` outer blocks) | Unbiased out-of-sample `ATS_0`, `ATS_1`, and paired `t`-intervals (`df = 9`) |
| Physical-Time Steady-State Evaluation | `2101, 2202, ..., 3010` (`10` outer blocks) | `T_warm = 200` steady-state delay with random intra-interval fault onset |
| Industrial Plant Streams | `8101..8503`, `9501`, `9601` | Granule manufacturing (`D = 3`) and float-glass oxide (`D = 8`) validation |

## Citation

```bibtex
@article{tran2027constrained,
  title   = {Constrained Evolutionary Policy Optimization for Trend-Aware Adaptive Sampling of Compositional Process Streams},
  author  = {Tran, Kim Duc and Johannssen, Arne and He, Zhenglei and Gautama, Sidharta and Tran, Kim Phuc},
  journal = {Engineering Applications of Artificial Intelligence},
  year    = {2027},
  note    = {Manuscript EAAI-26-31928}
}
```

## License

Released under the [MIT License](LICENSE). See [`data/DATA_PROVENANCE.md`](data/DATA_PROVENANCE.md) for original dataset attributions and licenses.
