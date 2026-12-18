# Industrial Datasets & Provenance

This directory contains the two published real-world industrial compositional datasets analyzed in **Section 4.4** and **Section 5.7 (Table 10 & Figure 6b)** of the manuscript.

## 1. European Food-Granule Particle-Size Manufacturing Stream (`D = 3`)

- **Files:**
  - `european_food_granule_phase1.csv` (`52` validated in-control Phase-I plant batches)
  - `european_food_granule_phase2.csv` (`40` sequential Phase-II production batches; assignable shift after batch `20`)
- **Compositional Parts:** Sieve weight fractions of medium (`medium_M`), small (`small_S`), and large (`large_L`) cereal granules summing to unity (subject to two-decimal reporting rounding in Phase-II, closed via `closure()` prior to isometric log-ratio transformation).
- **Primary Sources:**
  - Vives-Mestres, M., Daunis-i-Estadella, J., & Martín-Fernández, J. A. (2014). Out-of-control signals in three-part compositional T2 control chart. *Quality and Reliability Engineering International*, 30(3), 337--346. https://doi.org/10.1002/qre.1573
  - Tran, K. P., Heuchenne, C., & Balakrishnan, N. (2018). On the performance of MEWMA chart for compositional data. *Journal of Applied Statistics*, 46(6), 1060--1075. https://doi.org/10.1080/02664763.2018.1534788
  - Nguyen, H. D., Tran, K. P., & Heuchenne, C. (2025). Monitoring compositional data using support vector data description-based control charts. *Computers & Industrial Engineering*, 200, 110865 (Tables 3 & 4). https://doi.org/10.1016/j.cie.2025.110865

## 2. Industrial Float-Glass Eight-Oxide Chemical Composition Stream (`D = 8`)

- **File:** `uci_glass_identification.csv` (`214` glass specimens across `8` oxide weight percentages: `Na2O`, `MgO`, `Al2O3`, `SiO2`, `K2O`, `CaO`, `BaO`, `Fe2O3`)
- **Zero-Structure Profile:**
  - **Structural zeros:** `BaO` is absent (`0.00 wt%`) in `69/70` float-processed building window glass specimens (`Type == 1`), reflecting barium-free soda-lime float formulation; excluded from the `7`-part active soda-lime subcomposition and monitored via a dedicated impurity indicator. Specialty container/tableware/headlamp formulations (`Type in {5, 6, 7}`) introduce structural zeros in `MgO` and `K2O`.
  - **Rounded detection-limit zeros:** `Fe2O3` (`45/70` zeros) and `K2O` (`2/70` zeros) fall below the `0.01 wt%` X-ray fluorescence reporting limit and are imputed via multiplicative nonparametric replacement (`delta_j = 0.65 * 1e-4`; Martín-Fernández et al., 2003).
- **Primary Source & License:**
  - German, B. (1987). *Glass Identification* [Dataset]. UCI Machine Learning Repository (CC BY 4.0). https://doi.org/10.24432/C5WW2P
