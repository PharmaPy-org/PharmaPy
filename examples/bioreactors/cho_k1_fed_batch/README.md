# CHO-K1 Fed-Batch Calibration, Identifiability, and MBDoE Prototype (WP3.3: `#362`, `#363`)

This example demonstrates a license-clean, end-to-end bioprocess calibration,
practical identifiability, profile-likelihood, `CalibrationRecord` integrity &
replay, and local D-optimal model-based experiment design (MBDoE) workflow in
PharmaPy using real mammalian cell-culture bioreactor data.

## 1. Upstream Dataset Attribution and License

- **Dataset:** *Dataset Based on Chinese Hamster Ovary (CHO) Cultivations including Turbidity, Permittivity, O2 and CO2 Measurements*
- **Creators:** Selina Uhlendorff, Ruwen Fulek, Jonas Eimler, Miriam Pein-Hackelbusch, and Björn Frahm (OWL University of Applied Sciences and Arts, Lemgo, Germany)
- **Version DOI:** <https://doi.org/10.5281/zenodo.20829178>
- **Concept DOI:** <https://doi.org/10.5281/zenodo.20829177>
- **Companion Data Descriptor:** <https://doi.org/10.20944/preprints202611.0377.v1>
- **License:** Creative Commons Attribution 4.0 International (**CC BY 4.0**, <https://creativecommons.org/licenses/by/4.0/>)
- **Offline Cell Counter:** **Countstar BioTech** automated image-based cell analyzer (per companion descriptor; offline metabolite concentrations are measured by the campaign's offline medium bioanalyzer).
- **Upstream Archive (`Dataset.zip`, 227,627,771 bytes — NOT committed):**
  - MD5: `71b2a35b7df2ed11644ec9f177453772`
  - SHA-256: `46a6b92b77883d56df3be015895d93c85b2b2547121af0b8bc0a92f3fbefd17b`

Full attribution and modification notes are recorded in [`data/ATTRIBUTION.md`](data/ATTRIBUTION.md)
and pinned by LF-normalized SHA-256 digests in [`data/provenance.json`](data/provenance.json).

## 2. Dataset Audit and Run Selection

All 24 parallel bioreactor runs (`EXP001`–`EXP009` batch; `EXP010`–`EXP012` fed-batch)
were audited directly from the raw `.xlsx` workbooks (`offline_CellAnalysis`,
`offline_MediumAnalysis`, `inline_ProcessParameters`, `online_Feed`, `online_NaOH`,
with verified OOXML `inlineStr` worksheet headers) and cross-checked against the
time-axis aligned `.csv` files:

- **Basal-medium compatibility (`TCX6D` vs `TC-42`):**
  - **Homogeneous TCX6D fed-batch subset (selected):** `EXP011_R01`, `EXP012_R01`,
    and `EXP012_R02` share identical initial osmolality (`320–323 mOsmol/kg`), early
    exponential growth rate (`0.030–0.034 1/h`), glycolytic lactate yield (`~0.70 g/g`),
    and bleed-free fed-batch operation (`V_0 = 0.545 L`, `V_end = 0.754–0.803 L`)
    without post-depletion lactate re-consumption.
    - **Calibration runs:** `EXP012_R01` and `EXP012_R02` (two distinct physical
      reactors, never averaged into one synthetic reactor).
    - **Independent, intervened out-of-campaign holdout:** `EXP011_R01` (separate
      campaign with different inoculum density `0.36 x 10^6 cells/mL`, feed onset
      `51.8 h` vs `48.0 h`, and simulation-window feed `228.50 g` vs `274.34–281.88 g`).
      Per the companion descriptor (`10.20944/preprints202611.0377.v1`), after bacterial
      contamination occurred in parallel reactor `EXP011_R02`, **antibiotics were
      administered to both `EXP011` reactors as a precaution**, and **`EXP011` also
      used a modified lower impeller configuration**. `EXP011_R01` therefore tests
      out-of-campaign generalization under both process-schedule and experimental
      interventions rather than an exact replicate condition.
  - **Excluded contaminated reactor:** `EXP011_R02` is excluded due to bacterial
    contamination after `~51 h` (dissolved O₂ crashes to `3.06%`, ammonium spikes to
    `48.93 mmol/L`, VCD collapses to `0.00`, feeding stopped at `11.43 g`).
  - **Incompatible TC-42 fed-batch pair (`EXP010_R01`, `EXP010_R02`):** Exhibited lower
    initial osmolality (`298–299 mOsmol/kg`, matching `EXP001`–`EXP007`), an `~18 h`
    lag phase (`mu_0_48 = 0.013–0.017 1/h`), `~2x` higher cell yield on glucose, lower
    lactate yield (`~0.48 g/g`), `817.44–857.27 g` simulation-window feed, and four
    large bleed withdrawals (`87–300 mL`). Pooling `EXP010` with `EXP012` inflates
    reduced chi-square `s^2` by `>20x` (`59.3` vs `2.7`). `EXP010_R01`/`R02` are
    extracted into `data/` for bleed and volume-closure verification but excluded from
    TCX6D kinetic calibration.
  - **Batch runs (`EXP001`–`EXP009`):** Exhibit post-glucose-depletion lactate
    re-consumption at low osmolality (`~260–280 mOsmol/kg`), outside the high-lactate
    fed-batch regime modeled here.
- **Raw `.xlsx` `NaN` vs aligned `.csv` `0.0` audit:** Empty offline cells in raw
  `.xlsx` `offline_MediumAnalysis` reflect concentrations below the offline analyzer's
  detection/quantification limit (the companion descriptor `10.20944/preprints202611.0377.v1`
  does not publish an exact numeric LOD), whereas the time-axis aligned `.csv` tables
  zero-fill those cells to `0.0` (`8–11` cells per clean fed-batch run). Curated CSVs
  extract directly from raw `.xlsx` and preserve empty cells as `NaN` without fabricating
  zero values.
- **`EXP012_R01` inline gap and piecewise feed-onset audit:**
  - The time-axis aligned `EXP012_fed-batch_R01_inline.csv` contains six gaps `> 0.5 h`,
    including a `19.35 h` gap (`53.92–73.27 h`) across which cumulative feed rose from
    `9.22` to `52.95 g` and NaOH rose from `2.50` to `12.70 g`. Auditing the raw `.xlsx`
    worksheets confirms `R01_online_Feed` (`max_dt = 0.00861 h`) and `R01_online_NaOH`
    (`max_dt = 0.05833 h`) are continuous across the entire run with zero lost feed mass.
  - **Piecewise-interval feed-onset approximation on `EXP012_R01`:** Raw `R01_online_Feed`
    reads `0.00 g` through `47.9917 h` and jumps to `1.51 g` at `48.0000 h`. Because
    offline sample boundaries occur at `40.0 h` and `48.0 h`, piecewise-interval averaging
    distributes that `1.51 g` increment (`0.55%` of total feed) across `[40.0, 48.0] h`
    (`~0.000189 L/h`), smearing feed onset backward by `8 h`.
- **Vessel working-volume limits, mass closure, and checkpoint vs full-resolution volume closure:**
  - **Equipment vs operating vs design volume limits:**
    - **Equipment maximum working volume:** `1.00 L` (companion descriptor).
    - **Historical fed-batch operating envelope:** `~0.55–0.8 L` nominal (`EXP012_R02`
      reaches `0.80263 L` logged at `219.0 h` and `0.80761 L` peak inline; `EXP010_R01`
      peaks at `0.86676 L` prior to bleed withdrawals).
    - **Conservative MBDoE design ceiling (design assumption):** `0.80 L`, leaving
      `0.20 L` headspace below the `1.00 L` equipment limit (`overfill_feed_infeasible`
      reaches `1.121 L`, violating both the `0.80 L` design envelope and the `1.00 L`
      equipment maximum working volume).
  - Feed glucose is `20.0 g/L` per Sartorius/Xell 4Cell Basic Feed specifications; feed
    and NaOH gravimetric logs are preprocessed through a non-negative monotonic
    running-maximum envelope to suppress minor scale jitter (e.g., `EXP011_R01` raw
    interpolated window feed `228.46 g` vs monotonic-envelope `228.50 g`) and converted
    at `1.000 kg/L` (matching the bioreactor's inline volume integration). Integrated
    piecewise inlet masses match simulation-window `[0, runtime_h]` monotonic-envelope
    balance totals within `< 0.01 g` for feed and `<= 0.025 g` for NaOH (max `0.02023 g`
    on `EXP010_R01`):

| Run | `runtime` [h] | `V_peak` inline [L] | Archive / Window / Integrated Feed [g] | Checkpoint max err [%] | Full-res inline max err [%] / [mL] (`N_pts`) |
| --- | ---: | ---: | :---: | ---: | ---: |
| `EXP010_R01` | `328.5` | `0.86676` | `857.30` / `857.27` / `857.27` | `0.2248%` | `2.3079%` / `17.213 mL` (`19,711`) |
| `EXP010_R02` | `328.5` | `0.84453` | `817.44` / `817.44` / `817.44` | `0.2225%` | `2.8836%` / `20.712 mL` (`19,711`) |
| `EXP011_R01` | `195.0` | `0.76419` | `228.53` / `228.50` / `228.50` | `0.9100%` | `1.0919%` / `8.178 mL` (`11,701`) |
| `EXP012_R01` | `219.0` | `0.79868` | `274.40` / `274.34` / `274.34` | `0.2866%` | `1.6103%` / `8.929 mL` (`13,141`) |
| `EXP012_R02` | `219.0` | `0.80761` | `281.94` / `281.88` / `281.88` | `0.0503%` | `1.2970%` / `7.690 mL` (`13,141`) |

## 3. Model Equations, Literature Provenance, and Modeling Assumptions

The unstructured CHO-K1 macro-kinetic model structure is informed by:

- **Xing, Z., Bishop, N., Leister, K., & Li, Z. J. (2010)**, *"Modeling kinetics of a
  large-scale fed-batch CHO cell culture by Markov chain Monte Carlo method,"*
  *Biotechnology Progress*, **26(1), 208–219**, DOI `10.1002/btpr.284` (PubMed `19834967`)
  — primary-literature large-scale CHO fed-batch MCMC kinetic reference (reporting
  `mu_max ~ 0.029 1/h`, `K_glc = 0.56 mM ≈ 0.101 g/L`, `K_I,lac = 57.7 mM ≈ 5.20 g/L`,
  `K_I,amm = 4.7 mM` on a 5000 L CHO process; provides CHO kinetic structure and
  order-of-magnitude context, not directly transferable across different cell lines/media).
- **Jang, J.-D., & Barford, J. P. (2000)**, *"An unstructured kinetic model of
  macromolecular metabolism in batch and fed-batch cultures of hybridoma cells producing
  monoclonal antibody,"* *Biochemical Engineering Journal*, **4(2), 153–168**,
  DOI `10.1016/S1369-703X(99)00041-8` — **hybridoma unstructured kinetic-structure
  precedent only** (not a CHO-K1 numerical parameter source).
- **Yoon, S. K., Song, J. Y., & Lee, G. M. (2003)** (*Biotechnol. Bioeng.* 82(3),
  289–298) and **Fox, S. R., Patel, U. A., Yap, M. G., & Wang, D. I. (2004)**
  (*Biotechnol. Bioeng.* 85(2), 177–184) — CHO mild-hypothermia (37 °C → 33 °C)
  growth-reduction studies qualitatively motivating the exponential temperature-shift
  factor (`exp(alpha_T * delta_T_K)`, which reduces identically to `1.0` for all
  isothermal 37 °C runs with `delta_T_K = 0`); **not** the source of our nominal `Q10`
  assumption below.

$$\mu = \mu_{\max}\,\exp(\alpha_T\,\Delta T)\,\frac{S}{K_S + S}\,\frac{1}{1 + L/K_{iL}}\,\frac{1}{1 + A/K_{iA}}$$

$$k_d = k_{d0} + k_{dS}\,\frac{K_{dS}}{K_{dS} + S}$$

$$q_S = \frac{\mu}{Y_{X/S}} + m_S\,\frac{S}{K_S + S}$$

$$r_{X_v} = (\mu - k_d)\,X_v, \quad r_{X_d} = k_d\,X_v, \quad r_S = -q_S\,X_v, \quad r_L = Y_{L/S}\,q_S\,X_v, \quad r_A = (Y_{A/X}\,\mu + m_A)\,X_v$$

### Fixed Parameters and Design Bounds (Explicitly Separated from Verified Literature)

All six fixed kinetic constants, the nominal augmented temperature sensitivity `alpha_T`,
and all optimization bounds are **explicitly labeled modeling/design assumptions** (not
claimed as direct measurements from Xing et al. 2010, Jang & Barford 2000, Yoon et al.
2003, or Fox et al. 2004):

| Constant / Bound | Value | Unit | Classification & Rationale |
| --- | --- | --- | --- |
| `K_S` | `0.18` | `g/L` | **Modeling assumption** (`~1.0 mM` D-glucose; fixed due to rapid depletion under `~14.6 h` sampling; cf. Xing 2010 `0.56 mM`) |
| `K_iA` | `15.0` | `mmol/L` | **Modeling assumption** (fixed due to collinearity `303.2` with `K_iL` under co-accumulating lactate/ammonium; cf. Xing 2010 `4.7 mM`) |
| `k_d0` | `0.0008` | `1/h` | **Modeling assumption** (`~0.019 1/day`; fixed because ~96% exponential viability drives unfixed `log10_k_d0` onto its lower bound) |
| `K_dS` | `0.20` | `g/L` | **Modeling assumption** (smooth starvation-death transition half-saturation placed near empirical glucose depletion; not from Xing 2010) |
| `m_S` | `0.015` | `g/(10^9 cells h)` | **Modeling assumption** (fixed due to collinearity `32.8` with `Y_XS` and `K_S`) |
| `m_A` | `0.010` | `mmol/(10^9 cells h)` | **Modeling assumption** (basal non-growth ammonium release from unmeasured L-glutamine; fixed due to collinearity with `Y_AX`) |
| `alpha_T` (augmented) | `0.059` (`[0, 0.15]`) | `1/K` | **Modeling/design assumption** (`Q10 = 1.8 => ln(1.8)/10 = 0.0588 1/K`, bounds `Q10 ∈ [1.0, 4.48]`, for MBDoE rank-repair diagnostic) |
| `Y_LS` upper bound | `1.20` (fitted `0.6935`) | `g/g` | **Design envelope** above the `2*90.078/180.156 = 1.000 g/g` pure-glucose glycolytic stoichiometry to allow minor lumped lactate overflow from unmeasured amino acids |
| `L(0), A(0)` ODE IC | `0.0`, `0.0` | `g/L`, `mmol/L` | **Initial-condition assumption** for raw `.xlsx` blank/BLOD `t = 0 h` lactate and ammonium cells |

### Species Molecular Weights and Bookkeeping Basis (`inputs/thermo.json`)

| Species | Reported unit | `mw` [g/mol] | Physical basis |
| --- | --- | ---: | --- |
| `viable_cells` | `g/L` (formal) | `1.0` | **1 formal g/L = 10⁶ viable cells/mL (10⁹ cells/L)** |
| `dead_cells` | `g/L` (formal) | `1.0` | **1 formal g/L = 10⁶ dead cells/mL (10⁹ cells/L)** |
| `glucose` | `g/L` | `180.156` | Anhydrous D-glucose ($\text{C}_6\text{H}_{12}\text{O}_6$) |
| `lactate` | `g/L` | `90.078` | Lactic acid ($\text{C}_3\text{H}_6\text{O}_3$) |
| `ammonium` | `mmol/L` | `18.039` | Ammonium ion ($\text{NH}_4^+$) |
| `water` | carrier | `18.015` | Aqueous solvent (`rho_liq = 1000 kg/m^3`) |

## 4. Empirical Measurement-Noise Model

Per-channel biological replicate standard deviations are derived directly from matched
finite timestamps of clean parallel reactors without inventing error bars:

$$\hat{\sigma}_{\text{bio},c} = \sqrt{\frac{1}{2 N_c} \sum_{k=1}^{N_c} \left(y_{R01,c}(t_k) - y_{R02,c}(t_k)\right)^2}$$

| Channel | Unit | `EXP012` (TCX6D) $\hat{\sigma}_{\text{bio}}$ | `N_pairs` | Hetero. corr | `EXP010` (TC-42) $\hat{\sigma}_{\text{bio}}$ |
| --- | --- | ---: | ---: | ---: | ---: |
| `viable_cells` | `10^6 cells/mL` | `0.1991` | `16` | `+0.107` | `0.3442` |
| `dead_cells` | `10^6 cells/mL` | `0.3647` | `16` | `+0.721` | `0.7967` |
| `glucose` | `g/L` | `0.2272` | `7` | `+0.544` | `0.2946` |
| `lactate` | `g/L` | `0.3366` | `15` | `+0.410` | `0.5323` |
| `ammonium` | `mmol/L` | `0.2714` | `15` | `+0.514` | `0.3692` |

- **Countstar BioTech technical SEM medians on `EXP012`:** `VCD SEM = 0.0709`,
  `TCD SEM = 0.0946` (`10^6 cells/mL`), confirming biological run-to-run variance exceeds
  analyzer counting precision by `~3x`.
- **Important statistical caveats:**
  1. **Same-run pairing:** Because `EXP011_R02` was contaminated and `EXP010` used TC-42,
     the same parallel reactor pair (`EXP012_R01` & `EXP012_R02`) supplies both the
     empirical noise SDs and the calibration observations.
  2. **Inclusion of `t = 0 h`:** Matched finite `t = 0 h` readings are included in the
     replicate SD pool (`viable_cells`, `dead_cells`, `glucose`; `lactate` and `ammonium`
     are blank/`NaN` at `t = 0 h` and excluded automatically). Excluding `t = 0 h` shifts
     the SDs by at most `~3%` (`viable_cells`: `0.2056`, `dead_cells`: `0.3766`,
     `glucose`: `0.2226`).
  3. **Small glucose pair count:** Only `N_pairs = 7` finite matched glucose pairs exist
     prior to post-depletion censoring (`0–91 h`), giving wider chi-square sampling
     uncertainty on `sigma_bio['glucose']` than on the 15–16 pair channels.

## 5. Calibration, Identifiability, Profile Likelihood, and Held-Out Results (`#362`)

### 5.1 Full 11-Parameter Screening

Screening all 11 kinetic parameters on `EXP012_R01` + `EXP012_R02` (`133` post-inoculation
observations; bounded at `max_nfev = 15`, `optimizer_status = 0`, `nfev = 15`, `njev = 11`,
`optimizer_success = False` — preserved explicitly in `records/cho_k1_calibration.json`)
yields `identifiable = False`, infinite condition number and collinearity index, active
lower bound on `log10_k_d0` (`-4.0`), and **5 unresolved directions**:

- `log10_k_d0` hits its lower bound (basal death unidentifiable at ~96% exponential viability);
- `log10_K_iL (+0.70)` vs `log10_K_iA (-0.71)` (collinearity `303.2`, lactate and ammonium co-accumulate);
- `log10_m_S (+0.75)` vs `log10_Y_XS (+0.51)` + `log10_K_S (+0.37)` (collinearity `32.8`);
- `log10_K_S (-0.65)` vs `log10_Y_XS (+0.53)` (collinearity `10.1`);
- `log10_mu_max (+0.67)` vs `log10_Y_AX (-0.34)` / `log10_m_A (+0.32)` (collinearity `6.57`).

Fixing those 5 parameters (`K_S`, `K_iA`, `k_d0`, `m_S`, `m_A`) at the explicitly
documented modeling assumptions above via `optimize_flags` keeps all 11 physical
parameters visible in [`records/cho_k1_calibration.json`](records/cho_k1_calibration.json)
(including its pinned Git `model.revision` commit SHA and `input_sha256_lf` digests)
while leaving a cleanly identifiable 6-parameter interior core.

### 5.2 Core 6-Parameter Calibration, Uncertainty, and Numerical Verification

- **Objective convention (`0.5 * SSE`):** SciPy/PharmaPy minimizes
  `0.5 * sum((r_i / sigma_i)^2) = 173.3536`, giving residual mean square
  **`s^2 = 2 * 173.3536 / 127 = 2.7300`** (`dof = 127`).
- **Identifiability (`include_mse=True` / `include_mse=False`):** `True` / `True`
- **Condition number / collinearity index:** `98.42` / `6.46`
- **Active bounds / unresolved parameters:** `()` / `()` (strictly interior optimum)
- **Derivative check (`scipy.optimize.Bounds`, `rel_step = 2.154e-3`):** all 6 parameters
  central-difference verified, max relative error `1.251e-3` (min `3.68e-5`)
- **100× tolerance refinement (`1e-10/1e-14` vs `1e-8/1e-12`, 13 stencil points):**
  certified `output_rtol = 7.190e-8` (`EXP012_R01`: `5.915e-8`, `EXP012_R02`: `7.190e-8`)
- **3-seed dispersed multi-start repeatability (`nominal`, `low_shifted`, `high_shifted`):**
  max spread `5.294e-3 × SE` (`<= 0.01 × SE` PASS)
- **Profile likelihood on weakest parameter (`log10_K_iL`, 7 points, all converged):**
  - 95% MSE-scaled CI: `log10` `[0.8944, 1.3392]` → **`K_iL ∈ [7.84, 21.84] g/L`**
  - 95% absolute-noise CI: `log10` `[0.9613, 1.2208]` → **`K_iL ∈ [9.15, 16.63] g/L`**
- **Deterministic `CalibrationRecord` integrity & `check_rerun`:** max `|diff| = 0.000e+00`
  (verified by centralized `verify_record_integrity` covering curated `data/`, model
  `inputs/`, `model.revision`, parameter order/flags/bounds, and embedded experiments).

| Parameter | Unit (`log10`) | Estimate (`log10`) | `SE_mse` | `SE_abs` | Linear Estimate | Linear Unit | `deriv_err` |
| --- | --- | ---: | ---: | ---: | ---: | --- | ---: |
| `log10_mu_max` | `log10(1/h)` | `-1.3525` | `0.0143` | `0.0087` | `0.04441` | `1/h` | `1.25e-03` |
| `log10_K_iL` | `log10(g/L)` | `+1.0778` | `0.1107` | `0.0670` | `11.96` | `g/L` | `1.71e-04` |
| `log10_k_dS` | `log10(1/h)` | `-1.7554` | `0.0209` | `0.0126` | `0.01756` | `1/h` | `3.68e-05` |
| `log10_Y_XS` | `log10((10^6/mL)/(g/L))` | `+0.1288` | `0.0152` | `0.0092` | `1.345` | `(10^6 cells/mL)/(g/L)` | `6.51e-05` |
| `log10_Y_LS` | `log10(g/g)` | `-0.1589` | `0.0078` | `0.0047` | `0.6935` | `g/g` | `1.08e-04` |
| `log10_Y_AX` | `log10(mmol/10^9 cells)` | `-0.1396` | `0.0140` | `0.0084` | `0.7251` | `mmol/10^9 cells` | `9.52e-05` |

### 5.3 Calibration vs Independent Intervened Holdout (`EXP011_R01`) Residuals

Both normalized MSE (`mse / stated = mean((r/sigma)^2)`, including squared bias) and
centered sample variance ratio (`cvar / stated = var(r/sigma, ddof=1)`, excluding mean
bias) are reported below:

| Run (Role) | Channel | `n` | RMSE | Bias (`pred - obs`) | `mse / stated` | `cvar / stated` | Lag-1 `rho_1` |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `EXP012_R01` (Cal) | `viable_cells` | `15` | `0.545` | `+0.169` | `7.50` | `7.26` | `+0.616` |
| `EXP012_R01` (Cal) | `dead_cells` | `15` | `0.790` | `+0.559` | `4.69` | `2.51` | `+0.596` |
| `EXP012_R01` (Cal) | `glucose` | `7` | `0.144` | `-0.016` | `0.40` | `0.47` | `+0.096` |
| `EXP012_R01` (Cal) | `lactate` | `15` | `0.424` | `-0.008` | `1.58` | `1.70` | `+0.417` |
| `EXP012_R01` (Cal) | `ammonium` | `15` | `0.304` | `+0.059` | `1.26` | `1.30` | `+0.043` |
| `EXP012_R02` (Cal) | `viable_cells` | `15` | `0.456` | `+0.051` | `5.24` | `5.54` | `+0.652` |
| `EXP012_R02` (Cal) | `dead_cells` | `15` | `0.395` | `+0.185` | `1.17` | `0.98` | `+0.735` |
| `EXP012_R02` (Cal) | `glucose` | `6` | `0.106` | `-0.003` | `0.22` | `0.26` | `-0.072` |
| `EXP012_R02` (Cal) | `lactate` | `15` | `0.274` | `-0.071` | `0.66` | `0.66` | `+0.312` |
| `EXP012_R02` (Cal) | `ammonium` | `15` | `0.232` | `-0.004` | `0.73` | `0.79` | `+0.090` |
| `EXP011_R01` (Holdout*) | `viable_cells` | `16` | `1.018` | `+0.780` | `26.13` | `11.50` | `+0.805` |
| `EXP011_R01` (Holdout*) | `dead_cells` | `16` | `0.808` | `+0.508` | `4.91` | `3.17` | `+0.922` |
| `EXP011_R01` (Holdout*) | `glucose` | `12` | `0.578` | `-0.460` | `6.48` | `2.59` | `+0.715` |
| `EXP011_R01` (Holdout*) | `lactate` | `15` | `0.534` | `-0.223` | `2.51` | `2.22` | `+0.755` |
| `EXP011_R01` (Holdout*) | `ammonium` | `15` | `0.824` | `+0.592` | `9.22` | `4.77` | `+0.736` |

*\*`EXP011_R01` received precautionary antibiotics (after `EXP011_R02` contaminated) and used a modified lower impeller configuration; notice that subtracting systematic bias drops its normalized `viable_cells` variance ratio by more than half (`26.13 -> 11.50`).*

### 5.4 Post-Depletion Blank/BLOD Glucose Audit

The companion descriptor (`10.20944/preprints202611.0377.v1`) explains that blank offline
metabolite entries reflect concentrations below the analyzer's detection/quantification
limit without publishing an exact numeric LOD. Across all five curated fed-batch runs, the
lowest positive finite glucose reading is **`0.1065 g/L`** (`EXP011_R01` at `148.5 h`).
Using **`0.10 g/L`** explicitly as an **empirical censoring floor (design assumption)**:

- **`EXP012_R01`** (`8` blank glucose timestamps, `120.0–219.0 h`): fitted glucose
  predictions lie in `0.0260–0.0820 g/L` (`0` exceeding `0.10 g/L`).
- **`EXP012_R02`** (`9` blank glucose timestamps, `111.5–219.0 h`): fitted predictions
  **exceed the `0.10 g/L` empirical censoring floor at two transition timestamps** —
  **`0.6963 g/L` at `111.5 h`** and **`0.1827 g/L` at `120.0 h`** — before dropping to
  `0.0328–0.0460 g/L` across `136.0–219.0 h`. This is an explicit model discrepancy during
  rapid glucose depletion (where `EXP012_R02` depleted slightly earlier than `EXP012_R01`).
- **`EXP011_R01`** (`4` blank glucose timestamps, `162.5–195.0 h`): fitted predictions
  lie in `0.0114–0.0281 g/L` (`0` exceeding `0.10 g/L`).

## 6. Model-Based Experiment Design Results (`#363`)

> **Forecast vs. experimental validation:** All D-optimal scores, log information gains,
> uncertainty-volume ratios $\exp(-\Delta / 2)$, and per-parameter SE reductions below are
> **local linearized Gauss-Newton Fisher forecasts conditioned on `theta_hat`** and the
> stated noise covariance (`relative_noise=True` matched to the MSE-scaled fit report).
> Empirical out-of-campaign predictive validation is audited separately on held-out
> `EXP011_R01` (Section 5.3); experimental execution is required to validate any prospective
> MBDoE gain.

### 6.1 Primary Full-Schedule D-Optimal Ranking (`baseline_rank = 6/6`, Independent Noise)

Feasible candidates are screened against the **`0.80 L` conservative design envelope**
(leaving `0.20 L` headspace below the `1.00 L` equipment maximum working volume):

| Rank | Candidate | Status | `cRank`/`pRank` | Gain `Δ` | `exp(-Δ/2)` | `V_max` [L] | `ΔSE(mu_max)` | `ΔSE(K_iL)` | `ΔSE(k_dS)` | `ΔSE(Y_XS)` | `ΔSE(Y_LS)` | `ΔSE(Y_AX)` |
| ---: | --- | --- | :---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | `high_feed_lactate_lever` | `ranked` | `6/6` | `5.3279` | `0.0697` | `0.800` | `-44.9%` | `-55.3%` | `-32.4%` | `-35.0%` | `-32.8%` | `-29.2%` |
| 2 | `transition_dense_sampling` | `ranked` | `6/6` | `3.4916` | `0.1745` | `0.765` | `-20.1%` | `-20.9%` | `-24.4%` | `-26.4%` | `-24.4%` | `-26.8%` |
| 3 | `baseline_repeat_fedbatch` | `ranked` | `6/6` | `2.3672` | `0.3062` | `0.790` | `-17.5%` | `-16.6%` | `-19.0%` | `-18.6%` | `-18.1%` | `-17.8%` |
| 4 | `delayed_step_feed_probe` | `ranked` | `6/6` | `1.9331` | `0.3804` | `0.788` | `-22.2%` | `-22.6%` | `-16.3%` | `-17.4%` | `-14.0%` | `-15.5%` |
| 5 | `low_s0_early_depletion_batch` | `ranked` | `6/6` | `0.5158` | `0.7727` | `0.600` | `-11.0%` | `-10.7%` | `-7.9%` | `-8.8%` | `-1.9%` | `-3.1%` |
| 6 | `vcd_only_late_sampling` | `ranked` | `3/6` | `0.1796` | `0.9141` | `0.790` | `-0.3%` | `-0.5%` | `-6.3%` | `-0.3%` | `-0.0%` | `-0.4%` |
| — | `overfill_feed_infeasible` | `failed` | `—` | `—` | `—` | `1.121` | — | — | — | — | — | — |

- `overfill_feed_infeasible` diagnostic: `Sensitivity evaluation: ValueError: Candidate 'overfill_feed_infeasible' violates vessel working-volume design limit: peak V = 1.121 L exceeds 0.80 L (and exceeds the 1.00 L equipment maximum working volume).`
- Physical interpretation: `high_feed_lactate_lever` (35 g/L glucose feed, `V_max = 0.800 L`)
  drives elevated lactate accumulation to directly sharpen the weakest parameter
  (`log10_K_iL`, `-55.3%` SE forecast, 14.4× predicted 6-D confidence-volume shrinkage).

### 6.2 Availability-Aware (BLOD-Masked) MBDoE Sensitivity (`glucose >= 0.10 g/L` Empirical Floor)

Because post-depletion glucose readings drop below the analyzer's quantification limit in
practice, we also evaluate an availability-aware ranking that masks prospective scheduled
glucose observations whose nominal prediction at `theta_hat` falls below the `0.10 g/L`
empirical censoring floor (design assumption), slicing **both** sensitivity rows and
noise-covariance rows/columns with the exact same observation mask:

| Rank | Candidate | Status | Retained / Total Obs | Masked BLOD Glc | Full-Schedule Gain | BLOD-Masked Gain | BLOD `exp(-Δ/2)` |
| ---: | --- | --- | :---: | :---: | ---: | ---: | ---: |
| 1 | `high_feed_lactate_lever` | `ranked` | `70 / 75` | `5` (`176–216 h`) | `5.3279` | `5.3279` | `0.0697` |
| 2 | `transition_dense_sampling` | `ranked` | `90 / 100` | `10` (`126–216 h`) | `3.4916` | `3.4912` | `0.1745` |
| 3 | `baseline_repeat_fedbatch` | `ranked` | `68 / 75` | `7` (`136–216 h`) | `2.3672` | `2.3668` | `0.3062` |
| 4 | `delayed_step_feed_probe` | `ranked` | `69 / 75` | `6` (`72, 152–216 h`) | `1.9331` | `1.9331` | `0.3804` |
| 5 | `low_s0_early_depletion_batch` | `ranked` | `64 / 75` | `11` (`52–144 h`) | `0.5158` | `0.5137` | `0.7735` |
| 6 | `vcd_only_late_sampling` | `ranked` | `3 / 3` | `0` | `0.1796` | `0.1796` | `0.9141` |
| — | `overfill_feed_infeasible` | `failed` | `0 / 45` | `—` | `—` | `—` | `—` |

Masking unavailable post-depletion glucose samples preserves the exact ranking order and
changes gains by `<= 0.0021` (`< 0.41%`), confirming that Fisher information comes from
pre-depletion glucose drawdown plus cell/lactate/ammonium trajectories rather than
near-zero post-depletion glucose readings.

### 6.3 AR(1) Dense-SPD Correlated-Noise Robustness Check

Using the empirical calibration lag-1 residual autocorrelations
(`viable_cells: 0.634`, `dead_cells: 0.666`, `glucose: 0.012`, `lactate: 0.365`,
`ammonium: 0.066`) in a strictly SPD continuous-time Ornstein-Uhlenbeck block covariance
(`dt_ref = 14.6 h`, matching `EXP012`'s mean `219 h / 15` twice-daily sampling cadence)
preserves the exact ranking order while appropriately discounting tightly spaced temporal
sampling (`transition_dense_sampling` loses 45% of its apparent gain, whereas
`high_feed_lactate_lever` retains 75%):

| Rank | Candidate | Status | Independent Gain | AR(1) Gain | AR(1) `exp(-Δ/2)` | AR(1) `ΔSE(K_iL)` |
| ---: | --- | --- | ---: | ---: | ---: | ---: |
| 1 | `high_feed_lactate_lever` | `ranked` | `5.3279` | `4.0075` | `0.1348` | `-53.5%` |
| 2 | `transition_dense_sampling` | `ranked` | `3.4916` | `1.9210` | `0.3827` | `-18.4%` |
| 3 | `baseline_repeat_fedbatch` | `ranked` | `2.3672` | `1.5980` | `0.4498` | `-15.9%` |
| 4 | `delayed_step_feed_probe` | `ranked` | `1.9331` | `1.3298` | `0.5143` | `-21.1%` |
| 5 | `low_s0_early_depletion_batch` | `ranked` | `0.5158` | `0.2553` | `0.8802` | `-6.1%` |
| 6 | `vcd_only_late_sampling` | `ranked` | `0.1796` | `0.1088` | `0.9470` | `-0.3%` |
| — | `overfill_feed_infeasible` | `failed` | `—` | `—` | `—` | — |

### 6.4 Augmented `(p - 1)`-Rank Diagnostic (`baseline_rank = 6/7`, Exact Rank Repair)

Augmenting the 6-parameter fit with the Arrhenius temperature-shift coefficient
`responses.alpha_T` (`[1/K]`) produces exact zero information under isothermal 37 °C
calibration (`zero_information = ('responses.alpha_T',)`, `baseline_rank = 6 < 7`).
For any constant-temperature candidate, `mu_eff = 10**(log10_mu_max + alpha_T * delta_T_K / ln(10))`,
so `cho_design.py` computes the `responses.alpha_T` sensitivity column via the exact
analytical chain rule `(delta_T_K / ln(10)) * d_y/d_log10(mu_max)` (verified against real
central-FD ODE perturbation to `< 1e-3`). Consequently, `temp_shift_33c_fedbatch`
(`delta_T_K = -4.0 K`) is properly rank-6 on its own (`cRank = 6`, since one constant
temperature cannot separate `mu_max` from `alpha_T` alone) and repairs pooled rank from
`6` to `7` (`pRank = 7`) when combined with the 37 °C calibration baseline:

| Candidate | Status | `cRank` | `pRank` | Score | `V_max` [L] | Diagnostic / Posterior Forecast |
| --- | --- | ---: | ---: | ---: | ---: | --- |
| `temp_shift_33c_fedbatch` | `ranked` | `6` | `7` | `65.9914` | `0.790` | **Genuine rank repair (`6 -> 7`)**; forecast `SE(alpha_T) = 0.00289 1/K` |
| `baseline_repeat_fedbatch` | `rank_deficient` | `6` | `6` | `—` | `0.790` | `Pooled information is rank deficient` |
| `overfill_feed_infeasible` | `failed` | `—` | `—` | `—` | `1.121` | `ValueError: ... peak V = 1.121 L exceeds 0.80 L (and exceeds the 1.00 L equipment maximum working volume).` |

## 7. Biological and Modeling Limitations

- **Unmeasured L-glutamine:** L-glutamine is not assayed in the Zenodo offline tables;
  ammonium production is represented by lumped growth-associated (`Y_AX`) and
  maintenance-associated (`m_A`) kinetics rather than explicit glutamine uptake and
  spontaneous thermal degradation.
- **Inoculation lag and late apoptosis:** Memoryless Monod kinetics omit the `~6–10 h`
  post-inoculation adaptation lag and late high-osmolality apoptosis acceleration,
  producing modest positive lag-1 residual autocorrelation (`rho_1`) that is explicitly
  propagated into the AR(1) dense-SPD MBDoE robustness check.
- **Left-censored post-depletion glucose:** Raw `.xlsx` leaves post-depletion glucose
  readings blank (below detection/quantification limit, without a published numeric LOD).
  Preserving these entries as `NaN` avoids fabricated `0.0 g/L` residuals, while the
  post-depletion audit (Section 5.4) explicitly exposes the rapid-depletion discrepancy on
  `EXP012_R02` (`0.696 g/L` at `111.5 h` and `0.183 g/L` at `120.0 h`), and Section 6.2
  evaluates availability-aware BLOD-masked MBDoE sensitivity.
- **Scope:** Validated for isothermal 37 °C TCX6D fed-batch without lactate
  re-consumption; batch lactate-shift regimes (`EXP001`–`EXP009`), TC-42 media
  (`EXP010`), ionic pH/osmolality balances, and dissolved oxygen transfer are outside
  this prototype's scope.

## 8. CLI and Verification Usage

```bash
# 1. Verify committed curated data against data/provenance.json (no Dataset.zip needed)
python examples/bioreactors/cho_k1_fed_batch/extract_zenodo_subset.py --verify-only

# 2. Re-extract and verify deterministically from local Zenodo Dataset.zip
python examples/bioreactors/cho_k1_fed_batch/extract_zenodo_subset.py \
    --zip-path /tmp/wp33_zenodo_cache/Dataset.zip

# 3. Verify integrity and replay the committed CalibrationRecord JSON (#362)
python examples/bioreactors/cho_k1_fed_batch/cho_calibration.py --replay-only

# 4. Run full calibration, screening, derivative check, refinement, profile & replay
python examples/bioreactors/cho_k1_fed_batch/cho_calibration.py

# 5. Run primary, BLOD-masked, AR(1), and augmented rank-repair MBDoE ranking (#363)
python examples/bioreactors/cho_k1_fed_batch/cho_design.py

# 6. Run Core and Assimulo test suites (notebook execution runs in Assimulo env)
pixi run pytest tests/Bioreactor/test_cho_k1_calibration.py tests/Bioreactor/test_cho_k1_design.py -v
pixi run -e assimulo pytest tests/Bioreactor/test_cho_k1_assimulo.py -v
```

## 9. Secondary License-Clean Bioreactor Dataset Catalog (Not Bundled in v1)

The following open-access datasets were audited as secondary license-clean candidates for
future PharmaPy bioreactor workflows and are **not** bundled into this CHO-K1 v1 example:

1. **Hiller et al. (2024)** — *Bacillus subtilis* BMV9 Surfactin 30 L Fed-Batch
   (<https://doi.org/10.1186/s12934-024-02531-w>, Springer, **CC BY 4.0**).
2. **Schröder-Kleeberg et al. (2025)** — *Escherichia coli* 2mag `S1 Figure_3a`
   (<https://doi.org/10.3390/bioengineering12101081>, MDPI, **CC BY 4.0** supplement;
   note: `Figure_2A`, `wo_YE`, and `Figure_3c` are excluded; evaporation, plate-reader
   OD600 calibration, and replacement-medium composition require explicit qualification
   before `#629` use).
3. **Toivari et al. (2025, VTT)** — Yeast Xylitol Batch & Fed-Batch
   (<https://doi.org/10.5281/zenodo.10671450>, Zenodo, **CC BY 4.0**).
4. **Schäpertöns et al. (2026)** — NISTCHO Bioreactor Dataset
   (<https://doi.org/10.5281/zenodo.18609042>, Zenodo, **CC BY 4.0**).
5. **Solle & Schellenberg (2021)** — CHO DG44 Cultivation Dataset
   (<https://doi.org/10.25835/0066265>, **CC0 1.0**).
6. **Hans et al. (2020)** — *Escherichia coli* Fed-Batch Dataset
   (<https://doi.org/10.3390/bioengineering7040145>, MDPI, **CC BY 4.0**).
