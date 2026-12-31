# CHO-K1 Fed-Batch Calibration, Identifiability, and MBDoE Prototype (WP3.3: `#362`, `#363`)

This example demonstrates a license-clean, end-to-end bioprocess calibration,
practical identifiability, profile-likelihood, `CalibrationRecord` replay, and
local D-optimal model-based experiment design (MBDoE) workflow in PharmaPy
using real mammalian cell-culture bioreactor data.

## 1. Upstream Dataset Attribution and License

- **Dataset:** *Dataset Based on Chinese Hamster Ovary (CHO) Cultivations including Turbidity, Permittivity, O2 and CO2 Measurements*
- **Creators:** Selina Uhlendorff, Ruwen Fulek, Jonas Eimler, Miriam Pein-Hackelbusch, and Björn Frahm (OWL University of Applied Sciences and Arts, Lemgo, Germany)
- **Version DOI:** <https://doi.org/10.5281/zenodo.20829178>
- **Concept DOI:** <https://doi.org/10.5281/zenodo.20829177>
- **Companion Data Descriptor:** <https://doi.org/10.20944/preprints202611.0377.v1>
- **License:** Creative Commons Attribution 4.0 International (**CC BY 4.0**, <https://creativecommons.org/licenses/by/4.0/>)
- **Upstream Archive (`Dataset.zip`, 227,627,771 bytes — NOT committed):**
  - MD5: `71b2a35b7df2ed11644ec9f177453772`
  - SHA-256: `46a6b92b77883d56df3be015895d93c85b2b2547121af0b8bc0a92f3fbefd17b`

Full attribution and modification notes are recorded in [`data/ATTRIBUTION.md`](data/ATTRIBUTION.md)
and pinned by LF-normalized SHA-256 digests in [`data/provenance.json`](data/provenance.json).

## 2. Dataset Audit and Run Selection

All 24 parallel bioreactor runs (`EXP001`–`EXP009` batch; `EXP010`–`EXP012` fed-batch)
were audited directly from the raw `.xlsx` workbooks (`offline_CellAnalysis`,
`offline_MediumAnalysis`, `inline_ProcessParameters`, `online_Feed`, `online_NaOH`)
and cross-checked against the time-axis aligned `.csv` files:

- **Basal-medium compatibility (`TCX6D` vs `TC-42`):**
  - **Homogeneous TCX6D fed-batch subset (selected):** `EXP011_R01`, `EXP012_R01`,
    and `EXP012_R02` share identical initial osmolality (`320–323 mOsmol/kg`), early
    exponential growth rate (`0.030–0.034 1/h`), glycolytic lactate yield (`~0.70 g/g`),
    and bleed-free fed-batch operation (`V_0 = 0.545 L`, `V_end = 0.754–0.803 L`)
    without post-depletion lactate re-consumption.
    - **Calibration runs:** `EXP012_R01` and `EXP012_R02` (two distinct physical
      reactors, never averaged into one synthetic reactor).
    - **Independent out-of-campaign holdout:** `EXP011_R01` (separate campaign with
      different inoculum density `0.36 x 10^6 cells/mL`, feed onset `51.8 h` vs `48.0 h`,
      and total feed `228.5 g` vs `274–282 g`).
  - **Excluded contaminated reactor:** `EXP011_R02` is excluded due to bacterial
    contamination after `~51 h` (dissolved O₂ crashes to `3.06%`, ammonium spikes to
    `48.93 mmol/L`, VCD collapses to `0.00`, feeding stopped at `11.4 g`).
  - **Incompatible TC-42 fed-batch pair (`EXP010_R01`, `EXP010_R02`):** Exhibited lower
    initial osmolality (`298–299 mOsmol/kg`, matching `EXP001`–`EXP007`), an `~18 h`
    lag phase (`mu_0_48 = 0.013–0.017 1/h`), `~2x` higher cell yield on glucose, lower
    lactate yield (`~0.48 g/g`), `817–857 g` total feed, and four large bleed withdrawals
    (`87–300 mL`). Pooling `EXP010` with `EXP012` inflates reduced chi-square `s^2` by
    `>20x` (`59.3` vs `2.7`). `EXP010_R01`/`R02` are extracted into `data/` for bleed
    and volume-closure verification but excluded from TCX6D kinetic calibration.
  - **Batch runs (`EXP001`–`EXP009`):** Exhibit post-glucose-depletion lactate
    re-consumption at low osmolality (`~260–280 mOsmol/kg`), outside the high-lactate
    fed-batch regime modeled here.
- **Raw `.xlsx` `NaN` vs aligned `.csv` `0.0` audit:** Every missing/below-limit-of-detection
  (BLOD) cell in raw `.xlsx` `offline_MediumAnalysis` (early `Lactate`/`Ammonium` and
  post-depletion `Glucose`) was zero-filled to `0.0` in the aligned `.csv` tables
  (`8–11` cells per clean fed-batch run). Curated CSVs extract directly from raw `.xlsx`
  and preserve `NaN` explicitly without fabricating zero values.
- **`EXP012_R01` inline gap audit:** The time-axis aligned `EXP012_fed-batch_R01_inline.csv`
  contains six gaps `> 0.5 h`, including a `19.35 h` gap (`53.92–73.27 h`) across which
  cumulative feed rose from `9.22` to `52.95 g` and NaOH rose from `2.50` to `12.70 g`.
  Auditing the raw `.xlsx` worksheets confirms `R01_online_Feed` (`max_dt = 0.0086 h`)
  and `R01_online_NaOH` (`max_dt = 0.0583 h`) are continuous across the entire run with
  exact endpoint agreement and zero lost feed mass.
- **Feed composition, density, and working-volume closure:** Feed glucose is `20.0 g/L`
  per Sartorius/Xell 4Cell Basic Feed specifications; feed and NaOH gravimetric logs are
  converted at `1.000 kg/L` (matching the bioreactor's inline volume integration).
  Simulated working volume closes against logged inline `Liquid volume (L)` within
  **< 1.0%** on every extracted run (`EXP010_R01`: `0.22%`, `EXP010_R02`: `0.22%`,
  `EXP011_R01`: `0.91%`, `EXP012_R01`: `0.29%`, `EXP012_R02`: `0.05%`).

## 3. Model Equations and Unit Basis

The unstructured CHO-K1 macro-kinetic model follows Xing et al. (*Biotechnol. Bioeng.*
2010, 106(1), 62–72) and Jang & Barford (*Biochem. Eng. J.* 2000, 4(2), 153–168), with
an exponential Arrhenius temperature-shift factor around 37 °C (Yoon et al. 2003; Fox et al.
2004) that reduces identically to `1.0` for all isothermal 37 °C runs (`delta_T_K = 0`):

$$\mu = \mu_{\max}\,\exp(\alpha_T\,\Delta T)\,\frac{S}{K_S + S}\,\frac{1}{1 + L/K_{iL}}\,\frac{1}{1 + A/K_{iA}}$$

$$k_d = k_{d0} + k_{dS}\,\frac{K_{dS}}{K_{dS} + S}$$

$$q_S = \frac{\mu}{Y_{X/S}} + m_S\,\frac{S}{K_S + S}$$

$$r_{X_v} = (\mu - k_d)\,X_v, \quad r_{X_d} = k_d\,X_v, \quad r_S = -q_S\,X_v, \quad r_L = Y_{L/S}\,q_S\,X_v, \quad r_A = (Y_{A/X}\,\mu + m_A)\,X_v$$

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

Cedex technical replicate SEM medians on `EXP012`: `VCD SEM = 0.0709`, `TCD SEM = 0.0946` (`10^6 cells/mL`), confirming biological run-to-run variance exceeds analyzer counting precision by `~3x`.

## 5. Calibration, Identifiability, Profile Likelihood, and Held-Out Results (`#362`)

### 5.1 Full 11-Parameter Screening

Screening all 11 kinetic parameters on `EXP012_R01` + `EXP012_R02` (`133` post-inoculation
observations) yields `identifiable = False`, infinite condition number and collinearity
index, active lower bound on `log10_k_d0` (`-4.0`, since exponential-phase viability is
`~96%`), and **5 unresolved directions**:

- `log10_k_d0` hits its lower bound (basal death unidentifiable at ~96% exponential viability);
- `log10_K_iL (+0.70)` vs `log10_K_iA (-0.71)` (collinearity `304.1`, lactate and ammonium co-accumulate);
- `log10_m_S (+0.75)` vs `log10_Y_XS (+0.51)` + `log10_K_S (+0.37)` (collinearity `32.9`);
- `log10_K_S (-0.65)` vs `log10_Y_XS (+0.53)` (collinearity `10.1`);
- `log10_mu_max (+0.67)` vs `log10_Y_AX (-0.34)` / `log10_m_A (+0.32)` (collinearity `6.58`).

Fixing those 5 parameters (`K_S = 0.18 g/L`, `K_iA = 15.0 mmol/L`, `k_d0 = 0.0008 1/h`,
`m_S = 0.015 g/(10^9 cells h)`, `m_A = 0.010 mmol/(10^9 cells h)`) at cited literature
values via `optimize_flags` keeps all 11 physical parameters visible in
[`records/cho_k1_calibration.json`](records/cho_k1_calibration.json) while leaving a
cleanly identifiable 6-parameter interior core.

### 5.2 Core 6-Parameter Calibration, Uncertainty, and Numerical Verification

- **Identifiability (`include_mse=True` / `include_mse=False`):** `True` / `True`
- **Residual mean square (`s^2`):** `2.7300` (`dof = 127`, weighted objective `173.3536`)
- **Condition number / collinearity index:** `98.42` / `6.46`
- **Active bounds / unresolved parameters:** `()` / `()` (strictly interior optimum)
- **Derivative check (`scipy.optimize.Bounds`, `rel_step = 2.154e-3`):** all 6 parameters
  central-difference verified, max relative error `1.251e-3` (min `3.68e-5`)
- **100× tolerance refinement (`1e-10/1e-14` vs `1e-8/1e-12`, 13 stencil points):**
  certified `output_rtol = 7.191e-8` (`EXP012_R01`: `5.918e-8`, `EXP012_R02`: `7.191e-8`)
- **3-seed dispersed multi-start repeatability (`nominal`, `low_shifted`, `high_shifted`):**
  max spread `7.070e-4 × SE` (`<= 0.01 × SE` PASS)
- **Profile likelihood on weakest parameter (`log10_K_iL`, 7 points, all converged):**
  - 95% MSE-scaled CI: `log10` `[0.8944, 1.3392]` → **`K_iL ∈ [7.84, 21.84] g/L`**
  - 95% absolute-noise CI: `log10` `[0.9613, 1.2208]` → **`K_iL ∈ [9.15, 16.63] g/L`**
- **Deterministic `CalibrationRecord` reload & `check_rerun`:** max `|diff| = 0.000e+00`

| Parameter | Unit (`log10`) | Estimate (`log10`) | `SE_mse` | `SE_abs` | Linear Estimate | Linear Unit | `deriv_err` |
| --- | --- | ---: | ---: | ---: | ---: | --- | ---: |
| `log10_mu_max` | `log10(1/h)` | `-1.3525` | `0.0143` | `0.0087` | `0.04441` | `1/h` | `1.25e-03` |
| `log10_K_iL` | `log10(g/L)` | `+1.0778` | `0.1107` | `0.0670` | `11.96` | `g/L` | `1.71e-04` |
| `log10_k_dS` | `log10(1/h)` | `-1.7554` | `0.0209` | `0.0126` | `0.01756` | `1/h` | `3.68e-05` |
| `log10_Y_XS` | `log10((10^6/mL)/(g/L))` | `+0.1288` | `0.0152` | `0.0092` | `1.345` | `(10^6 cells/mL)/(g/L)` | `6.51e-05` |
| `log10_Y_LS` | `log10(g/g)` | `-0.1589` | `0.0078` | `0.0047` | `0.6935` | `g/g` | `1.08e-04` |
| `log10_Y_AX` | `log10(mmol/10^9 cells)` | `-0.1396` | `0.0140` | `0.0084` | `0.7251` | `mmol/10^9 cells` | `9.52e-05` |

### 5.3 Calibration vs Independent Out-of-Campaign Holdout (`EXP011_R01`) Residuals

| Run (Role) | Channel | `n` | RMSE | Bias (`pred - obs`) | `var / stated` | Lag-1 `rho_1` |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| `EXP012_R01` (Cal) | `viable_cells` | `15` | `0.545` | `+0.169` | `7.50` | `+0.616` |
| `EXP012_R01` (Cal) | `dead_cells` | `15` | `0.789` | `+0.559` | `4.69` | `+0.596` |
| `EXP012_R01` (Cal) | `glucose` | `7` | `0.144` | `-0.016` | `0.40` | `+0.096` |
| `EXP012_R01` (Cal) | `lactate` | `15` | `0.424` | `-0.008` | `1.58` | `+0.417` |
| `EXP012_R01` (Cal) | `ammonium` | `15` | `0.304` | `+0.059` | `1.26` | `+0.043` |
| `EXP012_R02` (Cal) | `viable_cells` | `15` | `0.456` | `+0.051` | `5.24` | `+0.652` |
| `EXP012_R02` (Cal) | `dead_cells` | `15` | `0.395` | `+0.185` | `1.17` | `+0.735` |
| `EXP012_R02` (Cal) | `glucose` | `6` | `0.106` | `-0.003` | `0.22` | `-0.072` |
| `EXP012_R02` (Cal) | `lactate` | `15` | `0.274` | `-0.071` | `0.66` | `+0.312` |
| `EXP012_R02` (Cal) | `ammonium` | `15` | `0.232` | `-0.004` | `0.73` | `+0.090` |
| `EXP011_R01` (Holdout) | `viable_cells` | `16` | `1.018` | `+0.780` | `26.13` | `+0.805` |
| `EXP011_R01` (Holdout) | `dead_cells` | `16` | `0.808` | `+0.508` | `4.91` | `+0.922` |
| `EXP011_R01` (Holdout) | `glucose` | `12` | `0.578` | `-0.460` | `6.48` | `+0.715` |
| `EXP011_R01` (Holdout) | `lactate` | `15` | `0.534` | `-0.223` | `2.51` | `+0.755` |
| `EXP011_R01` (Holdout) | `ammonium` | `15` | `0.824` | `+0.592` | `9.22` | `+0.736` |

## 6. Model-Based Experiment Design Results (`#363`)

> **Forecast vs. experimental validation:** All D-optimal scores, log information gains,
> uncertainty-volume ratios $\exp(-\Delta / 2)$, and per-parameter SE reductions below are
> **local linearized Gauss-Newton Fisher forecasts conditioned on `theta_hat`** and the
> stated noise covariance (`relative_noise=True` matched to the MSE-scaled fit report).
> Empirical out-of-campaign predictive validation is audited separately on held-out
> `EXP011_R01` (Section 5.3); experimental execution is required to validate any prospective
> MBDoE gain.

### 6.1 Primary Full-Rank D-Optimal Ranking (`baseline_rank = 6/6`, Independent Noise)

| Rank | Candidate | Status | `cRank`/`pRank` | Gain `Δ` | `exp(-Δ/2)` | `V_max` [L] | `ΔSE(mu_max)` | `ΔSE(K_iL)` | `ΔSE(k_dS)` | `ΔSE(Y_XS)` | `ΔSE(Y_LS)` | `ΔSE(Y_AX)` |
| ---: | --- | --- | :---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | `high_feed_lactate_lever` | `ranked` | `6/6` | `5.3278` | `0.0697` | `0.800` | `-44.9%` | `-55.3%` | `-32.4%` | `-35.0%` | `-32.8%` | `-29.2%` |
| 2 | `transition_dense_sampling` | `ranked` | `6/6` | `3.4909` | `0.1746` | `0.765` | `-20.1%` | `-20.9%` | `-24.4%` | `-26.4%` | `-24.4%` | `-26.8%` |
| 3 | `baseline_repeat_fedbatch` | `ranked` | `6/6` | `2.3667` | `0.3063` | `0.790` | `-17.5%` | `-16.6%` | `-19.0%` | `-18.6%` | `-18.1%` | `-17.8%` |
| 4 | `delayed_step_feed_probe` | `ranked` | `6/6` | `1.9330` | `0.3804` | `0.788` | `-22.2%` | `-22.6%` | `-16.3%` | `-17.5%` | `-14.0%` | `-15.5%` |
| 5 | `low_s0_early_depletion_batch` | `ranked` | `6/6` | `0.5157` | `0.7727` | `0.600` | `-11.0%` | `-10.7%` | `-7.9%` | `-8.8%` | `-1.9%` | `-3.1%` |
| 6 | `vcd_only_late_sampling` | `ranked` | `3/6` | `0.1797` | `0.9141` | `0.790` | `-0.3%` | `-0.5%` | `-6.3%` | `-0.3%` | `-0.0%` | `-0.4%` |
| — | `overfill_feed_infeasible` | `failed` | `—` | `—` | `—` | `1.121` | — | — | — | — | — | — |

- `overfill_feed_infeasible` diagnostic: `Sensitivity evaluation: ValueError: Candidate 'overfill_feed_infeasible' violates vessel working-volume limit: peak V = 1.121 L exceeds 0.80 L.`
- Physical interpretation: `high_feed_lactate_lever` (35 g/L glucose feed, `V_max = 0.800 L`)
  drives elevated lactate accumulation to directly sharpen the weakest parameter
  (`log10_K_iL`, `-55.3%` SE forecast, 14.4× predicted 6-D confidence-volume shrinkage).

### 6.2 AR(1) Dense-SPD Correlated-Noise Robustness Check

Using the empirical calibration lag-1 residual autocorrelations
(`viable_cells: 0.634`, `dead_cells: 0.666`, `glucose: 0.012`, `lactate: 0.365`,
`ammonium: 0.066`) in a strictly SPD continuous-time Ornstein-Uhlenbeck block covariance
preserves the exact ranking order while appropriately discounting tightly spaced temporal
sampling (`transition_dense_sampling` loses 45% of its apparent gain, whereas
`high_feed_lactate_lever` retains 75%):

| Rank | Candidate | Status | Independent Gain | AR(1) Gain | AR(1) `exp(-Δ/2)` | AR(1) `ΔSE(K_iL)` |
| ---: | --- | --- | ---: | ---: | ---: | ---: |
| 1 | `high_feed_lactate_lever` | `ranked` | `5.3278` | `4.0084` | `0.1348` | `-53.5%` |
| 2 | `transition_dense_sampling` | `ranked` | `3.4909` | `1.9203` | `0.3828` | `-18.4%` |
| 3 | `baseline_repeat_fedbatch` | `ranked` | `2.3667` | `1.5977` | `0.4498` | `-15.9%` |
| 4 | `delayed_step_feed_probe` | `ranked` | `1.9330` | `1.3296` | `0.5144` | `-21.1%` |
| 5 | `low_s0_early_depletion_batch` | `ranked` | `0.5157` | `0.2552` | `0.8802` | `-6.1%` |
| 6 | `vcd_only_late_sampling` | `ranked` | `0.1797` | `0.1088` | `0.9470` | `-0.3%` |
| — | `overfill_feed_infeasible` | `failed` | `—` | `—` | `—` | — |

### 6.3 Augmented `(p - 1)`-Rank Diagnostic (`baseline_rank = 6/7`, Rank Repair)

Augmenting the 6-parameter fit with the Arrhenius temperature-shift coefficient
`responses.alpha_T` (`[1/K]`) produces exact zero information under isothermal 37 °C
calibration (`zero_information = ('responses.alpha_T',)`, `baseline_rank = 6 < 7`):

| Candidate | Status | `cRank` | `pRank` | Score | `V_max` [L] | Diagnostic / Posterior Forecast |
| --- | --- | ---: | ---: | ---: | ---: | --- |
| `temp_shift_33c_fedbatch` | `ranked` | `7` | `7` | `65.9910` | `0.790` | **Rank repaired (`6 -> 7`)**; forecast `SE(alpha_T) = 0.00289 1/K` |
| `baseline_repeat_fedbatch` | `rank_deficient` | `6` | `6` | `—` | `0.790` | `Pooled information is rank deficient` |
| `overfill_feed_infeasible` | `failed` | `—` | `—` | `—` | `1.121` | `ValueError: ... peak V = 1.121 L exceeds 0.80 L.` |

## 7. Biological and Modeling Limitations

- **Unmeasured L-glutamine:** L-glutamine is not assayed in the Zenodo offline tables;
  ammonium production is represented by lumped growth-associated (`Y_AX`) and
  maintenance-associated (`m_A`) kinetics rather than explicit glutamine uptake and
  spontaneous thermal degradation.
- **Inoculation lag and late apoptosis:** Memoryless Monod kinetics omit the `~6–10 h`
  post-inoculation adaptation lag and late high-osmolality apoptosis acceleration,
  producing modest positive lag-1 residual autocorrelation (`rho_1`) that is explicitly
  propagated into the AR(1) dense-SPD MBDoE robustness check.
- **Left-censored post-depletion glucose:** Raw `.xlsx` omits readings below the
  bioanalyzer limit of detection (`~0.1 g/L`). Keeping these entries as `NaN` avoids
  fabricated `0.0 g/L` residuals; simulated glucose naturally drops below `0.1 g/L`
  across the entire post-depletion window (`~0.03–0.08 g/L`).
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

# 3. Replay and verify the committed CalibrationRecord JSON (#362)
python examples/bioreactors/cho_k1_fed_batch/cho_calibration.py --replay-only

# 4. Run full calibration, screening, derivative check, refinement, profile & replay
python examples/bioreactors/cho_k1_fed_batch/cho_calibration.py

# 5. Run primary, AR(1), and augmented rank-repair MBDoE ranking (#363)
python examples/bioreactors/cho_k1_fed_batch/cho_design.py

# 6. Run Core and Assimulo test suites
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
