# Attribution and License Notice

## Upstream Dataset

- **Title:** Dataset Based on Chinese Hamster Ovary (CHO) Cultivations including Turbidity, Permittivity, O2 and CO2 Measurements
- **Creators:** Selina Uhlendorff, Ruwen Fulek, Jonas Eimler, Miriam Pein-Hackelbusch, and Björn Frahm (OWL University of Applied Sciences and Arts, Lemgo, Germany)
- **Publication Year:** 2026
- **Version DOI:** <https://doi.org/10.5281/zenodo.20829178>
- **Concept DOI:** <https://doi.org/10.5281/zenodo.20829177>
- **Companion Data Descriptor:** <https://doi.org/10.20944/preprints202611.0377.v1>
- **Archive File:** `Dataset.zip` (227,627,771 bytes)
  - MD5: `71b2a35b7df2ed11644ec9f177453772`
  - SHA-256: `46a6b92b77883d56df3be015895d93c85b2b2547121af0b8bc0a92f3fbefd17b`

## License

The upstream dataset is published under the **Creative Commons Attribution 4.0 International (CC BY 4.0)** license:

- **License URI:** <https://creativecommons.org/licenses/by/4.0/>

No additional restrictions are applied beyond CC BY 4.0. This repository does not endorse or imply endorsement by the dataset creators.

## Modifications Made for PharmaPy Curated Subset

All modifications are performed deterministically from the original `Dataset.zip` archive by [`../extract_zenodo_subset.py`](../extract_zenodo_subset.py) and are audited in [`provenance.json`](provenance.json):

1. **Subset selection:** Curated offline tables and piecewise-constant feeding/sampling recipes were extracted for the five uncontaminated fed-batch cultivations (`EXP010_R01`, `EXP010_R02`, `EXP011_R01`, `EXP012_R01`, `EXP012_R02`). Reactor `EXP011_R02` is excluded due to documented bacterial contamination (observed dissolved-oxygen crash to 3.1%, ammonium spike to 48.9 mM, and cell collapse after 51 h). Batch runs (`EXP001`–`EXP009`) are not bundled in the curated fed-batch subset.
2. **Preservation of missing / below-limit-of-detection readings:** Offline metabolite columns (`Glucose (g/L)`, `Lactate (g/L)`, `Ammonium (mM)`, `Osmolality (mOsmol/kg)`) were extracted from the raw `.xlsx` `offline_MediumAnalysis` worksheets (cross-checked against the time-axis aligned `.csv` tables) so empty/below-limit-of-detection cells remain empty (`NaN`) rather than adopting the aligned `.csv` zero-fill (`0.0`).
3. **Unit scaling for cell counts:** Viable cell density (`VCD Mean (cells/mL)`) and derived dead cell density (`TCD Mean - VCD Mean`) are additionally reported in `10^6 cells/mL` (mapped to formal `g/L` at `mw = 1.0 g/mol` in PharmaPy's thermodynamic phase table), while preserving the original Cedex `cells/mL` columns and technical `VCD SEM` / `TCD SEM`.
4. **Piecewise-constant recipe aggregation:** Raw 30 s / 1 min `online_Feed`, `online_NaOH`, and `inline_ProcessParameters` worksheets from the raw `.xlsx` files were aggregated over offline sampling intervals into piecewise-constant `flow` events (assuming 1.000 kg/L gravimetric-to-volume conversion and 20.0 g/L D-glucose in Sartorius/Xell Basic Feed, verified by working-volume closure `< 1%` against logged `Liquid volume (L)`) and discrete `sample` events (5 mL offline withdrawals plus the four logged well-mixed bleeds in `EXP010_R01`/`EXP010_R02`).
5. **Line endings:** Extracted CSV and JSON files are serialized with LF (`\n`) line endings and pinned by LF-normalized SHA-256 digests in [`provenance.json`](provenance.json).
