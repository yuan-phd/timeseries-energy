# Zero-shot foundation models versus gradient boosting for Swiss aFRR price spikes

[![Code licence: MIT](https://img.shields.io/badge/code%20licence-MIT-blue.svg)](LICENSE)
[![Data licence: CC BY 4.0](https://img.shields.io/badge/data%20licence-CC%20BY%204.0-lightgrey.svg)](https://creativecommons.org/licenses/by/4.0/)

aFRR (automatic frequency restoration reserve) is balancing energy that the transmission system operator (Swissgrid) activates automatically to keep the power system balanced; in this study a price spike is a 15-minute interval whose Swiss aFRR up-regulation price exceeds the 90th percentile of the prices in the preceding 90 days.

Code, analysis plan, deviation log, released predictions and results for the paper *Do zero-shot foundation models beat gradient boosting for Swiss aFRR price spikes? A benchmark under publication-time constraints* (arXiv: link to follow). The paper source is in `paper/`.

The study compares zero-shot Timestral-209M, Timestral-28M, Chronos-2 and TimesFM 2.5 with tuned and default XGBoost quantile regression for these spikes, 1 h and 24 h ahead, on two test periods (2025; January to September 2026), using only data published by the forecast time.

## Main result

- **CRPS (primary metric), both horizons:** seven of the eight Timestral and Chronos-2 configurations have significantly lower CRPS than both tuned and default XGBoost in all four horizon-by-period cells (Holm-corrected paired day-block bootstrap, 1-day blocks); the eighth, Chronos-2 `known_future`, in three of four. Relative to the stronger XGBoost model, CRPS is lower by 2.5 to 5.8 % (1.0 to 2.4 EUR/MWh) at 1 h 2025 and 7.5 to 10.3 % (2.2 to 3.0 EUR/MWh) at 1 h 2026; at 24 h by 1.7 to 5.0 % (0.8 to 2.2 EUR/MWh) in 2025 and 7.6 to 10.7 % (2.5 to 3.6 EUR/MWh) in 2026 (configurations significant against both; 95 % intervals in [`results/final/main_table.md`](results/final/main_table.md)).
- **Spike ranking (PR-AUC):** the point estimates of all eight Timestral and Chronos-2 configurations exceed both XGBoost models in every cell, but the number significant against both ranges from eight to none across cells and block lengths; the ranking advantage is small and sensitive to block length.
- TimesFM 2.5 is a reference only and enters none of these claims.
- **Scope and limits:** one market and one target series; all foundation models are used zero-shot (fine-tuning not evaluated); XGBoost is fitted once on 2023–2024 and not refitted during the test periods (a refitted baseline was not evaluated).

<img src="paper/figures/fig_diffs.png" width="420" alt="Paired differences against tuned XGBoost at 1 h and 24 h in 2025 and 2026: all eight Timestral and Chronos-2 configurations have lower CRPS than tuned XGBoost in all four cells; their PR-AUC point estimates are higher, but fewer of these differences are significant, none at 24 h 2026.">

*Paired differences of each configuration against tuned XGBoost (all features), all origins, 1-day blocks, with 95 % bootstrap intervals; columns: CRPS and Brier score (lower is better), PR-AUC (higher is better). Filled markers: Holm p < 0.05 in either direction (raw p for default XGBoost). Paper Figure 3; source PDF [`paper/figures/fig_diffs.pdf`](paper/figures/fig_diffs.pdf), data [`results/final/paired_diffs_vs_xgb_all.csv`](results/final/paired_diffs_vs_xgb_all.csv).*

## Repository

| Path | Content |
|---|---|
| `ANALYSIS_PLAN.md` | analysis plan, fixed before any model run |
| `DEVIATIONS.md` | every deviation from or clarification of the plan |
| `DATA.md`, `COMPLIANCE.md` | data sources, information rule, licence checks |
| `MODELS.md` | models, pinned revisions and licence texts |
| `tsenergy/` | code (dataset, models, evaluation) |
| `results/final/` | released predictions and results ([README](results/final/README.md)) |
| `data_evidence/` | SMARD snapshots documenting one day of publication times |
| `paper/` | LaTeX source, tables and figures (`paper/make_figures.py`) |

## Reproduction

From the released predictions (environment `environment.yml`), one command recomputes all results and rebuilds every table and figure (9.4 minutes on an Apple M1 Max with 8 parallel jobs):

```bash
conda env create -f environment.yml
conda activate afrr4
python -m tsenergy.rebuild --jobs 8
```

The full rerun from the original sources (ENTSO-E API token required) is described in [`results/final/README.md`](results/final/README.md) and DATA.md.

## Data sources and attribution

All data come from two sources under the Creative Commons Attribution 4.0 International licence (CC BY 4.0, https://creativecommons.org/licenses/by/4.0/):

- **Source: ENTSO-E Transparency Platform**, https://transparency.entsoe.eu/. Prices of activated balancing energy (Regulation (EU) 543/2013 Art. 17(1)(f)), Switzerland, aFRR; physical flows (Art. 12(1)(g)) on the borders CH–DE-LU, CH–FR and CH–IT; day-ahead total load forecast (Art. 6(1)(b)), Switzerland. CC BY 4.0.
- **Source: Bundesnetzagentur | SMARD.de**, https://www.smard.de/. Day-ahead forecast and actual generation (wind onshore, wind offshore, photovoltaics) and forecast consumption, region DE-LU. CC BY 4.0.

Changes made: conversion to a 15-minute UTC grid, unit conversion, gap filling of the aFRR price with 0 and a gap flag, net flows, the DE-LU wind and solar forecast error, masking by publication time (details in DATA.md). The released predictions and results in `results/final/` and the snapshots in `data_evidence/` are distributed under CC BY 4.0.

## Licences

- Code: MIT License (`LICENSE`).
- Released results and data-derived files: CC BY 4.0 (see above).
- Models are not redistributed. Timestral-209M and Timestral-28M weights: Modified MIT License (Mistral AI), with a condition on the monthly revenue of the user's company or employer; Chronos-2 and TimesFM 2.5: Apache-2.0. See `MODELS.md`.

## Citation

See `CITATION.cff`. BibTeX (generated from it with cffconvert; arXiv entry to follow):

```bibtex
@misc{yuan_timeseries_energy,
author = {Yuan, Ye},
month = {11},
title = {Do zero-shot foundation models beat gradient boosting for Swiss aFRR price spikes? A benchmark under publication-time constraints},
url = {https://github.com/yuan-phd/timeseries-energy},
year = {2026}
}
```

## Contact

yuan.phd.ai@gmail.com
