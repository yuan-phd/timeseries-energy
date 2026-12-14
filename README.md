# Zero-shot foundation models versus gradient boosting for Swiss aFRR price spikes

[![Code licence: MIT](https://img.shields.io/badge/code%20licence-MIT-blue.svg)](LICENSE)
[![Data licence: CC BY 4.0](https://img.shields.io/badge/data%20licence-CC%20BY%204.0-lightgrey.svg)](https://creativecommons.org/licenses/by/4.0/)

Swissgrid, the Swiss transmission system operator, activates automatic frequency restoration reserve (aFRR) to keep the power system balanced. We define a price spike as a 15-minute interval in which the Swiss aFRR up-regulation price exceeds the 90th percentile of the preceding 90 days.

This repository contains the code, analysis plan, deviation log, predictions and results for *Do zero-shot foundation models beat gradient boosting for Swiss aFRR price spikes? A benchmark under publication-time constraints*. The manuscript and its source files are maintained separately.

The study compares zero-shot Timestral-209M, Timestral-28M, Chronos-2 and TimesFM 2.5 with tuned and default XGBoost quantile regression. Each model forecasts prices and spike probabilities 1 h and 24 h ahead using only data published by the forecast time.

## Main result

**Seven of eight Timestral and Chronos-2 configurations achieved significantly lower CRPS than both XGBoost baselines in all four comparisons.** The eighth, Chronos-2 `known_future`, did so in three. The continuous ranked probability score (CRPS) measures the accuracy of the forecast price distribution and is the study's primary metric.

The table counts how many of the eight configurations significantly outperformed both baselines on each metric. The CRPS reduction range covers those with significantly lower CRPS and uses the better XGBoost score in each row as the reference.

| Forecast horizon | Test period | Lower CRPS | CRPS reduction | Lower Brier score | Higher PR-AUC |
|---|---|---:|---:|---:|---:|
| 1 h | 2025 | 8/8 | 2.5–5.8% (1.0–2.4 EUR/MWh) | 8/8 | 1/8 |
| 1 h | Jan–Sep 2026 | 8/8 | 7.5–10.3% (2.2–3.0 EUR/MWh) | 8/8 | 8/8 |
| 24 h | 2025 | 7/8 | 1.7–5.0% (0.8–2.2 EUR/MWh) | 4/8 | 4/8 |
| 24 h | Jan–Sep 2026 | 8/8 | 7.6–10.7% (2.5–3.6 EUR/MWh) | 0/8 | 0/8 |

We used a paired bootstrap with one-day blocks and Holm-adjusted p < 0.05. All eight configurations had higher PR-AUC point estimates than both baselines in every row, but the significance of those gains varied with the test period, horizon and block length. TimesFM 2.5 serves as a reference and is excluded from the counts.

See the [scores and 95% intervals](results/final/main_table.md), [paired differences against tuned XGBoost](results/final/paired_diffs_vs_xgb_all.csv) and [significance tests against both baselines](results/final/step17/a3_significance_tuned_default_both.csv).

**Scope and limits.** The study covers one market and one target series. All foundation models run zero-shot. XGBoost was fitted once on 2023–2024 data. The study did not evaluate fine-tuning or refitting during the test periods.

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

## Reproduction

Recompute the benchmark metrics and statistical tests from the released predictions without downloading the original data or running the models.

```bash
conda env create -f environment.yml
conda activate afrr4
python -m tsenergy.rebuild --jobs 8 --no-figures
```

The command checks the prediction files, compares 23 recomputed CSVs with the released results and writes the comparison to `results/rebuild/rebuild_check.json`. The `--no-figures` option skips the manuscript tables and figures.

For a full rerun from the original sources, see the [reproduction instructions](results/final/README.md#reproduction) and [data guide](DATA.md). This requires an ENTSO-E API token.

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

The following BibTeX entry was generated from [CITATION.cff](CITATION.cff) with cffconvert.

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
