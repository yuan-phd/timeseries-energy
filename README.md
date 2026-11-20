# Zero-shot foundation models versus gradient boosting for Swiss aFRR price spikes

Code, analysis plan, deviation log, released predictions and results for the paper *Do zero-shot foundation models beat gradient boosting for Swiss aFRR price spikes? A benchmark under publication-time constraints* (arXiv: [ARXIV ID]). The paper source is in `paper/`.

The study compares zero-shot Timestral-209M, Timestral-28M, Chronos-2 and TimesFM 2.5 with tuned and default XGBoost quantile regression for spikes of the Swiss aFRR up-regulation price, 1 h and 24 h ahead, using only data published by the forecast time.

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

See `CITATION.cff`.

## Contact

yuan.phd.ai@gmail.com
