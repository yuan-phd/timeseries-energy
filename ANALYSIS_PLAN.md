# Analysis plan

Benchmark of zero-shot time-series foundation models against tuned XGBoost for forecasting price spikes of Swiss aFRR up-regulation activated balancing energy.

This plan was written before any model was run on the dataset described here. It is fixed from its first commit. Any deviation is recorded in LOG.md with date and reason and reported in the paper. Everything listed below is reported whatever the result.

Items marked **[added]** are operational details that the decisions of the author did not fix explicitly and that were set while writing this plan, before any data were fetched.

## 0. Disclosure

The author previously explored a similar setup on a different version of data from the same market. No numbers from that work are used here. Some design choices, including the hyperparameter search ranges, were informed by it. This plan is therefore fixed before running on this dataset, but it is not a strict pre-registration.

## 1. Data and roles

All times are handled on one 15-minute grid in UTC. Local time means Europe/Zurich unless stated otherwise (Europe/Berlin equals Europe/Zurich at all times in the period). Sources, licences and download settings are in DATA.md and COMPLIANCE.md.

Data are fetched for **2022-10-01 to 2026-09-30 (UTC)**. Rows before 2023-01-01 are history only (thresholds, lags, context); they are never targets.

| Role | Series | Source | Native resolution |
|---|---|---|---|
| Target | Swiss aFRR up-regulation activated balancing energy price, EUR/MWh | ENTSO-E 17.1.f (documentType A84, processType A16, businessType A96, direction A01 up, control area 10YCH-SWISSGRIDZ) | 15 min |
| Known-ahead | DE-LU wind onshore, wind offshore, solar day-ahead generation forecasts, MW | SMARD 123, 3791, 125, region DE-LU | 15 min |
| Known-ahead | Calendar: hour, weekday, month, Swiss public holiday | derived; holidays package, version pinned in environment.yml | — |
| Past observation | DE-LU wind and solar forecast error = (actual wind onshore + wind offshore + solar) − (the three day-ahead forecasts), MW | SMARD 4067, 1225, 4068 minus 123, 3791, 125, region DE-LU | 15 min |
| Past observation | Net physical flow into CH from DE, FR, IT (flow X→CH minus flow CH→X), three series, MW | ENTSO-E 12.1.g | DE 15 min; FR, IT 60 min |
| Past observation | CH day-ahead total load forecast, MW | ENTSO-E 6.1.b | 60 min |
| Past observation | DE-LU forecast consumption, MW | SMARD 411, region DE-LU | 15 min |

- **Target gaps.** A 15-minute interval without a 17.1.f value is set to 0 EUR/MWh (no activation) and flagged in a gap column. The filled value is used everywhere: labels, thresholds, lags, context. Sensitivity 8.2 excludes gap targets from the metrics.
- **[added]** SMARD values are MWh per quarter-hour and are converted to MW (× 4). The forecast error is one combined series (sum of the three technologies), as in the decision text.
- **[added]** Hourly values are repeated on their four 15-minute slots. Their availability is set by the end of the native hour (section 2).
- **[added]** Covariate gaps are left missing. Models that cannot take missing inputs receive the last available value (forward fill using only values available at T); no interpolation across a gap.
- **[added]** Calendar features use the local time of the target interval. Swiss public holidays are the nationwide holidays of `holidays.Switzerland()` without a subdivision.

## 2. Information rule

Availability times follow the publication deadlines of Regulation (EU) 543/2013. **Assumption:** Switzerland is not bound by the Regulation; we assume that Swiss data on the ENTSO-E Transparency Platform follow the same deadlines.

The value of an interval becomes available at:

| Series | Available at |
|---|---|
| aFRR price (17.1.f) | end of the interval + 1 h |
| Physical flows (12.1.g) | end of the native interval + 1 h |
| SMARD actual generation (and therefore the forecast error) | end of the interval + 1 h |
| DE-LU day-ahead wind and solar forecasts (SMARD 123, 3791, 125) | 18:00 local on the day before the local delivery day of the interval |
| CH load forecast (6.1.b), DE-LU load forecast (SMARD 411) | end of the native interval + 1 h (used as past observations only) |
| Calendar features | always |

- At origin T, a value is usable if and only if its availability time is ≤ T.
- Under this rule the most recent target value available at a full-hour origin T is the interval starting at T − 1 h 15 min.
- **Leakage check.** Before any run, for every model input set: rebuild the inputs at a sample of origins from a copy of the data in which every value not yet available at T is masked (set to missing). Every input must be unchanged. **Negative controls**, which the check must flag: (a) the target price of the interval starting at T + h; (b) the price of the interval ending at T (available only under the real-time sensitivity); (c) a DE-LU day-ahead forecast for a not-yet-published day; (d) the label threshold of the target instead of the threshold known at T. **[added]** The sample is all origins of 14 days per period (train, test A, test B) including every clock-change day, plus 2,000 random origins (seed 0). A run starts only if every real input passes and every negative control is flagged.

## 3. Task

- **Origins:** every full hour (UTC; equal to full hours in local time).
- **Horizons:** 1 h and 24 h, measured in absolute time on the UTC grid: 4 and 96 steps of 15 minutes, also across clock changes.
- **Target:** the single 15-minute interval starting at T + h.
- **Spike:** the target price is above the 90th percentile of prices over the 90 days strictly before the target interval. **[added]** The percentile uses linear interpolation over the 8,640 gap-filled intervals whose start lies in [t − 90 d, t), t the target start.
- **Threshold known at T:** models use the threshold computable from prices available at T, i.e. the same percentile over the 90 days strictly before T − 1 h (the 8,640 intervals ending at or before T − 1 h).
- **Periods**, assigned by the target interval start in UTC:
  - train: 2023-01-01 00:00 to 2024-12-31 23:45;
  - test A: 2025-01-01 00:00 to 2025-12-31 23:45;
  - test B: 2026-01-01 00:00 to 2026-09-30 23:45.
  A forecast whose origin lies in one period and whose target lies in the next belongs to the period of its target.
- All tuning, early stopping and calibration use the training period only.

## 4. Strata at 24 h

An origin is in the **published** stratum if the DE-LU day-ahead forecasts for its target interval are available at T under the information rule; otherwise it is in the **not-published** stratum. This places origins from 18:00 to 23:00 local in the published stratum, except 23:00 on the Saturday before the spring clock change, whose target falls on Monday.

For each stratum and period: number of origins, number of spikes, base rate and the distribution of origins by local time of day are reported. **[added]** All metrics at 24 h are reported for all origins and separately per stratum.

## 5. Configurations

Foundation models:

| Name | Inputs |
|---|---|
| none | target history only |
| past_only | target plus past observations |
| known_future | target plus DE-LU day-ahead forecasts plus calendar features |

XGBoost feature sets:

| Name | Features |
|---|---|
| price only | price lags, rolling statistics, threshold known at T |
| price + past observations | adds the past observations |
| price + known-ahead | adds the DE-LU day-ahead forecasts and calendar features |
| all features (primary) | everything above |

**[added] XGBoost features**, all computed from values available at T. Let a be the last available target interval (start T − 1 h 15 min).
- Price: price at a, a − 1, a − 2, a − 3, a − 96 and a − 672 (steps of 15 minutes); the seasonal-persistence value of section 6; mean, standard deviation and maximum over the last 4, 16, 96 and 672 available intervals; share of gap intervals and share of intervals above the threshold known at T over the last 96 and 672 available intervals; threshold known at T.
- Past observations: for each of the six series, the last available value, the mean over the last 4 and 16 available native intervals, and the change between the last two available native intervals.
- Known-ahead: the three DE-LU day-ahead forecasts and their sum for the target interval (missing if not available at T); calendar features of the target interval.
- Horizon h itself is not a feature: one model per horizon.

**[added] Foundation-model inputs.** Known-future covariates are passed for all steps up to the target; values not available at T are passed as missing. Where a model cannot take missing future covariates, the handling is documented in LOG.md before the run and applied identically to all origins.

## 6. Models

All models produce 21 quantiles at levels 0.01, 0.05, 0.10, 0.15, …, 0.90, 0.95, 0.99. **[added]** Quantiles are sorted per forecast to remove crossings.

**Spike probability.** One shared function for all models: P(price > threshold known at T) = 1 − F(threshold), where F is the linear interpolation of the CDF through the points (q_τ, τ). **[added]** Below q0.01, F = 0.01; at or above q0.99, F = 0.99, so probabilities lie in [0.01, 0.99]. With equal quantiles, F counts all quantiles ≤ threshold (right-continuous).

**Baselines.** Let a be the last available target interval at T.
- Climatology by hour of day **[added]**: the 21 empirical quantiles of training-period target prices over full-hour intervals with the same local hour as the target.
- Persistence **[added]**: all 21 quantiles equal the price at a.
- Seasonal persistence **[added]**: all 21 quantiles equal the price at the same time of day as the target on the latest day available at T: target − k days with the smallest k ≥ 1 that is available (k = 1 at 1 h, k = 2 at 24 h).

**XGBoost quantile regression (primary).**
- Objective `reg:quantileerror` with the 21 levels in one model, `tree_method=hist`, seed 0.
- Random search of 30 configurations (seed 0): max_depth 3 to 10 (integer, uniform), learning_rate 0.01 to 0.2 (log-uniform), min_child_weight 1 to 100 (log-uniform), subsample 0.5 to 1, colsample_bytree 0.4 to 1, reg_lambda 0.1 to 30 (log-uniform).
- Rolling-origin validation inside training: fold 1 validates targets in 2024 H1 (2024-01-01 to 2024-06-30), trained on earlier targets; fold 2 validates 2024 H2, trained on earlier targets. Purge gap h: training samples whose target starts within h before the validation start are dropped.
- **[added]** Inside each fold, the number of trees is set by early stopping (patience 100, at most 4,000 trees) on the purged last 15 % of that fold's training samples.
- Selection by mean validation CRPS over the two folds; refit on the whole training period with early stopping on the purged last 15 % of training (same patience and maximum).
- Run for all four feature sets and both horizons.

**XGBoost, default hyperparameters**, all features, as a reference: library defaults, same objective and levels, no early stopping.

**Foundation models**, zero-shot:

| Model | Configurations |
|---|---|
| Timestral-209M | none, past_only, known_future |
| Chronos-2 | none, past_only, known_future |
| Timestral-28M | none, known_future |
| TimesFM 2.5 | none |

- Context: the 2016 most recent available rows of the target at T (rows up to a). Past observations, where used, are aligned on the same rows and masked by the information rule.
- **[added]** Prediction length h + 5 steps from a (9 at 1 h, 101 at 24 h); the forecast for the target interval is the last step. In the real-time sensitivity the context ends at the interval ending at T and the prediction length is h + 1.
- TimesFM gives deciles only. Intermediate levels 0.15, 0.25, …, 0.85 are linear interpolations between neighbouring deciles; q0.95 = q0.90 + 0.5 (q0.90 − q0.80), q0.99 = q0.90 + 0.9 (q0.90 − q0.80), q0.05 = q0.10 − 0.5 (q0.20 − q0.10), q0.01 = q0.10 − 0.9 (q0.20 − q0.10).

## 7. Evaluation

Per model, configuration, horizon and period (and per stratum at 24 h):
- PR-AUC (average precision) and lift = PR-AUC / base rate.
- Brier score and Brier skill score against the climatology baseline.
- CRPS. **[added]** Approximated from the 21 quantiles as twice the mean pinball loss over the levels.
- MAE of the median.
- Coverage of the 10–90 and 5–95 intervals.
- Reliability of central intervals 20 to 98 %: nominal 20, 30, …, 90 and 98 % against observed coverage.
- CPU seconds per forecast and peak memory.
- Precision at the top 5 % and 10 % of origins by spike probability. **[added]** Ties at the cut-off are counted at their expected precision under random tie-breaking.
- Number of spikes and base rate per period and stratum in every table.

Uncertainty and tests:
- Paired day-block bootstrap, 1,000 resamples (seed 0); blocks are UTC calendar days of the target (primary) and 7-day blocks (sensitivity). 95 % percentile intervals for each metric and for paired differences.
- Holm correction over the foundation configurations (9) versus tuned XGBoost (all features), per horizon and period. **[added]** Two-sided bootstrap p-values of the paired difference, corrected separately for each metric.

## 8. Sensitivities

1. **Real-time access at 1 h:** prices and past observations are available up to and including the interval that ends at T (threshold known at T computed accordingly). Run for tuned XGBoost (all features; **[added]** re-tuned with the same procedure on the real-time inputs) and the none configuration of every foundation model.
2. **Gap exclusion:** all metrics recomputed without target intervals that were gaps.
