# Models and pinned revisions

Every model used in the paper, with the exact weights and code versions. The foundation-model weights are loaded offline (`HF_HUB_OFFLINE=1`) from the local Hugging Face cache at these repository commits; the same hashes are in `configs/fm_models.json` and in COMPLIANCE.md (with the licence checks). Inference options are in `configs/fm_models.json` and DEVIATIONS.md entry 8; call settings in `configs/fm_calls.json`.

## Foundation models (zero-shot)

| Model | Hugging Face repository | Revision (commit) | Code | Licence | Configurations |
|---|---|---|---|---|---|
| Timestral-209M | mistralai/Timestral-209M | `9874d252ab0aae16f7f7c999f98f98d6ad7d8365` | timestral git `a534bdbd244d64f3d9d743f46c7bf6fc330ed4ff` (1.0.0) | Modified MIT | none, past_only, known_future |
| Timestral-28M | mistralai/Timestral-28M | `49b26409ac87b5935539a5d8ffe7f397b720db47` | timestral git `a534bdbd244d64f3d9d743f46c7bf6fc330ed4ff` (1.0.0) | Modified MIT | none, known_future |
| Chronos-2 | amazon/chronos-2 | `29ec3766d36d6f73f0696f85560a422f50e8498c` | chronos-forecasting 2.3.2 (PyPI) | Apache-2.0 | none, past_only, known_future |
| TimesFM 2.5 200M | google/timesfm-2.5-200m-pytorch | `1d952420fba87f3c6dee4f240de0f1a0fbc790e3` | timesfm git `e51928e27119cb17bebc005be2696b75e0a9e688` (3.0.2; TimesFM 2.5 code path only) | Apache-2.0 | none |

Common settings: CPU, float32, 8 threads; torch 2.15.0, transformers 5.22.2 (environment `afrr4-fm`, `environment-fm.yml`). Context: the 2,016 most recent available target rows (ANALYSIS_PLAN.md section 6).

## Gradient boosting and baselines

| Model | Version | Settings |
|---|---|---|
| XGBoost, tuned | xgboost 3.4.2 | `reg:quantileerror`, 21 levels, `tree_method=hist`, seed 0; selected hyperparameters in `configs/xgb_selected.json` (real-time variant: `configs/xgb_selected_realtime.json`) |
| XGBoost, default | xgboost 3.4.2 | scikit-learn API defaults (100 trees), `random_state=0` (DEVIATIONS.md entry 3) |
| Climatology, persistence, seasonal persistence | — | ANALYSIS_PLAN.md section 6 |

Analysis environment: `afrr4` (`environment.yml`), Python 3.12.16, holidays 0.108.
