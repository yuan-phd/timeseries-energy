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

## Licences (checked 2026-11-14 at the pinned revisions)

### Timestral-209M and Timestral-28M weights: Modified MIT License

Source: `https://huggingface.co/mistralai/Timestral-209M/raw/9874d252ab0aae16f7f7c999f98f98d6ad7d8365/LICENSE` and `https://huggingface.co/mistralai/Timestral-28M/raw/49b26409ac87b5935539a5d8ffe7f397b720db47/LICENSE`. The two files are identical (SHA-256 `648194727930df730890e9f9affdbcc5c930d406d6829559b25ca3d5a973fc8c`, same as in COMPLIANCE.md on 2026-11-11). Both model cards (`license: other`) state: "Models have been released under a Modified MIT license".

Title and attribution notice (verbatim):

> Modified MIT License
>
> Attribution notice: 2026 - Mistral AI

Grant clause (verbatim):

> Permission is hereby granted, free of charge, to any person obtaining a copy of the weights of this model and associated documentation files (the “Model”), to deal in the Model without restriction, including without limitation the rights to use, copy, modify, merge, publish, distribute, sublicense, and/or sell copies of the Model, and to permit persons to whom the Model is furnished to do so, subject to the following conditions:

Notice requirement (verbatim, condition 1):

> 1. The above attribution notice and this permission notice shall be included in all copies or substantial portions of the Model.

Added restriction, revenue cap (verbatim, condition 2):

> 2. You are not authorized to exercise any rights under this license if the global consolidated monthly revenue of your company (or that of your employer) exceeds $20 million (or its equivalent in another currency) for the preceding month. This restriction in (b) applies to the Model and any derivatives, modifications, or combined works based on it, whether provided by Mistral AI or by a third party. You may contact Mistral AI (sales@mistral.ai) to request a commercial license, which Mistral AI may grant you at its sole discretion, or choose to use the Model on Mistral AI's hosted services available at https://mistral.ai/.

Clause on outputs or published results: none. The licence defines the Model as "the weights of this model and associated documentation files" and contains no clause on model outputs (forecasts) or on publishing results. The only other text is the warranty disclaimer ("THE MODEL IS PROVIDED “AS IS”, WITHOUT WARRANTY OF ANY KIND, …").

Reading for this project (not legal advice):
- (a) Research use: permitted under the grant, provided condition 2 does not apply (the monthly revenue of the user's company, or of their employer, does not exceed USD 20 million in the preceding month). Condition 2 removes all rights under the licence, including use, if the cap is exceeded.
- (b) Publishing forecasts and metrics produced with the model: the licence places no condition on outputs; publishing them needs no licence text or notice under this licence. Condition 2 still governs whether the model may be used at all.
- (c) This repository: it does not contain the weights or any portion of them (they are loaded from the Hugging Face cache at the revisions above), so condition 1 (include the attribution and permission notice in copies of the Model) is not triggered. Naming the licence and "Mistral AI" (as in this file, COMPLIANCE.md and the paper) is good practice, not a requirement here.

### timestral code (github.com/mistralai/timestral, git `a534bdbd244d64f3d9d743f46c7bf6fc330ed4ff`): Apache-2.0

`LICENSE` at that commit is the standard Apache License 2.0 text (SHA-256 `cfc7749b96f63bd31c3c42b5c471bf756814053e847c10f3eb003417bc523d30`); no `NOTICE` file at that commit (404). The code is installed from the pinned commit (`environment-fm.yml`) and not redistributed here.

### Chronos-2 and TimesFM 2.5: Apache-2.0

- Weights: the Hugging Face repositories at the pinned revisions contain only `.gitattributes`, `README.md`, `config.json`, `model.safetensors` (no LICENSE or NOTICE file); the licence is the model-card metadata `license: apache-2.0` (amazon/chronos-2 at `29ec3766…`, google/timesfm-2.5-200m-pytorch at `1d952420…`).
- Code: chronos-forecasting 2.3.2, `LICENSE` Apache-2.0 (SHA-256 `09e8a9bc…`) and a `NOTICE` file reading "Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved."; timesfm git `e51928e`, `LICENSE` Apache-2.0 (SHA-256 `cfc7749b…`), no `NOTICE` file.

Apache-2.0 grant (verbatim, section 2):

> Subject to the terms and conditions of this License, each Contributor hereby grants to You a perpetual, worldwide, non-exclusive, no-charge, royalty-free, irrevocable copyright license to reproduce, prepare Derivative Works of, publicly display, publicly perform, sublicense, and distribute the Work and such Derivative Works in Source or Object form.

Notice requirements apply on redistribution only (section 4: "You must give any other recipients of the Work or Derivative Works a copy of this License", retain notices, and include the NOTICE contents "If the Work includes a "NOTICE" text file"). No revenue cap, no field-of-use restriction, no clause on outputs.

Reading (not legal advice): (a) research use is permitted; (b) publishing forecasts and metrics needs no licence text or notice; (c) this repository redistributes neither weights nor code of these models, so section 4 is not triggered.
