# Compliance ledger

This ledger records the terms under which each data source, model and library is used. The repository contains no copies of third-party documents. Each document was viewed on the date given and saved locally by the author, outside this repository; the SHA-256 identifies that saved copy.

## Rules applied

- Data only from (a) ENTSO-E Transparency Platform items on the list of data available for free re-use (CC BY 4.0) and (b) SMARD.de market data from the official download area (CC BY 4.0).
- No Swissgrid data, no ENTSO-E items outside the free re-use list, no wholesale prices.
- No data files are committed; DATA.md gives the commands that rebuild the dataset from the sources.

## Data sources

| Document | URL | Viewed | SHA-256 of saved copy | Verdict |
|---|---|---|---|---|
| ENTSO-E General Terms and Conditions for the use of the Transparency Platform ("approved 29 March 2023, applicable as from 01 November 2023"), PDF | https://transparencyplatform.zendesk.com/hc/en-us/article_attachments/40921869376401 | 2026-11-11 | `665d08621f711e3c0971581b15b2572e69054d4a017f693e32c20924d476352b` | Clause 2.5: a subset of data is published as Open Data under CC BY 4.0. Clause 3.1: mention the Transparency Platform as source; check the free re-use list before each re-use. |
| ENTSO-E List of Data available for free re-use ("Last modified: 18 October 2023"), PDF | https://transparencyplatform.zendesk.com/hc/en-us/article_attachments/40921869379729 | 2026-11-11 | `b21717e8a5a41b9b8544db730d11c2a717abc9b07f89704437a89332b708ff9a` | Used items are listed: **#1** day-ahead total load forecast (6.1.b), **#18** physical flows (12.1.g), **#25** prices of activated balancing energy (17.1.f). CH, DE, FR and IT are not among the exclusions. **OK.** |
| ENTSO-E help-centre article "Legal Terms and Conditions" (links the two PDFs) | https://transparencyplatform.zendesk.com/hc/en-us/articles/40921911218961-Legal-Terms-and-Conditions | 2026-11-11; 2026-11-20 (browser) | not saved (HTTP 403 to scripted access) | Checked by the author in a browser on 2026-11-20: the current list of data for free re-use is still the 18 October 2023 version; it contains #1, #18 and #25 and lists no item for Art. 12.1.d (day-ahead prices) or 12.1.f (scheduled day-ahead commercial exchanges). **OK.** |
| SMARD data use page (English) | https://www.smard.de/en/datennutzung | 2026-11-11 | `72d23ba68007421fdcef7edc8adbc6053920e6ded69f73234c10846ce9515cc7` | Market data from the download section are licensed CC BY 4.0, attribution "Bundesnetzagentur \| SMARD.de". The licensing review under HEDWIG concerns wholesale prices, which are not used. **OK.** |
| SMARD data use page (German) | https://www.smard.de/home/datennutzung | 2026-11-11 | `97a02972758d75d699a4b48d5a0a9750473c1a5bf04d23fc8893c60f3f2d14be` | Same content as the English page. |
| SMARD imprint | https://www.smard.de/en/impressum | 2026-11-11 | `761dc4f6e5b80eaee9eccc1dfd6358dd4920eeb03a5e3f58adfb5edd38fef988` | Website content is CC BY-ND 4.0 "unless otherwise indicated"; market data are the indicated exception (CC BY 4.0). No website text or graphics are reused. |
| SMARD user manual 04/2026, PDF | https://www.smard.de/resource/blob/220052/9d526adf4b948599da4a956dfae6dab9/smard-benutzerhandbuch-04-2026-data.pdf | 2026-11-11 | `331df7ccba31bf53d35e4d392481e33b5949881baaee998043ada0eacc0b88bd` | §3: CC BY 4.0, credit "Bundesnetzagentur \| SMARD.de", link to licence, indicate changes. §1.2.2: day-ahead wind and solar forecasts are submitted by 18:00 on the previous day. |
| SMARD download area (market data) | https://www.smard.de/en/downloadcenter/download-market-data | 2026-11-11 | `41f4c9565f6b0207c1d6a567562fb1f93cd3d5f8e6db9446ca8a8306bcb66d92` | Official download area; states CC BY 4.0. The download script sends the same request as the page's form (see DATA.md). |
| Regulation (EU) No 543/2013, Articles 6, 12, 14, 16, 17 (publication deadlines for the information rule) | https://www.legislation.gov.uk/eur/2013/543/article/6/adopted (and /12, /14, /16, /17); official text: https://eur-lex.europa.eu/eli/reg/2013/543/oj | 2026-11-11 | see list below | Reference only; no licence question. |

Note on the Regulation copies (full SHA-256):
- Art 6: `bfab400743152087ca6ee6422d4de9970554376f6b8d5e95f879fd0d15c02217`
- Art 12: `033edfc811bc21e9386987915b0afb0139cd2f54d872180ea8e9a9329f6b2e00`
- Art 14: `100feb5357a5ae3e26650b50422ed0a8d0e7ab1ae1c8f80c4e8ae802c4de7b55`
- Art 16: `066dc9ae14d124c2736551639a3f5c075993c295b8c2b7a10c30d70b93a6c75d`
- Art 17: `1e595b42c8f9040a8d2b3c95ce72ab9b250eae4e8dafa8319481a0e2ee50d940`

SMARD series used (all region DE-LU, quarter-hour): day-ahead forecasts 123 (wind onshore), 3791 (wind offshore), 125 (solar); actual generation 4067 (wind onshore), 1225 (wind offshore), 4068 (solar); forecast consumption 411. None is a wholesale price. SMARD obtains these series from the ENTSO-E Transparency Platform (items 14.1.d, 16.1.b/c and 6.1.b); they are used here under SMARD's CC BY 4.0 licence.

## Models and libraries

Checked 2026-11-11. Models are downloaded by the user from their original hosts; no weights are redistributed.

| Component | URL | Viewed | SHA-256 of saved copy | Licence | Verdict |
|---|---|---|---|---|---|
| Timestral-209M weights | https://huggingface.co/mistralai/Timestral-209M/blob/main/LICENSE | 2026-11-11 | `648194727930df730890e9f9affdbcc5c930d406d6829559b25ca3d5a973fc8c` | "Modified MIT License" | OK for this use. Non-standard clauses: the attribution and permission notice must accompany copies of the model; no rights if the user's (or employer's) global consolidated monthly revenue exceeds USD 20 million. Attribution notice: "2026 - Mistral AI". |
| Timestral-28M weights | https://huggingface.co/mistralai/Timestral-28M/blob/main/LICENSE | 2026-11-11 | `648194727930df730890e9f9affdbcc5c930d406d6829559b25ca3d5a973fc8c` (identical file) | as above | as above |
| timestral code | https://github.com/mistralai/timestral/blob/main/LICENSE | 2026-11-11 | `cfc7749b96f63bd31c3c42b5c471bf756814053e847c10f3eb003417bc523d30` | Apache-2.0 | OK |
| Chronos-2 weights (model card) | https://huggingface.co/amazon/chronos-2 | 2026-11-11 | `c7b29bc88f5bc3ebc6e7213b6353be80090d671fefa4aa74ed20498838c16558` | Apache-2.0 | OK |
| chronos-forecasting code | https://github.com/amazon-science/chronos-forecasting/blob/main/LICENSE | 2026-11-11 | `09e8a9bcec8067104652c168685ab0931e7868f9c8284b66f5ae6edae5f1130b` | Apache-2.0 | OK |
| TimesFM 2.5 weights (model card) | https://huggingface.co/google/timesfm-2.5-200m-pytorch | 2026-11-11 | `4c3f16633a3d8b9324904bf004429aced2ee009b84e64effb59a902520cc7f2e` | Apache-2.0 | OK |
| timesfm code | https://github.com/google-research/timesfm/blob/master/LICENSE | 2026-11-11 | `cfc7749b96f63bd31c3c42b5c471bf756814053e847c10f3eb003417bc523d30` | Apache-2.0 | OK |
| XGBoost | https://github.com/dmlc/xgboost/blob/master/LICENSE | 2026-11-11 | `b96f9cead5f4ea4c0a217bd9d879427443a353598fb72694f2d8c4428b53a6af` | Apache-2.0 | OK |
| holidays 0.108 (Python package; licence file shipped in the installed package) | https://github.com/vacanza/holidays/blob/main/LICENSE | 2026-11-11 | `a9a45b34c5338850f987329f35102934ec96d2b3a44563998bccc01bd9c9e3e9` | MIT | OK |

### Model revisions and code versions used

Weights are loaded from the local Hugging Face cache at these exact repository commits (offline, `HF_HUB_OFFLINE=1`); the same hashes are in `configs/fm_models.json`. Checked 2026-11-12: each equals the repository's `main` on that day. Code versions are pinned in `environment-fm.yml` (environment `afrr4-fm`, CPU).

| Model | Hugging Face repository | Revision (commit) |
|---|---|---|
| Timestral-209M | mistralai/Timestral-209M | `9874d252ab0aae16f7f7c999f98f98d6ad7d8365` |
| Timestral-28M | mistralai/Timestral-28M | `49b26409ac87b5935539a5d8ffe7f397b720db47` |
| Chronos-2 | amazon/chronos-2 | `29ec3766d36d6f73f0696f85560a422f50e8498c` |
| TimesFM 2.5 200M | google/timesfm-2.5-200m-pytorch | `1d952420fba87f3c6dee4f240de0f1a0fbc790e3` |

| Code | Version |
|---|---|
| timestral | git `a534bdbd244d64f3d9d743f46c7bf6fc330ed4ff` (github.com/mistralai/timestral, version 1.0.0) |
| timesfm | git `e51928e27119cb17bebc005be2696b75e0a9e688` (github.com/google-research/timesfm, version 3.0.2; only the Apache-2.0 TimesFM 2.5 code path and weights are used, not the TimesFM 3.0 weights, which have a non-commercial licence) |
| chronos-forecasting | 2.3.2 (PyPI) |
| torch | 2.15.0 (PyPI, CPU) |
| transformers | 5.22.2 (PyPI) |

The remaining Python libraries in environment.yml (pandas, NumPy, PyArrow, SciPy, scikit-learn, requests, lxml, matplotlib, python-dotenv, pytest) and environment-fm.yml (additionally PyTorch, transformers, huggingface_hub, safetensors, accelerate, einops) are under permissive licences (BSD, Apache-2.0, MIT, PSF-compatible) and are used unmodified.

## Attribution texts

For the paper and the README. One per source.

**ENTSO-E Transparency Platform**

> Source: ENTSO-E Transparency Platform, https://transparency.entsoe.eu/. Data items: prices of activated balancing energy (Regulation (EU) 543/2013 Art. 17(1)(f)), Switzerland, aFRR; physical flows (Art. 12(1)(g)) on the borders CH–DE-LU, CH–FR and CH–IT; day-ahead total load forecast (Art. 6(1)(b)), Switzerland. Licensed under CC BY 4.0, https://creativecommons.org/licenses/by/4.0/. Changes: converted to a 15-minute UTC grid; hourly values repeated on their four quarter-hours; intervals without an aFRR price set to 0 EUR/MWh and flagged; flows in both directions combined into net flow into Switzerland; values masked by publication time.

**SMARD**

> Source: Bundesnetzagentur | SMARD.de, https://www.smard.de/. Data: day-ahead forecast generation (wind onshore, wind offshore, photovoltaics), actual generation (same technologies) and forecast consumption, region DE-LU, quarter-hour resolution. Licensed under CC BY 4.0, https://creativecommons.org/licenses/by/4.0/. Changes: converted from local time to UTC and from MWh per quarter-hour to MW; forecast error computed as the sum of actual generation minus the sum of day-ahead forecasts; values masked by publication time.

**Models** (paper, methods section): Timestral-209M and Timestral-28M (Mistral AI, Modified MIT License), Chronos-2 (Amazon, Apache-2.0), TimesFM 2.5 200M (Google, Apache-2.0), XGBoost (Apache-2.0), holidays (MIT).
