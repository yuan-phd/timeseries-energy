# Data

The dataset is rebuilt from the original sources by one command. The dataset itself is not part of this repository; the saved test-period predictions and the aggregated results derived from it are released under `results/final/` (see `results/final/README.md`).

```bash
conda env create -f environment.yml        # once
conda activate afrr4
echo "ENTSOE_TOKEN=<your token>" > .env    # ENTSO-E Transparency Platform API token
python -m tsenergy.build --from-scratch    # deletes data/, downloads, rebuilds, checks
```

`python -m tsenergy.build` without the flag reuses raw files already in `data/raw/`. `python -m pytest tests` runs the unit tests of the information rule.

## Outputs (under `data/`, git-ignored)

| File | Content |
|---|---|
| `raw/entsoe/<query>/<query>_YYYYMM.xml` | ENTSO-E API responses, one per query and month; `fetch_meta.json` holds the query parameters (no token) and fetch times |
| `raw/smard/smard_<from>_<to>.zip` | SMARD download-area responses; `manifest.json` holds the exact request form and the SHA-256 of every ZIP and CSV |
| `dataset.parquet` | one row per 15-minute interval, index = interval start (UTC), 2022-10-01 00:00 to 2026-09-30 23:45 (140,256 rows) |
| `availability.parquet` | same index and columns: UTC time at which each value becomes available (information rule) |
| `availability_rules.csv` | the column-level availability table below |
| `reports/` | gap shares, coverage, consistency checks (`checks.json`), PriceType inventory, build metadata |

Rows before 2023-01-01 are history only (thresholds, lags, context); they are never targets (ANALYSIS_PLAN.md section 1).

## Sources

### ENTSO-E Transparency Platform (RESTful API, `https://web-api.tp.entsoe.eu/api`)

One request per query and calendar month (UTC), 2022-10 to 2026-09.

| Query | Data item (Reg. 543/2013) | Parameters | Free re-use list |
|---|---|---|---|
| `afrr_price` | 17.1.f Prices of activated balancing energy | `documentType=A84`, `processType=A16` (realised), `businessType=A96` (aFRR), `controlArea_Domain=10YCH-SWISSGRIDZ`; direction A01 = up (target), A02 = down (checks only) | #25 |
| `flow_{de,fr,it}_ch`, `flow_ch_{de,fr,it}` | 12.1.g Physical flows | `documentType=A11`, `out_Domain`/`in_Domain` = CH `10YCH-SWISSGRIDZ` and DE-LU `10Y1001A1001A82H`, FR `10YFR-RTE------C`, IT `10YIT-GRTN-----B` | #18 |
| `ch_load_fc` | 6.1.b Day-ahead total load forecast | `documentType=A65`, `processType=A01`, `outBiddingZone_Domain=10YCH-SWISSGRIDZ` | #1 |

Parsing follows the curve type of each TimeSeries: for `A01` (sequential fixed size blocks) a missing position is missing; for `A03` (variable sized blocks) a value holds until the next position, so a missing position inside a Period repeats the previous value. Conflicting duplicate intervals stop the build.

### SMARD.de official download area

The download page `https://www.smard.de/en/downloadcenter/download-market-data` posts a JSON form to `https://www.smard.de/nip-download-manager/nip/download/market-data`. `tsenergy/smard.py` sends the same form:

| Setting | Value |
|---|---|
| Region | `DE-LU` |
| Resolution | `quarterhour` |
| Format | `CSV`, language `en`, type `discrete` |
| Periods | local (Europe/Berlin) dates [from, to): 2022-09-30 to 2023-01-01, then calendar years 2023, 2024, 2025, then 2026-01-01 to 2026-10-02 |
| Module ids (filter id) | 2000123 (123, wind onshore day-ahead forecast), 2003791 (3791, wind offshore day-ahead forecast), 2000125 (125, photovoltaics day-ahead forecast), 1004067 (4067, actual wind onshore), 1001225 (1225, actual wind offshore), 1004068 (4068, actual photovoltaics), 6000411 (411, forecast consumption, total grid load) |

The module ids and filter ids are SMARD's own (`/app/chart_configuration/market_data_configuration.json`, `id` and `data_id`); the filter ids 4067, 1225 and 4068 are confirmed there as actual generation ("Stromerzeugung", module prefix 1) and by the file names of the download (`Actual_generation_…`, `Forecasted_generation_Day-Ahead_…`, `Forecasted_consumption_…`). Exact request forms and file checksums of every build are in `data/raw/smard/manifest.json`; the checksums of the build used for the paper are listed in the section "Build record" below.

The CSV timestamps are German local time. The autumn repeated hour appears twice in file order (CEST first, then CET) and is resolved accordingly; spring-forward times do not occur. Values are MWh per quarter-hour and are converted to MW (× 4). Missing values are `-`.

## Columns and availability

Availability rules implement ANALYSIS_PLAN.md section 2. `end+1h` uses the end of the **native** interval: for hourly series (CH load forecast; FR and IT flows) all four quarter-hours of an hour become available one hour after the end of the hour.

| Column | Role | Source | Availability |
|---|---|---|---|
| `afrr_up_price` | target, EUR/MWh, gaps filled with 0 | ENTSO-E 17.1.f, up | end + 1 h |
| `afrr_up_gap` | target gap flag (1 = no 17.1.f value) | ENTSO-E 17.1.f, up | end + 1 h |
| `afrr_up_price_raw` | target before gap filling (checks only) | ENTSO-E 17.1.f, up | end + 1 h |
| `afrr_down_price_raw` | down price, checks only, never a model input | ENTSO-E 17.1.f, down | end + 1 h |
| `de_wind_onshore_da`, `de_wind_offshore_da`, `de_solar_da` | known-ahead, MW | SMARD 123, 3791, 125 | 18:00 Europe/Berlin on the day before the local delivery day |
| `de_wind_onshore_act`, `de_wind_offshore_act`, `de_solar_act` | components of the forecast error, MW | SMARD 4067, 1225, 4068 | end + 1 h |
| `de_ws_error` | past observation, MW: sum of actuals − sum of day-ahead forecasts (missing if any component is missing) | SMARD | end + 1 h |
| `de_load_fc` | past observation, MW | SMARD 411 | end + 1 h |
| `ch_load_fc` | past observation, MW (hourly) | ENTSO-E 6.1.b | end of the hour + 1 h |
| `flow_{de,fr,it}_ch`, `flow_ch_{de,fr,it}` | components, MW | ENTSO-E 12.1.g | end of native interval + 1 h |
| `net_flow_de`, `net_flow_fr`, `net_flow_it` | past observation, MW: flow into CH − flow out of CH | ENTSO-E 12.1.g | end of native interval + 1 h |
| `cal_hour`, `cal_weekday`, `cal_month` | known-ahead, local time (Europe/Zurich) of the interval start | derived | always |
| `cal_holiday` | known-ahead, 1 on Swiss nationwide public holidays (`holidays.Switzerland()`, no subdivision, holidays 0.108) | derived | always |

**Assumption.** Switzerland is not bound by Regulation (EU) 543/2013; the deadlines of the Regulation are assumed to apply to the Swiss data on the Transparency Platform.

## Gap handling

- **Target.** An interval without a 17.1.f up value is set to 0 EUR/MWh and flagged in `afrr_up_gap`. The filled value is used for labels, thresholds, lags and context. Gap shares are in `reports/target_gap_share_by_month.csv` and in the section "Build record" below.
- **Covariates.** Gaps stay missing. Nothing is interpolated.

## PriceType and TypeOfProduct of the Swiss 17.1.f series

Read from the API XML of every month, 2022-10 to 2026-09, both directions (`tsenergy/pricetype.py`, output `reports/pricetype_spans.csv` and `reports/pricetype_inventory_by_month.csv`). Code meanings are from the ENTSO-E Code List version 96 (`urn-entsoe-eu-wgedi-codelists.xsd`, https://eepublicdownloads.blob.core.windows.net/public-cdn-container/clean-documents/EDI/Library/CodelistV96.zip, viewed 2026-11-11, SHA-256 of the saved ZIP `498907783228b00c6696a350f836f538ba901dce1a28fb9bb6e5f3d41bef13c9`).

| Element | Value | Meaning (Code List V96) | Period |
|---|---|---|---|
| `imbalance_Price.category` (price type, on every point) | A06 | Average bid price: "The average bid price for a given product." | every point, 2022-10 to 2026-09, up and down; never changes |
| `original_MarketProduct.marketProductType` (type of product) | absent | — | until 2024-12-31 22:45 UTC |
| | A04 | Local balancing product: "A balancing product that is neither standard nor specific." | from 2024-12-31 23:00 UTC (2025-01-01 00:00 local), up and down |
| `businessType` | A96 | Automatic frequency restoration reserve | throughout |
| `mktPSRType.psrType` | A04 | Generation (AssetTypeList) | throughout |
| `curveType` | A03 | Variable sized Block | throughout |
| units | EUR, MWH | | throughout |

So the price type is the average activated-bid price over the whole period. The product-type element appears from 1 January 2025 and is then always "local", i.e. the documents label the product without any change in the price-type code. Nothing in the documents indicates a change in what the price measures.

The Transparency Platform website export (and the File Library CSV with `PriceType` / `TypeOfProduct` columns) was **not checked**: the website could not be read by script and the File Library needs an account login.

## Consistency checks

`tsenergy/checks.py` runs on every build and writes `reports/checks.json`. It uses only the sources above.

| Check | Result (build 2026-11-11) |
|---|---|
| Grid complete, unique, increasing | pass: 140,256 rows |
| SMARD raw files: rows per local day = 92 / 96 / 100 as the calendar requires | pass: 4,389 file-days |
| Hourly series constant within each hour (CH load, FR and IT flows) | pass: 0 hours with varying values; native resolution PT60M in all 48 months |
| Non-negative generation, forecasts, loads, gross flows | pass |
| Plausible maxima (DE-LU onshore < 70 GW, offshore < 12 GW, solar < 90 GW; CH load median 3–12 GW; DE-LU load median 30–80 GW) | pass |
| Time alignment: lag (−8 to +8 quarter-hours) maximising the correlation of actual and day-ahead solar = 0; mean diurnal solar peak at 12:00–14:00 local | pass: solar lag 0, peak 12:00 for both. Wind lags −1 (reported only: the wind correlation changes in the 4th decimal between −1 and 0) |
| Day-ahead forecast vs actual, correlation per year > 0.85 | pass: onshore 0.978–0.987, offshore 0.899–0.939, solar 0.992–0.996 |
| Forecast-error identity, net-flow identity | pass |
| Target fill consistency (gap flag ⇔ missing raw value; filled value 0) | pass |
| Availability: day-ahead forecasts published ≥ 6 h before the interval start; every `end+1h` value ≥ 75 min after the interval start | pass: lead 6.0 to 30.75 h |
| 24 h stratum (rule computed on all full-hour origins with targets 2023-01-01 to 2026-09-30) | pass: published at 18:00–23:00 local, except 23:00 on the four spring Saturdays (not published) and 00:00 on the three autumn Sundays 2023-10-29, 2024-10-27, 2025-10-26 (published: the target is 23:00 on the same 25-hour day) |

Observations recorded by the checks:
- Covariate missing slots: SMARD 123 and 125 miss 4 slots on each autumn clock-change night 2023–2025 (12 each); 4067 and 4068 miss one slot on 2025-07-09; SMARD 411 misses 392 slots (whole days 2022-12-21, 2022-12-22, 2023-03-13, 2023-08-31 and the autumn nights 2023 and 2024).
- Curve type A03: missing positions inside a Period repeat the previous value in 61 up and 55 down aFRR slots; the flows use A03 extensively (runs of equal values are sent once).
- Actual solar (SMARD 4068) has a small night-time level: median 3 MW at 00:00–03:00 local in 2023, rising to 12 MW in 2026.
- Up and down aFRR prices are never both missing in the same slot.

## Build record

Build of 2026-11-11 (raw data fetched 2026-11-11, 21:32–22:07 UTC).

**Target gap share** (share of 15-minute intervals without a 17.1.f up value): history (2022-10 to 2022-12) 12.8 %, train 11.2 %, test A 4.6 %, test B 4.1 %.

<details><summary>Per month (UTC)</summary>

| Month | Up gap share |
|---|---|
| 2022-10 | 14.2 % |
| 2022-11 | 12.0 % |
| 2022-12 | 12.1 % |
| 2023-01 | 11.1 % |
| 2023-02 | 12.3 % |
| 2023-03 | 15.1 % |
| 2023-04 | 11.8 % |
| 2023-05 | 13.4 % |
| 2023-06 | 9.2 % |
| 2023-07 | 13.8 % |
| 2023-08 | 11.7 % |
| 2023-09 | 15.0 % |
| 2023-10 | 11.2 % |
| 2023-11 | 10.8 % |
| 2023-12 | 12.2 % |
| 2024-01 | 12.2 % |
| 2024-02 | 12.6 % |
| 2024-03 | 7.1 % |
| 2024-04 | 9.9 % |
| 2024-05 | 9.7 % |
| 2024-06 | 12.9 % |
| 2024-07 | 17.8 % |
| 2024-08 | 9.6 % |
| 2024-09 | 6.9 % |
| 2024-10 | 7.1 % |
| 2024-11 | 5.9 % |
| 2024-12 | 9.1 % |
| 2025-01 | 7.5 % |
| 2025-02 | 3.4 % |
| 2025-03 | 5.0 % |
| 2025-04 | 6.3 % |
| 2025-05 | 5.4 % |
| 2025-06 | 5.5 % |
| 2025-07 | 6.3 % |
| 2025-08 | 4.5 % |
| 2025-09 | 4.7 % |
| 2025-10 | 2.2 % |
| 2025-11 | 1.6 % |
| 2025-12 | 2.7 % |
| 2026-01 | 3.1 % |
| 2026-02 | 3.1 % |
| 2026-03 | 3.1 % |
| 2026-04 | 5.5 % |
| 2026-05 | 4.2 % |
| 2026-06 | 5.3 % |
| 2026-07 | 5.3 % |
| 2026-08 | 4.4 % |
| 2026-09 | 3.1 % |

</details>

**SMARD CSV files** (inside the ZIPs; the ZIP bytes themselves may differ between downloads):

| File | Bytes | SHA-256 |
|---|---|---|
| `Actual_generation_202209300000_202301010000_Quarterhour_1.csv` | 587,073 | `1414caadde68d55962a46483782248286586ed38eea03b52bed40b83c09b8cba` |
| `Forecasted_generation_Day-Ahead_202209300000_202301010000_Quarterhour_2.csv` | 587,871 | `9ed1294f91befd84941ae1ce7f7690a6c224cd19a8dd06a3bf8ea12c0d4a19c1` |
| `Forecasted_consumption_202209300000_202301010000_Quarterhour_3.csv` | 471,153 | `f429326eb9ff1af793a5b38c61d26f28ec5390c3441b06e63c6ef22c78dbf424` |
| `Actual_generation_202301010000_202401010000_Quarterhour_1.csv` | 2,301,303 | `6efb99ad8307c8d093f5ce326c8e181d72152c3d0c63a99954ea4fd697b55e1b` |
| `Forecasted_generation_Day-Ahead_202301010000_202401010000_Quarterhour_2.csv` | 2,304,009 | `3543ae45cbcb1fe2795c2123d4e343a4f6fdbc76dc3c40d18720df850438cd18` |
| `Forecasted_consumption_202301010000_202401010000_Quarterhour_3.csv` | 1,849,463 | `f81673068aaabd0b3f562a223146c2515389036ebc90bcb66f04fb36fc9e1df0` |
| `Actual_generation_202401010000_202501010000_Quarterhour_1.csv` | 2,313,490 | `824b73d9d94d2deb7e619411413c7950a864de4423f5080d2e55c2a97949d69d` |
| `Forecasted_generation_Day-Ahead_202401010000_202501010000_Quarterhour_2.csv` | 2,317,842 | `128c8abb10c293c92aa182c5988736672bef4c76ecf4af41af19b7e25f1fbf78` |
| `Forecasted_consumption_202401010000_202501010000_Quarterhour_3.csv` | 1,856,931 | `88d1fc27886a0318d61de8224d1d2cac54d6c475eceef80ccd0337b1394f9e80` |
| `Actual_generation_202501010000_202601010000_Quarterhour_1.csv` | 2,313,085 | `68e9ffdc1a6cacc3589ccfc0f503fda2d56140e49e3f7c8a30ead962e102a6bb` |
| `Forecasted_generation_Day-Ahead_202501010000_202601010000_Quarterhour_2.csv` | 2,312,227 | `483aa8a058ecac70c9809ce16a6d6b105d2e39e54d876ee6512a61313ca2c982` |
| `Forecasted_consumption_202501010000_202601010000_Quarterhour_3.csv` | 1,852,653 | `d7aa30fee267a49c579f238f433b7f18a5c4f0dffa0d35c7d76309e33ef679ce` |
| `Actual_generation_202601010000_202610020000_Quarterhour_1.csv` | 1,741,556 | `ebe5c5e86d1f254db610d809abe5343833d16a713fbcf535dbf62c69a934ae86` |
| `Forecasted_generation_Day-Ahead_202601010000_202610020000_Quarterhour_2.csv` | 1,740,725 | `c9bf032904184690ed5daaa3e34e2d0c9300e5c8f354cba031687f00a3e8be38` |
| `Forecasted_consumption_202601010000_202610020000_Quarterhour_3.csv` | 1,390,373 | `cf148b7d027e7719d46ae73db941613b5bb16574130feb081d0271e99e9ea605` |

## Licences and attribution

Both sources are CC BY 4.0. Details, verdicts and the attribution texts are in COMPLIANCE.md. Short form:

- ENTSO-E Transparency Platform, https://transparency.entsoe.eu/, CC BY 4.0. Changes: UTC 15-minute grid, hourly values repeated, aFRR gaps set to 0 and flagged, net flows, publication-time masking.
- Bundesnetzagentur | SMARD.de, https://www.smard.de/, CC BY 4.0. Changes: local time to UTC, MWh per quarter-hour to MW, forecast error, publication-time masking.

## Observation of SMARD publication (one day)

On 2026-11-11 the author polled SMARD (series 123, 3791, 125, region DE-LU, quarter-hour) about every 21 minutes from 15:21 to 20:15 local time and recorded when the forecast for the next delivery day (2026-11-12) appeared. Source: the author's private polling log in the verification workspace (`out/v12_live.log`, `out/v12_live_stats.json` and the snapshot files `data/v12/live/smard_<id>_<UTC stamp>.json`; not part of this repository). SMARD timestamps only, local time (CET) = file save time of the snapshot:

| Snapshot (UTC stamp) | Saved (CET) | Values for 2026-11-12 (123 / 3791 / 125) |
|---|---|---|
| 20261111T1709 | 18:09:34–35 | none (0 / 0 / 0 of 96) |
| 20261111T1729 | 18:30:52 | 96 / 96 / 96 (first snapshot with data) |
| 20261111T1914 | 20:15:06–07 | 96 / 96 / 96, unchanged versus the first (0 changed values) |

The next-day forecast therefore appeared between 18:09 and 18:30 local time and was unchanged at 20:15. This is a single day, not a systematic check. Whether intraday updates later overwrite the stored day-ahead values was not systematically verified; the analysis assumes that the first-published version is stored.
