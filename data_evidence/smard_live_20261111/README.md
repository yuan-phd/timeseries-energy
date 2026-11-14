# SMARD publication time of the day-ahead forecast, 2026-11-11 (one day)

Snapshots of the SMARD chart-data files for the DE-LU day-ahead generation forecasts, saved while polling SMARD about every 21 minutes on 2026-11-11 (15:21 to 20:15 local time). Only the three snapshots that bracket the publication of the next-day forecast and the last snapshot are included. File name: `smard_<series>_<UTC stamp of the poll>.json`; content unchanged as downloaded (`meta_data`, `series` = [time in ms UTC, MWh per quarter-hour]).

| Series | Snapshot (UTC stamp) | Saved (local, CET) | Values for delivery day 2026-11-12 (96 quarter-hours) |
|---|---|---|---|
| 123 wind onshore | 20261111T1709 | 18:09:34 | 0 of 96 |
| 123 wind onshore | 20261111T1729 | 18:30:52 | 96 of 96 |
| 123 wind onshore | 20261111T1914 | 20:15:06 | 96 of 96, file identical to T1729 |
| 3791 wind offshore | 20261111T1709 | 18:09:35 | 0 of 96 |
| 3791 wind offshore | 20261111T1729 | 18:30:52 | 96 of 96 |
| 3791 wind offshore | 20261111T1914 | 20:15:07 | 96 of 96, file identical to T1729 |
| 125 photovoltaics | 20261111T1709 | 18:09:35 | 0 of 96 |
| 125 photovoltaics | 20261111T1729 | 18:30:52 | 96 of 96 |
| 125 photovoltaics | 20261111T1914 | 20:15:07 | 96 of 96, file identical to T1729 |

Saved times are the file modification times recorded when each snapshot was written (git does not keep them). The next-day forecast therefore appeared between 18:09 and 18:30 local time and was unchanged at 20:15. This is a single day, not a systematic check.

Source: Bundesnetzagentur | SMARD.de, https://www.smard.de/. Data: forecasted generation day-ahead, wind onshore (123), wind offshore (3791), photovoltaics (125), region DE-LU, quarter-hour. Licensed under CC BY 4.0, https://creativecommons.org/licenses/by/4.0/. Changes: none (files as downloaded; only the selection of snapshots).

Audited by `python -m tsenergy.release_audit` (only SMARD 123/3791/125 snapshot files with SMARD chart-data keys allowed).
