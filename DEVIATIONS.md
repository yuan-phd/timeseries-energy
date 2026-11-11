# Deviations from the analysis plan

Public record of every deviation from, or clarification of, ANALYSIS_PLAN.md (fixed at commit `66284ab`). ANALYSIS_PLAN.md itself is never edited. Data sanity checks are not plan deviations; they are documented in DATA.md.

| # | Date | Section | What the plan says | What is done | Reason |
|---|---|---|---|---|---|
| 1 | 2026-11-11 | 4. Strata at 24 h | "An origin is in the published stratum if the DE-LU day-ahead forecasts for its target interval are available at T under the information rule … This places origins from 18:00 to 23:00 local in the published stratum, except 23:00 on the Saturday before the spring clock change, whose target falls on Monday." | Clarification. Under the stated rule, origins at 00:00 local on the autumn clock-change Sundays (2023-10-29, 2024-10-27, 2025-10-26) are also in the published stratum: on these 25-hour days the target, 24 h later, is 23:00 on the same day, whose forecasts were published at 18:00 on the Saturday. Membership follows the rule, not the descriptive sentence. | The descriptive sentence did not mention this case; found when the stratum was computed on the data grid (DATA.md, consistency checks). |
