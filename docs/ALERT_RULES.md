# Alert rules: version 1 and version 2

All numbers below come from `results/rules_comparison.csv` and from the archived
v1 files in `results/archive_rules_v1/`, both produced by `scripts/run_all.py`.

## What did not change
- The indicators (quality, PSI, performance per month and per road-user type).
- Every threshold, fixed on 2023 before 2024-2025 were read
  (`results/reference/reference_frozen.json`).

## Version 1 (2026-12-27)
The status of a month was the worst of about 140 indicators. Over the 22 months
with known outcomes: 16 red, 4 orange, 2 green, 86 alert lines. In 12 of the 16
red months, only road-user segments were red.
With 30 standard-deviation-based indicators able to colour a month, a healthy
month would still show at least one signal 75% of the time, by chance alone
(1 - 0.9545^30). Constant alerts get ignored.

## Version 2 (2026-12-30)
Indicators get a role. The split follows a rule that does not depend on the
2024-2025 results: an alert indicator measures the health of the data or the
quality of the model itself.

| Level | Indicators | Role |
|---|---|---|
| alert | quality checks; PSI of the score; global PR-AUC, ROC-AUC, recall | decide the month's status |
| diagnostic | PSI of each input; global precision, flagged share, KSI rate; every road-user indicator | shown, explain alerts, never colour the month |

- "Orange 2 months in a row, same side, bad direction -> red" applies to alert indicators only.
- A diagnostic indicator enters `results/watchlist.csv` after 3 months in a row
  out of its band, on the same side, in the bad direction.
- One alert per monthly batch (`results/alerts.csv`), listing all its causes,
  the suspect variables, the watch list and one recommended action.

Result over the same 22 months: 2 red, 5 orange, 15 green, 8 alert lines.
Chance of a signal in a healthy month: 13% (3 indicators).

## Honesty note
v2 was written AFTER seeing the v1 results on 2024-2025. The thresholds were not
touched, and the split rule is stated independently of the results, but the
decision to restructure was informed by production data. Both versions are kept.

## Known limits
- An alert indicator that leaves its band in the GOOD direction (recall 0.917,
  above its band, in 2024-08) still gives an orange alert, as the plan's rule
  says "beyond 2 sd". Since 2026-12-30 its message says "better than usual":
  check that the month's outcomes are complete and that the data did not change,
  no retraining. A sudden gain can hide missing outcomes or a data change
  (step 5: twice as many motorcyclists raised the PR-AUC).
- The 2023 standard deviations come from 12 months only (approximate limits).
- A big change in one category (twice as many motorcyclists) gives a small PSI
  and is not detected (step 5).
