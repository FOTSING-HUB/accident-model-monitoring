-- Monthly indicators recomputed in SQL from the two person-level tables.
-- Must equal the Python values of results/monitoring_metrics.csv
-- (check = performance, segment = all).
--
-- {predictions} and {outcomes} are replaced by the table names:
--   BigQuery: `project.dataset.predictions`; local check: SQLite.
-- The query is written to run unchanged on both (no SAFE_DIVIDE, no integer division).
--
-- A month is kept only when ALL its outcomes are known on {as_of}, like the Python
-- monitoring. At the end of the replay (2025-12-31) that is 2024-01 to 2025-10.

SELECT
  p.month,
  COUNT(*)                                              AS people,
  AVG(o.KSI)                                            AS ksi_rate,
  AVG(p.decision)                                       AS flagged_share,
  1.0 * SUM(p.decision * o.KSI) / SUM(o.KSI)            AS recall,
  1.0 * SUM(p.decision * o.KSI) / SUM(p.decision)       AS precision
FROM {predictions} AS p
JOIN {outcomes} AS o
  ON o.person_id = p.person_id AND o.month = p.month
GROUP BY p.month
HAVING MAX(o.outcome_known_at) <= '{as_of}'
ORDER BY p.month
