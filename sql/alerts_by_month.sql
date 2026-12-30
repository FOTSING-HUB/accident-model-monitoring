-- Number of orange and red ALERT-level indicators per measured month (rules v2).
-- Diagnostic indicators never colour a month, so they are left out.
-- {monitoring_metrics} is replaced by the table name.
SELECT
  measured_month,
  SUM(CASE WHEN status = 'orange' THEN 1 ELSE 0 END) AS orange,
  SUM(CASE WHEN status = 'red' THEN 1 ELSE 0 END)    AS red
FROM {monitoring_metrics}
WHERE level = 'alert'
GROUP BY measured_month
ORDER BY measured_month
