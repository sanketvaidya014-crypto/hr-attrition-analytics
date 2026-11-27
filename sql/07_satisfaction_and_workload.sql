-- Satisfaction and workload drivers (long format)
WITH d AS (
    SELECT 'JobSatisfaction' AS dimension, CAST(JobSatisfaction AS TEXT) AS value, attrition_flag FROM employees
    UNION ALL SELECT 'EnvironmentSatisfaction', CAST(EnvironmentSatisfaction AS TEXT), attrition_flag FROM employees
    UNION ALL SELECT 'WorkLifeBalance', CAST(WorkLifeBalance AS TEXT), attrition_flag FROM employees
    UNION ALL SELECT 'OverTime', OverTime, attrition_flag FROM employees
    UNION ALL SELECT 'BusinessTravel', BusinessTravel, attrition_flag FROM employees
    UNION ALL SELECT 'StockOptionLevel', CAST(StockOptionLevel AS TEXT), attrition_flag FROM employees
)
SELECT dimension, value,
       COUNT(*)                              AS headcount,
       ROUND(100.0 * AVG(attrition_flag), 2) AS attrition_rate_pct
FROM d
GROUP BY dimension, value
ORDER BY dimension, value;
