-- Rule-based risk segments (first matching rule wins). `lift` = segment attrition / company attrition.
WITH overall AS (SELECT AVG(attrition_flag) AS rate FROM employees),
seg AS (
    SELECT *,
           CASE WHEN JobLevel = 1 AND OverTime = 'Yes'                        THEN '1) Junior (L1) + overtime'
                WHEN OverTime = 'Yes' AND StockOptionLevel = 0                THEN '2) Overtime, no stock options (L2+)'
                WHEN JobLevel = 1                                             THEN '3) Junior (L1), no overtime'
                WHEN YearsSinceLastPromotion >= 4 AND JobSatisfaction <= 2    THEN '4) Stalled + low satisfaction'
                ELSE                                                               '5) All other employees' END AS segment
    FROM employees
)
SELECT s.segment,
       COUNT(*)                                          AS headcount,
       SUM(s.attrition_flag)                             AS leavers,
       ROUND(100.0 * AVG(s.attrition_flag), 2)           AS attrition_rate_pct,
       ROUND(AVG(s.attrition_flag) / o.rate, 2)          AS lift,
       ROUND(100.0 * SUM(s.attrition_flag) / SUM(SUM(s.attrition_flag)) OVER (), 1) AS share_of_all_leavers_pct,
       ROUND(AVG(s.MonthlyIncome), 0)                    AS avg_monthly_income
FROM seg s CROSS JOIN overall o
GROUP BY s.segment
ORDER BY attrition_rate_pct DESC;
