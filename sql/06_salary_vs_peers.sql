-- Pay fairness proxy (the dataset has no "salary satisfaction" column):
-- compa-ratio = monthly income / average income of the same job level. Does being paid below peers raise attrition?
WITH lvl AS (SELECT JobLevel, AVG(MonthlyIncome) AS peer_avg FROM employees GROUP BY JobLevel),
x AS (
    SELECT e.*, e.MonthlyIncome / l.peer_avg AS compa
    FROM employees e JOIN lvl l ON l.JobLevel = e.JobLevel
)
SELECT CASE WHEN compa < 0.85 THEN '1) Below 85% of peers'
            WHEN compa < 0.95 THEN '2) 85-95%'
            WHEN compa <= 1.05 THEN '3) 95-105% (at market)'
            WHEN compa <= 1.15 THEN '4) 105-115%'
            ELSE '5) Above 115%' END                 AS pay_vs_peers,
       COUNT(*)                                      AS headcount,
       SUM(attrition_flag)                           AS leavers,
       ROUND(100.0 * AVG(attrition_flag), 2)         AS attrition_rate_pct,
       ROUND(AVG(PercentSalaryHike), 1)              AS avg_last_hike_pct,
       ROUND(AVG(JobSatisfaction), 2)                AS avg_job_satisfaction
FROM x
GROUP BY 1
ORDER BY 1;
