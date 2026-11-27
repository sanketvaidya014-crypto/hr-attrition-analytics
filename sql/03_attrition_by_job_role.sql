-- Job-role analysis: attrition rate, share of all leavers, rank, pay and satisfaction
WITH r AS (
    SELECT JobRole, Department,
           COUNT(*)                          AS headcount,
           SUM(attrition_flag)               AS leavers,
           AVG(attrition_flag)               AS rate,
           AVG(MonthlyIncome)                AS avg_income,
           AVG(JobSatisfaction)              AS avg_job_sat,
           AVG(CASE WHEN OverTime = 'Yes' THEN 1.0 ELSE 0 END) AS overtime_share
    FROM employees GROUP BY JobRole, Department
)
SELECT RANK() OVER (ORDER BY rate DESC)                    AS rnk,
       JobRole, Department, headcount, leavers,
       ROUND(100.0 * rate, 2)                              AS attrition_rate_pct,
       ROUND(100.0 * leavers / SUM(leavers) OVER (), 1)    AS share_of_all_leavers_pct,
       ROUND(avg_income, 0)                                AS avg_monthly_income,
       ROUND(avg_job_sat, 2)                               AS avg_job_satisfaction,
       ROUND(100.0 * overtime_share, 1)                    AS overtime_pct
FROM r
ORDER BY rnk;
