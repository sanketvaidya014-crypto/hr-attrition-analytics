-- Department scorecard: attrition, pay, tenure, promotion gap, overtime
WITH overall AS (SELECT 100.0 * AVG(attrition_flag) AS rate FROM employees)
SELECT e.Department,
       COUNT(*)                                          AS headcount,
       SUM(e.attrition_flag)                             AS leavers,
       ROUND(100.0 * AVG(e.attrition_flag), 2)           AS attrition_rate_pct,
       ROUND(100.0 * AVG(e.attrition_flag) - o.rate, 2)  AS vs_overall_pp,
       ROUND(AVG(e.MonthlyIncome), 0)                    AS avg_monthly_income,
       ROUND(AVG(e.YearsAtCompany), 2)                   AS avg_tenure_years,
       ROUND(AVG(e.YearsSinceLastPromotion), 2)          AS avg_years_since_promotion,
       ROUND(100.0 * AVG(CASE WHEN e.OverTime = 'Yes' THEN 1.0 ELSE 0 END), 1) AS overtime_pct,
       ROUND(AVG(e.JobSatisfaction), 2)                  AS avg_job_satisfaction
FROM employees e CROSS JOIN overall o
GROUP BY e.Department
ORDER BY attrition_rate_pct DESC;
