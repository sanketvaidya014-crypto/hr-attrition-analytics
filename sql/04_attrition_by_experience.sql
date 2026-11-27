-- Attrition by experience level (long format): tenure at the company and total career experience
WITH bands AS (
    SELECT 'Years at company' AS dimension,
           CASE WHEN YearsAtCompany <= 1 THEN '1) 0-1 yrs' WHEN YearsAtCompany <= 4 THEN '2) 2-4 yrs'
                WHEN YearsAtCompany <= 9 THEN '3) 5-9 yrs' ELSE '4) 10+ yrs' END AS band,
           attrition_flag, MonthlyIncome FROM employees
    UNION ALL
    SELECT 'Total working years',
           CASE WHEN TotalWorkingYears <= 2 THEN '1) 0-2 yrs' WHEN TotalWorkingYears <= 7 THEN '2) 3-7 yrs'
                WHEN TotalWorkingYears <= 15 THEN '3) 8-15 yrs' ELSE '4) 16+ yrs' END,
           attrition_flag, MonthlyIncome FROM employees
    UNION ALL
    SELECT 'Job level', 'Level ' || JobLevel, attrition_flag, MonthlyIncome FROM employees
)
SELECT dimension, band,
       COUNT(*)                              AS headcount,
       SUM(attrition_flag)                   AS leavers,
       ROUND(100.0 * AVG(attrition_flag), 2) AS attrition_rate_pct,
       ROUND(AVG(MonthlyIncome), 0)          AS avg_monthly_income
FROM bands
GROUP BY dimension, band
ORDER BY dimension, band;
