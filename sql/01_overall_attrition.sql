-- Headline attrition KPIs, with leavers vs stayers side by side
SELECT COUNT(*)                                        AS headcount,
       SUM(attrition_flag)                             AS leavers,
       ROUND(100.0 * AVG(attrition_flag), 2)           AS attrition_rate_pct,
       ROUND(AVG(CASE WHEN attrition_flag = 1 THEN MonthlyIncome END), 0) AS avg_income_leavers,
       ROUND(AVG(CASE WHEN attrition_flag = 0 THEN MonthlyIncome END), 0) AS avg_income_stayers,
       ROUND(AVG(CASE WHEN attrition_flag = 1 THEN YearsAtCompany END), 2) AS avg_tenure_leavers,
       ROUND(AVG(CASE WHEN attrition_flag = 0 THEN YearsAtCompany END), 2) AS avg_tenure_stayers
FROM employees;
