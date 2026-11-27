-- Promotion gap: years since last promotion, and "stalled" employees (no promotion since joining)
WITH x AS (
    SELECT *,
           CASE WHEN YearsSinceLastPromotion = 0 THEN '1) Promoted this year'
                WHEN YearsSinceLastPromotion <= 2 THEN '2) 1-2 yrs ago'
                WHEN YearsSinceLastPromotion <= 5 THEN '3) 3-5 yrs ago'
                ELSE '4) 6+ yrs ago' END AS promo_band,
           CASE WHEN YearsAtCompany >= 3 AND YearsSinceLastPromotion = YearsAtCompany THEN 1 ELSE 0 END AS never_promoted
    FROM employees
)
SELECT promo_band,
       COUNT(*)                                  AS headcount,
       ROUND(100.0 * AVG(attrition_flag), 2)     AS attrition_rate_pct,
       ROUND(AVG(MonthlyIncome), 0)              AS avg_monthly_income,
       ROUND(AVG(YearsAtCompany), 1)             AS avg_tenure_years,
       SUM(never_promoted)                       AS never_promoted_3plus_yrs,
       ROUND(100.0 * AVG(CASE WHEN never_promoted = 1 THEN attrition_flag END), 2) AS attrition_if_never_promoted_pct
FROM x
GROUP BY promo_band
ORDER BY promo_band;
