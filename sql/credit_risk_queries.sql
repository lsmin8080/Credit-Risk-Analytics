-- ============================================================
-- CREDIT RISK ANALYTICS
-- SQL REPORTING QUERIES
-- ============================================================


-- 1. Portfolio Overview

SELECT
    COUNT(*) AS total_customers,
    ROUND(AVG("TARGET") * 100, 2) AS default_rate_pct,
    ROUND(AVG("PREDICTED_PD") * 100, 2) AS average_model_score_pct,
    ROUND(AVG("AMT_CREDIT"), 2) AS average_credit_amount
FROM credit_risk_scored;


-- 2. Risk Segment Summary

SELECT
    "RISK_SEGMENT",
    COUNT(*) AS customers,
    ROUND(AVG("PREDICTED_PD") * 100, 2) AS average_model_score_pct,
    ROUND(AVG("TARGET") * 100, 2) AS actual_default_rate_pct,
    ROUND(AVG("AMT_CREDIT"), 2) AS average_credit_amount
FROM credit_risk_scored
GROUP BY "RISK_SEGMENT"
ORDER BY average_model_score_pct DESC;


-- 3. Default Risk by Age Group

SELECT
    "AGE_GROUP",
    COUNT(*) AS customers,
    ROUND(AVG("TARGET") * 100, 2) AS default_rate_pct
FROM credit_risk_scored
GROUP BY "AGE_GROUP"
ORDER BY default_rate_pct DESC;


-- 4. Default Risk by Education

SELECT
    "NAME_EDUCATION_TYPE",
    COUNT(*) AS customers,
    ROUND(AVG("TARGET") * 100, 2) AS default_rate_pct
FROM credit_risk_scored
GROUP BY "NAME_EDUCATION_TYPE"
ORDER BY default_rate_pct DESC;


-- 5. Credit Exposure by Risk Segment

SELECT
    "RISK_SEGMENT",
    COUNT(*) AS customers,
    ROUND(SUM("AMT_CREDIT"), 2) AS total_credit_exposure,
    ROUND(AVG("AMT_CREDIT"), 2) AS average_credit_exposure,
    ROUND(AVG("TARGET") * 100, 2) AS actual_default_rate_pct
FROM credit_risk_scored
GROUP BY "RISK_SEGMENT"
ORDER BY total_credit_exposure DESC;


-- 6. Highest-Risk Customers

SELECT
    "SK_ID_CURR",
    "PREDICTED_PD",
    "RISK_SEGMENT",
    "AMT_CREDIT",
    "AMT_INCOME_TOTAL",
    "AGE_YEARS"
FROM credit_risk_scored
ORDER BY "PREDICTED_PD" DESC
LIMIT 20;