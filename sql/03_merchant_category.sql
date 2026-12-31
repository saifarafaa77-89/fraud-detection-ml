SELECT merchant_category, COUNT(*) AS transactions, SUM(is_fraud) AS fraud_labels,
       ROUND(100.0 * AVG(is_fraud),2) AS fraud_rate_pct,
       ROUND(100.0 * AVG(review_flag),2) AS review_rate_pct
FROM test_scores GROUP BY merchant_category ORDER BY fraud_rate_pct DESC;
