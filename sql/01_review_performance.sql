SELECT channel, COUNT(*) AS transactions, SUM(is_fraud) AS fraud_labels,
       SUM(review_flag) AS reviews, SUM(is_fraud * review_flag) AS fraud_detected,
       ROUND(100.0 * SUM(is_fraud * review_flag) / NULLIF(SUM(is_fraud),0),2) AS recall_pct
FROM test_scores GROUP BY channel ORDER BY transactions DESC;
