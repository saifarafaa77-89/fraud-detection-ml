SELECT DATE(event_time) AS event_day, COUNT(*) AS transactions, SUM(review_flag) AS reviews,
       SUM(is_fraud * review_flag) AS fraud_detected,
       ROUND(SUM(CASE WHEN is_fraud=1 AND review_flag=0 THEN amount_usd ELSE 0 END),2) AS missed_fraud_amount_usd
FROM test_scores GROUP BY DATE(event_time) ORDER BY event_day;
