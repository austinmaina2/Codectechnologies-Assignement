-- ============================================================================
-- Customer Churn Prediction — Supporting SQL
-- Use these queries against a typical warehouse schema:
--   customers(customer_id, signup_date, contract, payment_method, ...)
--   transactions(txn_id, customer_id, txn_date, amount, product_id)
--   support_tickets(ticket_id, customer_id, opened_date, closed_date, status)
--   churn_events(customer_id, churn_date)   -- NULL/absent if customer is active
-- ============================================================================

-- 1. Build the customer-level feature table used as model input
-- ----------------------------------------------------------------------------
WITH txn_agg AS (
    SELECT
        customer_id,
        COUNT(*)                                   AS total_transactions,
        SUM(amount)                                AS total_charges,
        AVG(amount)                                AS avg_txn_value,
        COUNT(*) FILTER (
            WHERE txn_date >= CURRENT_DATE - INTERVAL '30 days'
        )                                           AS txns_last_30d,
        MAX(txn_date)                              AS last_txn_date,
        DATE_PART('day', CURRENT_DATE - MAX(txn_date)) AS days_since_last_txn
    FROM transactions
    GROUP BY customer_id
),
ticket_agg AS (
    SELECT
        customer_id,
        COUNT(*)                                        AS num_support_tickets,
        COUNT(*) FILTER (WHERE status = 'open')          AS open_tickets,
        AVG(EXTRACT(EPOCH FROM (closed_date - opened_date)) / 86400.0)
                                                          AS avg_resolution_days
    FROM support_tickets
    GROUP BY customer_id
)
SELECT
    c.customer_id,
    DATE_PART('month', AGE(CURRENT_DATE, c.signup_date))     AS tenure_months,
    c.contract,
    c.payment_method,
    COALESCE(t.total_transactions, 0)                        AS total_transactions,
    COALESCE(t.total_charges, 0)                              AS total_charges,
    COALESCE(t.avg_txn_value, 0)                              AS avg_txn_value,
    COALESCE(t.txns_last_30d, 0)                              AS txns_last_30d,
    COALESCE(t.days_since_last_txn, 999)                      AS days_since_last_txn,
    COALESCE(k.num_support_tickets, 0)                        AS num_support_tickets,
    COALESCE(k.open_tickets, 0)                               AS open_tickets,
    COALESCE(k.avg_resolution_days, 0)                        AS avg_resolution_days,
    CASE WHEN ch.customer_id IS NOT NULL THEN 1 ELSE 0 END    AS churn
FROM customers c
LEFT JOIN txn_agg t     ON t.customer_id = c.customer_id
LEFT JOIN ticket_agg k  ON k.customer_id = c.customer_id
LEFT JOIN churn_events ch ON ch.customer_id = c.customer_id;


-- 2. Quick monitoring query: customers going quiet (no txn in 60+ days)
-- ----------------------------------------------------------------------------
SELECT customer_id, MAX(txn_date) AS last_txn_date,
       CURRENT_DATE - MAX(txn_date) AS days_inactive
FROM transactions
GROUP BY customer_id
HAVING CURRENT_DATE - MAX(txn_date) > 60
ORDER BY days_inactive DESC;


-- 3. Monthly churn rate trend (for dashboards / sanity-checking the model)
-- ----------------------------------------------------------------------------
SELECT
    DATE_TRUNC('month', churn_date) AS churn_month,
    COUNT(*)                        AS customers_churned
FROM churn_events
GROUP BY 1
ORDER BY 1;
