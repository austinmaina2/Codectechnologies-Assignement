# Customer Churn Prediction — Report

## 1. Objective
Predict which customers are likely to churn using historical behavior and
transaction data, so the business can prioritize retention efforts.

## 2. Approach
- Cleaned and feature-engineered customer-level data (tenure, spend, contract
  type, service usage, support interactions, engagement recency).
- Trained and compared three classifiers: Logistic Regression, Random Forest,
  and Gradient Boosting, using an 80/20 train/test split.
- Selected the model with the highest ROC-AUC on held-out data.

## 3. Model Performance

| Model | Accuracy | Precision | Recall | F1 | ROC-AUC |
|---|---|---|---|---|---|
| Logistic Regression **(selected)** | 0.710 | 0.728 | 0.723 | 0.726 | 0.774 |
| Random Forest | 0.688 | 0.693 | 0.739 | 0.715 | 0.754 |
| Gradient Boosting | 0.697 | 0.698 | 0.755 | 0.725 | 0.760 |


**Selected model: Logistic Regression**

ROC curve and confusion matrix are saved as `roc_curve.png` and
`confusion_matrix.png`.

## 4. What Drives Churn
Based on feature importance from the selected model, the strongest churn
signals are:

- **tenure_months** (importance: 0.817)
- **days_since_last_txn** (importance: 0.652)
- **contract_Month-to-month** (importance: 0.552)
- **contract_Two year** (importance: 0.446)
- **satisfaction_score** (importance: 0.382)
- **monthly_charges** (importance: 0.295)
- **payment_method_Electronic check** (importance: 0.235)
- **online_security_Yes** (importance: 0.203)

(See `feature_importance.png` for the full chart.)

## 5. Risk Segmentation
Every customer was scored with a churn probability and assigned a tier:

- **High risk** (probability ≥ 0.70): 846 customers (28.2% of base)
- **Medium risk** (0.40–0.70): 1059 customers
- **Low risk** (< 0.40): 1095 customers

Top 10 highest-risk customers:

| customer_id   |   churn_probability | risk_tier   |   tenure_months |   monthly_charges | contract       |   num_support_tickets |   satisfaction_score |
|:--------------|--------------------:|:------------|----------------:|------------------:|:---------------|----------------------:|---------------------:|
| CUST-01175    |              0.9784 | High        |               1 |            104.21 | Month-to-month |                     3 |                    1 |
| CUST-02095    |              0.977  | High        |              12 |             97.81 | Month-to-month |                     1 |                    1 |
| CUST-01055    |              0.9736 | High        |               6 |             73.71 | Month-to-month |                     1 |                    1 |
| CUST-02364    |              0.9665 | High        |               9 |             63.68 | Month-to-month |                     4 |                    1 |
| CUST-01316    |              0.9643 | High        |              22 |            149.04 | Month-to-month |                     1 |                    5 |
| CUST-02909    |              0.9624 | High        |              10 |             65.88 | Month-to-month |                     0 |                    1 |
| CUST-00157    |              0.9609 | High        |               9 |            157.43 | Month-to-month |                     1 |                    4 |
| CUST-00139    |              0.9606 | High        |              25 |            117.33 | Month-to-month |                     1 |                    1 |
| CUST-00327    |              0.9577 | High        |              17 |            103.28 | Month-to-month |                     3 |                    2 |
| CUST-02442    |              0.9571 | High        |               1 |             89.88 | Two year       |                     3 |                    3 |

Full ranked list: `high_risk_customers.csv`

## 6. Recommended Retention Strategies

**For High-risk customers (act within days):**
1. Proactive outreach from a retention specialist / account manager before contract renewal.
2. Personalized discount or loyalty offer, especially for month-to-month customers — converting them to annual contracts materially lowers churn risk.
3. Fast-track any open support tickets; unresolved tickets are a strong churn driver.
4. Offer free trial of value-add services (tech support, security bundle) shown to correlate with retention.

**For Medium-risk customers (nurture over weeks):**
1. Satisfaction check-in survey / NPS outreach.
2. Usage-based nudges (e.g., tips to get more value from underused products).
3. Loyalty program enrollment or milestone rewards (e.g., at 12/24 months tenure).

**For Low-risk customers:**
1. Standard engagement cadence; no urgent action needed.
2. Use as advocacy/referral targets (they're the most stable segment).

**Process recommendations:**
- Re-score the customer base monthly (or after each billing cycle) as new
  transaction data arrives.
- Track intervention outcomes (did the offer reduce churn?) to continuously
  improve the model and the playbook.
- Feed the `high_risk_customers.csv` output directly into the CRM /
  retention team's task queue, sorted by `churn_probability`.

---
*Generated automatically by `churn_prediction.py`.*
