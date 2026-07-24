"""
Customer Churn Prediction
=========================
Predicts customer attrition using past behavior and transaction data.

Pipeline:
1. Load data (or generate a realistic synthetic dataset if none provided)
2. Clean & feature-engineer
3. Train/compare classification models (Logistic Regression, Random Forest,
   Gradient Boosting)
4. Evaluate with accuracy, precision, recall, F1, ROC-AUC
5. Score every customer with a churn probability -> risk tier
6. Export:
   - outputs/high_risk_customers.csv   (ranked list of at-risk customers)
   - outputs/churn_report.md           (findings + retention strategy)
   - outputs/feature_importance.png
   - outputs/roc_curve.png
   - outputs/confusion_matrix.png

Usage
-----
    python churn_prediction.py                     # uses built-in synthetic data
    python churn_prediction.py --data mydata.csv    # uses your own dataset

If you supply your own CSV, it must contain a binary target column named
'Churn' (Yes/No or 1/0) and customer-level behavior/transaction columns.
The script auto-detects numeric vs categorical columns and handles the rest.

SQL note
--------
See churn_queries.sql for the SQL used to originally assemble this kind of
customer/transaction dataset from relational tables (customers, transactions,
support_tickets) -- useful if you're pulling data from a data warehouse
instead of a flat file.
"""

import argparse
import os
import warnings

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    RocCurveDisplay,
    accuracy_score,
    classification_report,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

warnings.filterwarnings("ignore")
RANDOM_STATE = 42
OUTDIR = "outputs"


# --------------------------------------------------------------------------- #
# 1. DATA
# --------------------------------------------------------------------------- #
def generate_synthetic_data(n_customers: int = 3000) -> pd.DataFrame:
    """Creates a realistic telecom/subscription-style customer dataset with
    an underlying churn-generating process, so the model has real signal
    to learn (not pure noise)."""
    rng = np.random.default_rng(RANDOM_STATE)

    tenure_months = rng.integers(1, 72, n_customers)
    monthly_charges = np.round(rng.normal(70, 30, n_customers).clip(15, 200), 2)
    contract = rng.choice(
        ["Month-to-month", "One year", "Two year"], n_customers, p=[0.55, 0.25, 0.20]
    )
    internet_service = rng.choice(
        ["DSL", "Fiber optic", "No"], n_customers, p=[0.35, 0.45, 0.20]
    )
    payment_method = rng.choice(
        ["Electronic check", "Mailed check", "Bank transfer", "Credit card"],
        n_customers,
    )
    tech_support = rng.choice(["Yes", "No"], n_customers, p=[0.4, 0.6])
    online_security = rng.choice(["Yes", "No"], n_customers, p=[0.4, 0.6])
    paperless_billing = rng.choice(["Yes", "No"], n_customers, p=[0.6, 0.4])
    num_support_tickets = rng.poisson(1.2, n_customers)
    avg_txn_per_month = rng.poisson(4, n_customers)
    days_since_last_txn = rng.integers(0, 120, n_customers)
    total_charges = np.round(monthly_charges * tenure_months * rng.uniform(0.9, 1.05, n_customers), 2)
    num_products = rng.integers(1, 5, n_customers)
    satisfaction_score = rng.integers(1, 11, n_customers)  # 1-10 survey score
    senior_citizen = rng.choice([0, 1], n_customers, p=[0.84, 0.16])
    partner = rng.choice(["Yes", "No"], n_customers)
    dependents = rng.choice(["Yes", "No"], n_customers, p=[0.3, 0.7])

    # --- underlying churn probability (logistic-style latent process) ---
    z = (
        -1.5
        - 0.035 * tenure_months
        + 0.015 * monthly_charges
        + np.where(contract == "Month-to-month", 1.1, 0)
        + np.where(contract == "One year", 0.2, 0)
        + np.where(internet_service == "Fiber optic", 0.5, 0)
        + 0.25 * num_support_tickets
        + 0.02 * days_since_last_txn
        - 0.15 * satisfaction_score
        + np.where(tech_support == "No", 0.4, 0)
        + np.where(online_security == "No", 0.3, 0)
        + np.where(paperless_billing == "Yes", 0.15, 0)
        - 0.1 * num_products
        + rng.normal(0, 0.6, n_customers)  # noise
    )
    churn_prob = 1 / (1 + np.exp(-z))
    churn = rng.binomial(1, churn_prob)

    df = pd.DataFrame(
        {
            "customer_id": [f"CUST-{i:05d}" for i in range(1, n_customers + 1)],
            "tenure_months": tenure_months,
            "monthly_charges": monthly_charges,
            "total_charges": total_charges,
            "contract": contract,
            "internet_service": internet_service,
            "payment_method": payment_method,
            "tech_support": tech_support,
            "online_security": online_security,
            "paperless_billing": paperless_billing,
            "num_support_tickets": num_support_tickets,
            "avg_txn_per_month": avg_txn_per_month,
            "days_since_last_txn": days_since_last_txn,
            "num_products": num_products,
            "satisfaction_score": satisfaction_score,
            "senior_citizen": senior_citizen,
            "partner": partner,
            "dependents": dependents,
            "Churn": np.where(churn == 1, "Yes", "No"),
        }
    )
    return df


def load_data(path: str | None) -> pd.DataFrame:
    if path and os.path.exists(path):
        print(f"Loading dataset from {path} ...")
        df = pd.read_csv(path)
    else:
        print("No dataset provided/found -> generating a synthetic sample "
              "dataset (3,000 customers) so the pipeline can run end-to-end.")
        df = generate_synthetic_data()
    return df


# --------------------------------------------------------------------------- #
# 2. CLEANING / FEATURE PREP
# --------------------------------------------------------------------------- #
def clean_data(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df.columns = [c.strip() for c in df.columns]

    # Standardize target (handles object dtype and pandas' newer 'str' dtype alike)
    if not pd.api.types.is_numeric_dtype(df["Churn"]):
        mapped = df["Churn"].astype(str).str.strip().map(
            {"Yes": 1, "No": 0, "yes": 1, "no": 0, "True": 1, "False": 0,
             "1": 1, "0": 0, "1.0": 1, "0.0": 0}
        )
        df["Churn"] = mapped.fillna(df["Churn"])
    df["Churn"] = pd.to_numeric(df["Churn"], errors="coerce")
    df = df.dropna(subset=["Churn"])
    df["Churn"] = df["Churn"].astype(int)

    # Drop obvious ID columns from features later; coerce numeric-looking strings
    for col in df.columns:
        if col in ("customer_id", "Churn"):
            continue
        if not pd.api.types.is_numeric_dtype(df[col]):
            converted = pd.to_numeric(df[col], errors="coerce")
            if converted.notna().mean() > 0.95:
                df[col] = converted

    # Basic imputation
    for col in df.columns:
        if col in ("customer_id", "Churn"):
            continue
        if pd.api.types.is_numeric_dtype(df[col]):
            df[col] = df[col].fillna(df[col].median())
        else:
            df[col] = df[col].fillna(df[col].mode().iloc[0] if not df[col].mode().empty else "Unknown")

    return df


# --------------------------------------------------------------------------- #
# 3. MODELING
# --------------------------------------------------------------------------- #
def build_pipeline(numeric_cols, categorical_cols, model):
    preprocessor = ColumnTransformer(
        transformers=[
            ("num", StandardScaler(), numeric_cols),
            ("cat", OneHotEncoder(handle_unknown="ignore"), categorical_cols),
        ]
    )
    return Pipeline(steps=[("prep", preprocessor), ("model", model)])


def train_and_select_model(X_train, X_test, y_train, y_test, numeric_cols, categorical_cols):
    candidates = {
        "Logistic Regression": LogisticRegression(max_iter=1000, class_weight="balanced"),
        "Random Forest": RandomForestClassifier(
            n_estimators=300, max_depth=8, random_state=RANDOM_STATE, class_weight="balanced"
        ),
        "Gradient Boosting": GradientBoostingClassifier(random_state=RANDOM_STATE),
    }

    results = {}
    fitted_pipelines = {}
    for name, model in candidates.items():
        pipe = build_pipeline(numeric_cols, categorical_cols, model)
        pipe.fit(X_train, y_train)
        proba = pipe.predict_proba(X_test)[:, 1]
        preds = pipe.predict(X_test)

        results[name] = {
            "accuracy": accuracy_score(y_test, preds),
            "precision": precision_score(y_test, preds, zero_division=0),
            "recall": recall_score(y_test, preds, zero_division=0),
            "f1": f1_score(y_test, preds, zero_division=0),
            "roc_auc": roc_auc_score(y_test, proba),
        }
        fitted_pipelines[name] = pipe
        print(f"\n{name}")
        print("-" * len(name))
        for k, v in results[name].items():
            print(f"  {k:10s}: {v:.3f}")

    best_name = max(results, key=lambda n: results[n]["roc_auc"])
    print(f"\n>> Best model by ROC-AUC: {best_name}")
    return best_name, fitted_pipelines[best_name], results


# --------------------------------------------------------------------------- #
# 4. REPORTING / VISUALS
# --------------------------------------------------------------------------- #
def plot_confusion_matrix(pipe, X_test, y_test, path):
    fig, ax = plt.subplots(figsize=(5, 4))
    ConfusionMatrixDisplay.from_estimator(
        pipe, X_test, y_test, display_labels=["Stayed", "Churned"], cmap="Blues", ax=ax
    )
    plt.title("Confusion Matrix - Best Model")
    plt.tight_layout()
    plt.savefig(path, dpi=150)
    plt.close(fig)


def plot_roc_curve(pipe, X_test, y_test, path):
    fig, ax = plt.subplots(figsize=(5, 4))
    RocCurveDisplay.from_estimator(pipe, X_test, y_test, ax=ax)
    plt.title("ROC Curve - Best Model")
    plt.tight_layout()
    plt.savefig(path, dpi=150)
    plt.close(fig)


def plot_feature_importance(pipe, numeric_cols, categorical_cols, path, top_n=15):
    model = pipe.named_steps["model"]
    prep = pipe.named_steps["prep"]

    try:
        cat_feature_names = list(
            prep.named_transformers_["cat"].get_feature_names_out(categorical_cols)
        )
    except Exception:
        cat_feature_names = []
    all_feature_names = list(numeric_cols) + cat_feature_names

    if hasattr(model, "feature_importances_"):
        importances = model.feature_importances_
    elif hasattr(model, "coef_"):
        importances = np.abs(model.coef_[0])
    else:
        print("Model has no interpretable feature importances; skipping plot.")
        return

    imp_df = pd.DataFrame({"feature": all_feature_names, "importance": importances})
    imp_df = imp_df.sort_values("importance", ascending=False).head(top_n)

    fig, ax = plt.subplots(figsize=(7, 6))
    sns.barplot(data=imp_df, x="importance", y="feature", ax=ax, color="#4C72B0")
    plt.title("Top Feature Importances (Churn Drivers)")
    plt.tight_layout()
    plt.savefig(path, dpi=150)
    plt.close(fig)
    return imp_df


def risk_tier(prob):
    if prob >= 0.70:
        return "High"
    elif prob >= 0.40:
        return "Medium"
    return "Low"


def build_high_risk_report(df_full, X_full, pipe, id_col="customer_id"):
    probs = pipe.predict_proba(X_full)[:, 1]
    out = df_full[[id_col]].copy() if id_col in df_full.columns else pd.DataFrame(index=df_full.index)
    out["churn_probability"] = np.round(probs, 4)
    out["risk_tier"] = out["churn_probability"].apply(risk_tier)

    # attach a few context columns if present, for readability
    for col in ["tenure_months", "monthly_charges", "contract",
                "num_support_tickets", "satisfaction_score"]:
        if col in df_full.columns:
            out[col] = df_full[col].values

    out = out.sort_values("churn_probability", ascending=False)
    return out


def write_markdown_report(results, best_name, imp_df, risk_df, path):
    n_total = len(risk_df)
    n_high = (risk_df["risk_tier"] == "High").sum()
    n_med = (risk_df["risk_tier"] == "Medium").sum()
    pct_high = 100 * n_high / n_total

    top_drivers = ""
    if imp_df is not None:
        top_drivers = "\n".join(
            f"- **{row.feature}** (importance: {row.importance:.3f})"
            for row in imp_df.head(8).itertuples()
        )

    model_table = "| Model | Accuracy | Precision | Recall | F1 | ROC-AUC |\n"
    model_table += "|---|---|---|---|---|---|\n"
    for name, m in results.items():
        marker = " **(selected)**" if name == best_name else ""
        model_table += (
            f"| {name}{marker} | {m['accuracy']:.3f} | {m['precision']:.3f} | "
            f"{m['recall']:.3f} | {m['f1']:.3f} | {m['roc_auc']:.3f} |\n"
        )

    top10 = risk_df.head(10).to_markdown(index=False)

    content = f"""# Customer Churn Prediction — Report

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

{model_table}

**Selected model: {best_name}**

ROC curve and confusion matrix are saved as `roc_curve.png` and
`confusion_matrix.png`.

## 4. What Drives Churn
Based on feature importance from the selected model, the strongest churn
signals are:

{top_drivers}

(See `feature_importance.png` for the full chart.)

## 5. Risk Segmentation
Every customer was scored with a churn probability and assigned a tier:

- **High risk** (probability ≥ 0.70): {n_high} customers ({pct_high:.1f}% of base)
- **Medium risk** (0.40–0.70): {n_med} customers
- **Low risk** (< 0.40): {n_total - n_high - n_med} customers

Top 10 highest-risk customers:

{top10}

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
"""
    with open(path, "w") as f:
        f.write(content)


# --------------------------------------------------------------------------- #
# MAIN
# --------------------------------------------------------------------------- #
def main(data_path: str | None):
    os.makedirs(OUTDIR, exist_ok=True)

    df = load_data(data_path)
    df = clean_data(df)

    id_col = "customer_id" if "customer_id" in df.columns else None
    feature_cols = [c for c in df.columns if c not in ("Churn", id_col)]
    X = df[feature_cols]
    y = df["Churn"]

    numeric_cols = X.select_dtypes(include=["int64", "float64"]).columns.tolist()
    categorical_cols = X.select_dtypes(include=["object"]).columns.tolist()

    print(f"\nDataset: {len(df)} customers | Churn rate: {y.mean()*100:.1f}%")
    print(f"Numeric features ({len(numeric_cols)}): {numeric_cols}")
    print(f"Categorical features ({len(categorical_cols)}): {categorical_cols}")

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=RANDOM_STATE, stratify=y
    )

    best_name, best_pipe, results = train_and_select_model(
        X_train, X_test, y_train, y_test, numeric_cols, categorical_cols
    )

    print("\nClassification report (best model, test set):")
    print(classification_report(y_test, best_pipe.predict(X_test), target_names=["Stayed", "Churned"]))

    plot_confusion_matrix(best_pipe, X_test, y_test, f"{OUTDIR}/confusion_matrix.png")
    plot_roc_curve(best_pipe, X_test, y_test, f"{OUTDIR}/roc_curve.png")
    imp_df = plot_feature_importance(best_pipe, numeric_cols, categorical_cols, f"{OUTDIR}/feature_importance.png")

    # Score the FULL customer base (not just test split) for the business report
    risk_df = build_high_risk_report(df, X, best_pipe, id_col=id_col or "customer_id")
    risk_df.to_csv(f"{OUTDIR}/high_risk_customers.csv", index=False)

    write_markdown_report(results, best_name, imp_df, risk_df, f"{OUTDIR}/churn_report.md")

    print(f"\nDone. Outputs written to ./{OUTDIR}/:")
    for f in sorted(os.listdir(OUTDIR)):
        print(f"  - {f}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Customer Churn Prediction")
    parser.add_argument("--data", type=str, default=None,
                         help="Path to a customer CSV with a 'Churn' column. "
                              "If omitted, a synthetic sample dataset is generated.")
    args = parser.parse_args()
    main(args.data)
