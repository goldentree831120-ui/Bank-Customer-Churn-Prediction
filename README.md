# Bank Customer Churn Prediction

A machine learning project predicting which bank customers are likely to close their account, comparing three models and uncovering a key non-linear feature relationship that simple correlation analysis misses.

## Overview

This project predicts customer churn (`Exited`/`churn` = 1) for 10,000 bank customers using demographic and account data, comparing Logistic Regression, Random Forest, and XGBoost. A central finding is that the single most important feature for prediction — number of products held — has almost no *linear* correlation with churn, but a very strong *non-linear* one, which only the tree-based models could exploit.

## Dataset

**Source:** [Churn Modelling dataset](https://www.kaggle.com/datasets/shubh0799/churn-modelling) (Kaggle)

10,000 bank customers across France, Germany, and Spain, with demographic, account, and engagement features, and a binary churn label. Churn rate: 20.4%.

## Methodology

1. **EDA** — visualised churn patterns across country, age, balance, number of products, and active membership
2. **Key discovery** — churn rate by number of products held showed a dramatic, non-linear pattern: 25% (1 product) → 8% (2 products) → 83% (3 products) → 100% (4 products) — yet its linear correlation with churn was only 0.048, the second-lowest of all features
3. **Preprocessing** — dropped the customer ID column, binary-encoded gender, one-hot encoded country (France as baseline)
4. **Modelling** — trained Logistic Regression (`class_weight='balanced'`), Random Forest (`class_weight='balanced'`), and XGBoost (`scale_pos_weight`), all evaluated by AUC-ROC rather than raw accuracy given the 80/20 class split
5. **Feature importance** — confirmed via XGBoost's importance ranking that `products_number` was in fact the single most predictive feature (importance 0.249), validating the non-linear pattern spotted in EDA despite its weak linear correlation

## Key results

| Model | AUC |
|---|---|
| Logistic Regression | 0.777 |
| Random Forest | 0.855 |
| **XGBoost** | **0.871** |

**XGBoost confusion matrix (test set, n=2,000):**

| | Predicted: Stayed | Predicted: Churned |
|---|---|---|
| **Actual: Stayed** | 1,293 | 300 |
| **Actual: Churned** | 101 | 306 |

- Recall on churners: **75.2%** (306/407) — catches 3 in 4 customers who actually churn
- Precision on churners: **50.5%** — half of flagged "at-risk" customers genuinely churn

**Top features (XGBoost importance):** `products_number` (0.249), `age` (0.200), `active_member` (0.178), `country_Germany` (0.113)

**Key insight:** `products_number` ranked #1 in feature importance despite a near-bottom linear correlation (0.048) with churn. The relationship is sharply non-linear — churn risk is lowest at 2 products and rises dramatically at 3–4 — which linear correlation cannot detect but tree-based models (Random Forest, XGBoost) exploit naturally. This is why XGBoost and Random Forest substantially outperformed Logistic Regression (AUC 0.871/0.855 vs 0.777).

**Business takeaway:** For retention strategy, a 75% recall rate on churners is operationally strong — assuming the cost of a retention offer to a loyal customer is low relative to the cost of losing an actual churner, this model is well-suited to driving a proactive retention campaign, particularly targeting customers holding 3+ products and customers in Germany.

## Tech stack

- Python 3
- `pandas`, `numpy` — data manipulation
- `scikit-learn` — Logistic Regression, Random Forest, preprocessing, evaluation metrics
- `xgboost` — gradient boosting model
- `matplotlib`, `seaborn` — EDA and results visualisation

## Repository contents

| File | Description |
|---|---|
| `churn_prediction.ipynb` | Full notebook — EDA, preprocessing, modelling, evaluation, feature importance |
| `churn_eda_dashboard.png` | 6-panel EDA — churn distribution, country/age/balance/product/activity patterns |
| `churn_roc_comparison.png` | ROC curves for all 3 models |
| `churn_confusion_matrix.png` | XGBoost confusion matrix |
| `churn_feature_importance.png` | Feature importance ranking from XGBoost |

## How to run

```bash
pip install pandas numpy scikit-learn xgboost matplotlib seaborn
jupyter notebook churn_prediction.ipynb
```

Download the dataset from the Kaggle link above and place the CSV in the same folder as the notebook before running. Run all cells in order.

## Notes & limitations

- The dataset's `products_number` = 4 segment has very few customers (a small sample driving the 100% churn figure), so that exact rate should be treated as indicative rather than statistically robust on its own — still, the broader 1→2→3 product pattern is well-supported by larger sample sizes
- Threshold tuning (moving beyond the default 0.5 cutoff) could shift the precision-recall balance to suit a specific retention budget
- This is an educational/portfolio exercise demonstrating methodology, not a deployed retention system
