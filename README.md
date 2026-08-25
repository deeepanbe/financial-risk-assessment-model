# Credit Risk Assessment Model

![Python](https://img.shields.io/badge/Python-3.9%2B-blue)
![scikit-learn](https://img.shields.io/badge/scikit--learn-GradientBoosting-orange)

Predicts loan default risk with a Gradient Boosting Classifier, using debt-to-income ratio, credit utilization, and payment history as engineered risk features alongside raw applicant data.

**This is a self-contained demo, not a claim about a real lending portfolio.** It generates 5,000 synthetic loan applications if no `data/loan_applications.csv` is present, with default risk driven by realistic factors (credit score, debt-to-income, utilization, payment history — the same factors real credit scoring uses) rather than an arbitrary label, so it's runnable without a private dataset.

## Run it yourself

```bash
pip install -r requirements.txt
python credit_risk_model.py
```

## What it does

1. Loads (or generates) loan applications with an ~18% default rate
2. Engineers debt-to-income, credit utilization, and payment-history-score features
3. Trains a Gradient Boosting Classifier on a stratified train/test split
4. Reports accuracy, ROC-AUC, full classification report, confusion matrix, and feature importance

## Actual output (reproducible — run it and you'll get this)

**Accuracy: 85.1%, ROC-AUC: 0.867** on a held-out test set (5,000 synthetic applications, 18% default rate).

|  | Precision | Recall | F1 |
|---|---|---|---|
| No Default | 0.89 | 0.94 | 0.91 |
| Default | 0.61 | 0.46 | 0.53 |

**Being upfront about the recall number:** 46% recall on the default class means the model misses roughly half of actual defaulters at this decision threshold — a realistic result for an imbalanced classification problem, not an inflated "90%+ across the board" figure. In a real credit-risk setting the decision threshold would be tuned based on the actual cost of a missed default vs. a rejected good applicant, rather than optimizing for accuracy alone.

Top predictive features (in order): debt-to-income ratio, credit score, credit utilization — consistent with how real credit scoring models are typically weighted.

## Stack

Python, pandas, NumPy, scikit-learn (GradientBoostingClassifier), joblib.

## Author

[Deepanraj Arumugam](https://deeepanbe.github.io) — Data Analyst / BI Developer
