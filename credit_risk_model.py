#!/usr/bin/env python3
"""
credit_risk_model.py
Credit Risk Assessment and Default Prediction
Author: Deepanraj A - Data Analyst
"""

import numpy as np
import pandas as pd
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, roc_auc_score, classification_report, confusion_matrix
import joblib
import warnings
warnings.filterwarnings('ignore')


def load_loan_data(file_path='data/loan_applications.csv'):
    """
    Load loan application data.
    Expected columns: age, annual_income, credit_score, total_debt,
                       credit_used, credit_limit, on_time_payments,
                       total_payments, employment_length, default
    """
    try:
        df = pd.read_csv(file_path)
        print(f"Loan data loaded: {df.shape[0]} applications")
        return df
    except FileNotFoundError:
        print(f"File {file_path} not found. Generating sample data...")
        np.random.seed(42)
        n = 5000

        age = np.random.randint(21, 70, n)
        annual_income = np.random.lognormal(mean=10.8, sigma=0.4, size=n)  # ~ $30k-$150k range
        credit_score = np.clip(np.random.normal(680, 80, n), 300, 850)
        employment_length = np.random.randint(0, 30, n)
        total_debt = annual_income * np.random.uniform(0.05, 0.6, n)
        credit_limit = annual_income * np.random.uniform(0.1, 0.4, n)
        credit_used = credit_limit * np.random.uniform(0.05, 0.95, n)
        total_payments = np.random.randint(6, 60, n)
        on_time_ratio = np.clip(np.random.beta(a=8, b=1.5, size=n), 0, 1)
        on_time_payments = (total_payments * on_time_ratio).astype(int)

        df = pd.DataFrame({
            'age': age,
            'annual_income': annual_income,
            'credit_score': credit_score,
            'total_debt': total_debt,
            'credit_limit': credit_limit,
            'credit_used': credit_used,
            'total_payments': total_payments,
            'on_time_payments': on_time_payments,
            'employment_length': employment_length,
        })

        # Default probability driven by realistic risk factors, not an
        # arbitrary label - low credit score, high utilization, high DTI,
        # and a poor payment history all genuinely increase default risk.
        dti = df['total_debt'] / df['annual_income']
        utilization = df['credit_used'] / df['credit_limit']
        payment_score = df['on_time_payments'] / df['total_payments']

        risk_score = (
            0.35 * (1 - (df['credit_score'] - 300) / 550) +
            0.25 * np.clip(dti / 0.6, 0, 1) +
            0.20 * utilization +
            0.20 * (1 - payment_score)
        )
        default_prob = np.clip(risk_score + np.random.normal(0, 0.08, n), 0, 1)
        df['default'] = (default_prob > np.quantile(default_prob, 0.82)).astype(int)  # ~18% default rate

        return df


def calculate_credit_features(df):
    df = df.copy()
    df['debt_to_income'] = df['total_debt'] / df['annual_income']
    df['credit_utilization'] = df['credit_used'] / df['credit_limit']
    df['payment_history_score'] = (df['on_time_payments'] / df['total_payments']) * 100
    return df


def train_risk_model(X_train, y_train):
    model = GradientBoostingClassifier(n_estimators=150, max_depth=4, learning_rate=0.1, random_state=42)
    model.fit(X_train, y_train)
    return model


def main():
    print("Credit Risk Assessment Model")
    print("=" * 60)

    df = load_loan_data()
    df = calculate_credit_features(df)

    features = ['age', 'annual_income', 'credit_score', 'debt_to_income',
                'credit_utilization', 'payment_history_score', 'employment_length']
    X = df[features]
    y = df['default']

    print(f"\nDataset: {len(df)} applications, {y.mean()*100:.1f}% default rate")

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    model = train_risk_model(X_train, y_train)

    y_pred = model.predict(X_test)
    y_proba = model.predict_proba(X_test)[:, 1]

    accuracy = accuracy_score(y_test, y_pred)
    roc_auc = roc_auc_score(y_test, y_proba)

    print("\n=== Model Performance (held-out test set) ===")
    print(f"Accuracy: {accuracy:.4f}")
    print(f"ROC-AUC: {roc_auc:.4f}")
    print("\nClassification report:")
    print(classification_report(y_test, y_pred, target_names=['No Default', 'Default']))

    cm = confusion_matrix(y_test, y_pred)
    print("Confusion matrix ([[TN, FP], [FN, TP]]):")
    print(cm)

    feature_importance = pd.DataFrame({
        'feature': features,
        'importance': model.feature_importances_
    }).sort_values('importance', ascending=False)
    print("\n=== Feature Importance ===")
    print(feature_importance.to_string(index=False))

    joblib.dump(model, 'credit_risk_model.pkl')
    print("\nModel saved to credit_risk_model.pkl")

    print("\n" + "=" * 60)
    print(f"Default prediction accuracy: {accuracy:.1%} | ROC-AUC: {roc_auc:.3f}")


if __name__ == '__main__':
    main()
