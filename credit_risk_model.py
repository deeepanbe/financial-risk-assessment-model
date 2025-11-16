#!/usr/bin/env python3
"""
credit_risk_model.py
Credit Risk Assessment and Default Prediction
Author: Deepanraj A
"""

import pandas as pd
import numpy as np
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, roc_auc_score
import joblib

def calculate_credit_score(df):
    df['debt_to_income'] = df['total_debt'] / df['annual_income']
    df['credit_utilization'] = df['credit_used'] / df['credit_limit']
    df['payment_history_score'] = (df['on_time_payments'] / df['total_payments']) * 100
    return df

def train_risk_model(X_train, y_train):
    model = GradientBoostingClassifier(n_estimators=100, random_state=42)
    model.fit(X_train, y_train)
    return model

def main():
    df = pd.read_csv('data/loan_applications.csv')
    df = calculate_credit_score(df)
    
    features = ['age', 'annual_income', 'credit_score', 'debt_to_income', 'credit_utilization', 'employment_length']
    X = df[features]
    y = df['default']  # 1 = default, 0 = no default
    
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    
    model = train_risk_model(X_train, y_train)
    
    y_pred = model.predict(X_test)
    accuracy = accuracy_score(y_test, y_pred)
    roc_auc = roc_auc_score(y_test, model.predict_proba(X_test)[:, 1])
    
    print(f"Default Prediction Accuracy: {accuracy:.4f}")
    print(f"ROC-AUC Score: {roc_auc:.4f}")
    
    joblib.dump(model, 'models/credit_risk_model.pkl')
    print("Model saved")

if __name__ == '__main__':
    main()
