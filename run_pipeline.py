"""
End-to-End Execution Script
Runs full credit risk default prediction pipeline and saves processed data, charts, and metrics.
"""

import os
import sys
import pandas as pd
import numpy as np

from src.data_processing import load_raw_data, clean_raw_data, engineer_features, prepare_ml_datasets
from src.modeling import train_logistic_regression, train_xgboost, evaluate_thresholds, simulate_credit_policy
from src.visualization import plot_eda_charts, plot_model_comparison, plot_shap_summary, plot_business_policy_tradeoff

def main():
    print("=" * 70)
    print(" CREDIT RISK & LOAN DEFAULT PREDICTION PIPELINE")
    print(" Target Audience: Indian Banking Risk Analytics Recruiters")
    print("=" * 70)
    
    # Step 1: Data Acquisition
    raw_df = load_raw_data("data/application_train.csv")
    
    # Step 2: Data Cleaning
    print("\n[STEP 1/6] Cleaning Raw Data & Handling Missingness/Anomalies...")
    cleaned_df = clean_raw_data(raw_df)
    
    # Step 3: Feature Engineering
    print("\n[STEP 2/6] Engineering Credit Ratios & Aggregate Score Features...")
    feat_df = engineer_features(cleaned_df)
    feat_df.to_csv("data/application_cleaned.csv", index=False)
    print(f"Saved processed dataset to 'data/application_cleaned.csv' ({feat_df.shape[1]} features).")
    
    # Step 4: Exploratory Data Analysis & Charts
    print("\n[STEP 3/6] Generating & Saving EDA Segment Charts...")
    plot_eda_charts(feat_df, output_dir="images")
    
    # Step 5: Machine Learning Dataset Preparation
    print("\n[STEP 4/6] Preparing Train/Test Split with Stratification...")
    X_train, X_test, y_train, y_test = prepare_ml_datasets(feat_df, target_col='TARGET', test_size=0.2, random_state=42)
    
    # Get test set original data for financial simulation
    test_indices = X_test.index
    df_test_orig = feat_df.loc[test_indices]
    
    # Step 6: Model Training
    print("\n[STEP 5/6] Training Baseline Logistic Regression & XGBoost Classifier...")
    print("  -> Logistic Regression with class_weight='balanced'...")
    lr_model = train_logistic_regression(X_train, y_train)
    
    print("  -> XGBoost Classifier with scale_pos_weight tuning...")
    xgb_model = train_xgboost(X_train, y_train)
    
    # Model Comparison Visualizations
    plot_model_comparison(lr_model, xgb_model, X_test, y_test, output_path="images/model_roc_pr_curves.png")
    
    # SHAP Tree Explainer
    print("  -> Computing SHAP values for XGBoost Model...")
    plot_shap_summary(xgb_model, X_test, output_path="images/shap_summary.png")
    
    # Step 7: Threshold Evaluation & Business Policy Simulation
    print("\n[STEP 6/6] Executing Business Translation & Credit Cutoff Simulation (LGD=60%)...")
    policy_df, tradeoff_statements = simulate_credit_policy(xgb_model, X_test, y_test, df_test_orig, lgd=0.60)
    plot_business_policy_tradeoff(policy_df, output_path="images/business_policy_tradeoff.png")
    
    print("\n" + "=" * 70)
    print(" BUSINESS TRANSLATION: CREDIT POLICY CUTOFF SIMULATION TABLE")
    print("=" * 70)
    print(policy_df[['Cutoff_Threshold', 'Approval_Rate_%', 'Bad_Rate_%', 'Good_Applicants_Forgone_%', 'Loss_Avoided_%']].to_string(index=False))
    
    print("\n" + "=" * 70)
    print(" KEY CREDIT POLICY TRADEOFF STATEMENTS")
    print("=" * 70)
    for st in tradeoff_statements[:4]:
        print(f" • {st}")
        
    print("\n[COMPLETE] Full pipeline executed successfully! All assets saved to data/ and images/.")

if __name__ == '__main__':
    main()
