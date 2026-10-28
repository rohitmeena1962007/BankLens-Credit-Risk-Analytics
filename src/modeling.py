"""
Machine Learning Modeling & Business Credit Policy Simulation Module
Credit Risk & Loan Default Prediction Project (Indian Banking Target)
"""

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.metrics import roc_auc_score, precision_recall_curve, auc, confusion_matrix, precision_score, recall_score, f1_score
import xgboost as xgb

def train_logistic_regression(X_train, y_train, random_state=42):
    """
    Trains a baseline Logistic Regression model with median imputation, standardized scaling, and balanced class weights.
    """
    pipeline = Pipeline([
        ('imputer', SimpleImputer(strategy='median')),
        ('scaler', StandardScaler()),
        ('classifier', LogisticRegression(
            class_weight='balanced',
            max_iter=1000,
            random_state=random_state,
            C=0.1 # L2 regularization to prevent overfitting
        ))
    ])
    
    pipeline.fit(X_train, y_train)
    return pipeline

def train_xgboost(X_train, y_train, random_state=42):
    """
    Trains an XGBoost Classifier with scale_pos_weight for class imbalance handling.
    """
    # Calculate scale_pos_weight ratio (negative_count / positive_count)
    pos_count = y_train.sum()
    neg_count = len(y_train) - pos_count
    scale_pos_weight = neg_count / max(pos_count, 1)
    
    xgb_model = xgb.XGBClassifier(
        n_estimators=150,
        max_depth=4,
        learning_rate=0.05,
        subsample=0.8,
        colsample_bytree=0.8,
        scale_pos_weight=scale_pos_weight,
        eval_metric='auc',
        random_state=random_state,
        n_jobs=-1
    )
    
    xgb_model.fit(X_train, y_train)
    return xgb_model

def evaluate_thresholds(model, X_test, y_test, thresholds=None):
    """
    Evaluates model performance metrics across multiple probability cutoffs.
    Returns a pandas DataFrame summarizing key metrics per threshold.
    """
    if thresholds is None:
        thresholds = [0.10, 0.15, 0.20, 0.25, 0.30, 0.40, 0.50, 0.60]
        
    y_probs = model.predict_proba(X_test)[:, 1]
    
    metrics_list = []
    for thresh in thresholds:
        y_pred = (y_probs >= thresh).astype(int)
        
        tn, fp, fn, tp = confusion_matrix(y_test, y_pred).ravel()
        
        approval_mask = (y_probs < thresh) # Applicants with default prob < threshold are APPROVED
        approved_count = approval_mask.sum()
        approved_defaults = y_test[approval_mask].sum() if approved_count > 0 else 0
        bad_rate = (approved_defaults / approved_count * 100) if approved_count > 0 else 0.0
        
        prec = precision_score(y_test, y_pred, zero_division=0)
        rec = recall_score(y_test, y_pred, zero_division=0)
        f1 = f1_score(y_test, y_pred, zero_division=0)
        
        metrics_list.append({
            'Threshold': thresh,
            'TN': tn,
            'FP': fp,
            'FN': fn,
            'TP': tp,
            'Precision': round(prec, 4),
            'Recall': round(rec, 4),
            'F1_Score': round(f1, 4),
            'Approval_Rate_%': round((approved_count / len(y_test)) * 100, 2),
            'Bad_Rate_%': round(bad_rate, 2)
        })
        
    return pd.DataFrame(metrics_list)

def simulate_credit_policy(model, X_test, y_test, df_test_orig, thresholds=None, lgd=0.60):
    """
    BUSINESS TRANSLATION ENGINE (CRITICAL DIFFERENTIATOR):
    Simulates portfolio financial performance across score cutoff thresholds.
    
    Parameters:
    - model: Trained ML classifier (XGBoost or Logistic Regression)
    - X_test: Preprocessed test features
    - y_test: Ground truth targets (0=repaid, 1=defaulted)
    - df_test_orig: Original test dataframe containing loan amount (AMT_CREDIT_CAPPED / EAD)
    - thresholds: List of default probability cutoffs for loan approval
    - lgd: Loss Given Default (default 0.60 = 60% of loan principal lost upon default)
    
    Returns:
    - policy_df: DataFrame with Cutoff, Approval Rate, Bad Rate, Good Forgone %, Financial Loss Avoided
    - summary_statements: Structured textual trade-off comparisons
    """
    if thresholds is None:
        thresholds = [0.05, 0.10, 0.15, 0.20, 0.25, 0.30, 0.35, 0.40, 0.50]
        
    y_probs = model.predict_proba(X_test)[:, 1]
    
    # Exposure at Default (EAD) = Loan Amount
    ead = df_test_orig['AMT_CREDIT_CAPPED'].values if 'AMT_CREDIT_CAPPED' in df_test_orig.columns else df_test_orig['AMT_CREDIT'].values
    
    total_applicants = len(y_test)
    total_good = (y_test == 0).sum()
    total_bad = (y_test == 1).sum()
    
    # Baseline: Approve Everyone (Cutoff = 1.0)
    baseline_loss = (y_test * ead * lgd).sum()
    
    results = []
    for thresh in thresholds:
        # Policy rule: Approve applicant if predicted default probability < thresh
        approved_mask = y_probs < thresh
        rejected_mask = ~approved_mask
        
        approved_count = approved_mask.sum()
        rejected_count = rejected_mask.sum()
        
        approval_rate = (approved_count / total_applicants) * 100
        rejection_rate = (rejected_count / total_applicants) * 100
        
        # Performance among approved applicants
        approved_y = y_test[approved_mask]
        approved_bads = (approved_y == 1).sum()
        approved_goods = (approved_y == 0).sum()
        
        bad_rate = (approved_bads / approved_count * 100) if approved_count > 0 else 0.0
        
        # Good applicants forgone (rejected good applicants as % of total good)
        rejected_y = y_test[rejected_mask]
        rejected_goods = (rejected_y == 0).sum()
        good_forgone_pct = (rejected_goods / total_good * 100) if total_good > 0 else 0.0
        
        # Financial Loss under Policy
        policy_loss = (approved_y * ead[approved_mask] * lgd).sum()
        loss_avoided = baseline_loss - policy_loss
        loss_avoided_pct = (loss_avoided / baseline_loss * 100) if baseline_loss > 0 else 0.0
        
        results.append({
            'Cutoff_Threshold': thresh,
            'Approved_Count': approved_count,
            'Approval_Rate_%': round(approval_rate, 2),
            'Rejection_Rate_%': round(rejection_rate, 2),
            'Approved_Defaults': approved_bads,
            'Bad_Rate_%': round(bad_rate, 2),
            'Good_Applicants_Forgone_%': round(good_forgone_pct, 2),
            'Policy_Loss_INR': round(policy_loss, 2),
            'Loss_Avoided_INR': round(loss_avoided, 2),
            'Loss_Avoided_%': round(loss_avoided_pct, 2)
        })
        
    policy_df = pd.DataFrame(results)
    
    # Generate structured trade-off comparison statements
    tradeoff_statements = []
    for i in range(len(thresholds) - 1):
        t_high = policy_df.iloc[i+1]['Cutoff_Threshold']
        t_low = policy_df.iloc[i]['Cutoff_Threshold']
        
        bad_rate_high = policy_df.iloc[i+1]['Bad_Rate_%']
        bad_rate_low = policy_df.iloc[i]['Bad_Rate_%']
        bad_reduction = bad_rate_high - bad_rate_low
        
        forgone_low = policy_df.iloc[i]['Good_Applicants_Forgone_%']
        forgone_high = policy_df.iloc[i+1]['Good_Applicants_Forgone_%']
        additional_good_forgone = forgone_low - forgone_high
        
        statement = (
            f"Moving cutoff from {t_high:.2f} down to {t_low:.2f} reduces bad rate by "
            f"{bad_reduction:.2f}% (from {bad_rate_high}% to {bad_rate_low}%) while only forgoing "
            f"{additional_good_forgone:.2f}% of good applicants."
        )
        tradeoff_statements.append(statement)
        
    return policy_df, tradeoff_statements
