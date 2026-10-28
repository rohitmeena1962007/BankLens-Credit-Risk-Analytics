"""
Visualization Engine
Generates publication-quality charts for EDA, Model Performance, SHAP, and Business Policy Tradeoffs
Credit Risk & Loan Default Prediction Project (Indian Banking Target)
"""

import os
import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np
import pandas as pd
from sklearn.metrics import roc_curve, roc_auc_score, precision_recall_curve, average_precision_score, auc
import shap

# Set cohesive consulting/banking visual styling
plt.style.use('seaborn-v0_8-whitegrid' if 'seaborn-v0_8-whitegrid' in plt.style.available else 'default')
NAVY = '#1B365D'
CORAL = '#E05A47'
TEAL = '#008080'
GOLD = '#D4AF37'
GRAY = '#666666'

def plot_eda_charts(df, output_dir='images'):
    """
    Generates 5 key EDA charts illustrating default rate variations across demographics, income,
    employment, credit size, and external score deciles.
    """
    os.makedirs(output_dir, exist_ok=True)
    
    # 1. Default Rate by Age Group
    fig, ax = plt.subplots(figsize=(8, 5))
    age_eda = df.groupby('AGE_GROUP', observed=False)['TARGET'].agg(['mean', 'count']).reset_index()
    age_eda['default_rate_%'] = age_eda['mean'] * 100
    
    sns.barplot(data=age_eda, x='AGE_GROUP', y='default_rate_%', palette='Blues_r', ax=ax)
    ax.set_title('Default Rate by Age Group (Younger Applicants Higher Risk)', fontsize=13, fontweight='bold', pad=12, color=NAVY)
    ax.set_xlabel('Age Bracket (Years)', fontsize=11, fontweight='bold')
    ax.set_ylabel('Default Rate (%)', fontsize=11, fontweight='bold')
    for p in ax.patches:
        ax.annotate(f"{p.get_height():.2f}%", (p.get_x() + p.get_width() / 2., p.get_height()),
                    ha='center', va='bottom', fontsize=10, fontweight='bold', xytext=(0, 3), textcoords='offset points')
    plt.tight_layout()
    fig.savefig(os.path.join(output_dir, 'eda_default_by_age.png'), dpi=300)
    plt.close(fig)
    
    # 2. Default Rate by Income Bracket
    fig, ax = plt.subplots(figsize=(8, 5))
    inc_eda = df.groupby('INCOME_BRACKET', observed=False)['TARGET'].agg(['mean', 'count']).reset_index()
    inc_eda['default_rate_%'] = inc_eda['mean'] * 100
    
    sns.barplot(data=inc_eda, x='INCOME_BRACKET', y='default_rate_%', palette='Greens_r', ax=ax)
    ax.set_title('Default Rate by Income Bracket', fontsize=13, fontweight='bold', pad=12, color=NAVY)
    ax.set_xlabel('Income Tier', fontsize=11, fontweight='bold')
    ax.set_ylabel('Default Rate (%)', fontsize=11, fontweight='bold')
    for p in ax.patches:
        ax.annotate(f"{p.get_height():.2f}%", (p.get_x() + p.get_width() / 2., p.get_height()),
                    ha='center', va='bottom', fontsize=10, fontweight='bold', xytext=(0, 3), textcoords='offset points')
    plt.tight_layout()
    fig.savefig(os.path.join(output_dir, 'eda_default_by_income.png'), dpi=300)
    plt.close(fig)
    
    # 3. Default Rate by Employment Length
    fig, ax = plt.subplots(figsize=(8, 5))
    emp_eda = df.groupby('EMPLOYMENT_BUCKET', observed=False)['TARGET'].agg(['mean', 'count']).reset_index()
    emp_eda['default_rate_%'] = emp_eda['mean'] * 100
    
    sns.barplot(data=emp_eda, x='EMPLOYMENT_BUCKET', y='default_rate_%', palette='Oranges_r', ax=ax)
    ax.set_title('Default Rate by Employment Duration', fontsize=13, fontweight='bold', pad=12, color=NAVY)
    ax.set_xlabel('Employment Length', fontsize=11, fontweight='bold')
    ax.set_ylabel('Default Rate (%)', fontsize=11, fontweight='bold')
    for p in ax.patches:
        ax.annotate(f"{p.get_height():.2f}%", (p.get_x() + p.get_width() / 2., p.get_height()),
                    ha='center', va='bottom', fontsize=10, fontweight='bold', xytext=(0, 3), textcoords='offset points')
    plt.tight_layout()
    fig.savefig(os.path.join(output_dir, 'eda_default_by_employment.png'), dpi=300)
    plt.close(fig)
    
    # 4. Default Rate by Credit Loan Size Bracket
    fig, ax = plt.subplots(figsize=(8, 5))
    cred_eda = df.groupby('CREDIT_BRACKET', observed=False)['TARGET'].agg(['mean', 'count']).reset_index()
    cred_eda['default_rate_%'] = cred_eda['mean'] * 100
    
    sns.barplot(data=cred_eda, x='CREDIT_BRACKET', y='default_rate_%', palette='Purples_r', ax=ax)
    ax.set_title('Default Rate by Loan Credit Size', fontsize=13, fontweight='bold', pad=12, color=NAVY)
    ax.set_xlabel('Credit Loan Bracket', fontsize=11, fontweight='bold')
    ax.set_ylabel('Default Rate (%)', fontsize=11, fontweight='bold')
    for p in ax.patches:
        ax.annotate(f"{p.get_height():.2f}%", (p.get_x() + p.get_width() / 2., p.get_height()),
                    ha='center', va='bottom', fontsize=10, fontweight='bold', xytext=(0, 3), textcoords='offset points')
    plt.tight_layout()
    fig.savefig(os.path.join(output_dir, 'eda_default_by_credit.png'), dpi=300)
    plt.close(fig)
    
    # 5. External Credit Score Distribution (Repaid vs Default)
    fig, ax = plt.subplots(figsize=(9, 5))
    sns.kdeplot(data=df[df['TARGET'] == 0], x='EXT_SOURCE_MEAN', label='Repaid (TARGET=0)', color=NAVY, fill=True, alpha=0.4, ax=ax)
    sns.kdeplot(data=df[df['TARGET'] == 1], x='EXT_SOURCE_MEAN', label='Default (TARGET=1)', color=CORAL, fill=True, alpha=0.4, ax=ax)
    ax.set_title('Composite External Credit Score Distribution by Default Status', fontsize=13, fontweight='bold', pad=12, color=NAVY)
    ax.set_xlabel('Composite External Score (EXT_SOURCE_MEAN)', fontsize=11, fontweight='bold')
    ax.set_ylabel('Density', fontsize=11, fontweight='bold')
    ax.legend(title='Loan Status', frameon=True)
    plt.tight_layout()
    fig.savefig(os.path.join(output_dir, 'eda_ext_source_distribution.png'), dpi=300)
    plt.close(fig)
    
    print(f"[VISUALIZATION] 5 EDA charts generated successfully in '{output_dir}/'.")

def plot_model_comparison(lr_model, xgb_model, X_test, y_test, output_path='images/model_roc_pr_curves.png'):
    """
    Plots side-by-side ROC Curves and Precision-Recall Curves comparing Logistic Regression vs. XGBoost.
    """
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    
    lr_probs = lr_model.predict_proba(X_test)[:, 1]
    xgb_probs = xgb_model.predict_proba(X_test)[:, 1]
    
    lr_auc = roc_auc_score(y_test, lr_probs)
    xgb_auc = roc_auc_score(y_test, xgb_probs)
    
    lr_fpr, lr_tpr, _ = roc_curve(y_test, lr_probs)
    xgb_fpr, xgb_tpr, _ = roc_curve(y_test, xgb_probs)
    
    lr_prec, lr_rec, _ = precision_recall_curve(y_test, lr_probs)
    xgb_prec, xgb_rec, _ = precision_recall_curve(y_test, xgb_probs)
    
    lr_pr_auc = auc(lr_rec, lr_prec)
    xgb_pr_auc = auc(xgb_rec, xgb_prec)
    
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 6))
    
    # ROC Curve Plot
    ax1.plot(lr_fpr, lr_tpr, label=f'Logistic Regression (AUC = {lr_auc:.3f})', color=TEAL, linewidth=2)
    ax1.plot(xgb_fpr, xgb_tpr, label=f'XGBoost Classifier (AUC = {xgb_auc:.3f})', color=NAVY, linewidth=2.5)
    ax1.plot([0, 1], [0, 1], 'k--', label='Random Guessing', alpha=0.6)
    ax1.set_title('Receiver Operating Characteristic (ROC) Curve', fontsize=12, fontweight='bold', color=NAVY)
    ax1.set_xlabel('False Positive Rate (1 - Specificity)', fontsize=10, fontweight='bold')
    ax1.set_ylabel('True Positive Rate (Recall)', fontsize=10, fontweight='bold')
    ax1.legend(loc='lower right', frameon=True)
    
    # Precision-Recall Curve Plot
    ax2.plot(lr_rec, lr_prec, label=f'Logistic Regression (PR-AUC = {lr_pr_auc:.3f})', color=TEAL, linewidth=2)
    ax2.plot(xgb_rec, xgb_prec, label=f'XGBoost Classifier (PR-AUC = {xgb_pr_auc:.3f})', color=NAVY, linewidth=2.5)
    ax2.set_title('Precision-Recall Curve (Minority Class)', fontsize=12, fontweight='bold', color=NAVY)
    ax2.set_xlabel('Recall (Sensitivity)', fontsize=10, fontweight='bold')
    ax2.set_ylabel('Precision', fontsize=10, fontweight='bold')
    ax2.legend(loc='upper right', frameon=True)
    
    plt.tight_layout()
    fig.savefig(output_path, dpi=300)
    plt.close(fig)
    print(f"[VISUALIZATION] Model ROC/PR comparison saved to '{output_path}'.")

def plot_shap_summary(xgb_model, X_test, output_path='images/shap_summary.png', top_n=15):
    """
    Generates and saves a SHAP summary plot explaining feature impact on default risk.
    """
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    
    explainer = shap.TreeExplainer(xgb_model)
    shap_values = explainer.shap_values(X_test)
    
    fig = plt.figure(figsize=(10, 7))
    shap.summary_plot(shap_values, X_test, max_display=top_n, show=False)
    plt.title('SHAP Feature Importance Summary (XGBoost Default Risk Model)', fontsize=13, fontweight='bold', pad=15, color=NAVY)
    plt.tight_layout()
    plt.savefig(output_path, dpi=300, bbox_inches='tight')
    plt.close(fig)
    print(f"[VISUALIZATION] SHAP summary plot saved to '{output_path}'.")

def plot_business_policy_tradeoff(policy_df, output_path='images/business_policy_tradeoff.png'):
    """
    Visualizes Credit Policy Trade-off: Approval Rate vs Bad Rate vs Financial Loss Avoided across cutoffs.
    """
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    
    fig, ax1 = plt.subplots(figsize=(10, 6))
    
    color_app = NAVY
    color_bad = CORAL
    color_loss = TEAL
    
    # Primary Axis: Rates (%)
    ax1.plot(policy_df['Cutoff_Threshold'], policy_df['Approval_Rate_%'], marker='o', color=color_app, linewidth=2.5, label='Approval Rate (%)')
    ax1.plot(policy_df['Cutoff_Threshold'], policy_df['Bad_Rate_%'], marker='s', color=color_bad, linewidth=2.5, linestyle='--', label='Bad Rate among Approved (%)')
    
    ax1.set_xlabel('Credit Probability Cutoff Threshold', fontsize=11, fontweight='bold')
    ax1.set_ylabel('Portfolio Rate (%)', fontsize=11, fontweight='bold', color=NAVY)
    ax1.tick_params(axis='y', labelcolor=NAVY)
    ax1.set_title('Credit Policy Trade-off Analysis: Cutoff vs. Approval Rate vs. Portfolio Bad Rate', fontsize=13, fontweight='bold', pad=15, color=NAVY)
    
    # Secondary Axis: Loss Avoided %
    ax2 = ax1.twinx()
    ax2.plot(policy_df['Cutoff_Threshold'], policy_df['Loss_Avoided_%'], marker='^', color=color_loss, linewidth=2, linestyle=':', label='Expected Loss Avoided (%)')
    ax2.set_ylabel('Expected Loss Avoided vs Baseline (%)', fontsize=11, fontweight='bold', color=color_loss)
    ax2.tick_params(axis='y', labelcolor=color_loss)
    
    # Combined legend
    lines1, labels1 = ax1.get_legend_handles_labels()
    lines2, labels2 = ax2.get_legend_handles_labels()
    ax1.legend(lines1 + lines2, labels1 + labels2, loc='center right', frameon=True)
    
    plt.tight_layout()
    fig.savefig(output_path, dpi=300)
    plt.close(fig)
    print(f"[VISUALIZATION] Business Policy Tradeoff chart saved to '{output_path}'.")
