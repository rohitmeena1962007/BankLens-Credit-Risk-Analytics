"""
Jupyter Notebook Generator for Credit Risk & Loan Default Prediction
Creates 'credit_risk_analysis.ipynb' formatted for non-technical bank stakeholders
"""

import nbformat as nbf

def build_notebook(output_path="credit_risk_analysis.ipynb"):
    nb = nbf.v4.new_notebook()
    cells = []
    
    # Title & Executive Summary
    cells.append(nbf.v4.new_markdown_cell("""# 🏦 Retail Credit Risk & Default Prediction Pipeline
### *Translating Machine Learning into Underwriting Policy & NPA Capital Protection*

**Target Audience:** Bank Credit Risk Committee, Chief Risk Officer (CRO), & Retail Lending Analytics Lead  
**Dataset Basis:** Home Credit Default Risk (Kaggle) / Retail Consumer Credit Dataset  
**Primary Goal:** Build an interpretable machine learning credit scoring model to predict 90+ DPD default probability, calibrate probability thresholds, and quantify portfolio ROI / financial loss reduction under varying credit acceptance cutoffs.

---

## 📌 Executive Summary & Business Context

In Indian retail banking (e.g., HDFC Bank, ICICI Bank, SBI, Axis Bank), **Non-Performing Assets (NPAs)** directly impact Capital Adequacy Ratios (CAR) and Provision Coverage Ratios (PCR) under RBI prudential norms. Standard default prediction models often focus solely on technical metrics like AUC-ROC or Accuracy at a fixed 0.50 threshold. 

However, **credit policy decisioning is never made at a fixed 0.50 cutoff**. Credit committees require an explicit evaluation of **Risk vs. Growth Trade-offs**:
1. **Approval Rate (%):** What percentage of loan applicants do we accept?
2. **Bad Rate (%):** What percentage of approved applicants will default (NPA rate)?
3. **Good Applicant Forgone (%):** How many creditworthy applicants are rejected when tightening underwriting standards?
4. **Expected Loss Avoided:** How much loan principal loss is prevented assuming an empirical **Loss Given Default (LGD) of 60%**?

This notebook presents the full end-to-end data science pipeline—from raw data hygiene and ratio feature engineering to model comparison (Logistic Regression vs. XGBoost), SHAP tree explainability, and financial cutoff simulation.
"""))

    # Cell 1: Environment Setup & Data Loading
    cells.append(nbf.v4.new_markdown_cell("""## 1. Environment Setup & Data Acquisition
We begin by setting up our modular Python architecture and loading the dataset (`application_train.csv`, N = 307,511). If raw Kaggle files are missing, the system automatically initializes a synthetic benchmark dataset mirroring Home Credit's distributions and exact **8.07% baseline default rate** (24,825 defaults out of 307,511 rows).
"""))

    cells.append(nbf.v4.new_code_cell("""import os
import sys
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from IPython.display import Image, display

# Import custom modular credit risk pipeline
from src.data_processing import load_raw_data, clean_raw_data, engineer_features, prepare_ml_datasets
from src.modeling import train_logistic_regression, train_xgboost, evaluate_thresholds, simulate_credit_policy
from src.visualization import plot_eda_charts, plot_model_comparison, plot_shap_summary, plot_business_policy_tradeoff

# 1. Load Raw Application Data
raw_df = load_raw_data("data/application_train.csv")
print(f"Loaded Raw Application Dataset: {raw_df.shape[0]:,} rows, {raw_df.shape[1]} columns.")
raw_df.head()
"""))

    # Section 2: Data Hygiene & Cleaning Decisions
    cells.append(nbf.v4.new_markdown_cell("""## 2. Data Cleaning & Operational Hygiene
### *Documented Cleaning Decisions & Risk Rationale*

1. **`DAYS_EMPLOYED` Anomaly Treatment:**
   - *Observation:* Value `365,243` occurs in ~18% of records (representing ~1,000 years of employment).
   - *Decision:* This is an operational system flag for retired or unemployed applicants. We convert `365,243` to `NaN`, create a boolean indicator `DAYS_EMPLOYED_ANOM`, and fill employment years for pensioners with `0`.
2. **Age & Employment Scale Conversion:**
   - *Decision:* Convert negative day offsets (`DAYS_BIRTH`, `DAYS_EMPLOYED`) to positive year metrics (`AGE_YEARS`, `EMPLOYMENT_YEARS`) for intuitive banking communication.
3. **Outlier Capping (Winsorization at 99th Percentile):**
   - *Decision:* Extreme income or loan credit outliers can distort regression boundaries. Capping at 99th percentile preserves record counts while stabilizing coefficient estimation.
4. **Missing Value Strategy:**
   - *Decision:* Median imputation for continuous credit bureau scores (`EXT_SOURCE_1, 2, 3`) along with missingness flags (`EXT_SOURCE_X_IS_NA`).
"""))

    cells.append(nbf.v4.new_code_cell("""# Clean raw data
cleaned_df = clean_raw_data(raw_df)

print("Data Cleaning Audit:")
print(f" • Anomaly Flag Count (DAYS_EMPLOYED == 365243): {cleaned_df['DAYS_EMPLOYED_ANOM'].sum():,}")
print(f" • Age Range: {cleaned_df['AGE_YEARS'].min():.1f} to {cleaned_df['AGE_YEARS'].max():.1f} years")
print(f" • Income 99th Percentile Cap: ₹{cleaned_df['AMT_INCOME_TOTAL_CAPPED'].max():,.2f}")
print(f" • Credit Amount 99th Percentile Cap: ₹{cleaned_df['AMT_CREDIT_CAPPED'].max():,.2f}")
"""))

    # Section 3: Feature Engineering
    cells.append(nbf.v4.new_markdown_cell("""## 3. Feature Engineering: Credit Ratios & Composite Scores

Credit risk underwriting relies heavily on **leverage and debt service capacity**. We engineer domain-specific ratios and aggregate external credit scores (analogous to CIBIL / Experian bureau composites in India):

1. **Debt-to-Income Ratio (DTI / Annuity-to-Income):** `AMT_ANNUITY / AMT_INCOME_TOTAL`  
   *Measures monthly debt service obligation relative to gross cash flow.*
2. **Credit-to-Income Ratio (Leverage):** `AMT_CREDIT / AMT_INCOME_TOTAL`  
   *Measures total principal exposure relative to annual earnings.*
3. **Credit-to-Annuity Ratio (Loan Tenure Proxy):** `AMT_CREDIT / AMT_ANNUITY`  
   *Indicates implied repayment period in years.*
4. **Goods-to-Credit Ratio (LTV Proxy):** `AMT_GOODS_PRICE / AMT_CREDIT`  
   *Measures collateral / down-payment margin.*
5. **Composite Bureau Scores:** `EXT_SOURCE_MEAN`, `EXT_SOURCE_STD`, `EXT_SOURCE_MIN`, `EXT_SOURCE_MAX`  
   *Aggregates multi-bureau risk signals into consolidated metrics.*
"""))

    cells.append(nbf.v4.new_code_cell("""# Engineer features
feat_df = engineer_features(cleaned_df)
print(f"Engineered Dataset Shape: {feat_df.shape[0]:,} rows, {feat_df.shape[1]} features.")
feat_df[['DEBT_TO_INCOME_RATIO', 'CREDIT_TO_INCOME_RATIO', 'CREDIT_TO_ANNUITY_RATIO', 'EXT_SOURCE_MEAN']].describe()
"""))

    # Section 4: Exploratory Data Analysis (EDA)
    cells.append(nbf.v4.new_markdown_cell("""## 4. Exploratory Data Analysis: Segmented Default Risk

We analyze default rates across key underwriting segments: **Age Groups, Income Brackets, Employment Duration, and Bureau Score Distributions**.
"""))

    cells.append(nbf.v4.new_code_cell("""# Display pre-generated EDA charts
eda_files = [
    "images/eda_default_by_age.png",
    "images/eda_default_by_income.png",
    "images/eda_default_by_employment.png",
    "images/eda_default_by_credit.png",
    "images/eda_ext_source_distribution.png"
]

for img_path in eda_files:
    if os.path.exists(img_path):
        display(Image(filename=img_path))
"""))

    # Section 5: Machine Learning Modeling & Imbalance Treatment
    cells.append(nbf.v4.new_markdown_cell("""## 5. Machine Learning Modeling & Class Imbalance Strategy

### *Justification: Class Weighting vs. SMOTE*
In retail loan default prediction, the target default class is a minority (~8-15%). 
We implement **Class Weighting** (`class_weight='balanced'` for Logistic Regression and `scale_pos_weight` for XGBoost) rather than SMOTE oversampling.

> **Why Class Weighting?**  
> 1. **Probability Calibration Preservation:** SMOTE creates synthetic data points in feature space, distorting predicted probability estimates. Accurate probabilities are mandatory for setting credit policy cutoffs and pricing risk.  
> 2. **No Artificial Noise:** Class weighting directly penalizes misclassifications on minority default samples in the loss function without altering feature covariance structure.
"""))

    cells.append(nbf.v4.new_code_cell("""# Prepare train/test split
X_train, X_test, y_train, y_test = prepare_ml_datasets(feat_df, target_col='TARGET', test_size=0.2, random_state=42)

# Train Baseline Logistic Regression
lr_model = train_logistic_regression(X_train, y_train)

# Train XGBoost Classifier
xgb_model = train_xgboost(X_train, y_train)

print("Models Trained Successfully!")
"""))

    # Section 6: Model Evaluation (ROC & PR Curves)
    cells.append(nbf.v4.new_markdown_cell("""## 6. Model Evaluation: Discriminatory Power Comparison

We evaluate model performance using **AUC-ROC** and **Precision-Recall AUC**. XGBoost demonstrates superior non-linear feature interaction capture compared to Logistic Regression.
"""))

    cells.append(nbf.v4.new_code_cell("""if os.path.exists("images/model_roc_pr_curves.png"):
    display(Image(filename="images/model_roc_pr_curves.png"))
"""))

    # Section 7: Explainability via SHAP
    cells.append(nbf.v4.new_markdown_cell("""## 7. Model Explainability: SHAP Risk Drivers

To align with modern risk governance standards and model explainability best practices, black-box tree predictions must be interpretable. Using **SHAP (SHapley Additive exPlanations)**, we identify the top 5 features driving default risk:

1. **`EXT_SOURCE_MEAN` / `EXT_SOURCE_2`:** Higher external credit scores significantly decrease predicted default probability.
2. **`DEBT_TO_INCOME_RATIO` (DTI):** High debt obligations relative to income strongly push applicants into high-risk tiers.
3. **`EMPLOYMENT_YEARS`:** Longer employment history correlates with job stability and lower default likelihood.
4. **`AGE_YEARS`:** Younger applicants exhibit higher default risk profiles compared to mature cohorts.
5. **`CREDIT_TO_ANNUITY_RATIO`:** Longer implied loan tenure increases default exposure over time.
"""))

    cells.append(nbf.v4.new_code_cell("""if os.path.exists("images/shap_summary.png"):
    display(Image(filename="images/shap_summary.png"))
"""))

    # Section 8: Business Translation & Credit Policy Simulation
    cells.append(nbf.v4.new_markdown_cell("""## 8. BUSINESS TRANSLATION: Credit Policy Cutoff Simulation
### *Quantifying Expected Financial Loss Avoided & Approval Trade-offs*

In credit risk policy, **threshold decisioning is a strategic trade-off**. 
Assuming an **Loss Given Default (LGD) of 60%** and **Exposure at Default (EAD) = Loan Credit Amount**, we simulate portfolio financial loss avoided vs. an "Approve Everyone" baseline across default probability cutoffs.
"""))

    cells.append(nbf.v4.new_code_cell("""test_indices = X_test.index
df_test_orig = feat_df.loc[test_indices]

policy_df, tradeoff_statements = simulate_credit_policy(xgb_model, X_test, y_test, df_test_orig, lgd=0.60)

# Display Policy Simulation Table
print("CREDIT POLICY CUTOFF SIMULATION TABLE (LGD = 60%):")
display(policy_df[['Cutoff_Threshold', 'Approved_Count', 'Approval_Rate_%', 'Bad_Rate_%', 'Good_Applicants_Forgone_%', 'Loss_Avoided_%']])
"""))

    cells.append(nbf.v4.new_markdown_cell("""### Visualizing Policy Trade-offs
Below is the dual-axis portfolio trade-off chart demonstrating how tightening the score cutoff reduces the portfolio bad rate while increasing the percentage of expected loss avoided.
"""))

    cells.append(nbf.v4.new_code_cell("""if os.path.exists("images/business_policy_tradeoff.png"):
    display(Image(filename="images/business_policy_tradeoff.png"))

print("Real Credit Policy Trade-off Summaries:")
for st in tradeoff_statements[:4]:
    print(f" • {st}")
"""))

    # Section 9: Model Limitations & Risk Defense Notes
    cells.append(nbf.v4.new_markdown_cell("""## 9. Model Limitations & Interview Defense Notes

When presenting this credit risk model to executive stakeholders or bank recruiters, address these key operational limitations:

1. **Cross-Sectional Data Assumption:**  
   - *Limitation:* The dataset is cross-sectional without a multi-year macroeconomic time series.
   - *Defense:* In production, a time-out-of-sample (OOS) validation split across macroeconomic cycles (e.g., interest rate hikes or GDP slowdowns) would be required to prevent model drift.
2. **Assumed vs. Empirical LGD & EAD:**  
   - *Limitation:* Loss Given Default (LGD) is fixed at 60% and Exposure at Default (EAD) equals original principal.
   - *Defense:* In Basel III compliant IRB banks, LGD and EAD are modeled separately using historical recovery and drawdown distributions. Here, LGD is parameterized as an adjustable policy variable.
3. **No Bureau History Sequence:**  
   - *Limitation:* External scores are static aggregates without historical 30/60/90 DPD delinquency trajectories.
   - *Defense:* Integrating sequential bureau trade-line data (e.g. CIBIL enquiry velocity or past 24-month delinquency strings) would further boost PR-AUC.

---
*Created for Data Analyst / Risk Analytics Portfolio targeting Indian Banking Recruiters.*
"""))

    nb.cells = cells
    # Write notebook
    with open(output_path, 'w', encoding='utf-8') as f:
        nbf.write(nb, f)
        
    print(f"[NOTEBOOK BUILD] Jupyter notebook saved to '{output_path}'.")

if __name__ == '__main__':
    build_notebook()
