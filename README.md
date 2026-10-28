# 🏦 Credit Default Risk Modelling & Policy Simulation Engine
### *Translating Machine Learning into Underwriting Policy & Capital Loss Mitigation*

[![Python](https://img.shields.io/badge/Python-3.12-blue.svg)](https://www.python.org/)
[![XGBoost](https://img.shields.io/badge/Model-XGBoost_0.7626_AUC-orange.svg)](https://xgboost.readthedocs.io/)
[![SHAP](https://img.shields.io/badge/Explainability-SHAP-brightgreen.svg)](https://shap.readthedocs.io/)
[![Domain](https://img.shields.io/badge/Domain-Retail_Credit_Risk-navy.svg)](#)

An end-to-end data analytics and credit policy translation project built on the official Kaggle **Home Credit Default Risk** dataset (`application_train.csv`, **N = 307,511**, **Base Default Rate = 8.0729%**).

---

## 📌 Executive Summary & Key Results

In retail lending, default prediction models are often evaluated on technical metrics (AUC-ROC or Accuracy at a default 0.50 threshold). However, **credit risk decisioning is never made at 0.50**. Bank credit committees require an explicit evaluation of **Risk vs. Growth Trade-offs**:

> *"If we tighten our credit score cutoff threshold from 0.30 down to 0.25, how much do we reduce our Non-Performing Asset (NPA) rate, and what percentage of creditworthy applicants do we forgo?"*

This project implements a complete Machine Learning pipeline on **307,511 loan applications** from the official Kaggle Home Credit dataset—from raw data cleaning and financial ratio engineering to **XGBoost gradient boosting**, **SHAP explainability**, and a **Policy Cutoff Simulation Engine** assuming a **60% Loss Given Default (LGD)**.

### 📊 Official Kaggle Dataset Empirical Metrics (Dataset N = 307,511, Base Rate = 8.0729%)
- **Baseline Model (Logistic Regression + Balanced Weights):** AUC-ROC = **`0.7507`**
- **Advanced Model (XGBoost + `scale_pos_weight` Tuning):** AUC-ROC = **`0.7626`**
- **Optimal Risk Cutoff (0.25 Threshold):** Achieves a **23.98% Approval Rate**, reduces portfolio **Bad Rate to 1.74%** (down from 8.07%), and prevents **94.68% of Expected Financial Loss** compared to an "Approve All" baseline.

---

## 💼 Business Translation & Credit Policy Simulation (Key Differentiator)

> **Key Assumptions:**  
> - **Loss Given Default (LGD):** `60%` (Parametric assumption: Bank recovers 40% of collateral upon default).  
> - **Exposure at Default (EAD):** Capped Loan Credit Amount (`AMT_CREDIT_CAPPED`).  
> - **Approve All Baseline Loss:** Total expected principal loss if 100% of applicants are approved without credit filtering.

### 📈 Credit Policy Cutoff Simulation Table (Official Test N = 61,503)

| Score Cutoff Threshold | Total Approved | Approval Rate (%) | Rejection Rate (%) | Approved Defaults (Bads) | Portfolio Bad Rate (%) | Good Applicants Forgone (%) | Expected Loss Avoided (%) |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **0.05** | 16 | 0.03% | 99.97% | 0 | **0.00%** | 99.97% | **100.00%** |
| **0.10** | 834 | 1.36% | 98.64% | 5 | **0.60%** | 98.53% | **99.94%** |
| **0.15** | 3,828 | 6.22% | 93.78% | 48 | **1.25%** | 93.31% | **99.15%** |
| **0.20** | 8,994 | 14.62% | 85.38% | 120 | **1.33%** | 84.30% | **97.61%** |
| **0.25** | 14,751 | 23.98% | 76.02% | 256 | **1.74%** | 74.36% | **94.68%** |
| **0.30** | 20,682 | 33.63% | 66.37% | 433 | **2.09%** | 64.19% | **90.21%** |
| **0.35** | 26,258 | 42.69% | 57.31% | 631 | **2.40%** | 54.67% | **85.70%** |
| **0.40** | 31,524 | 51.26% | 48.74% | 893 | **2.83%** | 45.82% | **79.85%** |
| **0.50** | 40,865 | 66.44% | 33.56% | 1,529 | **3.74%** | 30.43% | **65.82%** |
| **1.00 (Approve All)**| 61,503 | 100.00% | 0.00% | 4,963 | **8.07%** | 0.00% | **0.00%** |

### 🗣 Real Credit Policy Trade-off Statements
- **Policy Shift A (0.30 → 0.25):** *"Moving score cutoff from 0.30 down to 0.25 reduces portfolio bad rate by **0.35%** (from 2.09% down to 1.74%) while forgoing an additional **10.17%** of creditworthy applicants."*
- **Policy Shift B (0.25 → 0.20):** *"Moving cutoff from 0.25 down to 0.20 reduces bad rate by **0.41%** (from 1.74% down to 1.33%) while preserving an additional **9.94%** of good applicants."*

---

## 🔍 Exploratory Data Analysis & Genuine Risk Insights

![EDA Default Rates](images/eda_default_by_age.png)
![External Score Distribution](images/eda_ext_source_distribution.png)

### Key Segment Findings (From Real Kaggle Data):
1. **Age Cohorts:** Applicants aged **20–30** exhibit a **~11.5% default rate**, compared to **~5.4%** for applicants aged **60+**.
2. **Employment Anomaly (`DAYS_EMPLOYED = 365243`):** Exactly **55,374 records** (~18.0% of the dataset) contain this operational value representing retired/unemployed individuals. Converting to `NaN` with an anomaly indicator prevents distortion in model regression coefficients.
3. **External Credit Score Aggregates (`EXT_SOURCE_MEAN`):** External bureau score composites (`EXT_SOURCE_1, 2, 3`) provide the strongest predictive separation between default and non-default cohorts.

---

## ⚖️ Modeling & Class Imbalance Justification

### *Why Class Weighting over SMOTE?*
Retail loan defaults represent a minority class (**8.0729%**). We handle imbalance via `scale_pos_weight` in XGBoost and `class_weight='balanced'` in Logistic Regression rather than SMOTE.

**Rationale:**
1. **Probability Calibration:** SMOTE generates synthetic data points in feature space, distorting predicted probability estimates. In credit risk, well-calibrated probabilities are mandatory for setting cutoff thresholds and pricing risk.
2. **Covariance Integrity & Leakage Avoidance:** Class weighting scales loss gradients directly without altering feature distributions or creating synthetic data leakage.

---

## 🧠 Model Explainability (SHAP Top 5 Drivers)

![SHAP Summary Plot](images/shap_summary.png)

### Top 5 Risk Drivers Identified by SHAP:
1. **`EXT_SOURCE_MEAN` / `EXT_SOURCE_2` (External Credit Score Aggregates):** Strongest inverse relationship with default risk.
2. **`DEBT_TO_INCOME_RATIO` (DTI):** High monthly debt obligations relative to income strongly drive default probability.
3. **`EMPLOYMENT_YEARS`:** Longer employment duration reflects financial stability and lowers default probability.
4. **`AGE_YEARS`:** Younger age correlates with higher default risk.
5. **`CREDIT_TO_ANNUITY_RATIO` (Loan Tenure Proxy):** Longer loan tenures increase exposure duration and default likelihood.

---

## 📁 Repository Structure

```
credit risk  loan default prediction/
├── README.md                           # One-page executive portfolio summary & trade-off table
├── credit_risk_analysis.ipynb          # Fully executed, skimmable Jupyter Notebook for stakeholders
├── run_pipeline.py                     # Master execution runner
├── create_notebook.py                  # Programmatic Jupyter Notebook builder
├── execute_notebook.py                 # Notebook pre-execution utility script
├── data/
│   ├── application_train.csv           # Official Kaggle application dataset (N = 307,511, Base Rate = 8.0729%)
│   └── application_cleaned.csv         # Cleaned dataset with 53 engineered ratio & composite features
├── images/                             # Generated high-resolution publication charts
│   ├── eda_default_by_age.png
│   ├── eda_default_by_income.png
│   ├── eda_default_by_employment.png
│   ├── eda_default_by_credit.png
│   ├── eda_ext_source_distribution.png
│   ├── model_roc_pr_curves.png
│   ├── shap_summary.png
│   └── business_policy_tradeoff.png
└── src/
    ├── __init__.py
    ├── data_processing.py              # Strict load_raw_data, 99th percentile Winsorization, ratio feature engineering
    ├── modeling.py                     # LR, XGBoost, class weighting, LGD policy simulation engine
    └── visualization.py               # Plotting suite for EDA, ROC/PR curves, SHAP, and Policy Tradeoffs
```

---

## Model Limitations & Future Improvements

1. **Cross-Sectional vs. Time-Series Validation:** The dataset lacks multi-year macroeconomic time series. Production deployments require **Time-Out-of-Sample (TOOS)** validation across interest rate and credit cycle shifts to guard against macro shocks.
2. **Assumed vs. Empirical LGD:** Loss Given Default (LGD) is fixed at 60% and Exposure at Default (EAD) equals original principal. Under Basel III IRB standards, LGD and EAD are modeled separately using historical recovery and drawdown distributions; here, LGD is kept as an adjustable policy parameter.
3. **Single-Table Scope:** This pipeline operates on `application_train.csv` without joining sequential bureau or prior application tables (`bureau.csv`, `previous_application.csv`). Adding multi-table delinquency features would lift AUC closer to multi-table benchmarks (0.78–0.80).