"""
Data Acquisition, Cleaning, and Feature Engineering Pipeline
Credit Risk & Loan Default Prediction Project (Indian Banking Target)
"""

import os
import numpy as np
import pandas as pd

def load_raw_data(file_path="data/application_train.csv"):
    """
    Loads the official Kaggle Home Credit dataset (application_train.csv).
    No synthetic generator step anywhere in the path.
    """
    if not os.path.exists(file_path):
        raise FileNotFoundError(
            f"Official dataset not found at '{file_path}'. "
            "Please place the actual Kaggle application_train.csv into the data/ folder."
        )
    print(f"[DATA SETUP] Loading dataset from '{file_path}'...")
    
    # Core credit risk, demographic, bureau score, and debt service columns
    core_cols = [
        'SK_ID_CURR', 'TARGET', 'NAME_CONTRACT_TYPE', 'CODE_GENDER', 'FLAG_OWN_CAR', 'FLAG_OWN_REALTY',
        'CNT_CHILDREN', 'AMT_INCOME_TOTAL', 'AMT_CREDIT', 'AMT_ANNUITY', 'AMT_GOODS_PRICE',
        'NAME_INCOME_TYPE', 'NAME_EDUCATION_TYPE', 'NAME_FAMILY_STATUS', 'NAME_HOUSING_TYPE',
        'DAYS_BIRTH', 'DAYS_EMPLOYED', 'DAYS_REGISTRATION', 'DAYS_ID_PUBLISH',
        'OCCUPATION_TYPE', 'ORGANIZATION_TYPE', 'REGION_RATING_CLIENT',
        'EXT_SOURCE_1', 'EXT_SOURCE_2', 'EXT_SOURCE_3',
        'OBS_30_CNT_SOCIAL_CIRCLE', 'DEF_30_CNT_SOCIAL_CIRCLE',
        'DEF_60_CNT_SOCIAL_CIRCLE', 'DAYS_LAST_PHONE_CHANGE',
        'AMT_REQ_CREDIT_BUREAU_MON', 'AMT_REQ_CREDIT_BUREAU_QRT', 'AMT_REQ_CREDIT_BUREAU_YEAR'
    ]
    
    df = pd.read_csv(file_path, usecols=core_cols)
    
    # Memory optimization: downcast float64 to float32 and int64 to int32
    float_cols = df.select_dtypes(include=['float64']).columns
    df[float_cols] = df[float_cols].astype(np.float32)
    
    int_cols = [c for c in df.select_dtypes(include=['int64']).columns if c != 'SK_ID_CURR']
    df[int_cols] = df[int_cols].astype(np.int32)
    
    print(f"[DATA SETUP] Loaded {len(df):,} records with {len(df.columns)} core credit risk columns.")
    return df

def clean_raw_data(df):
    """
    Data Cleaning Step:
    1. Handle DAYS_EMPLOYED anomaly (365243 -> NaN, add boolean anomaly indicator).
    2. Convert negative day counts to positive year metrics (AGE_YEARS, EMPLOYMENT_YEARS).
    3. Treat extreme outliers in income & credit amount via 99th percentile capping.
    4. Impute missing values in numeric fields (median) and handle categoricals.
    
    *Commented with clear rationale for each decision.*
    """
    df_clean = df.copy()
    
    # 1. Handle DAYS_EMPLOYED anomaly
    # DECISION: Value 365,243 (~1000 years) is an operational code used for unemployed/retired individuals.
    # Replacing with NaN prevents distortion in employment calculation while flag captures retirement status.
    df_clean['DAYS_EMPLOYED_ANOM'] = df_clean['DAYS_EMPLOYED'] == 365243
    df_clean['DAYS_EMPLOYED'] = df_clean['DAYS_EMPLOYED'].replace(365243, np.nan)
    
    # 2. Convert days to positive years
    # DECISION: Days from application date are negative in raw data; converting to positive years
    # improves interpretability for banking credit committees.
    df_clean['AGE_YEARS'] = (-df_clean['DAYS_BIRTH'] / 365.25).round(1)
    df_clean['EMPLOYMENT_YEARS'] = (-df_clean['DAYS_EMPLOYED'] / 365.25).round(1)
    # Fill NaN employment years for retired/unemployed with 0
    df_clean['EMPLOYMENT_YEARS'] = df_clean['EMPLOYMENT_YEARS'].fillna(0)
    
    # 3. Outlier Capping (Winsorization at 99th Percentile)
    # DECISION: Extreme income or credit values (e.g. extreme high net worth outliers) can distort 
    # logistic regression coefficients. Capping at 99th percentile preserves data size while stabilizing models.
    inc_p99 = df_clean['AMT_INCOME_TOTAL'].quantile(0.99)
    cred_p99 = df_clean['AMT_CREDIT'].quantile(0.99)
    
    df_clean['AMT_INCOME_TOTAL_CAPPED'] = np.minimum(df_clean['AMT_INCOME_TOTAL'], inc_p99)
    df_clean['AMT_CREDIT_CAPPED'] = np.minimum(df_clean['AMT_CREDIT'], cred_p99)
    
    # 4. Impute continuous missing values
    # DECISION: External credit scores (EXT_SOURCE_1, 2, 3) contain missing values. Median imputation
    # is robust against skewness, and we create missing flags to allow models to learn if missingness is informative.
    for col in ['EXT_SOURCE_1', 'EXT_SOURCE_2', 'EXT_SOURCE_3']:
        df_clean[f'{col}_IS_NA'] = df_clean[col].isna().astype(int)
        median_val = df_clean[col].median()
        df_clean[col] = df_clean[col].fillna(median_val)
        
    # Impute missing annuity or goods price with median
    if 'AMT_ANNUITY' in df_clean.columns:
        df_clean['AMT_ANNUITY'] = df_clean['AMT_ANNUITY'].fillna(df_clean['AMT_ANNUITY'].median())
    if 'AMT_GOODS_PRICE' in df_clean.columns:
        df_clean['AMT_GOODS_PRICE'] = df_clean['AMT_GOODS_PRICE'].fillna(df_clean['AMT_CREDIT_CAPPED'])
        
    return df_clean

def engineer_features(df):
    """
    Feature Engineering Step:
    1. Debt-to-Income Ratio (DTI / Annuity-to-Income): Key measure of debt service capacity.
    2. Credit-to-Income Ratio: Leverage ratio evaluating overall debt vs earnings.
    3. Credit-to-Annuity Ratio: Loan duration proxy (higher ratio = longer tenure).
    4. Goods-to-Credit Ratio: Loan-to-Value (LTV) proxy.
    5. Employment-to-Age Ratio: Stability ratio (percentage of adult life spent working).
    6. Aggregate External Scores: Mean, Std, Min, Max across EXT_SOURCE_1, 2, 3 (analogous to CIBIL composite).
    7. Segmentation Buckets: Age groups, Income tiers, Employment length tiers, Credit tiers.
    
    *Commented with financial & domain logic rationale.*
    """
    df_feat = df.copy()
    
    # 1. Financial & Leverage Ratios
    # DTI Ratio: Annuity / Income. High DTI indicates applicant is over-leveraged with less buffer for shocks.
    df_feat['DEBT_TO_INCOME_RATIO'] = df_feat['AMT_ANNUITY'] / (df_feat['AMT_INCOME_TOTAL_CAPPED'] + 1)
    
    # Credit-to-Income Ratio: Total loan requested vs annual income.
    df_feat['CREDIT_TO_INCOME_RATIO'] = df_feat['AMT_CREDIT_CAPPED'] / (df_feat['AMT_INCOME_TOTAL_CAPPED'] + 1)
    
    # Credit-to-Annuity Ratio: Implied loan tenure in years.
    df_feat['CREDIT_TO_ANNUITY_RATIO'] = df_feat['AMT_CREDIT_CAPPED'] / (df_feat['AMT_ANNUITY'] + 1)
    
    # Goods-to-Credit Ratio: Assesses down-payment / margin ratio.
    df_feat['GOODS_TO_CREDIT_RATIO'] = df_feat['AMT_GOODS_PRICE'] / (df_feat['AMT_CREDIT_CAPPED'] + 1)
    
    # 2. Employment & Demographic Stability Ratios
    df_feat['EMPLOYMENT_TO_AGE_RATIO'] = df_feat['EMPLOYMENT_YEARS'] / (df_feat['AGE_YEARS'] + 1e-5)
    
    # 3. Composite External Bureau Scores (CIBIL / Credit Bureau Composite)
    # DECISION: Combining multiple bureau scores into aggregate metrics reduces noise and captures overall creditworthiness.
    ext_cols = ['EXT_SOURCE_1', 'EXT_SOURCE_2', 'EXT_SOURCE_3']
    df_feat['EXT_SOURCE_MEAN'] = df_feat[ext_cols].mean(axis=1)
    df_feat['EXT_SOURCE_STD'] = df_feat[ext_cols].std(axis=1).fillna(0)
    df_feat['EXT_SOURCE_MIN'] = df_feat[ext_cols].min(axis=1)
    df_feat['EXT_SOURCE_MAX'] = df_feat[ext_cols].max(axis=1)
    
    # 4. Categorical Binned Features for Segmented EDA & Business Rules
    # Age Groups
    df_feat['AGE_GROUP'] = pd.cut(
        df_feat['AGE_YEARS'],
        bins=[0, 30, 40, 50, 60, 100],
        labels=['20-30', '30-40', '40-50', '50-60', '60+']
    )
    
    # Income Brackets (Quartiles)
    income_q = df_feat['AMT_INCOME_TOTAL_CAPPED'].quantile([0.25, 0.50, 0.75]).values
    df_feat['INCOME_BRACKET'] = pd.cut(
        df_feat['AMT_INCOME_TOTAL_CAPPED'],
        bins=[-1, income_q[0], income_q[1], income_q[2], np.inf],
        labels=['Low', 'Lower-Mid', 'Upper-Mid', 'High']
    )
    
    # Employment Length Tiers
    df_feat['EMPLOYMENT_BUCKET'] = pd.cut(
        df_feat['EMPLOYMENT_YEARS'],
        bins=[-1, 2, 5, 10, np.inf],
        labels=['<2 Yrs', '2-5 Yrs', '5-10 Yrs', '10+ Yrs']
    )
    # Mark pensioners/unemployed explicitly
    df_feat['EMPLOYMENT_BUCKET'] = df_feat['EMPLOYMENT_BUCKET'].astype(str)
    df_feat.loc[df_feat['DAYS_EMPLOYED_ANOM'], 'EMPLOYMENT_BUCKET'] = 'Unemployed/Retired'
    
    # Credit Loan Size Brackets
    df_feat['CREDIT_BRACKET'] = pd.cut(
        df_feat['AMT_CREDIT_CAPPED'],
        bins=[-1, 300000, 700000, 1200000, np.inf],
        labels=['Small (<300k)', 'Medium (300k-700k)', 'Large (700k-1.2M)', 'Jumbo (>1.2M)']
    )
    
    return df_feat

def prepare_ml_datasets(df, target_col='TARGET', test_size=0.2, random_state=42):
    """
    Encodes categoricals and performs Stratified Train/Test split.
    """
    from sklearn.model_selection import train_test_split
    
    df_ml = df.copy()
    
    # Drop identifier and raw date fields not used directly in modeling
    cols_to_drop = ['SK_ID_CURR', 'DAYS_BIRTH', 'DAYS_EMPLOYED', 'AMT_INCOME_TOTAL', 'AMT_CREDIT']
    cols_to_drop = [c for c in cols_to_drop if c in df_ml.columns]
    df_ml = df_ml.drop(columns=cols_to_drop)
    
    # Categorical features to one-hot encode
    cat_cols = df_ml.select_dtypes(include=['object', 'category']).columns.tolist()
    # Don't drop binned columns if we want them, but one-hot encode for ML
    df_encoded = pd.get_dummies(df_ml, columns=cat_cols, drop_first=True)
    
    # Sanitize feature names for XGBoost compatibility (remove [, ], <, >, (, ), comma, spaces)
    import re
    df_encoded.columns = [re.sub(r'[\[\]<>\(\),\s]', '_', str(col)) for col in df_encoded.columns]
    
    X = df_encoded.drop(columns=[target_col]).astype(np.float32)
    y = df_encoded[target_col].astype(int)
    
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=random_state, stratify=y
    )
    
    print(f"[ML PREP] Train shape: {X_train.shape}, Test shape: {X_test.shape}")
    print(f"[ML PREP] Train default rate: {y_train.mean()*100:.2f}%, Test default rate: {y_test.mean()*100:.2f}%")
    
    return X_train, X_test, y_train, y_test
