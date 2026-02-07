# -*- coding: utf-8 -*-
"""
Business Case: PRCL-0015 - Credit Score Prediction for Bank GoodCredit
EDA Code - Data Exploration and Insights
Author: Data Scientist
Date: 2025-10-11
"""

# ============================================
# 1. IMPORT LIBRARIES
# ============================================

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sqlalchemy import create_engine
import warnings
warnings.filterwarnings('ignore')

# ============================================
# 2. DATABASE CONNECTION
# ============================================

host = '18.136.157.135'
port = 3306
username = 'dm_team1'
password = 'DM!Team&279@20!'
database = 'project_banking'

# Create connection string
connection_string = f'mysql+pymysql://{username}:{password}@{host}:{port}/{database}'
engine = create_engine(connection_string)

# ============================================
# 3. LOAD DATASETS
# ============================================

print("Loading datasets from database...")

# Load Customer Account Data
query_account = "SELECT * FROM Cust_Account"
df_account = pd.read_sql(query_account, engine)

# Load Customer Enquiry Data
query_enquiry = "SELECT * FROM Cust_Enquiry"
df_enquiry = pd.read_sql(query_enquiry, engine)

# Load Customer Demographics Data
query_demo = "SELECT * FROM Cust_Demographics"
df_demo = pd.read_sql(query_demo, engine)

print("Data loaded successfully.")
print(f"Account data shape: {df_account.shape}")
print(f"Enquiry data shape: {df_enquiry.shape}")
print(f"Demographics data shape: {df_demo.shape}")

# ============================================
# 4. BASIC DATA OVERVIEW
# ============================================

print("\n" + "="*60)
print("4. BASIC DATA OVERVIEW")
print("="*60)

# Account Data
print("\n--- Account Table Info ---")
print(df_account.info())
print("\nFirst 5 rows:")
print(df_account.head())

# Enquiry Data
print("\n--- Enquiry Table Info ---")
print(df_enquiry.info())
print("\nFirst 5 rows:")
print(df_enquiry.head())

# Demographics Data
print("\n--- Demographics Table Info ---")
print(df_demo.info())
print("\nFirst 5 rows:")
print(df_demo.head())

# ============================================
# 5. DATA QUALITY CHECKS
# ============================================

print("\n" + "="*60)
print("5. DATA QUALITY CHECKS")
print("="*60)

# Check for missing values
def check_missing(df, name):
    missing = df.isnull().sum()
    missing_pct = (missing / len(df)) * 100
    missing_df = pd.DataFrame({
        'Missing_Count': missing,
        'Missing_Percentage': missing_pct
    }).sort_values(by='Missing_Percentage', ascending=False)
    print(f"\nMissing values in {name}:")
    print(missing_df[missing_df['Missing_Count'] > 0])

check_missing(df_account, "Account Table")
check_missing(df_enquiry, "Enquiry Table")
check_missing(df_demo, "Demographics Table")

# Check duplicates
print(f"\nDuplicate rows in Account Table: {df_account.duplicated().sum()}")
print(f"Duplicate rows in Enquiry Table: {df_enquiry.duplicated().sum()}")
print(f"Duplicate rows in Demographics Table: {df_demo.duplicated().sum()}")

# ============================================
# 6. TARGET VARIABLE ANALYSIS
# ============================================

print("\n" + "="*60)
print("6. TARGET VARIABLE ANALYSIS (Bad_label)")
print("="*60)

# Distribution of target variable
target_dist = df_demo['Bad_label'].value_counts(normalize=True) * 100
print(f"Target Distribution:\n{target_dist}")

# Plot target distribution
plt.figure(figsize=(8,5))
sns.countplot(data=df_demo, x='Bad_label', palette='Set2')
plt.title('Distribution of Bad_label (0=Good, 1=Bad)')
plt.xlabel('Bad_label')
plt.ylabel('Count')
plt.show()

# ============================================
# 7. ACCOUNT DATA EXPLORATION
# ============================================

print("\n" + "="*60)
print("7. ACCOUNT DATA EXPLORATION")
print("="*60)

# Numeric columns summary
numeric_cols_account = df_account.select_dtypes(include=[np.number]).columns
print(f"\nNumeric columns in Account table: {list(numeric_cols_account)}")
print("\nSummary statistics for numeric columns:")
print(df_account[numeric_cols_account].describe())

# Categorical columns
categorical_cols_account = df_account.select_dtypes(include=['object']).columns
print(f"\nCategorical columns in Account table: {list(categorical_cols_account)}")

# Unique values in categorical columns
for col in categorical_cols_account:
    unique_vals = df_account[col].nunique()
    print(f"{col}: {unique_vals} unique values")

# Account type distribution
if 'acct_type' in df_account.columns:
    plt.figure(figsize=(10,5))
    df_account['acct_type'].value_counts().plot(kind='bar')
    plt.title('Distribution of Account Types')
    plt.xlabel('Account Type')
    plt.ylabel('Count')
    plt.xticks(rotation=45)
    plt.show()

# ============================================
# 8. ENQUIRY DATA EXPLORATION
# ============================================

print("\n" + "="*60)
print("8. ENQUIRY DATA EXPLORATION")
print("="*60)

# Enquiry purpose analysis
if 'enq_purpose' in df_enquiry.columns:
    print("\nTop 10 Enquiry Purposes:")
    print(df_enquiry['enq_purpose'].value_counts().head(10))
    
    plt.figure(figsize=(12,6))
    df_enquiry['enq_purpose'].value_counts().head(15).plot(kind='bar')
    plt.title('Top 15 Enquiry Purposes')
    plt.xlabel('Enquiry Purpose')
    plt.ylabel('Count')
    plt.xticks(rotation=45)
    plt.show()

# Enquiry amount distribution
if 'enq_amt' in df_enquiry.columns:
    plt.figure(figsize=(10,5))
    plt.subplot(1,2,1)
    df_enquiry['enq_amt'].hist(bins=50)
    plt.title('Distribution of Enquiry Amounts')
    plt.xlabel('Enquiry Amount')
    plt.ylabel('Frequency')
    
    plt.subplot(1,2,2)
    df_enquiry['enq_amt'].apply(np.log1p).hist(bins=50)
    plt.title('Log-Transformed Enquiry Amounts')
    plt.xlabel('Log(Enquiry Amount + 1)')
    plt.ylabel('Frequency')
    plt.tight_layout()
    plt.show()

# ============================================
# 9. DEMOGRAPHICS DATA EXPLORATION
# ============================================

print("\n" + "="*60)
print("9. DEMOGRAPHICS DATA EXPLORATION")
print("="*60)

# Feature columns (feature_1 to feature_79)
feature_cols = [col for col in df_demo.columns if col.startswith('feature_')]
print(f"Number of feature columns: {len(feature_cols)}")

# Basic statistics for features
print("\nBasic statistics for first 10 features:")
print(df_demo[feature_cols[:10]].describe())

# Correlation of top features with target
if len(feature_cols) > 0:
    # Calculate correlation with target for numeric features
    numeric_features = df_demo[feature_cols].select_dtypes(include=[np.number]).columns
    if len(numeric_features) > 0:
        correlations = {}
        for feat in numeric_features[:20]:  # Check first 20 features
            corr = df_demo[feat].corr(df_demo['Bad_label'])
            correlations[feat] = corr
        
        # Sort by absolute correlation
        sorted_corr = sorted(correlations.items(), key=lambda x: abs(x[1]), reverse=True)[:10]
        print("\nTop 10 features by absolute correlation with Bad_label:")
        for feat, corr in sorted_corr:
            print(f"{feat}: {corr:.4f}")

# ============================================
# 10. TIME-BASED ANALYSIS
# ============================================

print("\n" + "="*60)
print("10. TIME-BASED ANALYSIS")
print("="*60)

# Convert date columns if present
date_columns = ['dt_opened', 'upload_dt', 'opened_dt', 'last_paymt_dt', 
                'closed_dt', 'reporting_dt', 'enquiry_dt', 'entry_time']

for df, name in [(df_account, 'Account'), (df_enquiry, 'Enquiry'), (df_demo, 'Demographics')]:
    for col in date_columns:
        if col in df.columns:
            try:
                df[col] = pd.to_datetime(df[col])
                print(f"Converted {col} to datetime in {name} table")
            except:
                print(f"Could not convert {col} in {name} table")

# Monthly trend of account openings (if available)
if 'opened_dt' in df_account.columns and df_account['opened_dt'].dtype == 'datetime64[ns]':
    df_account['opened_month'] = df_account['opened_dt'].dt.to_period('M')
    monthly_openings = df_account.groupby('opened_month').size()
    
    plt.figure(figsize=(12,5))
    monthly_openings.plot()
    plt.title('Monthly Account Openings Trend')
    plt.xlabel('Month')
    plt.ylabel('Number of Accounts Opened')
    plt.grid(True)
    plt.show()

# ============================================
# 11. CUSTOMER-LEVEL AGGREGATION INSIGHTS
# ============================================

print("\n" + "="*60)
print("11. CUSTOMER-LEVEL AGGREGATION INSIGHTS")
print("="*60)

# Merge demographics with aggregated account data
if 'customer_no' in df_account.columns and 'customer no' in df_demo.columns:
    # Aggregate account data at customer level
    account_agg = df_account.groupby('customer_no').agg({
        'cur_balance_amt': ['mean', 'sum', 'max'],
        'high_credit_amt': ['mean', 'sum', 'max'],
        'amt_past_due': ['mean', 'sum', 'max'],
        'acct_type': 'nunique'
    }).reset_index()
    
    # Flatten column names
    account_agg.columns = ['customer_no', 'avg_balance', 'total_balance', 'max_balance',
                           'avg_high_credit', 'total_high_credit', 'max_high_credit',
                           'avg_past_due', 'total_past_due', 'max_past_due',
                           'unique_acct_types']
    
    # Merge with demographics
    df_merged = pd.merge(df_demo, account_agg, left_on='customer no', right_on='customer_no', how='left')
    
    print(f"Merged dataset shape: {df_merged.shape}")
    print("\nSample of merged data:")
    print(df_merged[['customer no', 'Bad_label', 'avg_balance', 'total_past_due']].head())
    
    # Compare aggregated metrics by target class
    if 'avg_balance' in df_merged.columns:
        balance_by_target = df_merged.groupby('Bad_label')['avg_balance'].mean()
        print(f"\nAverage balance by target class:\n{balance_by_target}")

# ============================================
# 12. OUTLIER DETECTION
# ============================================

print("\n" + "="*60)
print("12. OUTLIER DETECTION")
print("="*60)

# Check for outliers in key numeric columns
outlier_cols = ['cur_balance_amt', 'high_credit_amt', 'amt_past_due', 'enq_amt']

for col in outlier_cols:
    if col in pd.concat([df_account, df_enquiry], axis=0).columns:
        # Find which dataframe has the column
        if col in df_account.columns:
            data = df_account[col].dropna()
            source = 'Account'
        else:
            data = df_enquiry[col].dropna()
            source = 'Enquiry'
        
        Q1 = data.quantile(0.25)
        Q3 = data.quantile(0.75)
        IQR = Q3 - Q1
        lower_bound = Q1 - 1.5 * IQR
        upper_bound = Q3 + 1.5 * IQR
        
        outliers = data[(data < lower_bound) | (data > upper_bound)]
        outlier_pct = (len(outliers) / len(data)) * 100
        
        print(f"{col} ({source}): {len(outliers)} outliers ({outlier_pct:.2f}%)")

# ============================================
# 13. DATA INSIGHTS SUMMARY
# ============================================

print("\n" + "="*60)
print("13. DATA INSIGHTS SUMMARY")
print("="*60)

insights = [
    f"1. Target variable imbalance: {target_dist[0]:.1f}% Good vs {target_dist[1]:.1f}% Bad",
    f"2. Account data has {df_account.shape[1]} columns and {df_account.shape[0]} records",
    f"3. Enquiry data has {df_enquiry.shape[1]} columns and {df_enquiry.shape[0]} records",
    f"4. Demographics data has {len(feature_cols)} obscured feature columns",
    f"5. Missing values detected in: (check output above for details)",
    f"6. Key metrics aggregated at customer level show differences by target class",
]

for insight in insights:
    print(f"• {insight}")

print("\n" + "="*60)
print("EDA COMPLETE - Ready for Feature Engineering and Modeling")
print("="*60)