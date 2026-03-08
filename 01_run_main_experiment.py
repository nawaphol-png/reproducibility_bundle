
from pathlib import Path
import os

import pandas as pd
import numpy as np
from sklearn.model_selection import StratifiedShuffleSplit
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.ensemble import RandomForestClassifier
from xgboost import XGBClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score
import warnings
from scipy import stats

warnings.filterwarnings('ignore')

ROOT = Path(__file__).resolve().parent
os.chdir(ROOT)

# 1. Load Data
try:
    df_p = pd.read_excel("dataset/DataSetADHD300_Parent V1.0.xlsx")
    df_t = pd.read_excel("dataset/DataSetADHD300_Teacher V1.0.xlsx")
except FileNotFoundError:
    print("Error: Dataset files not found in 'dataset/' directory.")
    exit()

# 2. Merge and Filter
# Ensure IDs are strings or consistently typed
df_p['ID'] = df_p['ID'].astype(str)
df_t['ID'] = df_t['ID'].astype(str)

# Rename columns to distinguish Parent vs Teacher
# Identify SNAP-IV item columns. 
def get_snap_cols(df):
    # Only keep columns that end with a digit (e.g. Inatt_1, ODD_8) to avoid summary columns like 'SUMInatt_P'
    cols = [c for c in df.columns if any(x in c.lower() for x in ['inatt', 'hyp', 'odd']) and c[-1].isdigit()]
    return sorted(cols)

snap_cols = get_snap_cols(df_p)
print(f"Identified {len(snap_cols)} SNAP-IV items: {snap_cols}")

# Extract features
# We need to preserve order.
df_p_sub = df_p[['ID'] + snap_cols].copy()
df_t_sub = df_t[['ID'] + snap_cols].copy()

# Rename for merging
df_p_sub.columns = ['ID'] + [f"{c}_P" for c in snap_cols]
df_t_sub.columns = ['ID'] + [f"{c}_T" for c in snap_cols]

# Merge on ID
df = pd.merge(df_p_sub, df_t_sub, on='ID', how='inner')
print(f"Merged Dataset Shape: {df.shape} (N={len(df)})")

# 3. Target Definition
item_cols_p = [f"{c}_P" for c in snap_cols]
item_cols_t = [f"{c}_T" for c in snap_cols]

# Impute missing values for target calculation (if any, though paper says imputation in loop, target needs to be defined globally or we drop missing target rows?)
# Let's assume low missingness for target, or fill with row mean.
df[item_cols_p] = df[item_cols_p].apply(pd.to_numeric, errors='coerce')
df[item_cols_t] = df[item_cols_t].apply(pd.to_numeric, errors='coerce')

# Simple fill for target calculation (row mean)
df['Total_P'] = df[item_cols_p].mean(axis=1) * len(snap_cols) # Scaled to sum
df['Total_T'] = df[item_cols_t].mean(axis=1) * len(snap_cols)

df['Consensus_Score'] = (df['Total_P'] + df['Total_T']) / 2

# Inspect distribution for threshold
threshold = np.percentile(df['Consensus_Score'].dropna(), 60)
print(f"60th Percentile Threshold: {threshold:.2f}")

df['Target'] = (df['Consensus_Score'] > threshold).astype(int)
print("Class Distribution:\n", df['Target'].value_counts())

# 4. Experimental Vectors
X_parent = df[item_cols_p].values
X_teacher = df[item_cols_t].values
X_average = (X_parent + X_teacher) / 2
X_combined = np.hstack([X_parent, X_teacher])
y = df['Target'].values

# Feature Sets
feature_sets = {
    'Parent': X_parent,
    'Teacher': X_teacher,
    'Average': X_average,
    'Combined': X_combined
}

# Models
models = {
    'LR': LogisticRegression(max_iter=1000),
    'SVM': SVC(kernel='rbf', probability=True),
    'RF': RandomForestClassifier(n_estimators=100),
    'XGB': XGBClassifier(use_label_encoder=False, eval_metric='logloss'),
    'MLP': MLPClassifier(hidden_layer_sizes=(100,), max_iter=500)
}

# 5. Training Loop
n_repeats = 10
results = {m: {'Parent': [], 'Teacher': [], 'Average': [], 'Combined': []} for m in models}

# For Disagreement Stratification (using RF as representative model as in paper discussion, or Average of Single)
# We will track predictions for ALL models to be generic, or just focus on Single vs Combined avg
# We'll accumulate (y_true, y_pred, d_i) tuples for each fold and model/setting to compute aggregate bin stats
disagreement_data = {
    'Parent': {'Low': [], 'Medium': [], 'High': []},
    'Teacher': {'Low': [], 'Medium': [], 'High': []},
    'Average': {'Low': [], 'Medium': [], 'High': []},
    'Combined': {'Low': [], 'Medium': [], 'High': []}
}

print("\nStarting Training Loop (10 Repetitions)...")

for r in range(n_repeats):
    # Split
    sss = StratifiedShuffleSplit(n_splits=1, test_size=0.15, random_state=r) # 15% Test
    train_idx, test_idx = next(sss.split(X_combined, y))
    
    # Pre-calculate Disagreement for Test Set of this fold
    df_train = df.iloc[train_idx]
    df_test = df.iloc[test_idx]
    
    # Impute for disagreement calc
    imputer_raw = SimpleImputer(strategy='mean')
    X_p_train = imputer_raw.fit_transform(df_train[item_cols_p].values)
    X_t_train = imputer_raw.fit_transform(df_train[item_cols_t].values)
    
    X_p_test = imputer_raw.transform(df_test[item_cols_p].values)
    X_t_test = imputer_raw.transform(df_test[item_cols_t].values)
    
    scaler_p_raw = StandardScaler().fit(X_p_train)
    scaler_t_raw = StandardScaler().fit(X_t_train)
    
    Z_p_train = scaler_p_raw.transform(X_p_train)
    Z_t_train = scaler_t_raw.transform(X_t_train)
    d_i_train = np.mean(np.abs(Z_p_train - Z_t_train), axis=1)
    
    Z_p_test = scaler_p_raw.transform(X_p_test)
    Z_t_test = scaler_t_raw.transform(X_t_test)
    d_i_test = np.mean(np.abs(Z_p_test - Z_t_test), axis=1)
    
    # Define Tertile Thresholds based on Train Set distribution
    th1 = np.percentile(d_i_train, 33)
    th2 = np.percentile(d_i_train, 67)
    
    print(f"Fold {r}: Th1={th1:.3f}, Th2={th2:.3f}, Test Min={d_i_test.min():.3f}, Test Max={d_i_test.max():.3f}")
    
    for fs_name, X in feature_sets.items():
        X_train, X_test = X[train_idx], X[test_idx]
        y_train, y_test = y[train_idx], y[test_idx]
        
        # Preprocessing (Impute + Scale)
        imputer = SimpleImputer(strategy='mean')
        scaler = StandardScaler()
        
        X_train = imputer.fit_transform(X_train)
        X_test = imputer.transform(X_test)
        
        X_train = scaler.fit_transform(X_train)
        X_test = scaler.transform(X_test)
        
        # Using RF for Disagreement Analysis (Representative)
        rf_model = RandomForestClassifier(n_estimators=100) # Re-instantiate to avoid leakage
        rf_model.fit(X_train, y_train)
        rf_pred = rf_model.predict(X_test)
        
        # Store for Disagreement Analysis
        # Bin each test sample
        for i in range(len(y_test)):
            d_val = d_i_test[i]
            is_correct = 1 if rf_pred[i] == y_test[i] else 0
            
            bin_name = 'Low'
            if d_val > th2:
                bin_name = 'High'
            elif d_val > th1:
                bin_name = 'Medium'
                
            disagreement_data[fs_name][bin_name].append(is_correct)

        # Full Model Loop for Table 2
        for m_name, model in models.items():
            clf = model # Warning: sklearn models are mutable. Should clone.
            # But simple fit matches overwrite.
            clf.fit(X_train, y_train)
            pred = clf.predict(X_test)
            acc = accuracy_score(y_test, pred)
            results[m_name][fs_name].append(acc)


print("\n--- Results (Table 2) ---")
print(f"{'Model':<10} {'Parent':<15} {'Teacher':<15} {'Average':<15} {'Combined':<15}")
for m_name in models:
    p_mean = np.mean(results[m_name]['Parent']) * 100
    p_std = np.std(results[m_name]['Parent']) * 100
    t_mean = np.mean(results[m_name]['Teacher']) * 100
    t_std = np.std(results[m_name]['Teacher']) * 100
    avg_mean = np.mean(results[m_name]['Average']) * 100
    avg_std = np.std(results[m_name]['Average']) * 100
    c_mean = np.mean(results[m_name]['Combined']) * 100
    c_std = np.std(results[m_name]['Combined']) * 100
    
    print(f"{m_name:<10} {p_mean:.1f} +/- {p_std:.1f}   {t_mean:.1f} +/- {t_std:.1f}   {avg_mean:.1f} +/- {avg_std:.1f}   {c_mean:.1f} +/- {c_std:.1f}")

print("\n--- Statistical Significance (Table 2) ---")
for m_name in models:
    t_stat_avg, p_avg = stats.ttest_rel(results[m_name]['Combined'], results[m_name]['Average'])
    t_stat_p, p_p = stats.ttest_rel(results[m_name]['Combined'], results[m_name]['Parent'])
    print(f"{m_name:<10} Combined vs Average: p={p_avg:.4f} | Combined vs Parent: p={p_p:.4f}")

print("\n--- Disagreement Analysis (RF Model) ---")
# Calc mean accuracy per bin
bins = ['Low', 'Medium', 'High']
print(f"{'Bin':<10} {'Parent':<15} {'Teacher':<15} {'Average':<15} {'Combined':<15} {'Single-Avg':<15}")

summary_stats = {'Low': {}, 'Medium': {}, 'High': {}}

for b in bins:
    acc_p = np.mean(disagreement_data['Parent'][b]) * 100
    acc_t = np.mean(disagreement_data['Teacher'][b]) * 100
    acc_avg = np.mean(disagreement_data['Average'][b]) * 100
    acc_c = np.mean(disagreement_data['Combined'][b]) * 100
    acc_single_avg = (acc_p + acc_t) / 2
    
    summary_stats[b]['Parent'] = acc_p
    summary_stats[b]['Teacher'] = acc_t
    summary_stats[b]['Average'] = acc_avg
    summary_stats[b]['Combined'] = acc_c
    
    print(f"{b:<10} {acc_p:.1f}            {acc_t:.1f}            {acc_avg:.1f}            {acc_c:.1f}            {acc_single_avg:.1f}")

print("\n--- Feature Importance (RF Combined) ---")
# Train RF on full dataset for interpretation
rf = RandomForestClassifier(n_estimators=100, random_state=42)
X_comb_all = SimpleImputer(strategy='mean').fit_transform(X_combined)
y_all = y
rf.fit(X_comb_all, y_all)

importances = rf.feature_importances_
feature_names = [f"{c} (P)" for c in snap_cols] + [f"{c} (T)" for c in snap_cols]
indices = np.argsort(importances)[::-1]

for i in range(10):
    print(f"{i+1}. {feature_names[indices[i]]}: {importances[indices[i]]:.4f}")
