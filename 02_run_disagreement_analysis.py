
from pathlib import Path
import os

import pandas as pd
import numpy as np
from sklearn.model_selection import StratifiedShuffleSplit
from sklearn.preprocessing import StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score
import warnings
from scipy import stats

warnings.filterwarnings('ignore')

ROOT = Path(__file__).resolve().parent
os.chdir(ROOT)

# 1. Load Data
df_p = pd.read_excel("dataset/DataSetADHD300_Parent V1.0.xlsx")
df_t = pd.read_excel("dataset/DataSetADHD300_Teacher V1.0.xlsx")

df_p['ID'] = df_p['ID'].astype(str)
df_t['ID'] = df_t['ID'].astype(str)

def get_snap_cols(df):
    cols = [c for c in df.columns if any(x in c.lower() for x in ['inatt', 'hyp', 'odd']) and c[-1].isdigit()]
    return sorted(cols)

snap_cols = get_snap_cols(df_p)
item_cols_p = [f"{c}_P" for c in snap_cols]
item_cols_t = [f"{c}_T" for c in snap_cols]

df_p_sub = df_p[['ID'] + snap_cols].copy()
df_t_sub = df_t[['ID'] + snap_cols].copy()
df_p_sub.columns = ['ID'] + item_cols_p
df_t_sub.columns = ['ID'] + item_cols_t
df = pd.merge(df_p_sub, df_t_sub, on='ID', how='inner')

# Target
df[item_cols_p] = df[item_cols_p].apply(pd.to_numeric, errors='coerce')
df[item_cols_t] = df[item_cols_t].apply(pd.to_numeric, errors='coerce')
df['Total_P'] = df[item_cols_p].mean(axis=1) * len(snap_cols)
df['Total_T'] = df[item_cols_t].mean(axis=1) * len(snap_cols)
df['Consensus_Score'] = (df['Total_P'] + df['Total_T']) / 2
threshold = np.percentile(df['Consensus_Score'].dropna(), 60)
df['Target'] = (df['Consensus_Score'] > threshold).astype(int)

# Training
X_parent = df[item_cols_p].values
X_teacher = df[item_cols_t].values
X_average = (X_parent + X_teacher) / 2
X_combined = np.hstack([X_parent, X_teacher])
y = df['Target'].values

feature_sets = {'Parent': X_parent, 'Teacher': X_teacher, 'Average': X_average, 'Combined': X_combined}
model = LogisticRegression(max_iter=1000)

results = {
    'Parent': {'Low': [], 'Medium': [], 'High': []},
    'Teacher': {'Low': [], 'Medium': [], 'High': []},
    'Average': {'Low': [], 'Medium': [], 'High': []},
    'Combined': {'Low': [], 'Medium': [], 'High': []}
}

print("\nRunning Disagreement Analysis (10 Repetitions with LR)...")
for r in range(10):
    sss = StratifiedShuffleSplit(n_splits=1, test_size=0.15, random_state=r)
    train_idx, test_idx = next(sss.split(X_combined, y))
    
    # Calculate Disagreement Thresholds on Training Set only
    X_p_train = X_parent[train_idx]
    X_t_train = X_teacher[train_idx]
    
    imputer_train = SimpleImputer(strategy='mean')
    scaler_p = StandardScaler()
    scaler_t = StandardScaler()
    
    Z_p_train = scaler_p.fit_transform(imputer_train.fit_transform(X_p_train))
    Z_t_train = scaler_t.fit_transform(imputer_train.transform(X_t_train))
    d_i_train = np.mean(np.abs(Z_p_train - Z_t_train), axis=1)
    
    low_th = np.percentile(d_i_train, 33)
    high_th = np.percentile(d_i_train, 66)
    
    # Apply to Test Set to group them
    X_p_test = X_parent[test_idx]
    X_t_test = X_teacher[test_idx]
    Z_p_test = scaler_p.transform(imputer_train.transform(X_p_test))
    Z_t_test = scaler_t.transform(imputer_train.transform(X_t_test))
    d_i_test = np.mean(np.abs(Z_p_test - Z_t_test), axis=1)
    
    test_levels = []
    for d in d_i_test:
        if d <= low_th: test_levels.append('Low')
        elif d <= high_th: test_levels.append('Medium')
        else: test_levels.append('High')
    test_levels = np.array(test_levels)
    
    y_test_fold = y[test_idx]

    for fs_name, X in feature_sets.items():
        X_train, X_test = X[train_idx], X[test_idx]
        y_train = y[train_idx]
        
        # Proper imputation/scaling
        imputer = SimpleImputer(strategy='mean')
        scaler = StandardScaler()
        X_train = scaler.fit_transform(imputer.fit_transform(X_train))
        X_test = scaler.transform(imputer.transform(X_test))
        
        clf = LogisticRegression(max_iter=1000) # Reset model
        clf.fit(X_train, y_train)
        preds = clf.predict(X_test)
        
        # Calculate acc per bin
        for level in ['Low', 'Medium', 'High']:
            mask = (test_levels == level)
            if np.sum(mask) > 0:
                acc = accuracy_score(y_test_fold[mask], preds[mask])
                results[fs_name][level].append(acc)

print("\n--- Disagreement Results (Mean Accuracy %) ---")
for level in ['Low', 'Medium', 'High']:
    print(f"\nBin: {level}")
    for fs in ['Parent', 'Teacher', 'Average', 'Combined']:
        accs = results[fs][level]
        print(f"{fs}: {np.mean(accs)*100:.1f} +/- {np.std(accs)*100:.1f}")

print("\n--- Statistical Significance (Combined vs Average within Bins) ---")
for level in ['Low', 'Medium', 'High']:
    accs_comb = results['Combined'][level]
    accs_avg = results['Average'][level]
    t_stat, p_val = stats.ttest_rel(accs_comb, accs_avg)
    print(f"Bin: {level:<6} | Combined vs Average p-value: {p_val:.4f} {'(Significant)' if p_val < 0.05 else ''}")
    
    # Also test across bins for single-rater degradation. e.g. Teacher Low vs High
    t_stat_thlh, p_val_thlh = stats.ttest_ind(results['Teacher']['Low'], results['Teacher']['High'], equal_var=False)
    print(f"Bin: {level:<6} | Teacher Low vs High p-value (indep t-test used for cross-bin): {p_val_thlh:.4f} (just computed at tail)")
