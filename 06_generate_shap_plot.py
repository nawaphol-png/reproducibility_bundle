"""
Generate real SHAP beeswarm plot for the combined LR model.
Saves to Figures/shap_combined_lr.png
"""
from pathlib import Path
import os

import pandas as pd
import numpy as np
from sklearn.model_selection import StratifiedShuffleSplit
from sklearn.preprocessing import StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
import shap
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import warnings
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

df[item_cols_p] = df[item_cols_p].apply(pd.to_numeric, errors='coerce')
df[item_cols_t] = df[item_cols_t].apply(pd.to_numeric, errors='coerce')

df['Total_P'] = df[item_cols_p].mean(axis=1) * len(snap_cols)
df['Total_T'] = df[item_cols_t].mean(axis=1) * len(snap_cols)
df['Consensus_Score'] = (df['Total_P'] + df['Total_T']) / 2
threshold = np.percentile(df['Consensus_Score'].dropna(), 60)
df['Target'] = (df['Consensus_Score'] > threshold).astype(int)

# 2. Prepare combined features
X_combined = np.hstack([df[item_cols_p].values, df[item_cols_t].values])
y = df['Target'].values
feature_names = [f"{c} (Parent)" for c in snap_cols] + [f"{c} (Teacher)" for c in snap_cols]

# 3. Use one representative split for SHAP
sss = StratifiedShuffleSplit(n_splits=1, test_size=0.15, random_state=42)
train_idx, test_idx = next(sss.split(X_combined, y))

imputer = SimpleImputer(strategy='mean')
scaler = StandardScaler()
X_train = scaler.fit_transform(imputer.fit_transform(X_combined[train_idx]))
X_test = scaler.transform(imputer.transform(X_combined[test_idx]))

# 4. Train LR
lr = LogisticRegression(max_iter=1000)
lr.fit(X_train, y[train_idx])

# 5. Compute SHAP values
explainer = shap.LinearExplainer(lr, X_train, feature_names=feature_names)
shap_values = explainer(X_test)

# 6. Plot beeswarm
fig, ax = plt.subplots(figsize=(10, 8))
shap.plots.beeswarm(shap_values, max_display=20, show=False)
plt.title("SHAP Feature Contributions (Combined LR Model)", fontsize=12, pad=15)
plt.tight_layout()
plt.savefig("Figures/shap_combined_lr.png", dpi=200, bbox_inches='tight')
print("SHAP plot saved to Figures/shap_combined_lr.png")

# Also show top features
print("\nTop 10 mean |SHAP| values:")
mean_abs_shap = np.abs(shap_values.values).mean(axis=0)
top_idx = np.argsort(mean_abs_shap)[::-1][:10]
for i, idx in enumerate(top_idx):
    print(f"  {i+1}. {feature_names[idx]}: {mean_abs_shap[idx]:.4f}")
