from pathlib import Path
import os

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import StratifiedShuffleSplit
from sklearn.preprocessing import StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.ensemble import RandomForestClassifier
from xgboost import XGBClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.metrics import accuracy_score
import warnings

warnings.filterwarnings('ignore')

ROOT = Path(__file__).resolve().parent
os.chdir(ROOT)

# 1. Load Data
try:
    df_p = pd.read_excel("dataset/DataSetADHD300_Parent V1.0.xlsx")
    df_t = pd.read_excel("dataset/DataSetADHD300_Teacher V1.0.xlsx")
except FileNotFoundError:
    print("Error: Dataset files not found.")
    exit()

df_p['ID'] = df_p['ID'].astype(str)
df_t['ID'] = df_t['ID'].astype(str)

def get_snap_cols(df):
    cols = [c for c in df.columns if any(x in c.lower() for x in ['inatt', 'hyp', 'odd']) and c[-1].isdigit()]
    return sorted(cols)

snap_cols = get_snap_cols(df_p)

df_p_sub = df_p[['ID'] + snap_cols].copy()
df_t_sub = df_t[['ID'] + snap_cols].copy()

df_p_sub.columns = ['ID'] + [f"{c}_P" for c in snap_cols]
df_t_sub.columns = ['ID'] + [f"{c}_T" for c in snap_cols]

df = pd.merge(df_p_sub, df_t_sub, on='ID', how='inner')

item_cols_p = [f"{c}_P" for c in snap_cols]
item_cols_t = [f"{c}_T" for c in snap_cols]

df[item_cols_p] = df[item_cols_p].apply(pd.to_numeric, errors='coerce')
df[item_cols_t] = df[item_cols_t].apply(pd.to_numeric, errors='coerce')

df['Total_P'] = df[item_cols_p].mean(axis=1) * len(snap_cols)
df['Total_T'] = df[item_cols_t].mean(axis=1) * len(snap_cols)
df['Consensus_Score'] = (df['Total_P'] + df['Total_T']) / 2

threshold = np.percentile(df['Consensus_Score'].dropna(), 60)
df['Target'] = (df['Consensus_Score'] > threshold).astype(int)

X_parent = df[item_cols_p].values
X_teacher = df[item_cols_t].values
X_combined = np.hstack([X_parent, X_teacher])
y = df['Target'].values

feature_sets = {
    'Parent': X_parent,
    'Teacher': X_teacher,
    'Combined': X_combined
}

models = {
    'LR': LogisticRegression(max_iter=1000),
    'SVM': SVC(kernel='rbf', probability=True),
    'RF': RandomForestClassifier(n_estimators=100),
    'XGB': XGBClassifier(use_label_encoder=False, eval_metric='logloss'),
    'MLP': MLPClassifier(hidden_layer_sizes=(100,), max_iter=500)
}

train_fractions = [0.2, 0.4, 0.6, 0.8, 1.0]
n_repeats = 10

# Store results as records for plotting/tables
# format: {'Fraction': [], 'Model': [], 'FeatureSet': [], 'Accuracy': []}
records = []

print("Starting Learning Curve Experiment...")

for r in range(n_repeats):
    # Base split: 15% testing, 85% training pool
    sss = StratifiedShuffleSplit(n_splits=1, test_size=0.15, random_state=r)
    base_train_idx, test_idx = next(sss.split(X_combined, y))
    
    # We will subsample from base_train_idx
    X_train_pool_comb = X_combined[base_train_idx]
    y_train_pool = y[base_train_idx]
    
    for frac in train_fractions:
        print(f"  Rep {r+1}/10, Fraction {frac*100}%")
        
        if frac == 1.0:
            train_idx = base_train_idx
        else:
            # Subsample the pool
            # We use test_size as 1 - frac because we want to *keep* 'frac' of the train pool
            sss_sub = StratifiedShuffleSplit(n_splits=1, test_size=1.0 - frac, random_state=r)
            idx_sub_keep, _ = next(sss_sub.split(X_train_pool_comb, y_train_pool))
            # Map back to original indices
            train_idx = base_train_idx[idx_sub_keep]
            
        for fs_name, X in feature_sets.items():
            X_train, X_test = X[train_idx], X[test_idx]
            y_train, y_test = y[train_idx], y[test_idx]
            
            imputer = SimpleImputer(strategy='mean')
            scaler = StandardScaler()
            
            X_train = scaler.fit_transform(imputer.fit_transform(X_train))
            X_test = scaler.transform(imputer.transform(X_test))
            
            for m_name, model in models.items():
                clf = model # simple fit overwrites state
                clf.fit(X_train, y_train)
                pred = clf.predict(X_test)
                acc = accuracy_score(y_test, pred)
                
                records.append({
                    'Repetition': r,
                    'Fraction': frac * 100, # as percentage
                    'Model': m_name,
                    'FeatureSet': fs_name,
                    'Accuracy': acc * 100 # as percentage
                })

results_df = pd.DataFrame(records)
results_df.to_csv('learning_curve_results.csv', index=False)

# ----------------- PLOTTING -----------------
# We want to show:
# 1) Combined model stability across training sizes (Comparing LR vs MLP/XGB)
# 2) The single-view vs combined-view gap persists

sns.set_theme(style="whitegrid")
fig, axes = plt.subplots(1, 2, figsize=(14, 5))

# Plot 1: Model Stability within "Combined" Feature Set
combined_df = results_df[results_df['FeatureSet'] == 'Combined']
sns.lineplot(
    data=combined_df,
    x='Fraction', y='Accuracy', hue='Model', err_style='band', 
    ax=axes[0], marker='o', ci='sd'
)
axes[0].set_title('A: Model Stability in Combined-View Setting')
axes[0].set_xlabel('Training Data Fraction (%)')
axes[0].set_ylabel('Recovery Accuracy (%)')
axes[0].set_ylim(70, 100)
axes[0].legend(title='Model')

# Plot 2: Single vs Combined Degradation (Using LR as representative)
lr_df = results_df[results_df['Model'] == 'LR']
sns.lineplot(
    data=lr_df,
    x='Fraction', y='Accuracy', hue='FeatureSet', err_style='band',
    ax=axes[1], marker='s', ci='sd',
    palette={'Combined': 'green', 'Parent': 'blue', 'Teacher': 'red'}
)
axes[1].set_title('B: Information Recovery Gap persists across sample sizes (LR)')
axes[1].set_xlabel('Training Data Fraction (%)')
axes[1].set_ylabel('Recovery Accuracy (%)')
axes[1].set_ylim(60, 100)
axes[1].legend(title='Feature Set')

plt.tight_layout()
plt.savefig('Figures/learning_curve.pdf', dpi=300, bbox_inches='tight')
print("Saved plot to Figures/learning_curve.pdf")

# Generate LaTeX Summary Table for Appendix
agg_df = results_df.groupby(['Fraction', 'Model', 'FeatureSet'])['Accuracy'].agg(['mean', 'std']).reset_index()

# Format as string for the table
agg_df['Mean_SD'] = agg_df.apply(lambda row: f"{row['mean']:.1f} \\pm {row['std']:.1f}", axis=1)

# Pivot to get models as rows and fractions as columns (for just Combined?)
# Or feature sets x models?
# The user wants "appendix table สรุป mean ± SD"
# A clean table might show Models -> FeatureSets -> Fractions
pivot_df = agg_df.pivot_table(index=['Model', 'FeatureSet'], columns='Fraction', values='Mean_SD', aggfunc='first')
pivot_df.to_csv('learning_curve_latex_table.csv')

def generate_latex_table(pivot_df):
    tex = "\\begin{table}[H]\n\\centering\n\\small\n"
    tex += "\\caption{Learning Curve Results: Recovery Accuracy (Mean $\\pm$ SD \\%) across varying training data fractions (10 repeated splits).}\n"
    tex += "\\begin{tabular}{llccccc}\n\\toprule\n"
    tex += "& & \\multicolumn{5}{c}{Training Data Fraction} \\\\\n"
    tex += "\\cmidrule(lr){3-7}\n"
    tex += "\\textbf{Model} & \\textbf{Configuration} & \\textbf{20\\%} & \\textbf{40\\%} & \\textbf{60\\%} & \\textbf{80\\%} & \\textbf{100\\%} \\\\\n\\midrule\n"
    
    current_model = ""
    for idx, row in pivot_df.iterrows():
        model, config = idx
        if model != current_model:
            tex += f"\\textbf{{{model}}} "
            current_model = model
            tex += f"& {config} & {row[20.0]} & {row[40.0]} & {row[60.0]} & {row[80.0]} & {row[100.0]} \\\\\n"
        else:
            tex += f"& {config} & {row[20.0]} & {row[40.0]} & {row[60.0]} & {row[80.0]} & {row[100.0]} \\\\\n"
        
        if config == 'Teacher': # Last config in cycle
            tex += "\\addlinespace\n"
            
    tex += "\\bottomrule\n\\end{tabular}\n\\label{tab:learning_curve}\n\\end{table}\n"
    return tex

with open("learning_curve_table.tex", "w") as f:
    f.write(generate_latex_table(pivot_df))
    
print("Saved data to learning_curve_results.csv and learning_curve_table.tex")
