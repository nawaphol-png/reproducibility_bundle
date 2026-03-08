from pathlib import Path
import os

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.preprocessing import StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.ensemble import RandomForestClassifier

ROOT = Path(__file__).resolve().parent
os.chdir(ROOT)

# Set style
plt.style.use('default')
sns.set_theme(style="whitegrid")

def generate_figures():
    print("Loading data...")
    df_p = pd.read_excel("dataset/DataSetADHD300_Parent V1.0.xlsx")
    df_t = pd.read_excel("dataset/DataSetADHD300_Teacher V1.0.xlsx")
    
    # Ensure IDs
    df_p['ID'] = df_p['ID'].astype(str)
    df_t['ID'] = df_t['ID'].astype(str)
    
    # SNAP Cols
    def get_snap_cols(df):
        cols = [c for c in df.columns if any(x in c.lower() for x in ['inatt', 'hyp', 'odd']) and c[-1].isdigit()]
        return sorted(cols)

    snap_cols = get_snap_cols(df_p)
    
    # Merge
    df_p_sub = df_p[['ID'] + snap_cols].copy()
    df_t_sub = df_t[['ID'] + snap_cols].copy()
    df_p_sub.columns = ['ID'] + [f"{c}_P" for c in snap_cols]
    df_t_sub.columns = ['ID'] + [f"{c}_T" for c in snap_cols]
    df = pd.merge(df_p_sub, df_t_sub, on='ID', how='inner')
    
    # --- Figure 2: Class Distribution ---
    print("Generating Figure 2 (Class Distribution)...")
    item_cols_p = [f"{c}_P" for c in snap_cols]
    item_cols_t = [f"{c}_T" for c in snap_cols]
    
    df[item_cols_p] = df[item_cols_p].apply(pd.to_numeric, errors='coerce')
    df[item_cols_t] = df[item_cols_t].apply(pd.to_numeric, errors='coerce')
    
    df['Total_P'] = df[item_cols_p].mean(axis=1) * len(snap_cols)
    df['Total_T'] = df[item_cols_t].mean(axis=1) * len(snap_cols)
    df['Consensus_Score'] = (df['Total_P'] + df['Total_T']) / 2
    
    threshold = np.percentile(df['Consensus_Score'].dropna(), 60)
    df['Target'] = (df['Consensus_Score'] > threshold).astype(int)
    
    counts = df['Target'].value_counts().sort_index()
    
    plt.figure(figsize=(6, 5))
    ax = sns.barplot(x=counts.index, y=counts.values, palette=['#4c72b0', '#c44e52'])
    ax.set_xticklabels(['Class 0 (Low)', 'Class 1 (High)'])
    ax.set_ylabel('Number of Samples')
    ax.set_title('Class Distribution (60th Percentile Split)')
    for i, v in enumerate(counts.values):
        ax.text(i, v + 2, str(v), ha='center', fontweight='bold')
    plt.tight_layout()
    plt.savefig('Figures/Figure2.png', dpi=300)
    print("Saved Figures/Figure2.png")
    
    # --- Figure 4: Disagreement Distribution ---
    print("Generating Figure 4 (Disagreement Distribution)...")
    # Impute and Scale for calculation
    imputer = SimpleImputer(strategy='mean')
    scaler = StandardScaler()
    
    X_p = imputer.fit_transform(df[item_cols_p])
    X_t = imputer.fit_transform(df[item_cols_t])
    
    # Scale separately (Population stats)
    Z_p = StandardScaler().fit_transform(X_p)
    Z_t = StandardScaler().fit_transform(X_t)
    
    # Disagreement d_i
    d_i = np.mean(np.abs(Z_p - Z_t), axis=1)
    
    plt.figure(figsize=(7, 5))
    sns.histplot(d_i, bins=20, kde=True, color='#2ca02c')
    plt.xlabel('Inter-Rater Disagreement ($d_i$)')
    plt.title('Distribution of Inter-Rater Disagreement')
    
    # Add tertile lines
    th1 = np.percentile(d_i, 33)
    th2 = np.percentile(d_i, 67)
    plt.axvline(th1, color='k', linestyle='--', label='33rd Percentile')
    plt.axvline(th2, color='k', linestyle=':', label='67th Percentile')
    plt.legend()
    plt.tight_layout()
    plt.savefig('Figures/Figure4.png', dpi=300)
    print("Saved Figures/Figure4.png")
    
    # --- Figure 5: Feature Importance ---
    print("Generating Figure 5 (Feature Importance)...")
    X_combined = np.hstack([X_p, X_t])
    y = df['Target'].values
    
    rf = RandomForestClassifier(n_estimators=100, random_state=42)
    rf.fit(X_combined, y)
    
    importances = rf.feature_importances_
    feature_names = [f"{c} (P)" for c in snap_cols] + [f"{c} (T)" for c in snap_cols]
    
    # Sort
    indices = np.argsort(importances)[::-1][:10] # Top 10
    top_imp = importances[indices]
    top_names = [feature_names[i] for i in indices]
    
    # Color by rater
    palette = []
    for n in top_names:
        if "(P)" in n:
            palette.append('#4c72b0') # Blue for Parent
        else:
            palette.append('#c44e52') # Red for Teacher
            
    plt.figure(figsize=(10, 6))
    sns.barplot(x=top_imp, y=top_names, palette=palette)
    plt.xlabel('Mean Decrease in Impurity (Feature Importance)')
    plt.title('Top 10 Most Important Features (Random Forest)')
    plt.tight_layout()
    plt.savefig('Figures/Figure5.png', dpi=300)
    print("Saved Figures/Figure5.png")

if __name__ == "__main__":
    generate_figures()
