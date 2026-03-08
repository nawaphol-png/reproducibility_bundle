from pathlib import Path
import os

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import StratifiedShuffleSplit
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score
import warnings

warnings.filterwarnings('ignore')

ROOT = Path(__file__).resolve().parent
os.chdir(ROOT)

def simulate_data(n=3000, scenario='baseline', seed=42):
    rng = np.random.default_rng(seed)
    z = rng.normal(0, 1, size=n)
    
    if scenario == 'baseline':
        P = z + rng.normal(0, 0.5, size=n)
        T = z + rng.normal(0, 0.5, size=n)
    elif scenario == 'asym_mod':
        P = z + rng.normal(0, 0.8, size=n)
        T = z + rng.normal(0, 0.3, size=n)
    elif scenario == 'asym_strong':
        P = z + rng.normal(0, 1.2, size=n)
        T = z + rng.normal(0, 0.2, size=n)
    elif scenario == 'asym_rev':
        P = z + rng.normal(0, 0.2, size=n)
        T = z + rng.normal(0, 1.2, size=n)
    elif scenario == 'nonlinear':
        P = np.tanh(z) + rng.normal(0, 0.4, size=n)
        T = z + rng.normal(0, 0.4, size=n)
    else:
        raise ValueError("Unknown scenario")
        
    d = np.abs(P - T)
    return z, P, T, d

def get_target(z, z_train, pct=60):
    thr = np.percentile(z_train, pct)
    y = (z > thr).astype(int)
    return y

scenarios = {
    'Baseline (Linear, \u03c3_P=0.5, \u03c3_T=0.5)': 'baseline',
    'Mod. Asym (Linear, \u03c3_P=0.8, \u03c3_T=0.3)': 'asym_mod',
    'Strong Asym (Linear, \u03c3_P=1.2, \u03c3_T=0.2)': 'asym_strong',
    'Reverse Asym (Linear, \u03c3_P=0.2, \u03c3_T=1.2)': 'asym_rev',
    'Non-Linear (P=tanh(z), \u03c3=0.4)': 'nonlinear'
}

n_repeats = 10
results = []
plot_data = []

print("Running Misspecification Simulations...")

for split_id in range(n_repeats):
    print(f"  Split {split_id+1}/{n_repeats}...")
    for label, key in scenarios.items():
        # Generate data fresh per split to avoid any correlation, but use split_id as seed for consistency
        z, P, T, _ = simulate_data(n=3000, scenario=key, seed=split_id*100)
        
        # We need a stable stratification label just for splitting
        y_strat = (z > np.median(z)).astype(int)
        
        sss = StratifiedShuffleSplit(n_splits=1, test_size=0.15, random_state=split_id)
        train_idx, test_idx = next(sss.split(np.zeros_like(z), y_strat))
        
        # Get target from train percentile
        y = get_target(z, z[train_idx], pct=60)
        
        X_p = P.reshape(-1, 1)
        X_t = T.reshape(-1, 1)
        X_c = np.stack([P, T], axis=1)
        
        features = {'Parent': X_p, 'Teacher': X_t, 'Combined': X_c}
        
        # Compute Disagreement (using standardized features for robust distance)
        scaler_p = StandardScaler().fit(X_p[train_idx])
        scaler_t = StandardScaler().fit(X_t[train_idx])
        
        Z_p_train = scaler_p.transform(X_p[train_idx]).flatten()
        Z_t_train = scaler_t.transform(X_t[train_idx]).flatten()
        d_train = np.abs(Z_p_train - Z_t_train)
        
        Z_p_test = scaler_p.transform(X_p[test_idx]).flatten()
        Z_t_test = scaler_t.transform(X_t[test_idx]).flatten()
        d_test = np.abs(Z_p_test - Z_t_test)
        
        th1 = np.percentile(d_train, 33)
        th2 = np.percentile(d_train, 67)
        
        bins = np.full_like(d_test, 1, dtype=int)
        bins[d_test <= th1] = 0
        bins[d_test >= th2] = 2
        bin_names = {0: 'Low', 1: 'Medium', 2: 'High'}
        
        for config_name, X in features.items():
            X_train = StandardScaler().fit_transform(X[train_idx])
            X_test_scaled = StandardScaler().fit(X[train_idx]).transform(X[test_idx])
            
            lr = LogisticRegression(max_iter=1000)
            lr.fit(X_train, y[train_idx])
            preds = lr.predict(X_test_scaled)
            
            # Overall accuracy
            overall_acc = accuracy_score(y[test_idx], preds) * 100
            
            # Bin accuracy
            for b_idx, b_name in bin_names.items():
                mask = (bins == b_idx)
                if np.sum(mask) > 0:
                    b_acc = accuracy_score(y[test_idx][mask], preds[mask]) * 100
                else:
                    b_acc = np.nan
                
                results.append({
                    'Scenario': label,
                    'Split': split_id,
                    'Configuration': config_name,
                    'Disagreement': b_name,
                    'Accuracy': b_acc
                })
                
                # We need data for plotting the single representative curve.
                # Average across splits will be calculated from results DF automatically by seaborn.

df_results = pd.DataFrame(results)

# Generate Summary Table
agg_df = df_results.groupby(['Scenario', 'Configuration', 'Disagreement'])['Accuracy'].agg(['mean', 'std']).reset_index()
agg_df['Mean_SD'] = agg_df.apply(lambda row: f"{row['mean']:.1f} \\pm {row['std']:.1f}", axis=1)

# Pivot to Wide Format
pivot_df = agg_df.pivot_table(index=['Scenario', 'Configuration'], columns='Disagreement', values='Mean_SD', aggfunc='first')
pivot_df = pivot_df[['Low', 'Medium', 'High']]

print("\n--- Summary Table ---")
print(pivot_df)

# Write LaTeX Table
def generate_latex_table(pivot_df):
    tex = "\\begin{table}[H]\n\\centering\n\\small\n"
    tex += "\\caption{Misspecification Sensitivity Analysis: Recovery Accuracy (Mean $\\pm$ SD \\%) under varying latent generative models.}\n"
    tex += "\\begin{tabular}{llccc}\n\\toprule\n"
    tex += "& & \\multicolumn{3}{c}{Inter-Rater Disagreement Regime} \\\\\n"
    tex += "\\cmidrule(lr){3-5}\n"
    tex += "\\textbf{Scenario} & \\textbf{Configuration} & \\textbf{Low} & \\textbf{Medium} & \\textbf{High} \\\\\n\\midrule\n"
    
    current_scenario = ""
    # Sort scenarios conceptually
    order = ['Baseline (Linear, \u03c3_P=0.5, \u03c3_T=0.5)', 
             'Mod. Asym (Linear, \u03c3_P=0.8, \u03c3_T=0.3)',
             'Strong Asym (Linear, \u03c3_P=1.2, \u03c3_T=0.2)',
             'Reverse Asym (Linear, \u03c3_P=0.2, \u03c3_T=1.2)',
             'Non-Linear (P=tanh(z), \u03c3=0.4)']
             
    for scen in order:
        tex += f"\\multicolumn{{5}}{{l}}{{\\textit{{{scen}}}}} \\\\\n"
        for conf in ['Combined', 'Parent', 'Teacher']:
            val_low = pivot_df.loc[(scen, conf), 'Low']
            val_med = pivot_df.loc[(scen, conf), 'Medium']
            val_high = pivot_df.loc[(scen, conf), 'High']
            tex += f"& {conf} & {val_low} & {val_med} & {val_high} \\\\\n"
        tex += "\\addlinespace\n"
            
    tex += "\\bottomrule\n\\end{tabular}\n\\label{tab:misspecification}\n\\end{table}\n"
    # fix greek letters for latex
    tex = tex.replace('\u03c3', '$\\sigma$')
    return tex

with open("misspecification_table.tex", "w") as f:
    f.write(generate_latex_table(pivot_df))

# Plotting Panel A: Strong Asymmetric, Panel B: Non-Linear
sns.set_theme(style="whitegrid")
fig, axes = plt.subplots(1, 2, figsize=(16, 5))

def plot_panel(ax, scenario_key, title):
    data = df_results[df_results['Scenario'] == scenario_key]
    sns.lineplot(
        data=data, x='Disagreement', y='Accuracy', hue='Configuration', 
        marker='o', err_style='band', ax=ax,
        palette={'Combined': 'green', 'Parent': 'blue', 'Teacher': 'red'},
        sort=False # preserve Low, Medium, High order
    )
    # Reorder X axis explicitly
    ax.set_xticks([0, 1, 2])
    ax.set_xticklabels(['Low', 'Medium', 'High'])
    ax.set_title(title)
    ax.set_ylabel('Recovery Accuracy (%)')
    ax.set_xlabel('Disagreement Regime')
    ax.legend(title='Features')

# Ensure Disagreement is categorical with correct order
df_results['Disagreement'] = pd.Categorical(df_results['Disagreement'], categories=['Low', 'Medium', 'High'], ordered=True)

plot_panel(axes[0], 'Strong Asym (Linear, \u03c3_P=1.2, \u03c3_T=0.2)', 'A: Strong Asymmetric Noise')
plot_panel(axes[1], 'Non-Linear (P=tanh(z), \u03c3=0.4)', 'B: Non-Linear Observation')

# Fix legend
handles, labels = axes[0].get_legend_handles_labels()
axes[0].get_legend().remove()
axes[1].get_legend().remove()
fig.legend(handles, labels, loc='lower center', ncol=3, bbox_to_anchor=(0.5, -0.05))

plt.tight_layout()
plt.savefig('Figures/misspecification_plot.pdf', dpi=300, bbox_inches='tight')
print("Saved artifacts.")
