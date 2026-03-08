
from pathlib import Path
import os

import pandas as pd
import matplotlib.pyplot as plt
from sklearn.metrics import r2_score
import numpy as np

ROOT = Path(__file__).resolve().parent
os.chdir(ROOT)

# Load data
parent_df = pd.read_excel('dataset/DataSetADHD300_Parent V1.0.xlsx')
teacher_df = pd.read_excel('dataset/DataSetADHD300_Teacher V1.0.xlsx')

# Merge on ID
merged_df = pd.merge(parent_df, teacher_df, on='ID', suffixes=('_P', '_T'))

# Calculate Total Scores
# Summing Inattention, Hyperactivity, and ODD subscales
merged_df['Total_P'] = merged_df['SUMInatt_P'] + merged_df['Hyper_P'] + merged_df['ODD_P']
merged_df['Total_T'] = merged_df['SUMInatt_T'] + merged_df['Hyper_T'] + merged_df['ODD_T']

# Calculate correlation
corr = merged_df['Total_P'].corr(merged_df['Total_T'])
print(f"Correlation: {corr:.3f}")

# Plot
plt.figure(figsize=(8, 8))
plt.scatter(merged_df['Total_P'], merged_df['Total_T'], alpha=0.6, edgecolors='w', s=50, c='blue', label='Data Points')

# Add diagonal line (Perfect Agreement)
max_val = max(merged_df['Total_P'].max(), merged_df['Total_T'].max())
min_val = min(merged_df['Total_P'].min(), merged_df['Total_T'].min())
plt.plot([min_val, max_val], [min_val, max_val], 'r--', label='Perfect Agreement (y=x)')

plt.title('Comparison of Parent and Teacher Total SNAP-IV Scores', fontsize=14)
plt.xlabel('Parent Total Score', fontsize=12)
plt.ylabel('Teacher Total Score', fontsize=12)
plt.legend()
plt.grid(True, linestyle=':', alpha=0.6)

# Add correlation text
plt.text(0.05, 0.95, f'Pearson r = {corr:.2f}', transform=plt.gca().transAxes, 
         fontsize=12, verticalalignment='top', bbox=dict(boxstyle='round', facecolor='white', alpha=0.8))

plt.tight_layout()
plt.savefig('Figures/scatterplot_comparison.png', dpi=300)
plt.savefig('Figures/scatterplot_comparison.pdf')
print("Scatterplot saved to Figures/scatterplot_comparison.png and .pdf")
