# Reproducibility Bundle

This repository contains the minimal source-code subset needed to reproduce the main analyses and figures used in the manuscript.

## Expected repository layout

Run these scripts inside this repository, which should contain:

- `dataset/DataSetADHD300_Parent V1.0.xlsx`
- `dataset/DataSetADHD300_Teacher V1.0.xlsx`
- `Figures/`

The scripts automatically resolve the repository root from their own file location, so they can be launched from any working directory.

## Quick start

1. Create a Python environment.
2. Install dependencies:

```bash
pip install -r requirements.txt
```

3. Run the full pipeline:

```bash
bash run_all.sh
```

## Recommended run order

If you want to run pieces separately, use this order:

1. `01_run_main_experiment.py`
   - Reproduces the main classification benchmark across Parent, Teacher, Average, and Combined feature sets.
   - Writes the core console output for the manuscript's main performance table and disagreement summary.
2. `02_run_disagreement_analysis.py`
   - Reproduces the logistic-regression disagreement-stratified analysis.
3. `03_run_simple_baselines.py`
   - Reproduces the non-learned score-threshold baselines added for reviewer-facing robustness checks.
   - Writes `simple_baselines_results.csv`.
4. `04_run_misspecification_simulation.py`
   - Reproduces the latent misspecification simulation.
   - Writes `misspecification_table.tex` and `Figures/misspecification_plot.pdf`.
5. `05_run_learning_curve.py`
   - Reproduces the repeated-split learning-curve analysis.
   - Writes `learning_curve_results.csv`, `learning_curve_table.tex`, and `Figures/learning_curve.pdf`.
6. `06_generate_shap_plot.py`
   - Reproduces the SHAP beeswarm visualization for the combined logistic-regression model.
   - Writes `Figures/shap_combined_lr.png`.
7. `07_generate_summary_figures.py`
   - Rebuilds the overview figures derived directly from the real dataset.
   - Writes `Figures/Figure2.png`, `Figures/Figure4.png`, and `Figures/Figure5.png`.
8. `08_generate_scatterplot.py`
   - Reproduces the parent-versus-teacher total-score scatterplot.
   - Writes `Figures/scatterplot_comparison.png` and `Figures/scatterplot_comparison.pdf`.

## What was intentionally excluded

This bundle excludes one-off maintenance scripts, latexdiff helpers, manuscript build scripts, and exploratory inspection utilities because they are not required for scientific reproduction of the reported results.

## Notes for external researchers

- The dataset is not redistributed here; the scripts assume the two Excel files are already available under `dataset/`.
- Most outputs are regenerated in the repository root to keep the run procedure simple for external researchers.
- `xgboost` and `shap` are only needed for the full pipeline. If you only need the core tables, scripts `01` to `05` cover the main quantitative results.
