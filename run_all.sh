#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="${SCRIPT_DIR}"

mkdir -p "${REPO_ROOT}/Figures"

echo "[1/8] Main experiment"
python "${REPO_ROOT}/01_run_main_experiment.py"

echo "[2/8] Disagreement analysis"
python "${REPO_ROOT}/02_run_disagreement_analysis.py"

echo "[3/8] Simple baselines"
python "${REPO_ROOT}/03_run_simple_baselines.py"

echo "[4/8] Misspecification simulation"
python "${REPO_ROOT}/04_run_misspecification_simulation.py"

echo "[5/8] Learning curve"
python "${REPO_ROOT}/05_run_learning_curve.py"

echo "[6/8] SHAP plot"
python "${REPO_ROOT}/06_generate_shap_plot.py"

echo "[7/8] Summary figures"
python "${REPO_ROOT}/07_generate_summary_figures.py"

echo "[8/8] Scatterplot"
python "${REPO_ROOT}/08_generate_scatterplot.py"

echo
echo "Reproduction finished. Key outputs are in:"
echo "  ${REPO_ROOT}/Figures"
echo "  ${REPO_ROOT}/*.csv"
echo "  ${REPO_ROOT}/*.tex"
