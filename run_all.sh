#!/usr/bin/env bash
# Reproduce every number, table and figure in the paper (~5 min on a laptop CPU).
set -e
cd "$(dirname "$0")"
python3 experiments/tune.py        # DP-SGD hyperparameters on a validation split
python3 experiments/run_main.py    # 432 models: privacy-utility-leakage study
python3 experiments/run_scale.py   # 96 models: data-scale study
python3 experiments/make_figures.py
python3 experiments/make_tables.py
mkdir -p paper/figures && cp figures/*.pdf paper/figures/
echo "Done. Upload the paper/ folder to Overleaf and compile main.tex."
