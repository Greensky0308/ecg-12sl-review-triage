#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
python3 scripts/00_audit_ptbxl.py
python3 scripts/01_build_features.py
python3 scripts/02_signal_quality.py
python3 scripts/03_triage_eval.py
python3 scripts/04_tte_eval.py
python3 scripts/05_validation_extras.py
python3 scripts/06_type_specific.py
python3 scripts/09_ablation.py
python3 scripts/10_baseline_entropy.py
python3 scripts/11_tiers_importance.py
python3 scripts/08_figures_4panel.py
python3 scripts/12_fig6_extra.py
