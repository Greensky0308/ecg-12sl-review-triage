# Report-level triage of computer-interpreted electrocardiograms

Analysis code for a retrospective target trial emulation that evaluates review
allocation for computer-interpreted 12-lead ECGs. The pipeline uses PTB-XL
v1.0.3 and PTB-XL+ v1.0.1 and performs four tasks: discordance label
construction, feature extraction, triage model training, and strategy
evaluation under fixed review budgets.

## Repository layout

- `scripts/` - analysis and figure scripts (run in the order listed below)
- `data/raw/` - place downloaded public data here (not shipped)
- `out/` - generated intermediate and final outputs (created by the scripts)
- `run_all.sh` - runs the full pipeline in order
- `data/README.md` - data sources, versions and access notes

## Environment

Python 3.10 or later; the reported run used Python 3.14 and scikit-learn 1.8.0.
Install dependencies with:

```bash
pip install -r requirements.txt
```

## Data

The two PhysioNet datasets are obtained directly from their public pages; see
`data/README.md` for links, versions, DOIs and directory names. No patient-level
data are redistributed in this repository.

## Pipeline

```bash
python3 scripts/00_audit_ptbxl.py        # audit + discordance labels -> out/audit/
python3 scripts/01_build_features.py     # statement + measurement features -> out/features/
python3 scripts/02_signal_quality.py     # waveform quality features -> out/features/
python3 scripts/03_triage_eval.py        # baselines + HGB triage model -> out/triage/
python3 scripts/04_tte_eval.py           # target trial emulation -> out/triage/
python3 scripts/05_validation_extras.py  # calibration, DCA, subgroups, date-based holdout and site splits -> out/validation/
python3 scripts/06_type_specific.py      # exploratory type-specific models -> out/type_specific/
python3 scripts/09_ablation.py           # feature-block ablation -> out/ablation/
python3 scripts/10_baseline_entropy.py   # physician-label baseline + entropy features -> out/baseline_entropy/
python3 scripts/11_tiers_importance.py   # three-tier thresholds + permutation importance -> out/tiers_importance/
python3 scripts/08_figures_4panel.py     # 4-panel figures 1-5 -> out/figures4/
python3 scripts/12_fig6_extra.py         # 4-panel Fig6 -> out/figures4/
```

`run_all.sh` executes the same sequence. All random seeds are fixed (20261121).

## Key outputs

- `out/audit/case_level.csv`: per-record labels and discordance types
- `out/features/features_base.csv`, `features_quality.csv`, `12sl_numeric_features.csv`
- `out/triage/model_results.csv`, `test_scores.csv`, `val_scores.csv`
- `out/triage/TTE_table.csv`, `TTE_summary.json`
- `out/validation/`: calibration, DCA, subgroups, sensitivity, date-based holdout and site splits
- `out/type_specific/`: type-specific triage results
- `out/ablation/`, `out/baseline_entropy/`, `out/tiers_importance/`: additional analyses
- `out/figures4/`: four-panel vector and raster files

## Notes

- Records are split with the official `strat_fold` variable (folds 1-8 training,
  fold 9 validation, fold 10 test); test fold 10 is evaluated once.
- The primary outcome is any major discordance between 12SL statements and
  physician labels (Types A, B and C). Secondary analyses are exploratory.
- The code is released under the MIT License.
