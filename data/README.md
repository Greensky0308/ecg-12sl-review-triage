# Data sources

Neither dataset is redistributed here. Download both from PhysioNet and place
the extracted directories under `data/raw/` with the exact names below.

## PTB-XL v1.0.3

- URL: https://physionet.org/content/ptb-xl/1.0.3/
- DOI: 10.13026/kfzx-aw45
- Contents used: `ptbxl_database.csv`, `scp_statements.csv`, `records100/`
- Expected path: `data/raw/ptb-xl-a-large-publicly-available-electrocardiography-dataset-1.0.3/`
- License: CC BY 4.0 (see the dataset page)
- Size: 21,799 records from 18,869 patients

## PTB-XL+ v1.0.1

- URL: https://physionet.org/content/ptb-xl-plus/1.0.1/
- DOI: 10.13026/g6h6-7g88
- Contents used: `features/12sl_features.csv`, `labels/12sl_statements.csv`
- Expected path: `data/raw/ptb-xl-a-comprehensive-electrocardiographic-feature-dataset-1.0.1/`
- License: CC BY 4.0 (see the dataset page)

The zip archives from PhysioNet extract to these directory names. If a
different name is used, update the `PTBXL` and `PTBXLP` constants at the top of
`scripts/00_audit_ptbxl.py` and `scripts/02_signal_quality.py`.
