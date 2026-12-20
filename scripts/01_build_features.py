"""Step 1 (W3): build base feature table (metadata + 12SL statements + 12SL numeric).

Run: python3 01_build_features.py
Outputs under out/features/.
- features_base.csv        metadata + 12SL statement-derived + labels
- 12sl_numeric_features.csv  PTB-XL+ 12SL numeric features keyed by ecg_id
"""
import ast
import os

import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RAW = os.path.join(ROOT, "data", "raw")
PTBXL = os.path.join(RAW, "ptb-xl-a-large-publicly-available-electrocardiography-dataset-1.0.3")
PTBXLP = os.path.join(RAW, "ptb-xl-a-comprehensive-electrocardiographic-feature-dataset-1.0.1")
OUT = os.path.join(ROOT, "out", "features")
AUDIT = os.path.join(ROOT, "out", "audit")

CERT_MIN = 50.0


def parse_ext(x):
    return ast.literal_eval(x)


def main():
    os.makedirs(OUT, exist_ok=True)

    db = pd.read_csv(os.path.join(PTBXL, "ptbxl_database.csv"),
                     usecols=["ecg_id", "patient_id", "age", "sex", "site", "device",
                              "recording_date", "strat_fold", "pacemaker",
                              "baseline_drift", "static_noise", "burst_noise",
                              "electrodes_problems", "extra_beats"])
    db["year"] = pd.to_datetime(db["recording_date"]).dt.year
    db["noise_drift"] = db["baseline_drift"].notna().astype(int)
    db["noise_static"] = db["static_noise"].notna().astype(int)
    db["noise_burst"] = db["burst_noise"].notna().astype(int)
    db["noise_electrode"] = db["electrodes_problems"].notna().astype(int)
    db["extra_beats_flag"] = db["extra_beats"].notna().astype(int)
    db["pacemaker_flag"] = db["pacemaker"].notna().astype(int)
    db = db.drop(columns=["recording_date"])

    # 12SL statements; row order aligns with 12sl_features.csv (verified via HR correlation)
    st = pd.read_csv(os.path.join(PTBXLP, "labels", "12sl_statements.csv"),
                     usecols=["ecg_id", "statements_ext"])
    num = pd.read_csv(os.path.join(PTBXLP, "features", "12sl_features.csv"))
    assert len(st) == len(num), (len(st), len(num))
    assert (num["ecg_id"].values == st["ecg_id"].values).all(), "12SL numeric/statement order mismatch"

    # statement vocabulary frequency for rare statements (<1%)
    all_names = []
    parsed = [parse_ext(x) for x in st["statements_ext"]]
    for pairs in parsed:
        all_names.extend([n.split(";")[0] for n, _ in pairs])
    freq = pd.Series(all_names).value_counts()
    rare = set(freq[freq < 0.01 * len(st)].index)

    rows = []
    for pairs in parsed:
        names = [n for n, _ in pairs]
        base = [n.split(";")[0] for n in names]
        certs = np.array([c for _, c in pairs], dtype=float)
        sfx = [n.split(";")[1] for n in names if ";" in n]
        rows.append({
            "n_stmt": len(pairs),
            "stmt_min_cert": certs.min() if len(certs) else np.nan,
            "stmt_mean_cert": certs.mean() if len(certs) else np.nan,
            "stmt_max_cert": certs.max() if len(certs) else np.nan,
            "stmt_n_lt50": int((certs < CERT_MIN).sum()),
            "stmt_n_ge50": int((certs >= CERT_MIN).sum()),
            "stmt_n_rare": int(sum(b in rare for b in base)),
            "stmt_n_au": int(sum(s == "AU" for s in sfx)),
            "stmt_n_ac": int(sum(s == "AC" for s in sfx)),
        })
    sf = pd.DataFrame(rows)
    sf["ecg_id"] = st["ecg_id"].values

    # Labels from Step 0 audit (frozen)
    case = pd.read_csv(os.path.join(AUDIT, "case_level.csv"))
    for cls in ["NORM", "MI", "STTC", "CD", "HYP"]:
        case[f"sl_{cls}"] = case["sl_classes"].fillna("").apply(lambda s: int(cls in str(s).split(";")))
    case["sl_any_major"] = case[["sl_MI", "sl_STTC", "sl_CD", "sl_HYP"]].max(axis=1)
    case["y_discord"] = case["type"].isin(["A_miss", "B_over", "C_swap"]).astype(int)
    case["y_A_miss"] = (case["type"] == "A_miss").astype(int)
    case["y_B_over"] = (case["type"] == "B_over").astype(int)
    case["y_C_swap"] = (case["type"] == "C_swap").astype(int)

    feat = (case.drop(columns=["phys_classes", "sl_classes"])
            .merge(sf, on="ecg_id", how="left")
            .merge(db[["ecg_id", "noise_drift", "noise_static", "noise_burst",
                       "noise_electrode", "extra_beats_flag", "pacemaker_flag"]],
                   on="ecg_id", how="left"))
    feat.to_csv(os.path.join(OUT, "features_base.csv"), index=False)

    num.to_csv(os.path.join(OUT, "12sl_numeric_features.csv"), index=False)
    print("features_base", feat.shape)
    print("12sl_numeric", num.shape)
    print(feat[["y_discord", "y_A_miss", "y_B_over", "y_C_swap"]].sum().to_dict())
    print("missing numeric cols pct", round(num.isna().mean().mean() * 100, 2), "%")


if __name__ == "__main__":
    main()
