"""Step 0 audit: PTB-XL v1.0.3 + PTB-XL+ v1.0.1 12SL-physician discordance audit.

Run: python3 00_audit_ptbxl.py
Outputs under out/audit/.
"""
import ast
import collections
import json
import os

import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RAW = os.path.join(ROOT, "data", "raw")
PTBXL = os.path.join(RAW, "ptb-xl-a-large-publicly-available-electrocardiography-dataset-1.0.3")
PTBXLP = os.path.join(RAW, "ptb-xl-a-comprehensive-electrocardiographic-feature-dataset-1.0.1")
OUT = os.path.join(ROOT, "out", "audit")

CERT_MIN = 50.0
MAJOR = ["MI", "STTC", "CD", "HYP"]

# Superclass standing-proxy SNOMED codes for 12SL statements.
# Chosen by agreement with physician diagnostic_class on this dataset.
SNOMED_CLASS = {
    "NORM": {4065279},                                          # ECG normal
    "MI": {4329847},                                            # Myocardial infarction
    "CD": {316999},                                             # Conduction disorder of the heart
    "HYP": {4145489},                                           # Ventricular hypertrophy
    "STTC": {4065390, 4184762, 4064461, 4327859, 4295129, 4180593, 4064882},
}


def parse_pairs(x):
    return ast.literal_eval(x)


def phys_classes(scp_codes, code2class, cert_min=0.0):
    # PTB-XL physician scp certainty is label strength, not a probability:
    # 0 means "no qualifier". Primary analysis keeps any listed code
    # (matches standard PTB-XL superclass counts); cert_min is for sensitivity only.
    d = parse_pairs(scp_codes)
    out = set()
    for code, cert in d.items():
        if cert >= cert_min and code in code2class:
            out.add(code2class[code])
    return out


def sl_classes(ext_snomed):
    codes = {int(a) for a, b in parse_pairs(ext_snomed) if b >= CERT_MIN}
    out = set()
    for cls, ids in SNOMED_CLASS.items():
        if codes & ids:
            out.add(cls)
    return out


def discordance_type(phys, sl):
    pm = phys & set(MAJOR)
    sm = sl & set(MAJOR)
    if not pm and not sm:
        return "agree_normal"
    if not pm and sm:
        return "B_over"
    if pm and not sm:
        return "A_miss"
    if pm == sm:
        return "agree_major"
    return "C_swap"


def main():
    os.makedirs(OUT, exist_ok=True)

    db = pd.read_csv(os.path.join(PTBXL, "ptbxl_database.csv"),
                     usecols=["ecg_id", "patient_id", "age", "sex", "site", "device",
                              "recording_date", "scp_codes", "strat_fold",
                              "pacemaker", "baseline_drift", "static_noise",
                              "burst_noise", "electrodes_problems"])
    scp = pd.read_csv(os.path.join(PTBXL, "scp_statements.csv"), index_col=0)
    code2class = {i: r.diagnostic_class for i, r in scp.iterrows()
                  if isinstance(r.diagnostic_class, str)}
    sl = pd.read_csv(os.path.join(PTBXLP, "labels", "12sl_statements.csv"),
                     usecols=["ecg_id", "statements", "statements_ext_snomed"])

    df = db.merge(sl, on="ecg_id", how="left", indicator=True)
    df["has_12sl"] = df["_merge"] == "both"
    df["phys"] = df["scp_codes"].apply(lambda s: phys_classes(s, code2class))
    ok = df["has_12sl"].fillna(False)
    df["sl"] = None
    df.loc[ok, "sl"] = df.loc[ok, "statements_ext_snomed"].apply(sl_classes)
    df["sl_labelable"] = df["sl"].apply(lambda x: isinstance(x, set) and len(x) > 0
                                        or (isinstance(x, set) and len(x) == 0))
    df["type"] = [
        discordance_type(p, s) if isinstance(s, set) else "no_12sl"
        for p, s in zip(df["phys"], df["sl"])
    ]

    # Sensitivity: physician labels restricted to certainty >= 50
    df["phys50"] = df["scp_codes"].apply(lambda s: phys_classes(s, code2class, CERT_MIN))
    df["type_phys50"] = [
        discordance_type(p, s) if isinstance(s, set) else "no_12sl"
        for p, s in zip(df["phys50"], df["sl"])
    ]
    df["year"] = pd.to_datetime(df["recording_date"]).dt.year

    # Core counts
    n = len(df)
    n12 = int(df["has_12sl"].sum())
    coverage = n12 / n
    n_labelable = int(df["type"].ne("no_12sl").sum())
    types = df.loc[df["type"] != "no_12sl", "type"].value_counts()
    events = int(types.get("A_miss", 0) + types.get("B_over", 0) + types.get("C_swap", 0))

    # Class prevalence both sides
    prev = {}
    for cls in ["NORM"] + MAJOR:
        prev[cls] = {
            "physician": int(df["phys"].apply(lambda s: cls in s).sum()),
            "12sl": int(df["sl"].apply(lambda s: isinstance(s, set) and cls in s).sum()),
        }

    # Test fold 10 composition
    test = df[df["strat_fold"] == 10]
    test_pos = int(test["type"].isin(["A_miss", "B_over", "C_swap"]).sum())

    # Stratification feasibility
    strat = {
        "site_levels": int(df["site"].nunique()),
        "device_levels": int(df["device"].nunique()),
        "date_range": [str(df["year"].min()), str(df["year"].max())],
        "fold10_n": int(len(test)),
        "fold10_events": test_pos,
        "patients": int(df["patient_id"].nunique()),
    }

    summary = {
        "records_total": n,
        "patients_total": int(df["patient_id"].nunique()),
        "records_with_12sl": n12,
        "12sl_coverage": round(coverage, 4),
        "records_labelable": n_labelable,
        "discordance_types": {k: int(v) for k, v in types.items()},
        "major_discordance_events": events,
        "by_fold": {int(k): int(v) for k, v in
                    df[df["type"].isin(["A_miss", "B_over", "C_swap"])]
                    .groupby("strat_fold").size().items()},
        "class_prevalence": prev,
        "stratification": strat,
        "g0": {
            "records_12sl_ge_20000": n12 >= 20000,
            "coverage_ge_90pct": coverage >= 0.90,
            "major_events_ge_300": events >= 300,
        },
    }
    summary["g0_pass"] = all(summary["g0"].values())

    alt = df.loc[df["type_phys50"] != "no_12sl", "type_phys50"].value_counts()
    summary["sensitivity_physician_cert_ge50"] = {
        "discordance_types": {k: int(v) for k, v in alt.items()},
        "major_discordance_events": int(alt.get("A_miss", 0) + alt.get("B_over", 0)
                                        + alt.get("C_swap", 0)),
    }

    with open(os.path.join(OUT, "audit_summary.json"), "w") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)

    keep = ["ecg_id", "patient_id", "age", "sex", "site", "device", "year",
            "strat_fold", "pacemaker", "baseline_drift", "static_noise",
            "burst_noise", "electrodes_problems", "type"]
    case = df[keep].copy()
    case["phys_classes"] = df["phys"].apply(lambda s: ";".join(sorted(s)))
    case["sl_classes"] = df["sl"].apply(
        lambda s: ";".join(sorted(s)) if isinstance(s, set) else "")
    case.to_csv(os.path.join(OUT, "case_level.csv"), index=False)

    # 100-case review sample, stratified by discordance type (max 25/type)
    sample = []
    for t, g in case[case["type"].isin(["A_miss", "B_over", "C_swap", "agree_major",
                                        "agree_normal"])].groupby("type"):
        sample.append(g.sample(n=min(25, len(g)), random_state=20261121))
    pd.concat(sample).to_csv(os.path.join(OUT, "review_sample_100.csv"), index=False)

    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
