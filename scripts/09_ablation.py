"""Feature-group ablation (reviewer-facing): which feature block carries the signal?

Run: python3 09_ablation.py
Output: out/ablation/ablation_results.csv + json
Same HGB config as primary model (max_iter=250, lr=0.06, early_stopping=False, seed 20261121).
"""
import json
import os

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import roc_auc_score

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
FEAT = os.path.join(ROOT, "out", "features")
OUT = os.path.join(ROOT, "out", "ablation")
SEED = 20261121
BUDGET = 0.20

META = ["age", "sex", "noise_drift", "noise_static", "noise_burst", "noise_electrode", "extra_beats_flag"]
STMT = ["n_stmt", "stmt_min_cert", "stmt_mean_cert", "stmt_max_cert", "stmt_n_lt50", "stmt_n_ge50",
        "stmt_n_rare", "stmt_n_au", "stmt_n_ac", "sl_NORM", "sl_MI", "sl_STTC", "sl_CD", "sl_HYP",
        "sl_any_major"]
QUAL = ["q_flat_max", "q_flat_mean", "q_sat_max", "q_snr_min", "q_snr_med", "q_rrcv", "q_rpeak_ok"]


def bm(y, s, b=BUDGET):
    n = len(y)
    k = int(np.ceil(b * n))
    o = np.argsort(-s, kind="stable")
    tp = int(y[o[:k]].sum())
    npos = int(y.sum())
    return {"recall": tp / npos, "residual_per1000": (npos - tp) / (n - k) * 1000,
            "auc": roc_auc_score(y, s)}


def main():
    os.makedirs(OUT, exist_ok=True)
    base = pd.read_csv(os.path.join(FEAT, "features_base.csv"))
    num = pd.read_csv(os.path.join(FEAT, "12sl_numeric_features.csv"))
    qual = pd.read_csv(os.path.join(FEAT, "features_quality.csv"))
    df = base.merge(qual, on="ecg_id", how="left").merge(num, on="ecg_id", how="left",
                                                          suffixes=("", "_sl"))
    NUM = [c for c in num.columns if c != "ecg_id" and c in df.columns]
    tr = df[df["strat_fold"].between(1, 8)]
    va = df[df["strat_fold"] == 9]
    te = df[df["strat_fold"] == 10]

    groups = {
        "meta_only": META,
        "stmt_only": STMT,
        "qual_only": QUAL,
        "stmt+qual": STMT + QUAL,
        "meta+stmt+qual": META + STMT + QUAL,
        "num_only": NUM,
        "num+stmt": NUM + STMT,
        "meta+stmt+qual+num (all)": META + STMT + QUAL + NUM,
        "all_minus_qual": META + STMT + NUM,
        "all_minus_meta": STMT + QUAL + NUM,
        "all_minus_stmt": META + QUAL + NUM,
    }
    rows = []
    for gname, cols in groups.items():
        gb = HistGradientBoostingClassifier(random_state=SEED, max_iter=250,
                                            learning_rate=0.06, early_stopping=False)
        gb.fit(tr[cols].astype(float), tr["y_discord"].to_numpy())
        for split, d in [("val", va), ("test", te)]:
            p = gb.predict_proba(d[cols].astype(float))[:, 1]
            m = bm(d["y_discord"].to_numpy(), p)
            rows.append({"feature_set": gname, "n_features": len(cols), "split": split, **m})
    res = pd.DataFrame(rows)
    res.to_csv(os.path.join(OUT, "ablation_results.csv"), index=False)
    print(res.pivot_table(index="feature_set", columns="split",
                          values=["recall", "auc"]).round(3).to_string())
    with open(os.path.join(OUT, "ablation_summary.json"), "w") as f:
        json.dump(res.to_dict(orient="records"), f, indent=2)


if __name__ == "__main__":
    main()
