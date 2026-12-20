"""Exploratory secondary analysis: type-specific triage models (A_miss / B_over / C_swap).

Run: python3 06_type_specific.py
Outputs: out/type_specific/type_specific_results.csv, .json

Motivation: the primary any-discordance model ranks C_swap well but Type A (12SL misses
a major finding, clinically most important) poorly. Test whether a target-specific model
recovers Type A.
"""
import json
import os

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import roc_auc_score

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
FEAT = os.path.join(ROOT, "out", "features")
TR = os.path.join(ROOT, "out", "triage")
OUT = os.path.join(ROOT, "out", "type_specific")
SEED = 20261121
BUDGET = 0.20

META_COLS = ["age", "sex", "noise_drift", "noise_static", "noise_burst",
             "noise_electrode", "extra_beats_flag"]
STMT_COLS = ["n_stmt", "stmt_min_cert", "stmt_mean_cert", "stmt_max_cert",
             "stmt_n_lt50", "stmt_n_ge50", "stmt_n_rare", "stmt_n_au", "stmt_n_ac",
             "sl_NORM", "sl_MI", "sl_STTC", "sl_CD", "sl_HYP", "sl_any_major"]
QUAL_COLS = ["q_flat_max", "q_flat_mean", "q_sat_max", "q_snr_min", "q_snr_med",
             "q_rrcv", "q_rpeak_ok"]


def bm(y, s, b=BUDGET):
    n = len(y)
    k = int(np.ceil(b * n))
    o = np.argsort(-s, kind="stable")
    tp = int(y[o[:k]].sum())
    npos = int(y.sum())
    return {"recall": tp / npos if npos else np.nan,
            "residual_per1000": (npos - tp) / (n - k) * 1000 if n > k else np.nan,
            "k": k, "caught": tp, "n_pos": npos}


def main():
    os.makedirs(OUT, exist_ok=True)
    base = pd.read_csv(os.path.join(FEAT, "features_base.csv"))
    num = pd.read_csv(os.path.join(FEAT, "12sl_numeric_features.csv"))
    qual = pd.read_csv(os.path.join(FEAT, "features_quality.csv"))
    df = base.merge(qual, on="ecg_id", how="left").merge(
        num, on="ecg_id", how="left", suffixes=("", "_sl"))
    num_cols = [c for c in num.columns if c != "ecg_id" and c in df.columns]
    fc = META_COLS + STMT_COLS + QUAL_COLS + num_cols

    tr = df[df["strat_fold"].between(1, 8)]
    va = df[df["strat_fold"] == 9]
    te = df[df["strat_fold"] == 10]

    rows = []
    preds = {}
    for tgt in ["y_discord", "y_A_miss", "y_B_over", "y_C_swap"]:
        gb = HistGradientBoostingClassifier(random_state=SEED, max_iter=250,
                                            learning_rate=0.06, early_stopping=False)
        gb.fit(tr[fc].astype(float), tr[tgt].to_numpy())
        for nm, d in [("val", va), ("test", te)]:
            p = gb.predict_proba(d[fc].astype(float))[:, 1]
            preds[(tgt, nm)] = p
            for tgt_eval in ["y_discord", "y_A_miss", "y_B_over", "y_C_swap"]:
                y = d[tgt_eval].to_numpy()
                m = bm(y, p)
                rows.append({"model_target": tgt, "split": nm, "eval_target": tgt_eval,
                             **m, "auroc": roc_auc_score(y, p) if y.sum() > 0 else np.nan})
    res = pd.DataFrame(rows)
    res.to_csv(os.path.join(OUT, "type_specific_results.csv"), index=False)

    # combined scores on test
    pA = preds[("y_A_miss", "test")]
    pB = preds[("y_B_over", "test")]
    pC = preds[("y_C_swap", "test")]
    pmax = np.maximum.reduce([pA, pB, pC])
    yte = te["y_discord"].to_numpy()
    combo = {
        "max3_any_recall20": bm(yte, pmax)["recall"],
        "max3_any_residual": bm(yte, pmax)["residual_per1000"],
        "scoreA_any_recall20": bm(yte, pA)["recall"],
        "scoreA_any_residual": bm(yte, pA)["residual_per1000"],
        "scoreA_A_recall20": bm(te["y_A_miss"].to_numpy(), pA)["recall"],
        "scoreA_A_residual": bm(te["y_A_miss"].to_numpy(), pA)["residual_per1000"],
        "any_model_A_recall20": bm(te["y_A_miss"].to_numpy(),
                                   preds[("y_discord", "test")])["recall"],
    }
    with open(os.path.join(OUT, "type_specific_summary.json"), "w") as f:
        json.dump(combo, f, indent=2)

    v = res[res["eval_target"] == res["model_target"]]
    print(v[["model_target", "split", "recall", "residual_per1000", "auroc"]]
          .round(3).to_string(index=False))
    print("\ncombo:", json.dumps(combo, indent=2))


if __name__ == "__main__":
    main()
