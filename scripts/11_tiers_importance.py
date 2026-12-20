"""Three-tier thresholds (selected on fold 9) + feature-group permutation importance.

Run: python3 11_tiers_importance.py
Output: out/tiers_importance/
"""
import json
import os

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.inspection import permutation_importance
from sklearn.metrics import roc_auc_score

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
FEAT = os.path.join(ROOT, "out", "features")
TR = os.path.join(ROOT, "out", "triage")
OUT = os.path.join(ROOT, "out", "tiers_importance")
SEED = 20261121

META = ["age", "sex", "noise_drift", "noise_static", "noise_burst", "noise_electrode", "extra_beats_flag"]
STMT = ["n_stmt", "stmt_min_cert", "stmt_mean_cert", "stmt_max_cert", "stmt_n_lt50", "stmt_n_ge50",
        "stmt_n_rare", "stmt_n_au", "stmt_n_ac", "sl_NORM", "sl_MI", "sl_STTC", "sl_CD", "sl_HYP",
        "sl_any_major"]
QUAL = ["q_flat_max", "q_flat_mean", "q_sat_max", "q_snr_min", "q_snr_med", "q_rrcv", "q_rpeak_ok"]


def main():
    os.makedirs(OUT, exist_ok=True)
    va = pd.read_csv(os.path.join(TR, "val_scores.csv"))
    te = pd.read_csv(os.path.join(TR, "test_scores.csv"))

    # ---------- three tiers: thresholds set on fold 9 ----------
    t_high = float(va["score_hgb_all"].quantile(0.90))
    t_low = float(va["score_hgb_all"].quantile(0.50))

    def tier(s):
        return np.where(s >= t_high, "must_review",
                        np.where(s >= t_low, "suggest_review", "can_sign"))

    rows = []
    for nm, d in [("val", va), ("test", te)]:
        d = d.copy()
        d["tier"] = tier(d["score_hgb_all"].to_numpy())
        for t in ["must_review", "suggest_review", "can_sign"]:
            dd = d[d["tier"] == t]
            rows.append({"split": nm, "tier": t, "n": len(dd),
                         "share": len(dd) / len(d),
                         "n_discord": int(dd["y_discord"].sum()),
                         "discord_rate": dd["y_discord"].mean() if len(dd) else np.nan,
                         "share_of_all_discord": dd["y_discord"].sum() / d["y_discord"].sum()})
    tiers = pd.DataFrame(rows)
    tiers.to_csv(os.path.join(OUT, "tiers.csv"), index=False)
    with open(os.path.join(OUT, "thresholds.json"), "w") as f:
        json.dump({"t_low": t_low, "t_high": t_high,
                   "rule": "fold-9 quantiles: must>=p90, suggest p50-p90, can_sign <p50"}, f)
    print("thresholds", t_low, t_high)
    print(tiers[tiers["split"] == "test"].round(3).to_string(index=False))

    # ---------- permutation importance (group-level on test) ----------
    base = pd.read_csv(os.path.join(FEAT, "features_base.csv"))
    num = pd.read_csv(os.path.join(FEAT, "12sl_numeric_features.csv"))
    qual = pd.read_csv(os.path.join(FEAT, "features_quality.csv"))
    df = base.merge(qual, on="ecg_id", how="left").merge(num, on="ecg_id", how="left",
                                                         suffixes=("", "_sl"))
    NUM = [c for c in num.columns if c != "ecg_id" and c in df.columns]
    fc = META + STMT + QUAL + NUM
    tr = df[df["strat_fold"].between(1, 8)]
    tef = df[df["strat_fold"] == 10]
    gb = HistGradientBoostingClassifier(random_state=SEED, max_iter=250,
                                        learning_rate=0.06, early_stopping=False)
    gb.fit(tr[fc].astype(float), tr["y_discord"].to_numpy())
    X = tef[fc].astype(float).to_numpy()
    y = tef["y_discord"].to_numpy()
    base_auc = roc_auc_score(y, gb.predict_proba(X)[:, 1])

    rng = np.random.default_rng(SEED)
    groups = {"meta": META, "stmt": STMT, "qual": QUAL, "num12sl": NUM}
    gimp = {}
    for gname, cols in groups.items():
        idx = [fc.index(c) for c in cols]
        drops = []
        for _ in range(10):
            Xp = X.copy()
            perm = rng.permutation(len(X))
            Xp[:, idx] = Xp[perm][:, idx]
            drops.append(base_auc - roc_auc_score(y, gb.predict_proba(Xp)[:, 1]))
        gimp[gname] = {"mean_delta_auc": float(np.mean(drops)),
                       "sd": float(np.std(drops))}
    with open(os.path.join(OUT, "group_importance.json"), "w") as f:
        json.dump({"base_auc": base_auc, "groups": gimp}, f, indent=2)
    print("group importance:", {k: round(v["mean_delta_auc"], 4) for k, v in gimp.items()})

    # individual permutation importance (1 repeat, test fold)
    pi = permutation_importance(gb, X, y, scoring="roc_auc", n_repeats=1,
                                random_state=SEED, n_jobs=1)
    top = pd.DataFrame({"feature": fc, "delta_auc": pi.importances_mean}).sort_values(
        "delta_auc", ascending=False).head(30)
    top.to_csv(os.path.join(OUT, "top_features.csv"), index=False)
    print(top.head(15).to_string(index=False))


if __name__ == "__main__":
    main()
