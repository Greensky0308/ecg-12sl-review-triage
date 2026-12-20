"""Step 3 (W3-6): baseline rules + triage models + budget evaluation (G1).

Run: python3 03_triage_eval.py
Outputs under out/triage/:
- model_results.csv   per-model budget metrics (fold 9 validation, fold 10 test)
- model_results.json
- test_scores.csv and val_scores.csv

Protocol constants (frozen):
- Split: fold 1-8 train, fold 9 validation, fold 10 test (test evaluated once)
- Budgets: 10% / 20% (primary) / 30%
- Primary label: y_discord (A_miss | B_over | C_swap)
"""
import json
import os

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
FEAT = os.path.join(ROOT, "out", "features")
OUT = os.path.join(ROOT, "out", "triage")
SEED = 20261121
BUDGETS = [0.10, 0.20, 0.30]

META_COLS = ["age", "sex", "noise_drift", "noise_static", "noise_burst",
             "noise_electrode", "extra_beats_flag"]
STMT_COLS = ["n_stmt", "stmt_min_cert", "stmt_mean_cert", "stmt_max_cert",
             "stmt_n_lt50", "stmt_n_ge50", "stmt_n_rare", "stmt_n_au", "stmt_n_ac",
             "sl_NORM", "sl_MI", "sl_STTC", "sl_CD", "sl_HYP", "sl_any_major"]
QUAL_COLS = ["q_flat_max", "q_flat_mean", "q_sat_max", "q_snr_min", "q_snr_med",
             "q_rrcv", "q_rpeak_ok"]


def budget_metrics(y, score, budget):
    y = np.asarray(y)
    n = len(y)
    k = int(np.ceil(budget * n))
    order = np.argsort(-score, kind="stable")
    tp = int(y[order[:k]].sum())
    npos = int(y.sum())
    return {
        "budget": budget, "k": k, "tp": tp, "n_pos": npos,
        "recall": tp / npos if npos else np.nan,
        "residual_per1000": (npos - tp) / (n - k) * 1000 if n > k else np.nan,
        "nnr": k / tp if tp > 0 else np.nan,
    }


def load_data():
    base = pd.read_csv(os.path.join(FEAT, "features_base.csv"))
    num = pd.read_csv(os.path.join(FEAT, "12sl_numeric_features.csv"))
    qual = pd.read_csv(os.path.join(FEAT, "features_quality.csv"))
    df = base.merge(qual, on="ecg_id", how="left").merge(
        num, on="ecg_id", how="left", suffixes=("", "_sl"))
    num_cols = [c for c in num.columns if c != "ecg_id" and c in df.columns]
    return df, num_cols


def main():
    os.makedirs(OUT, exist_ok=True)
    df, num_cols = load_data()
    print("rows", len(df), "numeric 12SL cols", len(num_cols))

    tr = df[df["strat_fold"].between(1, 8)]
    va = df[df["strat_fold"] == 9]
    te = df[df["strat_fold"] == 10]
    for nm, d in [("train", tr), ("val", va), ("test", te)]:
        print(nm, len(d), "discord", int(d["y_discord"].sum()),
              round(d["y_discord"].mean(), 3))

    # ---------------- baseline rules ----------------
    rng = np.random.default_rng(SEED)
    rules = {
        "rule_random": lambda d: rng.random(len(d)),
        "rule_sl_major": lambda d: d["sl_any_major"].fillna(0).to_numpy(float),
        "rule_lowcert": lambda d: -d["stmt_min_cert"].fillna(100).to_numpy(float),
        "rule_quality": lambda d: (d["noise_drift"] + d["noise_static"] + d["noise_burst"]
                                   + d["noise_electrode"] + (1 - d["q_rpeak_ok"])).to_numpy(float),
        "rule_stmt_count": lambda d: (d["n_stmt"].fillna(0) + d["stmt_n_rare"].fillna(0)).to_numpy(float),
    }
    rule_scores = {n: pd.Series(f(df), index=df.index) for n, f in rules.items()}

    def eval_scores(score_series, label_col="y_discord"):
        rows = []
        for nm, d in [("val", va), ("test", te)]:
            y = d[label_col].to_numpy()
            s = np.asarray(score_series.loc[d.index])
            for b in BUDGETS:
                m = budget_metrics(y, s, b)
                m.update({"split": nm, "model": None})
                rows.append(m)
        return pd.DataFrame(rows)

    res = []
    for nm, s in rule_scores.items():
        r = eval_scores(s)
        r["model"] = nm
        res.append(r)

    # best simple rule on validation fold 9 (primary: recall@20%)
    def get_val_recall(model_name):
        r = [x for x in res if x["model"].iloc[0] == model_name][0]
        return float(r[(r["split"] == "val") & (r["budget"] == 0.20)]["recall"].iloc[0])

    best_rule = max(rules.keys(), key=get_val_recall)
    print("\nBest simple rule on fold 9 (recall@20):", best_rule, round(get_val_recall(best_rule), 3))

    # ---------------- triage models ----------------
    feat_cols = META_COLS + STMT_COLS + QUAL_COLS + num_cols
    Xtr = tr[feat_cols].astype(float)
    Xva = va[feat_cols].astype(float)
    Xte = te[feat_cols].astype(float)
    ytr = tr["y_discord"].to_numpy()
    yva = va["y_discord"].to_numpy()
    yte = te["y_discord"].to_numpy()

    models = {}
    # GBDT (HistGradientBoosting) — handles NaN natively
    gb = HistGradientBoostingClassifier(random_state=SEED, max_iter=250, learning_rate=0.06,
                                        early_stopping=False)
    gb.fit(Xtr, ytr)
    models["hgb_all"] = (gb.predict_proba(Xva)[:, 1], gb.predict_proba(Xte)[:, 1])

    # Logistic on imputed+scaled features
    lr = make_pipeline(SimpleImputer(strategy="median"), StandardScaler(),
                       LogisticRegression(max_iter=2000, C=1.0, random_state=SEED))
    lr.fit(Xtr, ytr)
    models["lr_all"] = (lr.predict_proba(Xva)[:, 1], lr.predict_proba(Xte)[:, 1])

    # GBDT without 12SL numeric (statement+quality+meta only)
    f2 = META_COLS + STMT_COLS + QUAL_COLS
    gb2 = HistGradientBoostingClassifier(random_state=SEED, max_iter=250, learning_rate=0.06,
                                         early_stopping=False)
    gb2.fit(tr[f2].astype(float), ytr)
    models["hgb_base"] = (gb2.predict_proba(va[f2].astype(float))[:, 1],
                          gb2.predict_proba(te[f2].astype(float))[:, 1])

    for nm, (pv, pt) in models.items():
        for split_name, d, p in [("val", va, pv), ("test", te, pt)]:
            y = d["y_discord"].to_numpy()
            rows = []
            for b in BUDGETS:
                m = budget_metrics(y, p, b)
                m.update({"split": split_name, "model": nm})
                rows.append(m)
            r = pd.DataFrame(rows)
            r["auroc"] = roc_auc_score(y, p)
            r["auprc"] = average_precision_score(y, p)
            res.append(r)

    out = pd.concat(res, ignore_index=True)
    out.to_csv(os.path.join(OUT, "model_results.csv"), index=False)

    # print concise table at 20% budget
    view = out[out["budget"] == 0.20][["model", "split", "k", "tp", "recall",
                                       "residual_per1000", "nnr"]]
    print("\n20% budget:")
    print(view.pivot_table(index="model", columns="split",
                           values=["recall", "residual_per1000"]).round(3).to_string())

    # save fold-10 scores for downstream TTE
    sc = te[["ecg_id", "patient_id", "strat_fold", "y_discord", "y_A_miss",
             "y_B_over", "y_C_swap"]].copy()
    sc["score_hgb_all"] = models["hgb_all"][1]
    sc["score_lr_all"] = models["lr_all"][1]
    sc["score_hgb_base"] = models["hgb_base"][1]
    for nm, s in rule_scores.items():
        sc[nm] = np.asarray(s.loc[te.index])
    sc.to_csv(os.path.join(OUT, "test_scores.csv"), index=False)

    val_sc = va[["ecg_id", "patient_id", "strat_fold", "y_discord"]].copy()
    val_sc["score_hgb_all"] = models["hgb_all"][0]
    val_sc["score_lr_all"] = models["lr_all"][0]
    val_sc["score_hgb_base"] = models["hgb_base"][0]
    for nm, s in rule_scores.items():
        val_sc[nm] = np.asarray(s.loc[va.index])
    val_sc.to_csv(os.path.join(OUT, "val_scores.csv"), index=False)

    with open(os.path.join(OUT, "model_results.json"), "w") as f:
        json.dump({"best_rule": best_rule,
                   "val_recall20": {k: get_val_recall(k) for k in rules},
                   "n_features": len(feat_cols)}, f, indent=2)
    print("\nbest rule:", best_rule)


if __name__ == "__main__":
    main()
