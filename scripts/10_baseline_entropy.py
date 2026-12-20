"""Baseline physician-label classifier + entropy features.

- 5 binary HGB classifiers predict physician superclass (NORM/MI/STTC/CD/HYP)
  from the full feature set.
- Train-fold probabilities are cross-fitted (GroupKFold by patient) -> OOF.
- Entropy / max-prob / margin derived, added to the triage model (hgb_plus).

Run: python3 10_baseline_entropy.py
Output: out/baseline_entropy/
"""
import json
import os

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GroupKFold

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
FEAT = os.path.join(ROOT, "out", "features")
AUD = os.path.join(ROOT, "out", "audit")
OUT = os.path.join(ROOT, "out", "baseline_entropy")
SEED = 20261121
BUDGET = 0.20
CLASSES = ["NORM", "MI", "STTC", "CD", "HYP"]

META = ["age", "sex", "noise_drift", "noise_static", "noise_burst", "noise_electrode", "extra_beats_flag"]
STMT = ["n_stmt", "stmt_min_cert", "stmt_mean_cert", "stmt_max_cert", "stmt_n_lt50", "stmt_n_ge50",
        "stmt_n_rare", "stmt_n_au", "stmt_n_ac", "sl_NORM", "sl_MI", "sl_STTC", "sl_CD", "sl_HYP",
        "sl_any_major"]
QUAL = ["q_flat_max", "q_flat_mean", "q_sat_max", "q_snr_min", "q_snr_med", "q_rrcv", "q_rpeak_ok"]


def bm(y, s, b=BUDGET):
    y = np.asarray(y)
    n = len(y)
    k = int(np.ceil(b * n))
    o = np.argsort(-s, kind="stable")
    tp = int(y[o[:k]].sum())
    npos = int(y.sum())
    return {"recall": tp / npos, "residual_per1000": (npos - tp) / (n - k) * 1000,
            "auc": roc_auc_score(y, s)}


def hgb():
    return HistGradientBoostingClassifier(random_state=SEED, max_iter=250,
                                          learning_rate=0.06, early_stopping=False)


def main():
    os.makedirs(OUT, exist_ok=True)
    base = pd.read_csv(os.path.join(FEAT, "features_base.csv"))
    num = pd.read_csv(os.path.join(FEAT, "12sl_numeric_features.csv"))
    qual = pd.read_csv(os.path.join(FEAT, "features_quality.csv"))
    aud = pd.read_csv(os.path.join(AUD, "case_level.csv"), usecols=["ecg_id", "phys_classes"])
    df = base.merge(qual, on="ecg_id", how="left").merge(num, on="ecg_id", how="left",
                                                         suffixes=("", "_sl")).merge(
        aud, on="ecg_id", how="left")
    NUM = [c for c in num.columns if c != "ecg_id" and c in df.columns]
    fc = META + STMT + QUAL + NUM

    phys = np.zeros((len(df), 5), dtype=int)
    for i, s in enumerate(df["phys_classes"].fillna("")):
        for j, c in enumerate(CLASSES):
            if c in str(s).split(";"):
                phys[i, j] = 1
    tr_mask = df["strat_fold"].between(1, 8).to_numpy()
    va_mask = (df["strat_fold"] == 9).to_numpy()
    te_mask = (df["strat_fold"] == 10).to_numpy()
    Xtr = df.loc[tr_mask, fc].astype(float)
    Xva = df.loc[va_mask, fc].astype(float)
    Xte = df.loc[te_mask, fc].astype(float)
    ytr = df.loc[tr_mask, "y_discord"].to_numpy()
    yva = df.loc[va_mask, "y_discord"].to_numpy()
    yte = df.loc[te_mask, "y_discord"].to_numpy()
    gtr = df.loc[tr_mask, "patient_id"].to_numpy()

    oof = np.zeros((tr_mask.sum(), 5))
    pva = np.zeros((va_mask.sum(), 5))
    pte = np.zeros((te_mask.sum(), 5))
    gkf = GroupKFold(n_splits=5)
    for j in range(5):
        yy = phys[tr_mask, j]
        for ti, vi in gkf.split(Xtr, yy, gtr):
            m = hgb().fit(Xtr.iloc[ti], yy[ti])
            oof[vi, j] = m.predict_proba(Xtr.iloc[vi])[:, 1]
        mfull = hgb().fit(Xtr, yy)
        pva[:, j] = mfull.predict_proba(Xva)[:, 1]
        pte[:, j] = mfull.predict_proba(Xte)[:, 1]

    def ent_feats(p):
        p = np.clip(p, 1e-6, 1)
        ent = -(p * np.log(p)).sum(axis=1) / np.log(5)
        mx = p.max(axis=1)
        srt = np.sort(p, axis=1)
        margin = srt[:, -1] - srt[:, -2]
        return np.column_stack([p, ent, mx, margin])

    ftr = ent_feats(oof)
    fva = ent_feats(pva)
    fte = ent_feats(pte)
    names = [f"bp_{c}" for c in CLASSES] + ["bp_entropy", "bp_max", "bp_margin"]

    # baseline classifier's own encoding of physician labels: AUROC of entropy as triage score?
    # Use entropy as ranking score for discordance (negative entropy = more uncertain -> higher score)
    base_scores = {"neg_entropy": (-ftr[:, 5], -fva[:, 5], -fte[:, 5]),
                   "max_prob": (ftr[:, 6], fva[:, 6], fte[:, 6])}

    rows = []
    for nm, (str_s, sva, ste) in base_scores.items():
        for split, y, s in [("val", yva, sva), ("test", yte, ste)]:
            rows.append({"model": nm, "split": split, **bm(y, s)})

    # hgb_all baseline and hgb_plus
    m0 = hgb().fit(Xtr, ytr)
    pv0, pt0 = m0.predict_proba(Xva)[:, 1], m0.predict_proba(Xte)[:, 1]
    m1 = hgb().fit(np.hstack([Xtr.to_numpy(), ftr]), ytr)
    pv1 = m1.predict_proba(np.hstack([Xva.to_numpy(), fva]))[:, 1]
    pt1 = m1.predict_proba(np.hstack([Xte.to_numpy(), fte]))[:, 1]
    for nm, pv, pt in [("hgb_all", pv0, pt0), ("hgb_plus_baseline", pv1, pt1)]:
        for split, y, s in [("val", yva, pv), ("test", yte, pt)]:
            rows.append({"model": nm, "split": split, **bm(y, s)})

    res = pd.DataFrame(rows)
    res.to_csv(os.path.join(OUT, "baseline_entropy_results.csv"), index=False)
    print(res.pivot_table(index="model", columns="split",
                          values=["recall", "auc"]).round(3).to_string())

    # also check baseline classifier discrimination for physician classes (sanity)
    auc_cls = {CLASSES[j]: float(roc_auc_score(phys[te_mask, j], pte[:, j]))
               for j in range(5)}
    with open(os.path.join(OUT, "baseline_entropy_summary.json"), "w") as f:
        json.dump({"physician_class_auroc_test": auc_cls,
                   "results": res.to_dict(orient="records")}, f, indent=2)
    print("physician-class AUROC (test):", {k: round(v, 3) for k, v in auc_cls.items()})


if __name__ == "__main__":
    main()
