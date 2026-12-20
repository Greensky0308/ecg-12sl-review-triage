"""Step 4 (W7-10): calibration, DCA, subgroups, sensitivity endpoints, date-based holdout & leave-one-site-out.

Run: python3 05_validation_extras.py
Outputs under out/validation/.
"""
import ast
import json
import os

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss, roc_auc_score

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RAW = os.path.join(ROOT, "data", "raw")
FEAT = os.path.join(ROOT, "out", "features")
TR = os.path.join(ROOT, "out", "triage")
OUT = os.path.join(ROOT, "out", "validation")
SEED = 20261121
BUDGET = 0.20

META_COLS = ["age", "sex", "noise_drift", "noise_static", "noise_burst",
             "noise_electrode", "extra_beats_flag"]
STMT_COLS = ["n_stmt", "stmt_min_cert", "stmt_mean_cert", "stmt_max_cert",
             "stmt_n_lt50", "stmt_n_ge50", "stmt_n_rare", "stmt_n_au", "stmt_n_ac",
             "sl_NORM", "sl_MI", "sl_STTC", "sl_CD", "sl_HYP", "sl_any_major"]
QUAL_COLS = ["q_flat_max", "q_flat_mean", "q_sat_max", "q_snr_min", "q_snr_med",
             "q_rrcv", "q_rpeak_ok"]


def load_all():
    base = pd.read_csv(os.path.join(FEAT, "features_base.csv"))
    num = pd.read_csv(os.path.join(FEAT, "12sl_numeric_features.csv"))
    qual = pd.read_csv(os.path.join(FEAT, "features_quality.csv"))
    df = base.merge(qual, on="ecg_id", how="left").merge(
        num, on="ecg_id", how="left", suffixes=("", "_sl"))
    num_cols = [c for c in num.columns if c != "ecg_id" and c in df.columns]
    return df, num_cols


def budget_metrics(y, score, budget):
    y = np.asarray(y)
    n = len(y)
    k = int(np.ceil(budget * n))
    order = np.argsort(-score, kind="stable")
    tp = int(y[order[:k]].sum())
    npos = int(y.sum())
    return {"k": k, "caught": tp, "n_pos": npos,
            "recall": tp / npos if npos else np.nan,
            "residual_per1000": (npos - tp) / (n - k) * 1000 if n > k else np.nan}


def main():
    os.makedirs(OUT, exist_ok=True)
    df, num_cols = load_all()
    ts = pd.read_csv(os.path.join(TR, "test_scores.csv"))
    te = df[df["strat_fold"] == 10].merge(
        ts[["ecg_id", "score_hgb_all", "score_lr_all", "score_hgb_base",
            "rule_stmt_count"]], on="ecg_id", how="left")
    aud = pd.read_csv(os.path.join(ROOT, "out", "audit", "case_level.csv"),
                      usecols=["ecg_id", "sl_classes"])
    te = te.merge(aud, on="ecg_id", how="left")
    assert te["score_hgb_all"].notna().all()
    y = te["y_discord"].to_numpy()
    p = te["score_hgb_all"].to_numpy()
    print("test n", len(te), "events", int(y.sum()))

    # ---------- calibration ----------
    cal_rows = []
    dec = pd.qcut(pd.Series(p), 10, duplicates="drop")
    g = pd.DataFrame({"p": p, "y": y, "dec": dec}).groupby("dec", observed=True)
    for k, (_, d) in enumerate(g):
        cal_rows.append({"decile": k + 1, "n": len(d), "mean_pred": d["p"].mean(),
                         "obs_rate": d["y"].mean()})
    pd.DataFrame(cal_rows).to_csv(os.path.join(OUT, "calibration_deciles.csv"), index=False)
    eps = 1e-6
    logit = np.log(np.clip(p, eps, 1 - eps) / (1 - np.clip(p, eps, 1 - eps)))
    lr = LogisticRegression(C=1e6, max_iter=1000).fit(logit.reshape(-1, 1), y)
    brier = brier_score_loss(y, p)
    # patient bootstrap for Brier CI
    rng = np.random.default_rng(SEED)
    pid = te["patient_id"].fillna(-1).to_numpy()
    uniq, inv = np.unique(pid, return_inverse=True)
    brier_bs = []
    for _ in range(1000):
        draw = rng.integers(0, len(uniq), len(uniq))
        w = np.bincount(draw, minlength=len(uniq))[inv] > 0
        brier_bs.append(brier_score_loss(y[w], p[w]))
    cal_summary = {
        "brier": float(brier),
        "brier_ci95": [float(np.percentile(brier_bs, 2.5)), float(np.percentile(brier_bs, 97.5))],
        "calibration_slope": float(lr.coef_[0][0]),
        "calibration_intercept": float(lr.intercept_[0]),
        "auroc": float(roc_auc_score(y, p)),
    }
    with open(os.path.join(OUT, "calibration_summary.json"), "w") as f:
        json.dump(cal_summary, f, indent=2)
    print("calibration:", cal_summary)

    # ---------- DCA ----------
    N = len(y)
    dca_rows = []
    for pt in np.arange(0.05, 0.301, 0.01):
        pred = p >= pt
        tp = int((pred & (y == 1)).sum())
        fp = int((pred & (y == 0)).sum())
        nb_model = tp / N - fp / N * (pt / (1 - pt))
        prev = y.mean()
        nb_all = prev - (1 - prev) * (pt / (1 - pt))
        dca_rows.append({"threshold": round(pt, 2), "net_benefit_model": nb_model,
                         "net_benefit_review_all": nb_all, "net_benefit_none": 0.0})
    pd.DataFrame(dca_rows).to_csv(os.path.join(OUT, "dca.csv"), index=False)

    # ---------- subgroups (global top 20% review set) ----------
    k = int(np.ceil(BUDGET * N))
    order = np.argsort(-p, kind="stable")
    top = np.zeros(N, dtype=bool)
    top[order[:k]] = True
    te = te.copy()
    te["in_top"] = top

    def subgroup_table():
        rows = []

        def add(name, mask):
            d = te[mask]
            npos = int(d["y_discord"].sum())
            cap = int((d["in_top"] & (d["y_discord"] == 1)).sum())
            rows.append({"subgroup_type": name,
                         "n": len(d), "n_pos": npos,
                         "captured": cap,
                         "recall": cap / npos if npos else np.nan,
                         "pos_rate": npos / len(d) if len(d) else np.nan})

        add("sex=0", te["sex"] == 0)
        add("sex=1", te["sex"] == 1)
        add("age<60", te["age"] < 60)
        add("age60-75", (te["age"] >= 60) & (te["age"] < 75))
        add("age>=75", te["age"] >= 75)
        add("site0", te["site"] == 0)
        add("site1", te["site"] == 1)
        add("site2", te["site"] == 2)
        add("site_other", ~te["site"].isin([0, 1, 2]))
        add("noise_any", te[["noise_drift", "noise_static", "noise_burst",
                             "noise_electrode"]].sum(axis=1) > 0)
        add("noise_none", te[["noise_drift", "noise_static", "noise_burst",
                              "noise_electrode"]].sum(axis=1) == 0)
        add("year<=1992", te["year"] <= 1992)
        add("year>=1993", te["year"] >= 1993)
        add("type_A_miss", te["type"] == "A_miss")
        add("type_B_over", te["type"] == "B_over")
        add("type_C_swap", te["type"] == "C_swap")
        return pd.DataFrame(rows)

    sg = subgroup_table()
    sg.to_csv(os.path.join(OUT, "subgroups.csv"), index=False)
    print(sg.round(3).to_string(index=False))

    # ---------- sensitivity endpoints ----------
    sens = {}

    # Type A only
    m = budget_metrics(te["y_A_miss"].to_numpy(), p, BUDGET)
    sens["type_A_only"] = m

    # physician certainty >=50 labels (recompute phys50 -> discordance with sl)
    db = pd.read_csv(os.path.join(RAW, "ptb-xl-a-large-publicly-available-electrocardiography-dataset-1.0.3",
                                  "ptbxl_database.csv"), usecols=["ecg_id", "scp_codes"])
    scp = pd.read_csv(os.path.join(RAW, "ptb-xl-a-large-publicly-available-electrocardiography-dataset-1.0.3",
                                   "scp_statements.csv"), index_col=0)
    code2class = {i: r.diagnostic_class for i, r in scp.iterrows()
                  if isinstance(r.diagnostic_class, str)}
    MAJOR = {"MI", "STTC", "CD", "HYP"}
    b = db.merge(te[["ecg_id", "sl_classes", "score_hgb_all"]], on="ecg_id", how="inner")

    def phys50(x):
        d = ast.literal_eval(x)
        return {code2class[c] for c, v in d.items() if v >= 50 and c in code2class}

    def slset(s):
        return set(str(s).split(";")) if isinstance(s, str) and s else set()

    def dtype(phys, sl):
        pm = phys & MAJOR
        sm = sl & MAJOR
        if not pm and not sm:
            return "agree_normal"
        if not pm and sm:
            return "B_over"
        if pm and not sm:
            return "A_miss"
        if pm == sm:
            return "agree_major"
        return "C_swap"

    b["phys50"] = b["scp_codes"].apply(phys50)
    b["slset"] = b["sl_classes"].apply(slset)
    b["type50"] = [dtype(pp, ss) for pp, ss in zip(b["phys50"], b["slset"])]
    y50 = b["type50"].isin(["A_miss", "B_over", "C_swap"]).to_numpy().astype(int)
    sens["physician_cert_ge50"] = budget_metrics(y50, b["score_hgb_all"].to_numpy(), BUDGET)

    # exclude pacemaker
    keep = te["pacemaker_flag"].to_numpy() == 0
    sens["exclude_pacemaker"] = budget_metrics(y[keep], p[keep], BUDGET)
    sens["only_pacemaker_n"] = int((~keep).sum())

    with open(os.path.join(OUT, "sensitivity.json"), "w") as f:
        json.dump(sens, f, indent=2)
    print("sensitivity:", json.dumps(sens, indent=2))

    # ---------- date-based held-out split ----------
    db2 = pd.read_csv(os.path.join(RAW, "ptb-xl-a-large-publicly-available-electrocardiography-dataset-1.0.3",
                                   "ptbxl_database.csv"), usecols=["ecg_id", "recording_date"])
    db2["recording_date"] = pd.to_datetime(db2["recording_date"])
    # patient-level first recording date
    pd_map = df[["ecg_id", "patient_id"]].merge(db2, on="ecg_id")
    pdate = pd_map.groupby("patient_id")["recording_date"].min()
    cut = pdate.quantile(0.80)
    ext_patients = set(pdate[pdate >= cut].index)
    ext_mask = df["patient_id"].isin(ext_patients).to_numpy()
    tr = df[~ext_mask]
    ex = df[ext_mask]
    feat_cols = META_COLS + STMT_COLS + QUAL_COLS + num_cols
    gb = HistGradientBoostingClassifier(random_state=SEED, max_iter=250, learning_rate=0.06,
                                        early_stopping=False)
    gb.fit(tr[feat_cols].astype(float), tr["y_discord"].to_numpy())
    pext = gb.predict_proba(ex[feat_cols].astype(float))[:, 1]
    yext = ex["y_discord"].to_numpy()
    te_ext = {
        "n_train": int(len(tr)), "n_ext": int(len(ex)),
        "n_ext_events": int(yext.sum()),
        "n_ext_patients": int(ex["patient_id"].nunique()),
        "ext_first_date_cutoff": str(cut.date()), "ext_year_min": int(ex["year"].min()),
        "ext_prevalence": float(yext.mean()),
        "recall20": budget_metrics(yext, pext, BUDGET)["recall"],
        "residual20": budget_metrics(yext, pext, BUDGET)["residual_per1000"],
        "auroc": float(roc_auc_score(yext, pext)),
    }
    with open(os.path.join(OUT, "date_holdout.json"), "w") as f:
        json.dump(te_ext, f, indent=2)
    print("date-based holdout:", json.dumps(te_ext, indent=2))

    # ---------- leave-one-site-out for top 3 sites ----------
    loso = []
    for s in [0.0, 1.0, 2.0]:
        mask = df["site"].to_numpy() == s
        if mask.sum() < 200:
            continue
        gb = HistGradientBoostingClassifier(random_state=SEED, max_iter=250,
                                            learning_rate=0.06, early_stopping=False)
        gb.fit(df.loc[~mask, feat_cols].astype(float), df.loc[~mask, "y_discord"].to_numpy())
        ps = gb.predict_proba(df.loc[mask, feat_cols].astype(float))[:, 1]
        ys = df.loc[mask, "y_discord"].to_numpy()
        m = budget_metrics(ys, ps, BUDGET)
        loso.append({"site": s, "n": int(mask.sum()), "n_pos": m["n_pos"],
                     "recall": m["recall"], "residual": m["residual_per1000"],
                     "auroc": float(roc_auc_score(ys, ps))})
    pd.DataFrame(loso).to_csv(os.path.join(OUT, "leave_site_out.csv"), index=False)
    print(pd.DataFrame(loso).round(3).to_string(index=False))


if __name__ == "__main__":
    main()
