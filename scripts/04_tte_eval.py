"""Step 4 (W6-8): Target Trial Emulation — review-strategy comparison (G2).

Run: python3 04_tte_eval.py
Input : out/triage/test_scores.csv (fold 10, evaluated once)
Output: out/triage/TTE_table.csv, TTE_bootstrap.csv, TTE_summary.json

Strategies (20% budget primary; 10/30% secondary):
  S1 triage          : top 20% by hgb_all score -> review, rest sign as-is
  S2 random 20%      : random assignment (analytic expectation)
  S3 rule            : best simple rule on fold 9 (rule_stmt_count)
  S4 review all      : every report reviewed
  S5 no review       : no report reviewed
Outcome: residual major discordance per 1,000 non-reviewed reports.
Assumption: reviewed report's discordance is detected (d=1.0 main; d=0.5/0.7/0.9 sensitivity).
"""
import json
import os

import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
TR = os.path.join(ROOT, "out", "triage")
SEED = 20261121
NBOOT = 2000
BUDGETS = [0.10, 0.20, 0.30]


def strategy_metrics(y, score, budget):
    n = len(y)
    k = int(np.ceil(budget * n))
    order = np.argsort(-score, kind="stable")
    tp = int(y[order[:k]].sum())
    npos = int(y.sum())
    return {
        "k": k, "caught": tp, "recall": tp / npos,
        "residual_per1000": (npos - tp) / (n - k) * 1000,
        "nnr": k / tp if tp > 0 else np.nan,
    }


def main():
    te = pd.read_csv(os.path.join(TR, "test_scores.csv"))
    n = len(te)
    y = te["y_discord"].to_numpy().astype(float)
    npos = int(y.sum())
    pid = te["patient_id"].fillna(-1).to_numpy()
    print("test n", n, "npos", npos, "patients", pd.Series(pid).nunique())

    # ---- point estimates at 20% budget ----
    rows = []
    for b in BUDGETS:
        m = strategy_metrics(y, te["score_hgb_all"].to_numpy(), b)
        rows.append(dict(strategy="S1_triage", budget=b, **m))
        m = strategy_metrics(y, te["rule_stmt_count"].to_numpy(), b)
        rows.append(dict(strategy="S3_rule", budget=b, **m))
        k = int(np.ceil(b * n))
        rows.append(dict(strategy="S2_random20", budget=b, k=k,
                         caught=round(b * npos, 1), recall=b,
                         residual_per1000=(npos - b * npos) / (n - k) * 1000,
                         nnr=k / (b * npos)))
        rows.append(dict(strategy="S4_review_all", budget=b, k=n, caught=npos,
                         recall=1.0, residual_per1000=0.0, nnr=n / npos))
        rows.append(dict(strategy="S5_no_review", budget=b, k=0, caught=0,
                         recall=0.0, residual_per1000=npos / n * 1000, nnr=np.nan))
    tab = pd.DataFrame(rows)
    tab.to_csv(os.path.join(TR, "TTE_table.csv"), index=False)

    # ---- patient-level paired bootstrap (20% budget) ----
    rng = np.random.default_rng(SEED)
    uniq, inv = np.unique(pid, return_inverse=True)
    npat = len(uniq)

    s1 = te["score_hgb_all"].to_numpy()
    s3 = te["rule_stmt_count"].to_numpy()
    o1 = np.argsort(-s1, kind="stable")
    o3 = np.argsort(-s3, kind="stable")
    y1, y3 = y[o1], y[o3]
    inv1, inv3 = inv[o1], inv[o3]
    budget = 0.20

    def weighted_metrics(idx_order_y, idx_order_inv, w_pat):
        w = w_pat[idx_order_inv]
        yw = idx_order_y * w
        tot = w.sum()
        nposw = yw.sum()
        cw = np.cumsum(w)
        j = int(np.searchsorted(cw, budget * tot, side="left")) + 1
        j = min(j, len(w))
        tp = yw[:j].sum()
        recall = tp / nposw if nposw > 0 else np.nan
        kw = cw[j - 1]
        residual = (nposw - tp) / (tot - kw) * 1000 if tot > kw else np.nan
        return recall, residual, tp, nposw, tot, kw

    rec = np.empty(NBOOT); res1 = np.empty(NBOOT); res3 = np.empty(NBOOT)
    rec1 = np.empty(NBOOT); rec3 = np.empty(NBOOT)
    for b_i in range(NBOOT):
        draw = rng.integers(0, npat, npat)
        w_pat = np.bincount(draw, minlength=npat).astype(float)
        r1, x1, _, npw, tw, kw = weighted_metrics(y1, inv1, w_pat)
        r3, x3, _, _, _, _ = weighted_metrics(y3, inv3, w_pat)
        rec1[b_i], res1[b_i] = r1, x1
        rec3[b_i], res3[b_i] = r3, x3

    # deltas vs S2 (random, analytic expectation 20% recall; residual = prevalence*1000)
    # and vs S3
    d_rec_random = rec1 - 0.20
    d_rec_rule = rec1 - rec3
    d_res_rule = res1 - res3
    d_res_random = res1 - (npos / n * 1000)

    def ci(a):
        return [float(np.percentile(a, 2.5)), float(np.percentile(a, 97.5))]

    summ = {
        "n_test": n, "n_pos": npos, "n_patients": npat,
        "budget": budget,
        "S1_recall": float(strategy_metrics(y, s1, 0.20)["recall"]),
        "S1_residual": float(strategy_metrics(y, s1, 0.20)["residual_per1000"]),
        "S3_recall": float(strategy_metrics(y, s3, 0.20)["recall"]),
        "S3_residual": float(strategy_metrics(y, s3, 0.20)["residual_per1000"]),
        "delta_recall_vs_random": {"point": float(strategy_metrics(y, s1, 0.20)["recall"] - 0.20),
                                   "ci95": ci(d_rec_random)},
        "delta_recall_vs_rule": {"point": float(strategy_metrics(y, s1, 0.20)["recall"]
                                                 - strategy_metrics(y, s3, 0.20)["recall"]),
                                 "ci95": ci(d_rec_rule)},
        "delta_residual_vs_random": {
            "point": float(strategy_metrics(y, s1, 0.20)["residual_per1000"] - npos / n * 1000),
            "ci95": ci(d_res_random)},
        "delta_residual_vs_rule": {
            "point": float(strategy_metrics(y, s1, 0.20)["residual_per1000"]
                           - strategy_metrics(y, s3, 0.20)["residual_per1000"]),
            "ci95": ci(d_res_rule)},
        "success_criterion": {
            "delta_recall_ge_5pp": bool((strategy_metrics(y, s1, 0.20)["recall"] - 0.20) >= 0.05),
            "or_rel_residual_drop_ge_20pct": bool(
                (strategy_metrics(y, s1, 0.20)["residual_per1000"]
                 / (npos / n * 1000)) <= 0.80),
        },
        "detection_sensitivity_residual": {
            str(d): {
                "S1": float((npos - strategy_metrics(y, s1, 0.20)["caught"] * d)
                            / (n - int(np.ceil(0.2 * n))) * 1000),
                "S3": float((npos - strategy_metrics(y, s3, 0.20)["caught"] * d)
                            / (n - int(np.ceil(0.2 * n))) * 1000),
            } for d in [1.0, 0.9, 0.7, 0.5]
        },
    }
    with open(os.path.join(TR, "TTE_summary.json"), "w") as f:
        json.dump(summ, f, indent=2)

    print("\nTTE 20% budget:")
    print(tab[tab.budget == 0.20].round(1).to_string(index=False))
    print("\nbootstrap summary:")
    print(json.dumps(summ, indent=2))


if __name__ == "__main__":
    main()
