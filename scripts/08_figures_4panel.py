"""Figures v2: 5 figures x 4 panels (a-d), PDF + TIF.

Run: python3 08_figures_4panel.py
Output: out/figures4/
"""
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.patches import FancyBboxPatch, Patch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
TR = os.path.join(ROOT, "out", "triage")
VAL = os.path.join(ROOT, "out", "validation")
TS = os.path.join(ROOT, "out", "type_specific")
AUD = os.path.join(ROOT, "out", "audit")
OUT = os.path.join(ROOT, "out", "figures4")

plt.rcParams.update({
    "font.family": "Arial", "font.size": 7,
    "axes.labelsize": 7, "axes.titlesize": 7,
    "xtick.labelsize": 6.5, "ytick.labelsize": 6.5,
    "legend.fontsize": 6, "axes.linewidth": 0.6,
    "xtick.major.width": 0.6, "ytick.major.width": 0.6,
    "lines.linewidth": 1.0, "figure.dpi": 150,
    "savefig.bbox": "tight", "pdf.fonttype": 42,
})
OK = {"blue": "#0072B2", "orange": "#E69F00", "green": "#009E73",
      "red": "#D55E00", "purple": "#CC79A7", "sky": "#56B4E9",
      "yellow": "#F0E442", "grey": "#7F7F7F", "black": "#000000"}


def clean(ax):
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)


def panel(ax, letter):
    ax.text(-0.16, 1.05, letter, transform=ax.transAxes, fontsize=8,
            va="bottom", ha="left")


def save(fig, name):
    fig.savefig(os.path.join(OUT, name + ".pdf"))
    fig.savefig(os.path.join(OUT, name + ".tif"), dpi=300)
    plt.close(fig)


def curve_metrics(y, score, budgets):
    y = np.asarray(y)
    n = len(y)
    npos = y.sum()
    order = np.argsort(-score, kind="stable")
    rec, res, nnr = [], [], []
    for b in budgets:
        k = int(np.ceil(b * n))
        tp = y[order[:k]].sum()
        rec.append(tp / npos)
        res.append((npos - tp) / (n - k) * 1000)
        nnr.append(k / tp if tp > 0 else np.nan)
    return np.array(rec), np.array(res), np.array(nnr)


# ------------------------------------------------------------------ Fig1
def fig1():
    fig, axes = plt.subplots(2, 2, figsize=(7.0, 5.6))
    ax = axes[0, 0]
    ax.axis("off")
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    boxes = [
        (0.80, "PTB-XL v1.0.3  ·  21,799 ECGs / 18,869 patients\n+ PTB-XL+ 12SL v243  ·  statements 100% coverage"),
        (0.48, "Patient-disjoint frozen split\nTrain folds 1-8: 17,418 (events 7,379)\nValidation fold 9: 2,183 (962)  ·  Test fold 10: 2,198 (976)"),
        (0.16, "Major discordance = 12SL vs physician\nA miss 2,793  ·  B over 1,266  ·  C swap 5,258  =  9,317 (42.7%)"),
    ]
    for yy, txt in boxes:
        b = FancyBboxPatch((0.03, yy - 0.11), 0.94, 0.22, boxstyle="round,pad=0.02,rounding_size=0.02",
                           fc="#F2F6FB", ec=OK["blue"], lw=0.7)
        ax.add_patch(b)
        ax.text(0.50, yy, txt, ha="center", va="center", fontsize=6.3)
    for y0, y1 in [(0.69, 0.59), (0.37, 0.27)]:
        ax.annotate("", xy=(0.5, y1), xytext=(0.5, y0),
                    arrowprops=dict(arrowstyle="-|>", color=OK["grey"], lw=0.8))
    panel(ax, "a")

    ax = axes[0, 1]
    counts = [2793, 1266, 5258, 4268, 8214]
    names = ["A miss", "B over", "C swap", "agree\nmajor", "agree\nnormal"]
    cols = [OK["red"], OK["orange"], OK["blue"], OK["sky"], OK["grey"]]
    ax.bar(range(5), counts, color=cols)
    for i, v in enumerate(counts):
        ax.text(i, v + 150, f"{v:,}", ha="center", fontsize=5.8)
    ax.set_xticks(range(5))
    ax.set_xticklabels(names, fontsize=5.8)
    ax.set_ylabel("Records")
    clean(ax)
    panel(ax, "b")

    ax = axes[1, 0]
    a = json.load(open(os.path.join(AUD, "audit_summary.json")))
    cp = a["class_prevalence"]
    classes = ["NORM", "MI", "STTC", "CD", "HYP"]
    x = np.arange(len(classes))
    ph = [cp[c]["physician"] for c in classes]
    sl = [cp[c]["12sl"] for c in classes]
    ax.bar(x - 0.18, ph, 0.36, color=OK["blue"], label="physician")
    ax.bar(x + 0.18, sl, 0.36, color=OK["orange"], label="12SL")
    ax.set_xticks(x)
    ax.set_xticklabels(classes)
    ax.set_ylabel("Records with class")
    ax.legend(frameon=False, loc="upper right")
    clean(ax)
    panel(ax, "c")

    ax = axes[1, 1]
    miss = {"CD": 1015, "STTC": 852, "MI": 821, "HYP": 517}
    ks = list(miss.keys())
    vs = list(miss.values())
    ax.bar(range(len(ks)), vs, color=OK["red"])
    for i, v in enumerate(vs):
        ax.text(i, v + 15, str(v), ha="center", fontsize=6)
    ax.set_xticks(range(len(ks)))
    ax.set_xticklabels(ks)
    ax.set_ylabel("Type A misses (records)")
    ax.set_title("Type A misses by missing class", fontsize=6.5)
    clean(ax)
    panel(ax, "d")
    fig.tight_layout(w_pad=2.0, h_pad=1.8)
    save(fig, "Fig1_design_cohort")


# ------------------------------------------------------------------ Fig2
def fig2():
    d = pd.read_csv(os.path.join(TR, "test_scores.csv"))
    y = d["y_discord"].to_numpy()
    budgets = np.arange(0.05, 0.401, 0.025)
    fig, axes = plt.subplots(2, 2, figsize=(7.0, 5.6))

    ax = axes[0, 0]
    for nm, c, ls in [("score_hgb_all", OK["blue"], "-"), ("score_lr_all", OK["sky"], "--"),
                      ("rule_stmt_count", OK["orange"], "-")]:
        r, _, _ = curve_metrics(y, d[nm].to_numpy(), budgets)
        ax.plot(budgets * 100, r * 100, color=c, ls=ls,
                label={"score_hgb_all": "HGB triage", "score_lr_all": "LR",
                       "rule_stmt_count": "best rule"}[nm])
    ax.plot(budgets * 100, budgets * 100, color=OK["grey"], ls=":", label="random")
    ax.axvline(20, color=OK["grey"], lw=0.5, ls="--")
    ax.set_xlabel("Review budget (%)")
    ax.set_ylabel("Recall (%)")
    ax.legend(frameon=False, loc="upper left")
    clean(ax)
    panel(ax, "a")

    ax = axes[0, 1]
    for nm, c, ls, lab in [("score_hgb_all", OK["blue"], "-", "HGB triage"),
                           ("score_lr_all", OK["sky"], "--", "LR"),
                           ("rule_stmt_count", OK["orange"], "-", "best rule")]:
        _, x, _ = curve_metrics(y, d[nm].to_numpy(), budgets)
        ax.plot(budgets * 100, x, color=c, ls=ls, label=lab)
    ax.axhline(y.mean() * 1000, color=OK["grey"], ls=":", label="random")
    ax.axvline(20, color=OK["grey"], lw=0.5, ls="--")
    ax.set_xlabel("Review budget (%)")
    ax.set_ylabel("Residual per 1,000")
    ax.legend(frameon=False, loc="lower left")
    clean(ax)
    panel(ax, "b")

    ax = axes[1, 0]
    mr = pd.read_csv(os.path.join(TR, "model_results.csv"))
    v = mr[(mr["split"] == "test") & (mr["budget"] == 0.20)].sort_values("recall")
    label_map = {"hgb_all": "HGB triage", "lr_all": "Logistic regression",
                 "hgb_base": "HGB (no 12SL numeric)",
                 "rule_stmt_count": "Rule: statement count",
                 "rule_sl_major": "Rule: any 12SL major",
                 "rule_lowcert": "Rule: low certainty",
                 "rule_quality": "Rule: poor signal quality",
                 "rule_random": "Random ranking (one draw)"}
    labs = [label_map.get(m, m) for m in v["model"]]
    cmap = {"hgb_all": OK["blue"], "lr_all": OK["sky"], "hgb_base": OK["green"],
            "rule_stmt_count": OK["orange"], "rule_sl_major": OK["red"],
            "rule_lowcert": OK["purple"], "rule_quality": OK["yellow"],
            "rule_random": OK["black"]}
    cols = [cmap[m] for m in v["model"]]
    ax.barh(range(len(v)), v["recall"] * 100, color=cols)
    ax.set_yticks(range(len(v)))
    ax.set_yticklabels(labs, fontsize=5.6)
    for i, val in enumerate(v["recall"] * 100):
        ax.text(val + 0.8, i, f"{val:.1f}", va="center", fontsize=5.5)
    ax.set_xlabel("Recall at 20% budget (%)")
    ax.set_xlim(0, 50)
    clean(ax)
    panel(ax, "c")

    ax = axes[1, 1]
    for nm, c, ls, lab in [("score_hgb_all", OK["blue"], "-", "HGB triage"),
                           ("rule_stmt_count", OK["orange"], "-", "best rule"),
                           ("rule_random", OK["grey"], ":", "random")]:
        _, _, nnr = curve_metrics(y, d[nm].to_numpy(), budgets)
        ax.plot(budgets * 100, nnr, color=c, ls=ls, label=lab)
    ax.axvline(20, color=OK["grey"], lw=0.5, ls="--")
    ax.set_xlabel("Review budget (%)")
    ax.set_ylabel("Number needed to review (NNR)")
    ax.legend(frameon=False, loc="upper right", bbox_to_anchor=(0.99, 0.78))
    clean(ax)
    panel(ax, "d")

    fig.tight_layout(w_pad=2.0, h_pad=1.8)
    save(fig, "Fig2_primary_performance")


# ------------------------------------------------------------------ Fig3
def fig3():
    tte = json.load(open(os.path.join(TR, "TTE_summary.json")))
    tab = pd.read_csv(os.path.join(TR, "TTE_table.csv"))
    fig, axes = plt.subplots(2, 2, figsize=(7.0, 5.6))

    ax = axes[0, 0]
    b = tab[tab["budget"] == 0.20].copy()
    order = ["S4_review_all", "S1_triage", "S3_rule", "S2_random20", "S5_no_review"]
    names = {"S4_review_all": "all", "S1_triage": "triage", "S3_rule": "rule",
             "S2_random20": "random", "S5_no_review": "none"}
    b = b.set_index("strategy").loc[order].reset_index()
    ax.bar(range(5), b["recall"] * 100,
           color=[OK["green"], OK["blue"], OK["orange"], OK["sky"], OK["red"]])
    for i, v in enumerate(b["recall"] * 100):
        ax.text(i, v + 1.5, f"{v:.0f}", ha="center", fontsize=6)
    ax.set_xticks(range(5))
    ax.set_xticklabels([names[s] for s in b["strategy"]])
    ax.set_ylabel("Recall at 20% budget (%)")
    ax.set_ylim(0, 110)
    clean(ax)
    panel(ax, "a")

    ax = axes[0, 1]
    contrasts = [("Triage vs. rule", tte["delta_recall_vs_rule"]),
                 ("Triage vs. random", tte["delta_recall_vs_random"])]
    for i, (lab, v) in enumerate(contrasts):
        p = v["point"] * 100
        lo, hi = v["ci95"][0] * 100, v["ci95"][1] * 100
        ax.errorbar(p, i, xerr=[[p - lo], [hi - p]], fmt="o", color=OK["blue"],
                    ms=4, capsize=2)
        ax.text(p, i + 0.18, f"{p:+.1f} pp", ha="center", fontsize=6)
    ax.axvline(0, color=OK["grey"], lw=0.5, ls="--")
    ax.axvline(5, color=OK["red"], lw=0.6, ls="--")
    ax.text(5, 1.52, "5 pp threshold", fontsize=5.5, ha="center", color=OK["red"])
    ax.set_yticks(range(len(contrasts)))
    ax.set_yticklabels([c[0] for c in contrasts])
    ax.set_xlabel("Delta recall (percentage points)")
    ax.set_ylim(-0.6, 1.6)
    clean(ax)
    panel(ax, "b")

    ax = axes[1, 0]
    contrasts = [("Triage vs. rule", tte["delta_residual_vs_rule"]),
                 ("Triage vs. random", tte["delta_residual_vs_random"])]
    for i, (lab, v) in enumerate(contrasts):
        p = v["point"]
        lo, hi = v["ci95"]
        ax.errorbar(p, i, xerr=[[p - lo], [hi - p]], fmt="o", color=OK["blue"],
                    ms=4, capsize=2)
        ax.text(p, i + 0.18, f"{p:+.1f}", ha="center", fontsize=6)
    ax.axvline(0, color=OK["grey"], lw=0.5, ls="--")
    ax.set_yticks(range(len(contrasts)))
    ax.set_yticklabels([c[0] for c in contrasts])
    ax.set_xlabel("Delta residual per 1,000")
    ax.set_ylim(-0.6, 1.6)
    clean(ax)
    panel(ax, "c")

    ax = axes[1, 1]
    ds = ["1.0", "0.9", "0.7", "0.5"]
    s1 = [tte["detection_sensitivity_residual"][d]["S1"] for d in ds]
    s3 = [tte["detection_sensitivity_residual"][d]["S3"] for d in ds]
    ax.plot(range(4), s1, "o-", color=OK["blue"], label="triage")
    ax.plot(range(4), s3, "o-", color=OK["orange"], label="rule")
    ax.set_xticks(range(4))
    ax.set_xticklabels(ds)
    ax.set_xlabel("Review detection rate (d)")
    ax.set_ylabel("Residual per 1,000")
    ax.legend(frameon=False, loc="upper left")
    clean(ax)
    panel(ax, "d")

    fig.tight_layout(w_pad=2.0, h_pad=1.8)
    save(fig, "Fig3_TTE_strategies")


# ------------------------------------------------------------------ Fig4
def wilson(k, n, z=1.96):
    if n == 0:
        return np.nan, np.nan
    p = k / n
    den = 1 + z * z / n
    c = (p + z * z / (2 * n)) / den
    h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return c - h, c + h


def fig4():
    fig, axes = plt.subplots(2, 2, figsize=(7.0, 6.0))

    ax = axes[0, 0]
    cal = pd.read_csv(os.path.join(VAL, "calibration_deciles.csv"))
    yerr = 1.96 * np.sqrt(cal["obs_rate"] * (1 - cal["obs_rate"]) / cal["n"])
    ax.errorbar(cal["mean_pred"], cal["obs_rate"], yerr=yerr, fmt="o",
                color=OK["blue"], ms=3, lw=0.8, capsize=1.5)
    ax.plot([0, 1], [0, 1], color=OK["grey"], ls="--", lw=0.6)
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.set_xlabel("Predicted probability")
    ax.set_ylabel("Observed discordance rate")
    clean(ax)
    panel(ax, "a")

    ax = axes[0, 1]
    dca = pd.read_csv(os.path.join(VAL, "dca.csv"))
    ax.plot(dca["threshold"] * 100, dca["net_benefit_model"], color=OK["blue"], label="triage model")
    ax.plot(dca["threshold"] * 100, dca["net_benefit_review_all"], color=OK["orange"],
            ls="--", label="review all")
    ax.axhline(0, color=OK["grey"], ls=":", label="review none")
    ax.set_xlabel("Threshold probability (%)")
    ax.set_ylabel("Net benefit")
    ax.legend(frameon=False, loc="upper right")
    clean(ax)
    panel(ax, "b")

    ax = axes[1, 0]
    sg = pd.read_csv(os.path.join(VAL, "subgroups.csv")).dropna(subset=["recall"]).reset_index(drop=True)
    lo, hi = zip(*[wilson(int(c), int(n)) for c, n in zip(sg["captured"], sg["n_pos"])])
    sg["lo"], sg["hi"] = lo, hi
    sg = sg.sort_values("recall").reset_index(drop=True)
    yy = np.arange(len(sg))
    ax.errorbar(sg["recall"] * 100, yy,
                xerr=[(sg["recall"] - sg["lo"]) * 100, (sg["hi"] - sg["recall"]) * 100],
                fmt="o", color=OK["blue"], ms=2.5, lw=0.7, capsize=1.2)
    ax.axvline(40.7, color=OK["grey"], ls="--", lw=0.6)
    sg_label = {"sex=0": "Male", "sex=1": "Female",
                "age<60": "Age <60 y", "age60-75": "Age 60-75 y", "age>=75": "Age >=75 y",
                "site0": "Site 0", "site1": "Site 1", "site2": "Site 2",
                "site_other": "Other sites",
                "noise_any": "Noise flag present", "noise_none": "No noise flag",
                "year<=1992": "De-identified year <=1992", "year>=1993": "De-identified year >=1993",
                "type_A_miss": "Type A miss", "type_B_over": "Type B over",
                "type_C_swap": "Type C swap"}
    ax.set_yticks(yy)
    ax.set_yticklabels([sg_label.get(x, x) for x in sg["subgroup_type"]], fontsize=5.3)
    ax.set_xlabel("Recall at 20% budget (%)")
    ax.set_xlim(0, 100)
    clean(ax)
    panel(ax, "c")

    ax = axes[1, 1]
    te = json.load(open(os.path.join(VAL, "date_holdout.json")))
    ls = pd.read_csv(os.path.join(VAL, "leave_site_out.csv"))
    sn = json.load(open(os.path.join(VAL, "sensitivity.json")))
    labels = ["Test fold", "Date-based\nholdout", "LOSO\nsite 0", "LOSO\nsite 1", "LOSO\nsite 2",
              "Excl.\npacemaker", "Phys cert\n>=50"]
    vals = [40.68, te["recall20"] * 100] + list(ls["recall"] * 100) + \
           [sn["exclude_pacemaker"]["recall"] * 100, sn["physician_cert_ge50"]["recall"] * 100]
    bar_cols = [OK["blue"], OK["green"], OK["orange"], OK["red"], OK["purple"],
                OK["sky"], OK["yellow"]]
    ax.bar(range(len(vals)), vals, color=bar_cols[:len(vals)])
    ax.axhline(40.68, color=OK["grey"], ls="--", lw=0.6)
    ax.set_xticks(range(len(vals)))
    ax.set_xticklabels(labels, fontsize=4.8)
    for i, v in enumerate(vals):
        ax.text(i, v + 1, f"{v:.1f}", ha="center", fontsize=5.0)
    ax.set_ylabel("Recall at 20% budget (%)")
    ax.set_ylim(0, 55)
    clean(ax)
    panel(ax, "d")

    fig.tight_layout(w_pad=2.0, h_pad=1.8)
    save(fig, "Fig4_validation")


# ------------------------------------------------------------------ Fig5
def fig5():
    ts = pd.read_csv(os.path.join(TS, "type_specific_results.csv"))
    fig, axes = plt.subplots(2, 2, figsize=(7.0, 5.6))

    keys = ["y_A_miss", "y_B_over", "y_C_swap"]
    labs = ["Type A (miss)", "Type B (over)", "Type C (swap)"]
    any_model = [float(ts[(ts.split == "test") & (ts.model_target == "y_discord")
                          & (ts.eval_target == k)]["recall"].iloc[0]) * 100 for k in keys]
    spec_model = [float(ts[(ts.split == "test") & (ts.model_target == k)
                           & (ts.eval_target == k)]["recall"].iloc[0]) * 100 for k in keys]
    type_cols = [OK["red"], OK["orange"], OK["blue"]]
    ax = axes[0, 0]
    x = np.arange(3)
    ax.bar(x - 0.18, any_model, 0.36, color=type_cols, alpha=0.35,
           label="any-discordance model")
    ax.bar(x + 0.18, spec_model, 0.36, color=type_cols, label="type-specific model")
    for xi, v in zip(x - 0.18, any_model):
        ax.text(xi, v + 1.5, f"{v:.0f}", ha="center", fontsize=6)
    for xi, v in zip(x + 0.18, spec_model):
        ax.text(xi, v + 1.5, f"{v:.0f}", ha="center", fontsize=6)
    ax.set_xticks(x)
    ax.set_xticklabels(labs)
    ax.set_ylabel("Recall at 20% budget (%)")
    ax.set_ylim(0, 110)
    handles = [Patch(facecolor="0.75", label="any-discordance model (light)"),
               Patch(facecolor="0.35", label="type-specific model (dark)")]
    ax.legend(handles=handles, frameon=False, loc="upper left")
    clean(ax)
    panel(ax, "a")

    ax = axes[0, 1]
    aurocs = [float(ts[(ts.split == "test") & (ts.model_target == "y_discord")
                       & (ts.eval_target == "y_discord")]["auroc"].iloc[0]),
              float(ts[(ts.split == "test") & (ts.model_target == "y_A_miss")
                       & (ts.eval_target == "y_A_miss")]["auroc"].iloc[0]),
              float(ts[(ts.split == "test") & (ts.model_target == "y_B_over")
                       & (ts.eval_target == "y_B_over")]["auroc"].iloc[0]),
              float(ts[(ts.split == "test") & (ts.model_target == "y_C_swap")
                       & (ts.eval_target == "y_C_swap")]["auroc"].iloc[0])]
    ax.bar(range(4), aurocs, color=[OK["green"], OK["red"], OK["orange"], OK["blue"]])
    for i, v in enumerate(aurocs):
        ax.text(i, v + 0.008, f"{v:.3f}", ha="center", fontsize=5.8)
    ax.set_xticks(range(4))
    ax.set_xticklabels(["Any\n(triage)", "Type A", "Type B", "Type C"], fontsize=6)
    ax.set_ylabel("AUROC")
    ax.set_ylim(0.8, 1.0)
    clean(ax)
    panel(ax, "b")

    ax = axes[1, 0]
    comp = [69, 29, 299]
    ax.bar([0, 1, 2], comp, color=[OK["red"], OK["orange"], OK["blue"]])
    for i, v in enumerate(comp):
        ax.text(i, v + 5, f"{v} ({v / sum(comp) * 100:.0f}%)", ha="center", fontsize=5.8)
    ax.set_xticks([0, 1, 2])
    ax.set_xticklabels(["Type A", "Type B", "Type C"])
    ax.set_ylabel("Captured discordances (top-20% set)")
    clean(ax)
    panel(ax, "c")

    ax = axes[1, 1]
    pairs = []
    for k, lab in zip(keys, ["A", "B", "C"]):
        vv = ts[(ts.model_target == k) & (ts.eval_target == k)]
        pairs.append((lab, float(vv[vv.split == "val"]["recall"].iloc[0]) * 100,
                      float(vv[vv.split == "test"]["recall"].iloc[0]) * 100))
    vv = ts[(ts.model_target == "y_discord") & (ts.eval_target == "y_discord")]
    pairs.append(("Any", float(vv[vv.split == "val"]["recall"].iloc[0]) * 100,
                  float(vv[vv.split == "test"]["recall"].iloc[0]) * 100))
    pt_col = {"A": OK["red"], "B": OK["orange"], "C": OK["blue"], "Any": OK["green"]}
    for lab, a, b in pairs:
        ax.plot(a, b, "o", color=pt_col[lab], ms=4)
        ax.text(a + 1, b + 1, lab, fontsize=6, color=pt_col[lab])
    ax.plot([0, 100], [0, 100], color=OK["grey"], ls="--", lw=0.6)
    ax.set_xlabel("Validation recall (%)")
    ax.set_ylabel("Test recall (%)")
    ax.set_xlim(20, 100)
    ax.set_ylim(20, 100)
    clean(ax)
    panel(ax, "d")

    fig.tight_layout(w_pad=2.0, h_pad=1.8)
    save(fig, "Fig5_type_specific")


def main():
    os.makedirs(OUT, exist_ok=True)
    fig1(); fig2(); fig3(); fig4(); fig5()
    print("saved to", OUT)


if __name__ == "__main__":
    main()
