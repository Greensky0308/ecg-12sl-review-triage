"""Fig6 extra analyses (ablation / tiers / permutation importance / baseline entropy).

Run: python3 12_fig6_extra.py -> out/figures4/Fig6_extra_analyses.{pdf,tif}
"""
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, "out", "figures4")
ABL = os.path.join(ROOT, "out", "ablation")
TI = os.path.join(ROOT, "out", "tiers_importance")
BE = os.path.join(ROOT, "out", "baseline_entropy")

plt.rcParams.update({
    "font.family": "Arial", "font.size": 7, "axes.labelsize": 7,
    "xtick.labelsize": 6.3, "ytick.labelsize": 6.3, "legend.fontsize": 6,
    "axes.linewidth": 0.6, "xtick.major.width": 0.6, "ytick.major.width": 0.6,
    "savefig.bbox": "tight", "pdf.fonttype": 42,
})
OK = {"blue": "#0072B2", "orange": "#E69F00", "green": "#009E73",
      "red": "#D55E00", "purple": "#CC79A7", "sky": "#56B4E9",
      "grey": "#7F7F7F"}


def clean(ax):
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)


def panel(ax, l):
    ax.text(-0.16, 1.05, l, transform=ax.transAxes, fontsize=8, va="bottom")


def main():
    fig, axes = plt.subplots(2, 2, figsize=(7.2, 6.0))

    # a) ablation
    ax = axes[0, 0]
    a = pd.read_csv(os.path.join(ABL, "ablation_results.csv"))
    a = a[a["split"] == "test"].sort_values("recall")
    names = {"meta+stmt+qual+num (all)": "All features",
             "num_only": "12SL numeric", "num+stmt": "12SL numeric + statements",
             "stmt_only": "12SL statements", "meta+stmt+qual": "No 12SL numeric (base)",
             "stmt+qual": "Statements + quality", "meta_only": "Metadata",
             "qual_only": "Signal quality", "all_minus_stmt": "All minus statements",
             "all_minus_qual": "All minus quality", "all_minus_meta": "All minus metadata"}
    labels = [names.get(x, x) for x in a["feature_set"]]
    pal = ["#0072B2", "#56B4E9", "#009E73", "#E69F00", "#D55E00", "#CC79A7",
           "#CC6677", "#117733", "#332288", "#88CCEE", "#44AA99", "#DDCC77"]
    ax.barh(range(len(a)), a["recall"] * 100, color=pal[:len(a)])
    ax.set_yticks(range(len(a)))
    ax.set_yticklabels(labels, fontsize=5.5)
    ax.set_xlabel("Recall at 20% budget (%)")
    ax.set_xlim(0, 45)
    clean(ax)
    panel(ax, "a")

    # b) tiers on test
    ax = axes[0, 1]
    t = pd.read_csv(os.path.join(TI, "tiers.csv"))
    t = t[t["split"] == "test"].set_index("tier").loc[
        ["must_review", "suggest_review", "can_sign"]].reset_index()
    ax.bar(range(3), t["discord_rate"] * 100,
           color=[OK["red"], OK["orange"], OK["green"]])
    for i, r in t.iterrows():
        ax.text(i, r["discord_rate"] * 100 + 2,
                f"{r['discord_rate'] * 100:.0f}%\nn={int(r['n'])}", ha="center", fontsize=5.8)
    ax.set_xticks(range(3))
    ax.set_xticklabels(["must\nreview", "suggest\nreview", "can\nsign"], fontsize=6)
    ax.set_ylabel("Discordance rate (%)")
    ax.set_ylim(0, 110)
    clean(ax)
    panel(ax, "b")

    # c) group permutation importance
    ax = axes[1, 0]
    gi = json.load(open(os.path.join(TI, "group_importance.json")))["groups"]
    ks = ["num12sl", "stmt", "meta", "qual"]
    vs = [gi[k]["mean_delta_auc"] for k in ks]
    ax.bar(range(4), vs, color=[OK["blue"], OK["orange"], OK["green"], OK["purple"]])
    for i, v in enumerate(vs):
        ax.text(i, v + 0.004, f"{v:.4f}", ha="center", fontsize=5.8)
    ax.set_xticks(range(4))
    ax.set_xticklabels(["12SL numeric", "12SL statements", "metadata", "quality"])
    ax.set_ylabel("Permutation delta AUROC")
    clean(ax)
    panel(ax, "c")

    # d) hgb_all vs hgb_plus_baseline
    ax = axes[1, 1]
    be = pd.read_csv(os.path.join(BE, "baseline_entropy_results.csv"))
    vals = {}
    for m in ["hgb_all", "hgb_plus_baseline"]:
        for sp in ["val", "test"]:
            vals[(m, sp)] = float(be[(be.model == m) & (be.split == sp)]["recall"].iloc[0]) * 100
    x = np.arange(2)
    ax.bar(x - 0.18, [vals[("hgb_all", "val")], vals[("hgb_all", "test")]], 0.36,
           color=OK["orange"], label="HGB triage")
    ax.bar(x + 0.18, [vals[("hgb_plus_baseline", "val")], vals[("hgb_plus_baseline", "test")]],
           0.36, color=OK["blue"], label="+ baseline entropy")
    ax.set_xticks(x)
    ax.set_xticklabels(["Validation fold 9", "Test fold 10"])
    ax.set_ylabel("Recall at 20% budget (%)")
    ax.set_ylim(35, 45)
    ax.legend(frameon=False, loc="upper left")
    clean(ax)
    panel(ax, "d")

    fig.tight_layout(w_pad=2.0, h_pad=1.8)
    fig.savefig(os.path.join(OUT, "Fig6_extra_analyses.pdf"))
    fig.savefig(os.path.join(OUT, "Fig6_extra_analyses.tif"), dpi=300)
    plt.close(fig)
    print("saved Fig6")


if __name__ == "__main__":
    main()
