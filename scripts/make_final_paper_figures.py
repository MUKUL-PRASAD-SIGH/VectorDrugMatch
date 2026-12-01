"""
scripts/make_final_paper_figures.py - result figures of the paper (final audit, vdm-1.0.0) from committed CSVs only.

    python scripts/make_final_paper_figures.py

Reads  reports/final_audit_20261117/{FINAL_METRICS.csv, DEV_CV_RUNS.csv, COMPARISON_BASELINES.csv, comparison/kge_raw_metrics.csv,
       analysis/performance_by_sparsity.csv, analysis/holdout_by_side_information.csv}
Writes Docs/paper/figures/fig_protocol, fig_holdout_comparison, fig_dev_cv_folds, fig_disease_protocol, fig_sparsity (.png and .pdf)
Nothing is computed beyond means of values in those files.
"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
import numpy as np
import pandas as pd

R = Path(__file__).resolve().parents[1]
A = R / "reports" / "final_audit_20261117"
OUT = R / "Docs" / "paper" / "figures"
OUT.mkdir(parents=True, exist_ok=True)
# Okabe-Ito, fixed per family (colour-blind safe)
FAM = {"deployed": "#D55E00", "component": "#0072B2", "feature": "#E69F00", "kge": "#009E73"}
plt.rcParams.update({"font.size": 8.5, "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "grid.alpha": 0.25,
                     "axes.axisbelow": True})


def save(fig, stem):
    fig.savefig(OUT / f"{stem}.png", dpi=220, bbox_inches="tight")
    fig.savefig(OUT / f"{stem}.pdf", bbox_inches="tight")
    plt.close(fig)


# ---------------------------------------------------------------- protocol schematic
fig, ax = plt.subplots(figsize=(8.4, 3.0))
ax.set_xlim(-1, 101.5); ax.set_ylim(0, 40); ax.axis("off")


def box(x, y, w, h, text, fc, ec="#333333", fs=6.6, bold=False):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.4,rounding_size=1.2", fc=fc, ec=ec, lw=0.8))
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=fs, weight="bold" if bold else "normal", wrap=True)


def arrow(x0, y0, x1, y1):
    ax.annotate("", xy=(x1, y1), xytext=(x0, y0), arrowprops=dict(arrowstyle="-|>", lw=0.9, color="#333333"))


box(0, 26, 24, 12, "PrimeKG\n1,801 drugs with indications\n(9,388 indication pairs)", "#F2F2F2", bold=False)
box(29, 30, 32, 8, "Development: 1,440 drugs\n5 drug-grouped CV folds (all selection)", "#DCEAF7")
box(29, 18, 32, 8, "Locked holdout: 361 drugs\nhashed, evaluated once after freezing", "#FBE3D6")
box(66, 30, 34, 8, "Predeclared selection on validation AP\n-> FROZEN_SELECTION.json", "#DCEAF7")
box(66, 18, 34, 8, "vdm-1.0.0 = rank-average(\nGCN x 5 seeds, cross-fitted GBM)", "#FBE3D6", bold=True)
arrow(24.5, 32, 28.5, 34); arrow(24.5, 30, 28.5, 22)
arrow(61.5, 34, 65.5, 34); arrow(83, 29.5, 83, 26.5); arrow(61.5, 22, 65.5, 22)
box(0, 2, 100, 11, "Leakage controls: no indication edges in message passing  |  held-out pairs removed from contraindication / off-label edges\n"
    "label-derived features cross-fitted by drug  |  negatives never a known pair  |  automated audit before every run (all 161 GPU runs pass)",
    "#FFFFFF", fs=6.6)
save(fig, "fig_protocol")

# ---------------------------------------------------------------- holdout comparison
fm = pd.read_csv(A / "FINAL_METRICS.csv")
fm = fm[fm.tier == "final_holdout"]
cb = pd.read_csv(A / "COMPARISON_BASELINES.csv")
rows = [("vdm-1.0.0 (deployed)", "SELECTED(rankavg[L3_combo+deg_conn_fp_gbm])", "deployed"),
        ("feature GBM (component)", "deg_conn_fp_gbm", "component"), ("GCN (component, 5 seeds)", "gcn_component_per_seed", "component"),
        ("connectivity GBM", "connectivity_gbm", "feature"), ("max Tanimoto", "max_tanimoto", "feature"),
        ("RF + disease profile", "rf_disease_profile", "feature"), ("degree GBM", "degree_gbm", "feature"),
        ("TransE", "TransE", "kge"), ("RotatE", "RotatE", "kge"), ("ComplEx", "ComplEx", "kge"), ("DistMult", "DistMult", "kge")]


def hold(model, st, col):
    r = fm[(fm.model == model) & (fm.candidate_set == st)]
    if len(r):
        return float(r[col].iloc[0])
    r = cb[(cb.method == model) & (cb.stage == f"holdout_{st}")]
    return float(r[col.replace("pr_auc_ap", "pr_auc_ap")].iloc[0])


fig, axes = plt.subplots(1, 2, figsize=(7.2, 3.3), sharey=True)
y = np.arange(len(rows))[::-1]
for ax, st, ttl in ((axes[0], "hard", "Locked holdout, sampled negatives"), (axes[1], "popmatch", "Locked holdout, popularity-matched negatives")):
    ap = [hold(m, st, "pr_auc_ap") for _, m, _ in rows]
    b = ax.barh(y, ap, color=[FAM[f] for *_, f in rows], height=0.7)
    for yi, v in zip(y, ap):
        ax.text(v + 0.008, yi, f"{v:.3f}", va="center", fontsize=6.8)
    ax.set_xlim(0, 0.92); ax.set_title(ttl, fontsize=8.5); ax.set_xlabel("average precision (AP)")
axes[0].set_yticks(y); axes[0].set_yticklabels([n for n, *_ in rows], fontsize=7.2)
handles = [plt.Rectangle((0, 0), 1, 1, color=FAM[k]) for k in FAM]
fig.legend(handles, ["deployed model", "its components", "feature baselines", "KG embeddings"], loc="lower center", ncol=4, fontsize=7,
           frameon=False, bbox_to_anchor=(0.55, -0.1))
save(fig, "fig_holdout_comparison")

# ---------------------------------------------------------------- dev CV per fold
dv = pd.read_csv(A / "DEV_CV_RUNS.csv")
kg = pd.read_csv(A / "comparison" / "kge_raw_metrics.csv")
series = [("vdm-1.0.0 recipe", "rankavg[L3_combo+deg_conn_fp_gbm]", FAM["deployed"], "o"), ("feature GBM", "deg_conn_fp_gbm", FAM["feature"], "s"),
          ("GCN (3 seeds)", "L3_combo", FAM["component"], "D")]
fig, axes = plt.subplots(1, 2, figsize=(7.2, 2.8))
folds = [f"cv_fold{i}" for i in range(5)]
for ax, col, kcol, ttl in ((axes[0], "val_auc", "roc_auc", "ROC-AUC"), (axes[1], "val_ap", "pr_auc_ap", "AP")):
    for name, m, c, mk in series:
        v = dv[dv.model == m].groupby("fold")[col].mean().reindex(folds)
        ax.plot(range(5), v.values, marker=mk, color=c, lw=1.4, ms=4, label=name)
    for name, ls in (("TransE", "--"), ("RotatE", ":"), ("ComplEx", "-."), ("DistMult", (0, (1, 3)))):
        v = kg[(kg.model == name) & (kg.eval_set == "val")].set_index("split").reindex(folds)[kcol]
        ax.plot(range(5), v.values, ls=ls, marker=".", color=FAM["kge"], lw=1.1, label=name)
    ax.set_xticks(range(5)); ax.set_xticklabels([f"fold {i}" for i in range(5)]); ax.set_title(f"Development CV, validation {ttl}", fontsize=8.5)
fig.legend(*axes[0].get_legend_handles_labels(), fontsize=6.8, ncol=7, frameon=False, loc="lower center", bbox_to_anchor=(0.5, -0.08))
save(fig, "fig_dev_cv_folds")

# ---------------------------------------------------------------- disease-disjoint protocol
dz = cb[cb.stage == "disease_test"].set_index("method")
order = [("GCN (3 seeds)", "L3_combo", "component"), ("TransE", "TransE", "kge"), ("RotatE", "RotatE", "kge"), ("DistMult", "DistMult", "kge"),
         ("ComplEx", "ComplEx", "kge"), ("deployed recipe", "rankavg[L3_combo+deg_conn_fp_gbm]", "deployed"),
         ("connectivity GBM", "connectivity_gbm", "feature"), ("feature GBM", "deg_conn_fp_gbm", "feature"),
         ("fingerprint / Tanimoto /\npopularity (3 models)", "max_tanimoto", "feature")]
fig, axes = plt.subplots(1, 2, figsize=(7.2, 3.0), sharey=True)
y = np.arange(len(order))[::-1]
for ax, col, ttl in ((axes[0], "roc_auc", "ROC-AUC"), (axes[1], "pr_auc_ap", "AP")):
    v = [float(dz.loc[m, col]) for _, m, _ in order]
    sd = [float(dz.loc[m, "roc_auc_sd" if col == "roc_auc" else "ap_sd"]) if m in ("L3_combo",) else 0 for _, m, _ in order]
    ax.barh(y, v, xerr=sd, color=[FAM[f] for *_, f in order], height=0.7, error_kw={"lw": 0.8})
    for yi, vi in zip(y, v):
        ax.text(vi + 0.01, yi, f"{vi:.3f}", va="center", fontsize=6.8)
    ax.axvline(0.5 if col == "roc_auc" else 1 / 6, color="#666666", lw=0.8, ls="--")
    ax.set_xlim(0, 1.08); ax.set_title(f"Disease-disjoint test, {ttl}", fontsize=8.5)
axes[0].set_yticks(y); axes[0].set_yticklabels([n for n, *_ in order], fontsize=7.2)
save(fig, "fig_disease_protocol")

# ---------------------------------------------------------------- sparsity strata
sp = pd.read_csv(A / "analysis" / "performance_by_sparsity.csv")
fig, axes = plt.subplots(1, 2, figsize=(7.2, 2.7), sharey=True)
for ax, strat, ttl in ((axes[0], "drug_gene_targets", "by number of drug gene targets"),
                       (axes[1], "disease_training_indications", "by disease training indications")):
    s = sp[sp.stratum == strat]
    x = np.arange(len(s)); w = 0.27
    for k, (c, lab, colr) in enumerate((("auc_selected", "vdm-1.0.0", FAM["deployed"]), ("auc_gcn", "GCN", FAM["component"]),
                                        ("auc_gbm", "feature GBM", FAM["feature"]))):
        ax.bar(x + (k - 1) * w, s[c], w, color=colr, label=lab)
    ax.set_xticks(x); ax.set_xticklabels([r.replace("-inf", "+").replace("0-0", "0") + f"\n(n+={p})" for r, p in zip(s["range"], s["pos"])],
                                         fontsize=6.8)
    ax.set_ylim(0.5, 1.0); ax.set_title(f"Holdout ROC-AUC {ttl}", fontsize=8.2)
axes[0].legend(fontsize=6.8, frameon=False, loc="upper left")
save(fig, "fig_sparsity")
print("figures written to", OUT)
