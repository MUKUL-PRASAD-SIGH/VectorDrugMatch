"""scripts/check_paper.py - structural and numeric checks on Docs/paper/PAPER_DRAFT_IEEE.md.

Checks citations (every cited number has an entry and vice versa, numbered by first citation), figures (embedded 1..N in order, files exist as
png + pdf, cited in running text), tables I..VI, and that the key numbers in the paper equal the committed result files in
reports/final_audit_20261117/ (rounded to 3 decimals).
"""
import json
import re
import sys
from pathlib import Path

import pandas as pd

R = Path(__file__).resolve().parents[1]
D = R / "Docs" / "paper"
A = R / "reports" / "final_audit_20261117"
t = (D / "PAPER_DRAFT_IEEE.md").read_text(encoding="utf-8")
body, refs = t.split("## References")
fails = []


def chk(ok, msg):
    print(f"  [{'PASS' if ok else 'FAIL'}] {msg}")
    if not ok:
        fails.append(msg)


# ---- citations
no_img = re.sub(r"!\[[^\]]*\]\([^)]*\)", "", body)
cited = []
for m in re.finditer(r"\[(\d+(?:\s*,\s*\d+)*)\]", no_img):
    cited += [int(x) for x in re.split(r"\s*,\s*", m.group(1))]
entries = [int(x) for x in re.findall(r"^\[(\d+)\] ", refs, re.M)]
first = list(dict.fromkeys(cited))
chk(set(cited) <= set(entries), f"every cited number has an entry (missing: {sorted(set(cited) - set(entries))})")
chk(set(entries) <= set(cited), f"every entry is cited (uncited: {sorted(set(entries) - set(cited))})")
chk(entries == list(range(1, len(entries) + 1)), "entries numbered 1..N without gaps")
chk(first == sorted(first), f"numbered by first citation (first-appearance order: {first})")

# ---- figures
emb = [int(x) for x in re.findall(r"!\[Fig\. (\d+)\.", body)]
chk(emb == list(range(1, len(emb) + 1)), f"figures embedded in order 1..N ({emb})")
for f in re.findall(r"\(figures/([^)]+\.png)\)", body):
    chk((D / "figures" / f).exists() and (D / "figures" / f.replace(".png", ".pdf")).exists(), f"figure files exist (png+pdf): {f}")
text_only = re.sub(r"!\[Fig[^\n]*\n|\*\*Fig\. \d+\.\*\*[^\n]*\n", "", body)
for n in emb:
    chk(re.search(rf"Fig\. {n}\b", text_only) is not None, f"Fig. {n} is cited in running text")
mentions = [int(x) for x in re.findall(r"Fig\. (\d+)\b", text_only)]
chk(list(dict.fromkeys(mentions)) == sorted(set(mentions)), f"figures first mentioned in order ({list(dict.fromkeys(mentions))})")
for tn in ("I", "II", "III", "IV", "V", "VI"):
    chk(re.search(rf"TABLE {tn}\.", body) is not None and re.search(rf"Table {tn}\b", body) is not None, f"Table {tn} present and cited")
chk("PENDING" not in body, "no [PENDING] placeholders")

# ---- numbers against the committed result files
fm = pd.read_csv(A / "FINAL_METRICS.csv")
fm = fm[fm.tier == "final_holdout"]
cb = pd.read_csv(A / "COMPARISON_BASELINES.csv")
pk = pd.read_csv(A / "comparison" / "paired_vs_kge_holdout.csv")


def f3(x):
    return f"{x:.3f}"


def hold(model, st, col):
    r = fm[(fm.model == model) & (fm.candidate_set == st)]
    if len(r):
        return r[col].iloc[0]
    return cb[(cb.method == model) & (cb.stage == f"holdout_{st}")][col].iloc[0]


sel = "SELECTED(rankavg[L3_combo+deg_conn_fp_gbm])"
nums = {}
for name, m in (("vdm", sel), ("gbm", "deg_conn_fp_gbm"), ("gcn", "gcn_component_per_seed"), ("TransE", "TransE"), ("RotatE", "RotatE"),
                ("DistMult", "DistMult"), ("ComplEx", "ComplEx"), ("conn", "connectivity_gbm"), ("tanimoto", "max_tanimoto"),
                ("rf", "rf_disease_profile"), ("pop", "disease_popularity")):
    for st in ("hard", "popmatch"):
        for col in ("roc_auc", "pr_auc_ap"):
            nums[f"{name} holdout {st} {col}"] = f3(hold(m, st, col))
for name, v in nums.items():
    chk(v in body, f"{name} = {v} appears in the paper")
for r in pk.itertuples():
    for c in ("roc_auc_diff", "ap_diff"):
        v = f"+{getattr(r, c):.3f}"
        chk(v in body, f"paired holdout vdm - {r.model_2} ({r.candidate_set}) {c} = {v} appears")
    chk(abs(r.roc_auc_p_holm - 0.008) < 1e-3 and abs(r.ap_p_holm - 0.008) < 1e-3, f"p_Holm = 0.008 for {r.model_2} {r.candidate_set}")
dz = cb[cb.stage == "disease_test"].set_index("method")
for m in ("L3_combo", "TransE", "RotatE", "DistMult", "ComplEx", "rankavg[L3_combo+deg_conn_fp_gbm]", "connectivity_gbm"):
    for c in ("roc_auc", "pr_auc_ap"):
        v = f3(dz.loc[m, c])
        chk(v in body, f"disease-disjoint {m} {c} = {v} appears")
dev = pd.read_csv(A / "DEV_CV_SUMMARY.csv").set_index("model")
for m in ("rankavg[L3_combo+deg_conn_fp_gbm]", "deg_conn_fp_gbm", "L3_combo"):
    chk(f3(dev.loc[m, "val_ap"]) in body and f3(dev.loc[m, "val_auc"]) in body, f"dev-CV {m} AP/AUC appear")
man = json.loads((A / "protocol_manifest_committed.json").read_text())
chk(f"{man['n_holdout_drugs']} drugs" in body and f"{man['holdout']['pos']:,}" in body and f"{man['holdout']['neg']:,}" in body,
    "holdout drugs / positives / negatives match the committed manifest")
print("\n=== RESULT ===", "all paper checks passed" if not fails else f"{len(fails)} FAILED")
sys.exit(1 if fails else 0)
