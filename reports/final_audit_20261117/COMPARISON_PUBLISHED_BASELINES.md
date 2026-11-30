# Comparison against published baseline methods

**Status: complete (2026-11-30).** All 31 GPU runs of `notebooks/colab_comparison_20261118.ipynb` finished on a Tesla T4 (31/31 runs on GPU,
31/31 per-run leakage audits pass); tables are assembled by `scripts/final_audit/make_comparison_tables.py` into `COMPARISON_BASELINES.csv` and
`comparison/` (`kge_raw_metrics.csv`, `paired_vs_kge_holdout.csv`, `paired_gcn_vs_kge_disease.csv`, `disease_protocol_metrics.csv`). Nothing here
changes the frozen selection or the deployed model: the model was selected and frozen (`FROZEN_SELECTION.json`), and the holdout evaluated once,
**before** any of this comparison work began. The KGE baselines were scored on the (already spent) holdout as **comparators only**, with
hyper-parameters fixed a priori; nothing was tuned or selected on it.

**Summary.**
* **Drug-disjoint (the deployed setting):** the deployed model `vdm-1.0.0` beats all four KG-embedding baselines on the locked holdout, on both
  candidate sets and both metrics (ΔAUC +0.08 to +0.13, ΔAP +0.06 to +0.21, all p_Holm = 0.008, the floor for B = 2,000 and 8 tests), and on
  every one of the 5 development folds. The **GCN component alone** beats them on ROC-AUC but **not** on AP: its holdout AP (0.698) ties TransE
  (0.703) and is lower than every KGE under popularity-matched negatives. The advantage at the top of the list comes from the GCN + GBM ensemble.
* **Disease-disjoint (the published protocol):** the VectorDrugMatch GCN has the best ROC-AUC (0.956 vs ≤ 0.913, significant against all four),
  but AP is statistically tied with the KG embeddings (TransE is higher by 0.03, n.s.). The **deployed ensemble degrades** there (AP 0.618, below
  every KGE) because its GBM component is at chance for unseen diseases (section 4.1). The deployed model must not be used for diseases without
  known treatments.

## 1. Can TxGNN itself be run? No - and why that matters
TxGNN (Huang et al., *Nature Medicine* 2024) is the PrimeKG authors' own drug-repurposing model and the most relevant published method.
It could **not** be run, for two independent reasons:

1. **Dependencies.** TxGNN pins `dgl==0.5.2` (September 2020) with Python 3.8. No DGL build of that version exists for Python 3.9+; this machine has
   Python 3.10/3.11/3.12 and no conda, and `pip download dgl==0.5.2` resolves to nothing (available versions jump 0.1.3 → 0.9.0). The `TxGNN` PyPI
   package (0.0.3) declares no dependencies, so it installs but cannot import a working DGL. Porting its code to DGL 2.x is a reimplementation, not
   a reproduction.
2. **Protocol mismatch - the deeper problem.** Every split TxGNN supports holds out whole **diseases** (`complex_disease`, the nine disease-area
   splits, `disease_eval`) or shuffles pairs at random. VectorDrugMatch holds out **drugs**. There is no supported way to give TxGNN a drug-disjoint
   split; its evaluation entry point is disease-centric as well.

Consequence: **no head-to-head claim against TxGNN is made in this project.** Quoting its published numbers next to ours would compare different
splits, different negative sampling and different candidate universes. Two defensible comparisons are made instead:
* **A.** The standard KG-embedding baselines (TransE, DistMult, ComplEx, RotatE) - the model class this literature benchmarks against - trained and
  evaluated on **identical** data, splits, graph and candidate pairs (section 3).
* **B.** VectorDrugMatch measured on a **disease-disjoint** split built to mirror the published protocol, so its behaviour in that setting is
  measured directly rather than argued about (section 4).

## 2. Method
* KG embeddings: `src/models/kge.py`, trained by `scripts/final_audit/train_kge.py`. Training triples = the same leakage-safe message-passing graph
  used by the GCN (no indication edges; contraindication / off-label edges of held-out pairs removed) **plus** the split's training indication edges,
  which a KGE model needs in order to learn the target relation. Held-out positives are never training triples - asserted by a per-run audit.
  Self-adversarial negative sampling (RotatE paper), type-correct corruption, target-relation negatives filtered against all known drug-disease pairs.
  Identical a-priori hyper-parameters for all four models (dim 128 = the deployed GCN's width, gamma 12, 64 negatives, Adam lr 2e-3, batch 8192,
  12,000 steps ≈ 200 passes, checkpoint = best validation ROC-AUC, patience 4 evaluations) - the same checkpoint policy as the GCN.
* Budget justification: a CPU pilot (DistMult, cv_fold0, batch 1024) was still improving at 1,500 steps (validation ROC-AUC 0.505 → 0.633), i.e. these
  models need far more optimisation steps than the GCN. Log: `comparison/kge_cpu_pilot_DistMult_cv_fold0.log`.
* **Known asymmetry, stated up front:** KG-embedding models are structure-only; they see no chemical fingerprints, whereas VectorDrugMatch uses Morgan
  fingerprints. This is inherent to the model class (TxGNN does not use fingerprints either). The matched structure-only comparator inside
  VectorDrugMatch is `connectivity_gbm`, which is reported alongside.
* Disease-disjoint protocol: `scripts/final_audit/make_disease_split.py` (committed files + SHA-256 in `disease_protocol_files/`). 1,226 training
  diseases, 68 validation, 69 test (442 test positives, 2,210 sampled negatives), stratified on NTD status and indication count, 1:5 negatives plus a
  popularity-matched set. Drug sets overlap by construction, so **these numbers must never be mixed with the drug-disjoint results.**

## 3. KG-embedding baselines on identical data (drug-disjoint)
### 3.1 Locked holdout (361 drugs; 11,514 pairs, 1,919 positives; identical pairs for every row)
KGE models trained on `final_train`, the same training data as `vdm-1.0.0`; one seed (42) each. VectorDrugMatch rows are from `FINAL_METRICS.csv`.

| Method | Family | hard AUC | hard AP | popmatch AUC | popmatch AP |
|---|---|---|---|---|---|
| **vdm-1.0.0 (deployed: GCN + GBM rank average)** | VectorDrugMatch | **0.907** | **0.793** | **0.860** | **0.656** |
| deg + conn + fp GBM (deployed component) | feature baseline | 0.880 | 0.759 | 0.837 | 0.648 |
| GCN component (5 seeds, mean) | VectorDrugMatch | 0.870 | 0.698 | 0.823 | 0.536 |
| connectivity GBM (structure-only, matched comparator) | feature baseline | 0.827 | 0.657 | 0.738 | 0.475 |
| TransE | KG embedding | 0.825 | 0.703 | 0.761 | 0.591 |
| RotatE | KG embedding | 0.813 | 0.687 | 0.756 | 0.598 |
| DistMult | KG embedding | 0.794 | 0.586 | 0.776 | 0.542 |
| ComplEx | KG embedding | 0.780 | 0.595 | 0.772 | 0.575 |

Paired hierarchical bootstrap, deployed model minus each KGE on identical pairs (B = 2,000, seed 20261117; Holm over the 8 tests):

| vs | set | ΔAUC [95% CI] | ΔAP [95% CI] | p_Holm (both) |
|---|---|---|---|---|
| TransE | hard | +0.082 [0.070, 0.093] | +0.090 [0.075, 0.105] | 0.008 |
| RotatE | hard | +0.094 [0.081, 0.106] | +0.106 [0.090, 0.121] | 0.008 |
| DistMult | hard | +0.112 [0.100, 0.125] | +0.207 [0.187, 0.225] | 0.008 |
| ComplEx | hard | +0.127 [0.114, 0.140] | +0.198 [0.179, 0.217] | 0.008 |
| TransE | popmatch | +0.099 [0.087, 0.112] | +0.065 [0.047, 0.084] | 0.008 |
| RotatE | popmatch | +0.103 [0.091, 0.117] | +0.058 [0.040, 0.076] | 0.008 |
| DistMult | popmatch | +0.084 [0.071, 0.096] | +0.114 [0.092, 0.136] | 0.008 |
| ComplEx | popmatch | +0.088 [0.075, 0.101] | +0.081 [0.061, 0.101] | 0.008 |

p = 0.008 is the smallest value attainable (1/(B+1) × 8 tests): no bootstrap replicate favoured a KGE baseline. The KGE side has one seed, so its
seed-to-seed variance is not in these intervals (dev-CV fold SD of KGE AP is 0.03-0.05).

### 3.2 Development CV (5 drug-grouped folds, validation; KGE 1 seed per fold, VectorDrugMatch GCN 3 seeds)
| Method | val AUC (SD) | val AP (SD) | popmatch AP |
|---|---|---|---|
| **vdm-1.0.0 recipe (rank average)** | **0.901** (0.011) | **0.764** (0.025) | 0.645 |
| L3_combo GCN | 0.875 (0.011) | 0.675 (0.032) | 0.521 |
| deg + conn + fp GBM | 0.865 (0.013) | 0.733 (0.025) | 0.633 |
| TransE | 0.819 (0.015) | 0.660 (0.036) | 0.557 |
| RotatE | 0.816 (0.020) | 0.672 (0.046) | 0.587 |
| max Tanimoto (chemistry only) | 0.792 (0.008) | 0.665 (0.021) | 0.599 |
| ComplEx | 0.779 (0.016) | 0.576 (0.030) | 0.524 |
| DistMult | 0.779 (0.022) | 0.535 (0.039) | 0.484 |

Fold by fold: the ensemble beats TransE and RotatE on **5/5 folds** for both AUC (+0.06 to +0.11) and AP (+0.05 to +0.14); the GBM beats them
on 5/5 folds for both metrics. The GCN alone beats them on AUC 5/5 (+0.04 to +0.08) but on AP only 3/5 against both (mean ΔAP +0.015 vs TransE,
+0.003 vs RotatE). Against the chemistry-only `max_tanimoto`, TransE / RotatE win AUC on 5/5 folds but AP on only 3/5 and 2/5.

### 3.3 Reading
* Standard KG embeddings - the model class the drug-repurposing literature benchmarks against - are clearly beaten by the deployed system on
  identical data, splits and candidates. This is the supportable comparative claim.
* That advantage is **not** a property of the GNN alone. The GCN ranks better overall (AUC) than every KGE, but at the top of the list (AP) it is
  only on par with TransE / RotatE and, under popularity-matched negatives, below them. The top-of-list gain comes from combining the GCN with the
  degree / connectivity / cross-fitted fingerprint GBM - consistent with `BASELINE_COMPARISON.md` (the GCN's value is complementary).
* Among structure-only methods, TransE beats the matched structure-only feature model `connectivity_gbm` on holdout AP (0.703 vs 0.657), so the
  KGE baselines were not under-trained into irrelevance; DistMult and ComplEx are consistently the weakest.

## 4. The zero-shot-disease protocol
### 4.1 Feature baselines (complete, CPU)
Test set of the disease-disjoint split (442 positives / 2,210 sampled negatives; a random ranker scores AP = 1/6 = 0.167):

| Method | test ROC-AUC | test AP | popularity-matched AUC | popularity-matched AP |
|---|---|---|---|---|
| connectivity GBM (structure-only) | 0.754 | 0.403 | 0.712 | 0.326 |
| degree GBM | 0.725 | 0.354 | 0.683 | 0.293 |
| deg+conn+fp GBM (deployed component) | 0.681 | 0.358 | 0.649 | 0.300 |
| fingerprint-profile GBM | **0.500** | **0.167** | 0.500 | 0.167 |
| max Tanimoto | **0.500** | **0.167** | 0.500 | 0.167 |
| disease popularity | **0.500** | **0.167** | 0.500 | 0.167 |

**Finding - a genuine limitation of the deployed model.** Every disease-profile and chemistry feature is *exactly* at chance, because all of them are
defined relative to "the training drugs known to treat this disease" and a held-out disease has none: the features are identically zero, so the models
emit a constant. The deployed GBM component therefore contributes nothing in the zero-shot-disease setting, and adding those dead features even hurts
slightly relative to the structure-only connectivity model (AP 0.358 vs 0.403). VectorDrugMatch as deployed is a **new-indication-for-a-known-drug**
system; it is not a zero-shot-disease system, which is precisely what TxGNN was designed to be.

### 4.2 VectorDrugMatch GCN and KG embeddings under this protocol (T4 GPU)
The GCN propagates over disease-gene and disease-disease edges, so unlike the feature baselines it is not structurally blind to an unseen disease.
Same test pairs for every row; GCN = L3_combo with the deployed hyper-parameters, 3 seeds (21, 42, 52); KGE 1 seed.

| Method | test AUC | test AP | popmatch AUC | popmatch AP |
|---|---|---|---|---|
| **L3_combo GCN** (3 seeds, SD) | **0.956** (0.005) | 0.791 (0.015) | **0.945** (0.007) | 0.730 (0.021) |
| TransE | 0.913 | **0.823** | 0.894 | **0.794** |
| RotatE | 0.878 | 0.792 | 0.859 | 0.775 |
| DistMult | 0.879 | 0.767 | 0.877 | 0.765 |
| ComplEx | 0.872 | 0.768 | 0.861 | 0.749 |
| deployed recipe (GCN + deg/conn/fp GBM rank average) | 0.879 | 0.618 | - | - |
| connectivity GBM (best feature baseline) | 0.754 | 0.403 | 0.712 | 0.326 |

Paired bootstrap, GCN (3 seeds) minus each KGE on identical pairs (B = 2,000; Holm over 8 tests; `comparison/paired_gcn_vs_kge_disease.csv`):

| vs | set | ΔAUC [95% CI] | p_Holm | ΔAP [95% CI] | p_Holm |
|---|---|---|---|---|---|
| TransE | test | +0.042 [0.026, 0.059] | 0.008 | −0.033 [−0.071, 0.007] | 0.70 |
| TransE | popmatch | +0.051 [0.033, 0.071] | 0.008 | −0.063 [−0.108, −0.015] | 0.096 |
| RotatE | test | +0.078 [0.058, 0.099] | 0.008 | −0.001 [−0.041, 0.039] | 1.00 |
| RotatE | popmatch | +0.086 [0.064, 0.111] | 0.008 | −0.044 [−0.092, 0.007] | 0.65 |
| DistMult | test | +0.077 [0.058, 0.098] | 0.008 | +0.024 [−0.016, 0.068] | 1.00 |
| DistMult | popmatch | +0.068 [0.048, 0.089] | 0.008 | −0.034 [−0.084, 0.018] | 1.00 |
| ComplEx | test | +0.083 [0.063, 0.104] | 0.008 | +0.023 [−0.018, 0.064] | 1.00 |
| ComplEx | popmatch | +0.085 [0.063, 0.106] | 0.008 | −0.018 [−0.068, 0.034] | 1.00 |

**Findings.**
1. The GCN is **not** blind to unseen diseases: it lifts AUC from the feature baselines' 0.50-0.75 to 0.956 and has the best AUC of every method,
   significantly ahead of all four KG embeddings.
2. On AP it is **statistically tied** with the KG embeddings; TransE is numerically ahead (by 0.03 on the sampled set, 0.06 under popularity
   matching, neither significant after Holm). No superiority claim on AP is supported in this setting.
3. The **deployed recipe degrades** here (AP 0.618 vs the GCN's 0.791), because rank-averaging with a GBM that is at chance for unseen diseases
   dilutes the GCN. This confirms section 4.1 with measured numbers: `vdm-1.0.0` is a new-indication-for-a-known-drug system. For diseases with no
   known treatment the GCN alone is the better-behaved component; any such use would need a separately validated, disease-aware configuration
   (e.g. routing by whether the disease has training indications), which is **not** part of the frozen model and was not selected here.
4. These numbers are higher than the drug-disjoint ones for every method; the two protocols use different held-out units and candidate pools and
   **must not be compared with each other**.

## 5. What this comparison can and cannot establish
* It **establishes** that the deployed VectorDrugMatch system outperforms standard KG-embedding methods (TransE, DistMult, ComplEx, RotatE) on
  identical drug-disjoint data, splits and candidate pairs, with paired significance on the locked holdout and consistency across all 5 folds.
* It **establishes** that the GNN component alone is better than KG embeddings at overall ranking (AUC) in both protocols but only on par at the top
  of the list (AP), and that the deployed ensemble should not be used for zero-shot diseases.
* Limits: one seed per KGE configuration; KGE hyper-parameters were fixed a priori and identical across models (not tuned per model, as published
  KGE benchmarks often do), which may understate the best achievable KGE; KG embeddings see no chemistry by design.
* It **cannot** establish that VectorDrugMatch is better or worse than TxGNN. That claim would need TxGNN executed on these splits (blocked by
  dependencies and by its disease-centric design) or VectorDrugMatch executed inside TxGNN's own harness on its own splits.
* No "state of the art" claim is made anywhere in this project.
