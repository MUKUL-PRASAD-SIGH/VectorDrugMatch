# Complementary, Not Sufficient: A Locked-Holdout Study of Graph Neural Networks for Drug-Disjoint Repurposing on PrimeKG

**VectorDrugMatch** — research preprint draft, 2026-11-30. Every number is taken from committed result files in
`reports/final_audit_20261117/` and is checked against them by `scripts/check_paper.py`; figures are drawn from the same files by
`scripts/make_final_paper_figures.py`. This version supersedes the 2026-11-11 draft (release tag `research-release-2026-11-11`), whose results came
from an earlier, repeatedly examined split and from baseline features later found to be biased (Section IV-D).

## Abstract
Graph neural networks (GNNs) are widely proposed for computational drug repurposing, but reported gains are often measured on splits that leak
information, on test sets examined many times, or against weak baselines. We evaluate a heterogeneous GNN for predicting new indications of drugs
held out entirely from training, on the PrimeKG knowledge graph [1], under a protocol designed to make the result hard to overstate: all model
selection on five drug-grouped development folds by a predeclared rule, and a 361-drug holdout written once, hashed, and evaluated exactly once
after the selection was frozen. The deployed model (`vdm-1.0.0`), a rank average of a four-layer GCN and a gradient-boosted model on degree,
connectivity and chemical-similarity features, reaches ROC-AUC 0.907 [0.899, 0.915] and average precision (AP) 0.793 [0.778, 0.808] on the
locked holdout, and 0.860 / 0.656 when negatives are matched for disease and drug popularity. It outperforms the four standard knowledge-graph
embedding (KGE) baselines (TransE, DistMult, ComplEx, RotatE) trained on identical data, by ΔAP +0.06 to +0.21 (all Holm-adjusted p = 0.008).
Three further findings qualify how such results should be read. (i) The GNN alone does **not** beat a well-built feature model (holdout AP 0.698
vs 0.759) and only ties the best KGE on AP; its value is complementary, concentrated on drugs with few known targets. (ii) A common
leave-one-out construction of label-derived features creates a train/test shift that tree models exploit, silently weakening baselines
(ROC-AUC 0.57 vs 0.71 with cross-fitting). (iii) The model that wins when *drugs* are held out degrades when *diseases* are held out (AP 0.618,
below every KGE), so the choice of protocol decides which method "wins". Of the 20 top-ranked unlabelled candidates, 7 have supporting or
established evidence and 2 are safety-concerning. We release the protocol, audits, checksummed model and inference service.

**Index Terms** — drug repurposing, knowledge graph, graph neural network, link prediction, data leakage, evaluation protocol.

## I. Introduction
Computational repurposing ranks existing drugs as candidates for new indications. Knowledge graphs such as PrimeKG [1] link drugs, genes and
diseases, and GNN-based methods such as TxGNN [2] learn from this structure, following earlier graph-based prioritisation on Hetionet [3]. How
much of the reported progress is due to graph learning itself, rather than to evaluation choices, is often hard to tell: indication edges can
leak through message passing, held-out sets are re-used during development, negatives are sampled in ways that reward popularity, and baselines
are not built with the same care as the proposed model.

This paper asks a narrow question and answers it under a strict protocol: **for a drug never seen in training, does a GNN on PrimeKG rank its
true indications better than strong non-GNN alternatives evaluated on exactly the same candidate pairs?** The contributions are:

1. **A locked-holdout, predeclared-selection protocol** for drug-disjoint repurposing: selection only on development folds, a 361-drug
   holdout evaluated once after freezing (timestamped lock file and SHA-256 of the selection and holdout), automated leakage audits before every
   one of 161 GPU training runs, and two negative sets (sampled and popularity-matched) reported side by side.
2. **A calibrated answer to "does the GNN help?"** The GNN is not sufficient on its own — a cross-fitted feature model beats it on AP — but it
   is complementary: the rank-average ensemble is significantly better than either component, with the largest gain for drugs with few gene
   targets (Section VII-D).
3. **Identification of a baseline pitfall:** leave-one-out label features shift between training and test rows and are exploited by tree
   models; drug-grouped cross-fitting removes the shift (Section IV-D).
4. **A same-data comparison with four standard KGE models**, the model class the repurposing literature benchmarks against, with paired
   significance tests on identical pairs (Section VII-C).
5. **A protocol-dependence result:** under a TxGNN-style disease-disjoint split the ranking of methods changes, and the deployed ensemble is not
   suitable for diseases without known treatments (Section VII-E).
6. **An evidence review of top candidates and a released, checksummed inference service** with the failure modes documented (Section VII-G).

No state-of-the-art claim is made. TxGNN [2] could not be run on our splits (Section II), so no head-to-head comparison with it is claimed.

## II. Related Work
PrimeKG [1] integrates 20 resources into a multimodal graph of 17,080 diseases and is the substrate for TxGNN [2], which targets zero-shot
prediction for diseases with few or no treatments and evaluates by holding out diseases. Translational and bilinear KGE models — TransE [4], DistMult [5], ComplEx [6], RotatE [7] — are the
standard link-prediction baselines; their reported performance is sensitive to training choices [8]. Leakage and reuse of test data are
recognised sources of irreproducible gains in ML-based science [9]. We could not execute TxGNN: it pins `dgl==0.5.2`, for which no build exists
on Python ≥ 3.9, and every split it supports holds out diseases or random pairs, not drugs. We therefore compare against the KGE class on
identical data and, separately, measure our model under a disease-disjoint protocol built to mirror TxGNN's setting.

## III. Data
PrimeKG `kg.csv` (Harvard Dataverse doi:10.7910/DVN/IXA7BM, SHA-256 `0a5a010f…`) provides 7,957 drugs, 17,080 diseases and 19,051 genes. The
prediction target is the drug→disease **indication** relation (9,388 pairs over 1,801 drugs). Contraindication (30,675 pairs) and off-label use
(2,568) are kept as separate graph relations and are never used as negative labels (Fig. 1). Contradictory records are reported, not hidden: 87
pairs are both indication and contraindication and 125 both indication and off-label; an indication stays a positive. Disease nodes are MONDO
terms [10]; 7,407 map exactly to a DOID, the rest are partial, ambiguous or unmapped grouped concepts, and nothing is dropped. Drug features are
2,048-bit Morgan fingerprints [11] (996 drugs have no structure). Neglected-tropical-disease (NTD) terms follow the WHO list [12]; with 18
positive NTD pairs in the holdout, no NTD-specific performance claim is made.

![Fig. 1. PrimeKG relations kept in the graph (log scale). Indication (orange) is the prediction target; contraindication and off-label stay as separate relations and are never negative labels.](figures/fig5_graph_relations.png)

**Fig. 1.** PrimeKG relations kept in the graph (log scale). Indication (orange) is the prediction target; contraindication and off-label stay as separate relations and are never negative labels.

## IV. Evaluation Protocol
### A. Three tiers of evidence
Results are kept in three tiers that are never pooled: **historical** (an earlier seed-42 split examined by many experiments; reported for
comparison only), **development** (five drug-grouped cross-validation folds over 1,440 drugs; all selection), and the **locked holdout**
(361 drugs). The holdout was drawn once (seed 20261117, stratified by NTD status and indication-count bucket), hashed (`b54367ad…`), committed,
never read by training or selection code — the trainer refuses any split named *holdout* — and evaluated once, after `FROZEN_SELECTION.json`
existed (Table I, Fig. 2).

**TABLE I.** Evaluation partitions (drug-disjoint; negatives 1:5).

| Partition | Drugs | Positives | Negatives | Use |
|---|---|---|---|---|
| Development (5 folds) | 1,440 | per fold ≈ 1/5 | 1:5 | selection on validation AP |
| Final training | 1,296 (+144 internal validation) | 6,784 | 33,920 | training of `vdm-1.0.0` |
| Locked holdout | 361 | 1,919 | 9,595 | one evaluation after freezing |

![Fig. 2. Evaluation protocol. All selection happens on development folds; the holdout is evaluated once after the selection is frozen. Leakage controls run before every training run.](figures/fig_protocol.png)

**Fig. 2.** Evaluation protocol. All selection happens on development folds; the holdout is evaluated once after the selection is frozen. Leakage controls run before every training run.

### B. Negatives
*Sampled* negatives draw a drug uniformly from the partition's positive drugs and a disease uniformly from its *unique* positive diseases.
Because positives are frequency-weighted, popular diseases are over-represented among positives, and disease popularity alone reaches holdout
ROC-AUC 0.679. We therefore also report a **popularity-matched** set in which negative drugs and diseases are drawn from the positives'
marginals; there the popularity score falls to 0.533 (chance). Negatives never include a known pair of any drug–disease relation. Sampled
negatives are unlabelled pairs, not confirmed non-indications.

### C. Leakage controls
Indication edges are never in the message-passing graph. Every held-out indication pair is removed from the contraindication and off-label
edges in both directions before training. An automated audit runs before every training run and checks drug-disjointness, absence of held-out
pairs from every relation and its reverse, and that negatives are not known pairs; all 42 historical, 130 final-protocol and 31 comparison runs
pass. Contraindication and off-label records of held-out drugs stay in the graph: they come from the same curated label source as the
indications, so they are legitimate for the intended use (new indications of drugs already documented) but inflate performance relative to new
chemical entities. We quantify this in Section VII-D.

### D. A pitfall in label-derived baseline features
Disease-profile features (e.g. the number of training drugs indicated for the disease, or the maximum fingerprint similarity of the candidate
drug to them) are often computed leave-one-out for training rows. This creates a systematic shift: a training positive sees its disease's count
minus itself, its negatives see the full count, and held-out rows never see the offset. Tree models learn the offset. On the historical split a
degree-only gradient-boosted model with leave-one-out features scored ROC-AUC 0.57 — below the raw popularity score (0.65) — and 0.71 with
**drug-grouped cross-fitting** (training rows of fold *j* use only other folds' positives). All baselines and the deployed feature model use
cross-fitting; the historical leave-one-out random-forest recipe is kept only as a reference comparator.

### E. Predeclared selection
The selection rule was committed before any final-protocol GNN result: mean validation AP over the five folds (ties within 0.005 broken by
popularity-matched AP, then fewer parameters). Candidates were 13 one-factor GCN variants, the top three plus a combination of improving factors
over three seeds, the cross-fitted feature model, and their parameter-free rank average.

## V. Models
**GCN.** A heterogeneous graph network with GraphConv layers [13] (mean aggregation) built with PyTorch Geometric [14]: 4 message-passing
layers, 128-dimensional embeddings, batch normalisation and residual connections, an MLP link head (64 units) on the concatenated drug and
disease embeddings, dropout 0.4, weight decay 5e-4, Adam (lr 5e-3), four mini-batch steps per epoch, checkpoint at best validation ROC-AUC
(patience 20, ≤ 200 epochs); 3,307,137 parameters; five seeds averaged.

**Feature model (GBM).** Histogram gradient boosting [15], [16] (300 iterations, learning rate 0.05, 31 leaves, L2 1.0) on 19 features:
graph degrees per relation, path counts and 2–3-hop reachability between drug and disease, and cross-fitted fingerprint-profile features
(max / mean Tanimoto to the disease's training drugs).

**Deployed model `vdm-1.0.0`.** The mean of the two components' percentiles among reference pairs. The output is a **ranking score, not a
probability**.

**KGE baselines.** TransE [4], DistMult [5], ComplEx [6] and RotatE [7], trained on the same leakage-safe graph plus the split's training
indication edges, with identical hyper-parameters fixed a priori (dimension 128, margin 12, 64 self-adversarial negatives, Adam lr 2e-3, batch
8,192, up to 12,000 steps, checkpoint at best validation ROC-AUC). KGE models see no chemistry by design.

**Other baselines.** Disease popularity, degree GBM, connectivity GBM, maximum Tanimoto similarity, fingerprint-profile GBM, and the historical
random forest with leave-one-out disease profile.

## VI. Statistics
Differences are estimated by a paired hierarchical bootstrap (B = 2,000): each replicate resamples training seeds and, stratified by class, test
pairs, applying the same pair resample to both models. We report 95% percentile intervals [17] and two-sided bootstrap p-values with Holm
correction [18] per family of tests; with 8 tests the smallest attainable adjusted p is 0.008. AP is the primary metric because positives are
a minority [19]. Intervals describe resampling of the fixed holdout and seed variation, not other drug populations.

## VII. Results
### A. Development selection
The extended training budget changed nothing (all seeds stopped by epoch 116), so gains came from configuration. A combined configuration
(4 layers, 128-d, dropout 0.4, weight decay 5e-4) was the best GCN. Negative results were informative: a relation-aware R-GCN [20], message
passing over training indication edges, and a "mechanism-only" graph without contraindication / off-label relations were all worse
(validation AP 0.621, 0.510 and 0.547 vs 0.650 for the base configuration). The rank average was selected with no tie (Table II).

**TABLE II.** Development selection (5 folds; validation, sampled negatives).

| Candidate | val AP (± SD) | val ROC-AUC | popularity-matched AP |
|---|---|---|---|
| **Rank average (GCN + GBM) — selected** | **0.764 ± 0.025** | **0.901** | **0.645** |
| Feature GBM | 0.733 ± 0.025 | 0.865 | 0.633 |
| GCN (4 layers, 3 seeds) | 0.675 ± 0.032 | 0.875 | 0.521 |

### B. Locked holdout
On its single evaluation the holdout reproduced the development ordering, rank average > GBM > GCN (Table III, Fig. 3). The ensemble is
significantly better than the GBM (ΔAUC +0.027 [0.022, 0.032], ΔAP +0.034 [0.026, 0.042]) and than the GCN (ΔAUC +0.036, ΔAP +0.095). Under
popularity matching its AUC gain over the GBM remains (+0.023) but the AP gain is not significant (+0.008, p_Holm = 0.079).

**TABLE III.** Locked holdout (361 drugs; 11,514 pairs; identical pairs for every row).

| Method | sampled ROC-AUC | sampled AP | pop.-matched ROC-AUC | pop.-matched AP |
|---|---|---|---|---|
| **`vdm-1.0.0` (deployed)** | **0.907** | **0.793** | **0.860** | **0.656** |
| Feature GBM (component) | 0.880 | 0.759 | 0.837 | 0.648 |
| GCN (component, 5 seeds) | 0.870 | 0.698 | 0.823 | 0.536 |
| TransE | 0.825 | 0.703 | 0.761 | 0.591 |
| RotatE | 0.813 | 0.687 | 0.756 | 0.598 |
| Connectivity GBM | 0.827 | 0.657 | 0.738 | 0.475 |
| Max Tanimoto | 0.811 | 0.686 | 0.772 | 0.603 |
| RF + disease profile (leave-one-out) | 0.835 | 0.678 | 0.758 | 0.543 |
| ComplEx | 0.780 | 0.595 | 0.772 | 0.575 |
| DistMult | 0.794 | 0.586 | 0.776 | 0.542 |
| Degree GBM | 0.769 | 0.540 | 0.632 | 0.308 |
| Disease popularity | 0.679 | 0.329 | 0.533 | 0.187 |

![Fig. 3. Locked-holdout average precision of every method on identical pairs, with sampled (left) and popularity-matched (right) negatives.](figures/fig_holdout_comparison.png)

**Fig. 3.** Locked-holdout average precision of every method on identical pairs, with sampled (left) and popularity-matched (right) negatives.

For a realistic search — one holdout drug against all ~17,000 diseases — on average 39.8% of a drug's indications rank in its top 10
(recall@10 0.398; @100 0.594; mean reciprocal rank 0.381); the median rank of an indication is about 3,000, so many true uses are buried.

### C. Comparison with knowledge-graph embeddings
The deployed model beats every KGE baseline on both negative sets and both metrics (Table IV); no bootstrap replicate favoured a KGE. The
result is consistent across development folds: the ensemble and the GBM beat TransE and RotatE on all 5 folds for both metrics (Fig. 4).
The GCN component alone beats every KGE on ROC-AUC (5/5 folds) but **only ties them on AP** (3/5 folds; holdout AP 0.698 vs TransE 0.703,
and below every KGE under popularity matching). Among structure-only methods TransE beats the connectivity GBM on holdout AP (0.703 vs 0.657),
so the KGE baselines were not under-trained into irrelevance.

**TABLE IV.** Deployed model minus each KGE on the locked holdout (paired bootstrap; Holm over 8 tests; all p_Holm = 0.008).

| vs | negatives | ΔROC-AUC [95% CI] | ΔAP [95% CI] |
|---|---|---|---|
| TransE | sampled | +0.082 [0.070, 0.093] | +0.090 [0.075, 0.105] |
| RotatE | sampled | +0.094 [0.081, 0.106] | +0.106 [0.090, 0.121] |
| DistMult | sampled | +0.112 [0.100, 0.125] | +0.207 [0.187, 0.225] |
| ComplEx | sampled | +0.127 [0.114, 0.140] | +0.198 [0.179, 0.217] |
| TransE | pop.-matched | +0.099 [0.087, 0.112] | +0.065 [0.047, 0.084] |
| RotatE | pop.-matched | +0.103 [0.091, 0.117] | +0.058 [0.040, 0.076] |
| DistMult | pop.-matched | +0.084 [0.071, 0.096] | +0.114 [0.092, 0.136] |
| ComplEx | pop.-matched | +0.088 [0.075, 0.101] | +0.081 [0.061, 0.101] |

![Fig. 4. Development cross-validation, fold by fold. The ensemble (vermillion) and the feature GBM lead on every fold; the GCN leads the KG embeddings on ROC-AUC but not consistently on AP.](figures/fig_dev_cv_folds.png)

**Fig. 4.** Development cross-validation, fold by fold. The ensemble (vermillion) and the feature GBM lead on every fold; the GCN leads the KG embeddings on ROC-AUC but not consistently on AP.

### D. Where the GCN helps, and where it does not
The GCN's contribution is largest where the feature model is weakest: for drugs with one or two gene targets the ensemble reaches ROC-AUC
0.878 against 0.832 for the GBM (Fig. 5). It is weakest for drugs with no gene targets (GCN 0.770 vs GBM 0.827) and for diseases without
training indications (all methods ≤ 0.656). Same-source side information matters: holdout drugs without contraindication or off-label records
(165 of 361) score ROC-AUC 0.862 / AP 0.579, against 0.921 / 0.852 for drugs with them, and removing these relations from the graph lowers
development AP from 0.650 to 0.547. Performance on new chemical entities, which have no such records, should be expected to be closer to the
lower figures.

![Fig. 5. Holdout ROC-AUC by drug sparsity (left) and by the number of training indications of the disease (right); n+ = positive pairs per stratum.](figures/fig_sparsity.png)

**Fig. 5.** Holdout ROC-AUC by drug sparsity (left) and by the number of training indications of the disease (right); n+ = positive pairs per stratum.

### E. The protocol decides the winner: disease-disjoint evaluation
To relate our results to the disease-held-out setting of TxGNN [2], we built a disease-disjoint split (1,226 training, 68 validation and 69 test
diseases; 442 test positives, 2,210 negatives) and re-ran every method. These numbers are **not comparable** with the drug-disjoint ones.
Every chemistry and disease-profile feature is exactly at chance (ROC-AUC 0.500), because these features are defined relative to a disease's
known drugs and an unseen disease has none. The GCN is not blind to unseen diseases: it propagates over disease–gene and disease–disease edges
and has the best ROC-AUC of any method (0.956 ± 0.005, significantly above all four KGE models). Its AP, however, is statistically tied with
the KGE models (TransE 0.823 vs 0.791; ΔAP −0.033 [−0.071, 0.007], p_Holm = 0.70). The deployed ensemble degrades to AP 0.618, below every KGE,
because rank-averaging with a component that is at chance dilutes the GCN (Table V, Fig. 6). A method that wins one protocol can lose the other;
drug-centric and disease-centric repurposing are different tasks and should be reported separately.

**TABLE V.** Disease-disjoint test set (GCN: 3 seeds; KGE: 1 seed).

| Method | ROC-AUC | AP | pop.-matched AP |
|---|---|---|---|
| GCN | **0.956** | 0.791 | 0.730 |
| TransE | 0.913 | **0.823** | **0.794** |
| RotatE | 0.878 | 0.792 | 0.775 |
| DistMult | 0.879 | 0.767 | 0.765 |
| ComplEx | 0.872 | 0.768 | 0.749 |
| Deployed recipe (GCN + GBM) | 0.879 | 0.618 | — |
| Connectivity GBM | 0.754 | 0.403 | 0.326 |
| Fingerprint, Tanimoto, popularity | 0.500 | 0.167 | 0.167 |

![Fig. 6. Disease-disjoint protocol. Dashed lines mark chance. Features defined through a disease's known drugs are at chance; the GCN has the best ROC-AUC, but its AP ties the KG embeddings and the deployed ensemble degrades.](figures/fig_disease_protocol.png)

**Fig. 6.** Disease-disjoint protocol. Dashed lines mark chance. Features defined through a disease's known drugs are at chance; the GCN has the best ROC-AUC, but its AP ties the KG embeddings and the deployed ensemble degrades.

### F. Calibration
The deployed score is a percentile and is not calibrated as a probability. The components are roughly calibrated at the sampled 1:5 prevalence
(GCN Brier 0.085, expected calibration error 0.035 [21], [22]) but over-confident under popularity matching. At the true prevalence of
indications among all drug–disease pairs (≈ 7 × 10⁻⁵), a component probability of 0.9 corresponds to about 0.003. Serving a ranking is
therefore the appropriate output.

### G. Evidence review of top-ranked candidates
For each holdout drug all 17,080 diseases were scored; pairs with any PrimeKG drug–disease relation were removed; the 20 highest-scoring pairs,
one per drug, were reviewed against PubMed (Table VI).

**TABLE VI.** Evidence for the 20 top unlabelled candidates.

| Class | n | Examples |
|---|---|---|
| Independently supported | 3 | cefotaxime → staphylococcal infection; prochlorperazine → anxiety |
| Established use missing from PrimeKG | 4 | prednisone → lupus; salbutamol → emphysema/COPD |
| Plausible, weakly supported | 4 | triamcinolone → iridocyclitis; aripiprazole lauroxil → bipolar disorder |
| Contradicted or safety-concerning | 2 | benzphetamine → anxiety; trazodone → mania |
| Insufficient evidence | 7 | topical/inhaled corticosteroids for systemic diseases |

Most supported candidates are known uses absent from PrimeKG, i.e. label incompleteness rather than discovery, which also means the sampled-negative
metrics are pessimistic. The dominant failure mode is class generalisation that ignores route and formulation (8 of 20 are corticosteroids,
several topical or inhaled); two candidates would be harmful. Expert review is therefore mandatory for any output.

## VIII. Discussion
Three lessons generalise beyond this model. **First, the baseline determines the conclusion.** Against leave-one-out features or KGE models the
GCN looks strong; against a cross-fitted feature model on identical pairs it is not better on its own. Its measurable value is complementary
signal for sparsely characterised drugs, which only a paired, same-candidate comparison reveals. **Second, the protocol determines the
winner.** The same methods reorder between drug-disjoint and disease-disjoint evaluation, and features that are strong for known diseases are
worthless for unseen ones. Published numbers from different protocols should not be placed in one table. **Third, popularity is a hidden
competitor.** Under conventional sampled negatives a popularity score reaches ROC-AUC 0.68; matched negatives reduce it to chance and lower every
model, and should be reported routinely.

## IX. Limitations
Negatives are sampled, not confirmed; PrimeKG labels are incomplete. Contraindication and off-label records share a source with the labels, so
results apply to drugs already documented in PrimeKG, not to new chemical entities. Drug nodes carry no route or formulation. KGE baselines used
one seed and shared a priori hyper-parameters rather than per-model tuning, which may understate the best achievable KGE [8]. The holdout is a
single partition of one graph snapshot; there is no temporal or prospective validation, and the bootstrap intervals do not describe other drug
populations. 53 holdout drugs overlap the historical test drugs of earlier work (no final-protocol model used their labels). NTD positives are
few. The evidence review covers 20 candidates and used general pharmacological knowledge where marked. No clinical validation is claimed.

## X. Ethical Use
Scores are research hypotheses for expert review, not treatment recommendations, and must not be used for patient care. The inference service
excludes known contraindications by default, warns on recorded ones, requires an API key, and returns a disclaimer with every response.

## XI. Reproducibility, Data and Code Availability
Code, protocol files with SHA-256, audits, result tables and figures: `https://github.com/MUKUL-PRASAD-SIGH/VectorDrugMatch`, branch
`exp/final-audit-20261117` (`reports/final_audit_20261117/`). GPU training: Tesla T4, PyTorch 2.14.1 with PyTorch Geometric, pinned notebooks
`notebooks/colab_final_audit_20261117.ipynb` and `notebooks/colab_comparison_20261118.ipynb`. The holdout lock (`HOLDOUT_EVALUATED.lock`) records
the single evaluation (2026-11-17, 21:08–21:17 UTC). The model bundle (57.6 MB, per-file SHA-256) and the FastAPI inference service
(`src/serving/`, Docker in `deploy/`) are versioned as `vdm-1.0.0`; raw third-party data and bundles are distributed separately pending licence
review of upstream sources.

## References
<!-- Numbered by first citation. [1], [3], [10]-[12], [17], [19], [20]-[22] verified against Crossref/arXiv in the 2026-11-10/11 audit; [2], [4]-[9], [13]-[16], [18] added 2026-11-30 and still to be verified (CITATION_AUDIT.md). -->
[1] P. Chandak, K. Huang, and M. Zitnik, "Building a knowledge graph to enable precision medicine," *Sci. Data*, vol. 10, no. 1, Art. no. 67, 2023, doi: 10.1038/s41597-023-01960-3.

[2] K. Huang *et al.*, "A foundation model for clinician-centered drug repurposing," *Nat. Med.*, vol. 30, pp. 3601-3613, 2024, doi: 10.1038/s41591-024-03233-x.

[3] D. S. Himmelstein *et al.*, "Systematic integration of biomedical knowledge prioritizes drugs for repurposing," *eLife*, vol. 6, Art. no. e26726, 2017, doi: 10.7554/eLife.26726.

[4] A. Bordes, N. Usunier, A. Garcia-Durán, J. Weston, and O. Yakhnenko, "Translating embeddings for modeling multi-relational data," in *Proc. Adv. Neural Inf. Process. Syst. (NIPS)*, 2013, pp. 2787-2795.

[5] B. Yang, W. Yih, X. He, J. Gao, and L. Deng, "Embedding entities and relations for learning and inference in knowledge bases," in *Proc. Int. Conf. Learn. Represent. (ICLR)*, 2015, arXiv:1412.6575.

[6] T. Trouillon, J. Welbl, S. Riedel, É. Gaussier, and G. Bouchard, "Complex embeddings for simple link prediction," in *Proc. Int. Conf. Mach. Learn. (ICML)*, 2016, pp. 2071-2080, arXiv:1606.06357.

[7] Z. Sun, Z.-H. Deng, J.-Y. Nie, and J. Tang, "RotatE: Knowledge graph embedding by relational rotation in complex space," in *Proc. Int. Conf. Learn. Represent. (ICLR)*, 2019, arXiv:1902.10197.

[8] M. Ali *et al.*, "Bringing light into the dark: A large-scale evaluation of knowledge graph embedding models under a unified framework," *IEEE Trans. Pattern Anal. Mach. Intell.*, vol. 44, no. 12, pp. 8825-8845, 2022, doi: 10.1109/TPAMI.2021.3124805.

[9] S. Kapoor and A. Narayanan, "Leakage and the reproducibility crisis in machine-learning-based science," *Patterns*, vol. 4, no. 9, Art. no. 100804, 2023, doi: 10.1016/j.patter.2023.100804.

[10] N. A. Vasilevsky *et al.*, "Mondo: Unifying diseases for the world, by the world," medRxiv (preprint), 2022, doi: 10.1101/2022.04.13.22273750.

[11] D. Rogers and M. Hahn, "Extended-connectivity fingerprints," *J. Chem. Inf. Model.*, vol. 50, no. 5, pp. 742-754, 2010, doi: 10.1021/ci100050t.

[12] World Health Organization, "Neglected tropical diseases," WHO health topic page. [Online]. Available: https://www.who.int/health-topics/neglected-tropical-diseases (accessed Nov. 10, 2026).

[13] C. Morris *et al.*, "Weisfeiler and Leman go neural: Higher-order graph neural networks," in *Proc. AAAI Conf. Artif. Intell.*, vol. 33, 2019, pp. 4602-4609, doi: 10.1609/aaai.v33i01.33014602.

[14] M. Fey and J. E. Lenssen, "Fast graph representation learning with PyTorch Geometric," in *ICLR Workshop on Representation Learning on Graphs and Manifolds*, 2019, arXiv:1903.02428.

[15] G. Ke *et al.*, "LightGBM: A highly efficient gradient boosting decision tree," in *Proc. Adv. Neural Inf. Process. Syst. (NIPS)*, 2017, pp. 3146-3154.

[16] F. Pedregosa *et al.*, "Scikit-learn: Machine learning in Python," *J. Mach. Learn. Res.*, vol. 12, pp. 2825-2830, 2011.

[17] B. Efron, "Bootstrap methods: Another look at the jackknife," *Ann. Statist.*, vol. 7, no. 1, pp. 1-26, 1979, doi: 10.1214/aos/1176344552.

[18] S. Holm, "A simple sequentially rejective multiple test procedure," *Scand. J. Statist.*, vol. 6, no. 2, pp. 65-70, 1979.

[19] T. Saito and M. Rehmsmeier, "The precision-recall plot is more informative than the ROC plot when evaluating binary classifiers on imbalanced datasets," *PLOS ONE*, vol. 10, no. 3, Art. no. e0118432, 2015, doi: 10.1371/journal.pone.0118432.

[20] M. Schlichtkrull *et al.*, "Modeling relational data with graph convolutional networks," in *The Semantic Web (ESWC 2018)* (Lecture Notes in Computer Science). Cham, Switzerland: Springer, 2018, pp. 593-607, doi: 10.1007/978-3-319-93417-4_38.

[21] G. W. Brier, "Verification of forecasts expressed in terms of probability," *Mon. Weather Rev.*, vol. 78, no. 1, pp. 1-3, 1950, doi: 10.1175/1520-0493(1950)078<0001:VOFEIT>2.0.CO;2.

[22] C. Guo, G. Pleiss, Y. Sun, and K. Q. Weinberger, "On calibration of modern neural networks," arXiv:1706.04599, 2017.
