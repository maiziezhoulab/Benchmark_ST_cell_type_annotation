# Reproducing the figures and tables

This page links each figure and table of the revised paper to the runs behind it. For each item it gives the
runner settings, the methods and variants, which run is shown, and what is computed from the predictions.

Figure and table numbers follow the revised manuscript, which is under review; they may change at publication.
The notebooks in `Analysis/` belong to the first preprint and use its numbering (see "Earlier version" at the
end).

The runner in this repository produces the predictions. The scoring code, the figure source data and the plotting
code of the revised paper are not part of this release.

## What the runner reproduces

Every run of the runner is one command:

    python runner/run.py --site site.yaml --method <Method> --setting <setting id> --seed <s> [--variant <v>]

Each run writes `pred.csv`, one label per query cell, plus the method's native output and a runtime record
(see [Running the benchmark](running.md)). Scores are computed from `pred.csv` and the held-out ground truth.
Metric definitions are in the Methods section of the paper.

Run counts, as the figure captions state them:

- **Stochastic methods**: ten random seeds; in the kidney figure, Tangram ran once per section.
- **Deterministic methods**: one run.
- **"Median run"** below means the run ranked at the median by macro F1. The captions of Figs. 6 and 9 define it
  as the fifth of ten runs ranked by increasing macro F1.

RCTD accepts a seed, but the seed only changes the sigma fit and the downsampling of large reference types, so
different seeds often give identical labels (see [RCTD](methods/RCTD.md)).

## The eight benchmark settings

| Setting in the paper | Runner setting ids | Reference -> query | Query sections |
|---|---|---|---|
| MERFISH, within batch | `merfish_F4C_k17` | 17 batch-0503 sections -> section 0503_F4_C | 1 |
| MERFISH, cross batch | `poolcs_merA_merB__<section>` (18) | batch-0415 neurons -> batch-0503 neurons, 143 shared genes, 27 harmonised classes | 18 (five mice) |
| Xenium -> MERFISH | `poolcs_xenA_merB__<section>` (18) | Xenium spinal cord neurons -> batch-0503 neurons, same genes and classes | 18 (five mice) |
| snRNA-seq -> MERFISH | not defined in `runner/settings/` (see below) | harmonised snRNA-seq atlas -> batch-0503 neurons | 18 (five mice) |
| Open-ST lymph node | `lymph_s4_s19` | section 4 -> section 19 | 1 |
| Xenium kidney | `kidney_<stage><L or R>` (12) | pooled snRNA-seq reference of the six time points -> each kidney section | 12 (six mice) |
| Axolotl development | `dev_s54_s44`, `dev_s44_s54` | stage 54 -> stage 44, and the reverse direction | 2 |
| Axolotl regeneration | `regen_rep12_rep3`, `regen_rep13_rep2`, `regen_rep23_rep1` | two 5-DPI replicates -> the third (leave one replicate out) | 3 |

The snRNA-seq -> MERFISH setting of the paper uses neurons only (10,815 query cells, Table 2). The snRNA-seq
settings in `runner/settings/snrna.yaml` use whole sections, so they are not this setting.

The full list of runner settings is in [Settings](settings.md). The dataset sources are in [Datasets](datasets.md).

## Main figures

| Figure | What it shows | Settings | Methods (variants) | Run shown | Computed from predictions |
|---|---|---|---|---|---|
| 1 | Benchmark overview (schematic) | none | none | none | none |
| 2a | Reference-based methods across the eight settings: classification and structure-aware metrics, ranks and min-max scaled scores | all eight above | 13 conventional reference-based methods (12 on the kidney, where GraphST ran out of memory); for the lymph node, ranks also include the nine foundation-model configurations | mean of ten seeds; deterministic methods once | per-setting scores, then ranks within each row |
| 2b | Five highest-ranked methods per metric (macro F1, accuracy, AvgBIO) with 95% bootstrap intervals | all eight | as 2a | every run (single-section settings) or section means | mean rank over the eight settings; bootstrap over seeds, sections or animals (10,000 resamples) |
| 3a, 3b | Scores as the MERFISH reference grows from 1 to 17 sections | `merfish_series_k1` ... `merfish_series_k17` (query 0503_F4_C) | reference-based methods (default variants) | mean of ten seeds; deterministic methods once | six metrics per reference size |
| 3c | Neuronal annotation with cross-batch MERFISH, Xenium or snRNA-seq references | the cross-batch and Xenium -> MERFISH settings above; the snRNA-seq setting is not in the runner | 13 methods | median run | mean over the 18 query sections |
| 4a, 4b | Accuracy along the neuronal hierarchy (Spatial-ID); per-type accuracy for each method | `merfish_F4C_k17` | reference-based methods | see the figure legend | accuracy at each hierarchy level; correct/total cells per type |
| 5 | Lymph node heatmap, 9 metrics x 22 configurations | `lymph_s4_s19` | 13 conventional methods + 9 foundation-model configurations (below) | mean of ten seeds; deterministic methods once | nine metrics |
| 6a-c | Lymph node: predicted labels in space, ground truth, UMAPs of 12 embedding configurations | `lymph_s4_s19` | as Fig. 5 | median run | none (labels and embeddings as written by each run) |
| 7a-c | Lymph node downstream biology: four cell types in space; marker AUC-ROC and pathway MAE against per-type F1 | `lymph_s4_s19` | as Fig. 5 | see the figure legend | marker-signature AUC-ROC; ssGSEA MAE over ten Reactome pathways; Spearman correlation with BH adjustment |
| 8a-d | Kidney injury and repair: marker-gene overlap, scores by stage, proportion deviations, Inj-PT and FR-PT proportions | the 12 kidney settings | 12 reference-based methods | mean of ten seeds (Tangram: one run) | top-10/20/30 DE gene overlap; per-stage scores; predicted minus true proportions |
| 9a, 9b | Axolotl closed-set heatmaps | `regen_rep12_rep3` (a); `dev_s54_s44` (b) | 13 methods | mean of ten seeds; deterministic methods once | nine metrics on reference-present cells |
| 9c-i | Axolotl reference-absent populations: label assignment, unknown-score AUROC/AUPRC | `dev_s54_s44` (c); `dev_s44_s54` (d-i) | 13 methods | median run (closed-set macro F1) | assignment shares; AUROC and AUPRC of each method's unknown score |
| 10 | Annotation with large language models | not produced by the runner | GPT-4.1, Claude Sonnet 4.5 via AnnDictionary | n/a | binary and categorical agreement |

The lymph node foundation-model configurations (Figs. 2, 5, 6):

| Configuration | `--method` | `--variant` |
|---|---|---|
| scGPT partial fine tuning / head tuning / reference mapping | `scGPT` | `partial_finetune` / `head_tuning` / `reference_mapping` |
| scCello partial fine tuning / head tuning | `scCello` | `partial_finetune` / `head_tuning` |
| Nicheformer partial fine tuning / head tuning | `Nicheformer` | `partial_finetune` / `head_tuning` |
| SToFM partial fine tuning / head tuning | `SToFM` | `partial_finetune_yuling0926` / `head_tuning` |

The variant ids are the names used on the command line. Their parameters are listed in the method pages.

## Tables

| Table | Content | Where it comes from |
|---|---|---|
| 1 | The 20 methods: type, use of spatial coordinates, output | `runner/methods/*.yaml`; [method index](methods/index.md) |
| 2 | Reference and query of each setting: cells and genes | the paper; for the settings above, the input manifests written by `runner/inputs/` hold the cell and gene counts of each reference and query |
| 3 | Practical guidance by scenario | summary of Figs. 2-9 |

## Supplementary analyses

The supplementary analyses that the main text and captions refer to, and their settings:

| Analysis | Settings | Methods (variants) |
|---|---|---|
| Foundation-model configurations, lymph node | `lymph_s4_s19` | the nine configurations above |
| Section-level results of Fig. 3c | the 36 per-section cross-batch and Xenium -> MERFISH settings (the snRNA-seq part is not in the runner) | 13 methods |
| Other regeneration folds; reverse developmental direction | `regen_rep13_rep2`, `regen_rep23_rep1`; `dev_s44_s54` | 13 methods |
| Reference-free methods at the selected clustering resolution or topic number (selection rules on the [BANKSY](methods/BANKSY.md), [SpaGCN](methods/SpaGCN.md) and [STdeconvolve](methods/STdeconvolve.md) pages) | the benchmark settings | BANKSY, SpaGCN, STdeconvolve |
| Runtime and memory | every run (`runtime.json`) | all |

## Earlier version (first preprint)

The notebooks and scripts in `Analysis/` made the figures of the first preprint, whose numbering differs from the
revised paper. They read the original result tables. The revised figures use the reruns described above.
