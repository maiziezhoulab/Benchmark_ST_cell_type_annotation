# Methods

One row per method in the benchmark. Each method has one adapter in `runner/adapters/`, one method file in
`runner/methods/` and a page in this folder; the original scripts of the published runs are in the folder named in
the last-but-one column.

| Method | Type | Output to label | Spatial coordinates | Language / env | GPU | Stochastic (seeds in the paper) | Variants run (role) | Adapter, method file, original scripts | Upstream code and version |
|---|---|---|---|---|---|---|---|---|---|
| [BANKSY](BANKSY.md) | reference-free clustering | clusters, unlabelled | Yes | R / system R 4.5 + `r_libs.r45` | no | yes (10: 2024, 1-4, 10-14) | `kgrid`, `kstab` (main); `oracle` (labelled upper bound); `oracle_pm2` (sensitivity); `fixedK` (spatial analysis) | `banksy.R`, `BANKSY.yaml`, `BANKSY/` | prabhakarlab/Banksy, Banksy 1.4.0 |
| [CARD](CARD.md) | reference-based | argmax of proportions | Yes | R / `r-gis` (R 4.4.3) + `r_libs.r44` | no | no (one run per section) | `default`; `permuted_spatial` (spatial analysis) | `card.R`, `CARD.yaml`, `CARD/` | YMa-lab/CARD, CARD 1.1 |
| [cell2location](cell2location.md) | reference-based | argmax of abundances | No | Python / `c2l` | yes | yes (10) | `default`; `no_gene_filter`, `tutorial_gene_filter` (sensitivity) | `cell2location.py`, `cell2location.yaml`, `cell2location/` | BayraktarLab/cell2location, 0.1.5 with scvi-tools 1.3.3 |
| [DestVI](DestVI.md) | reference-based | argmax of proportions | No | Python / `DestVI` | yes | yes (10) | `default`; `condscvi_default_lr` (sensitivity, kidney) | `destvi.py`, `DestVI.yaml`, `DestVI/` | scverse/scvi-tools 1.1.6.post2 |
| [GraphST](GraphST.md) | reference-based | mapping weights aggregated by type, argmax | Yes | Python / `GraphST` | yes (lymph node on the CPU) | yes (10: 2024, 1-4, 10-14) | `default`; `spatial_mode` none or permuted, `expression_graph` (spatial analysis); not run on the kidney | `graphst.py`, `GraphST.yaml`, `GraphST/` | JinmiaoChenLab/GraphST 1.1.1 |
| [Nicheformer](Nicheformer.md) | reference-based (foundation model) | argmax of classifier scores | No | Python / `nicheformer_env` | yes | yes (10: 0-9) | `head_tuning`, `partial_finetune`; `partial_finetune_valblock`, `partial_finetune_lr1e5` (sensitivity) | `nicheformer.py`, `Nicheformer.yaml`, `Nicheformer/` | theislab/nicheformer at 485cadb, `nicheformer.ckpt` |
| [RCTD](RCTD.md) | reference-based | native label (`first_type`, doublet mode) | No | R / system R 4.5 + `r_libs.r45` | no | the seed only changes the sigma subsample and reference downsampling; the captions show RCTD as one run | `default` | `rctd.R`, `RCTD.yaml`, `RCTD/` | dmcable/spacexr 2.2.1 |
| [scANVI](scANVI.md) | reference-based | native label (`predict()`) | No | Python / `DestVI` | yes | yes (10) | `default` | `scanvi.py`, `scANVI.yaml`, `scVI/` | scverse/scvi-tools 1.1.6.post2 |
| [scCello](scCello.md) | reference-based (foundation model) | argmax of classifier scores | No | Python / `scCello` | yes | yes (10: 0-9) | `head_tuning`, `partial_finetune`; `partial_finetune_valblock` (sensitivity) | `sccello.py`, `scCello.yaml`, `scCello/` | DeepGraphLearning/scCello, code tree of the published runs; checkpoint `scCello-zeroshot` revision e59304e5 |
| [scGPT](scGPT.md) | reference-based (foundation model) | argmax of classifier scores; reference mapping: native k-NN vote | No | Python / `scGPT` | yes | yes (10: 0-9) | `reference_mapping`, `head_tuning`, `partial_finetune`; `partial_finetune_valblock` (sensitivity) | `scgpt.py`, `scGPT.yaml`, `scGPT/` | bowang-lab/scGPT 0.2.4 at 0cd3c73 (+ `return_attn` patch), `scGPT_human` |
| [Seurat](Seurat.md) | reference-based | native label (`predicted.id`) | No | R / system R 4.5 + `r_libs.r45` | no | no (one run per section) | `default` | `seurat.R`, `Seurat.yaml`, `Seurat/` | satijalab/seurat, Seurat 5.3.1 |
| [SingleR](SingleR.md) | reference-based | native label (`labels`) | No | R / system R 4.5 + `r_libs.r45` | no | no (one run per section) | `default` | `singler.R`, `SingleR.yaml`, `SingleR/` | SingleR 2.10.0 (Bioconductor) |
| [SpaGCN](SpaGCN.md) | reference-free clustering | clusters, unlabelled | Yes | Python / `env_ST` | no | yes (10: 2024, 1-4, 10-14) | `kgrid`, `kstab` (main); `oracle_pm2_*` (sensitivity); `fixedK`, expression-graph and `spatial_mode` variants (spatial analysis) | `spagcn.py`, `SpaGCN.yaml`, `SpaGCN/` | jianhuupenn/SpaGCN 1.2.7 |
| [SpatialDWLS](SpatialDWLS.md) | reference-based | argmax of proportions | No | R / `giotto-r44` | no | yes, through the query clustering (10) | `default` | `spatialdwls.R`, `SpatialDWLS.yaml`, `spatialDWLS/` | Giotto Suite 4.2.2 (`runDWLSDeconv`) |
| [Spatial-ID](SpatialID.md) | reference-based | native label (stage-2 classifier) | Yes | Python / `spatialid` | yes | yes (10: 2024, 1-4, 10-14) | `default`; `compiled_trainer` (sensitivity); `spatial_mode` none or permuted, `official_trainer` (spatial analysis) | `spatialid.py`, `SpatialID.yaml`, `Spatial-ID/` | SpatialID 1.0.4 (STOmics/SpatialID 8cda5b2) with the original scripts' edits |
| [SPOTlight](SPOTlight.md) | reference-based | argmax of proportions | No | R / `spotlight_bioc` | no | yes (10) | `top100_markers` (gene panels), `default` (whole transcriptome) | `spotlight.R`, `SPOTlight.yaml`, `SPOTlight/` | MarcElosua/SPOTlight 1.12.2 |
| [STdeconvolve](STdeconvolve.md) | reference-free topics | topics, unlabelled (argmax topic) | No | R / `STdeconvolve` | no | yes (10 seeds, 5 distinct fits) | `default`, `kpool` | `stdeconvolve.R`, `STdeconvolve.yaml`, `STdeconvolve/` | JEFworks-Lab/STdeconvolve 1.3.2 |
| [SToFM](SToFM.md) | reference-based (foundation model) | argmax of classifier scores | Yes | Python / `SToFM` (+ pinned overlay) | yes | yes (10: head tuning 0, 5-9, 15-18; partial fine-tuning 0-9) | `head_tuning`, `partial_finetune_yuling0926`; `head_tuning_valblock` (sensitivity); `spatial_mode` permuted (spatial analysis) | `stofm.py`, `SToFM.yaml`, `SToFM/` | PharMolix/SToFM at 2354d57 with the original scripts' edits |
| [TACCO](TACCO.md) | reference-based | argmax of scores | No | Python / `TACCO_env` | no | no (one run per section) | `default` | `tacco.py`, `TACCO.yaml`, `TACCO/` | simonwm/tacco 0.4.0.post1 |
| [Tangram](Tangram.md) | reference-based | mapping weights aggregated by type, argmax | No | Python / `loki_env` | yes | yes (10; kidney: one run per section) | `default`; `hvg_on_counts` (sensitivity) | `tangram.py`, `Tangram.yaml`, `Tangram/` | broadinstitute/Tangram, tangram_sc 1.0.4 |

## How to read the table

"Spatial coordinates" follows Table 1 of the paper. "Output to label" is the rule that turns each method's native
output into `pred.csv`: the argmax of proportions, abundances or classifier scores; mapping weights summed per
reference type and then the argmax; the method's own label; or, for the three reference-free methods, cluster or
topic IDs that are scored with clustering and structure-aware metrics. Env names are the conda environments named in
the method files (under `env_roots` in `site.yaml`); the R methods without a conda env use the `rscript` and R
library set in `site.yaml`. Seeds are those of the paper's main runs; sensitivity runs often use fewer. "Variants
run" names the method-file variants that were run for the revision, with their role: the variants marked main, or
with no role, make the figures of the paper; the sensitivity, spatial-analysis and upper-bound variants are
additional runs that the paper's figures do not show. Each page lists every variant, including the ones that were
not run. The foundation models (scGPT, scCello, Nicheformer, SToFM) run on the lymph-node data
only. Adapter and method file names are relative to `runner/adapters/` and `runner/methods/`; the original scripts
folder is at the repository root.

## Pages

[BANKSY](BANKSY.md) · [CARD](CARD.md) · [cell2location](cell2location.md) · [DestVI](DestVI.md) ·
[GraphST](GraphST.md) · [Nicheformer](Nicheformer.md) · [RCTD](RCTD.md) · [scANVI](scANVI.md) ·
[scCello](scCello.md) · [scGPT](scGPT.md) · [Seurat](Seurat.md) · [SingleR](SingleR.md) · [SpaGCN](SpaGCN.md) ·
[SpatialDWLS](SpatialDWLS.md) · [Spatial-ID](SpatialID.md) · [SPOTlight](SPOTlight.md) ·
[STdeconvolve](STdeconvolve.md) · [SToFM](SToFM.md) · [TACCO](TACCO.md) · [Tangram](Tangram.md)
