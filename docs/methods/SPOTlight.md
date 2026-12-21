# SPOTlight

SPOTlight (Elosua-Bayes et al. 2021, Nucleic Acids Research; https://github.com/MarcElosua/SPOTlight) trains a
seeded non-negative matrix factorisation (NMF) on reference marker genes, then explains each spatial location
as a non-negative least-squares mixture of the cell-type topic profiles. The benchmark uses SPOTlight 1.12.2
(Bioconductor 3.21), the version of the published runs. SPOTlight is reference-based and does not use the
spatial coordinates (Table 1 of the paper: spatial information no).

## How the benchmark runs it

- Adapter [`runner/adapters/spotlight.R`](../../runner/adapters/spotlight.R), method file
  [`runner/methods/SPOTlight.yaml`](../../runner/methods/SPOTlight.yaml).
- Environment: no export in `runner/envs/`. A conda env (`${env_roots.rebuilt_envs}/spotlight_bioc`) with
  conda-forge r-base 4.5.1 and Bioconductor 3.21: SPOTlight 1.12.2, scran 1.36.0, scuttle 1.18.0,
  SingleCellExperiment 1.30.1. At seed 1 the runner reproduces the published MERFISH (k = 17 reference) and
  kidney Hour4L outputs exactly.
- Inputs: raw counts restricted to the shared genes (`shared_only: true`; the kidney differs, below), the
  reference label column `cell_type`, the query counts.
- Outputs: `probs.csv` = the proportions `res$mat`; `native.csv` = `res_ss` (residual sum of squares),
  `n_tied_max` and `all_zero`, plus on the kidney the raw-label argmax `pred_source_label`, the argmax of the
  summed proportions `pred_summed_argmax` and the 26 `source_prop::<label>` columns.
- Label: `pred.csv` is the argmax of the proportions (`max.col`, ties to the first). Cells with no positive
  proportion get `unassigned`.

### Steps

As in the original benchmark script, written with the SPOTlight 1.12.2 vignette's code: `logNormCounts` on the
reference; `modelGeneVar` and `getTopHVGs(n = 3000)`; downsampling to at most 100 cells per type (`sample()`
only for types above 100) before the markers; `scoreMarkers` on the downsampled cells and the marker rule of the
variant; `SPOTlight(x, y, groups, mgs, hvg, weight_id = "mean.AUC")`, which runs `trainNMF` and
`runDeconvolution` with `scale = TRUE`.

### Parameters

| Parameter | Default | Meaning |
|---|---|---|
| `marker_min_auc`, `marker_top_n` | 0.8, null | the vignette's rule: every marker with mean.AUC > 0.8. Variant `top100_markers`: the top 100 per type, no cut |
| `marker_fallback_n` | 10 | a type with no marker above the cut gets its top 10 by mean.AUC (`trainNMF` stops otherwise) |
| `marker_cells`, `downsample_rule` | `downsampled`, `haoran` (the other values are `full` and `vignette`) | markers on the downsampled cells, sampling only types above the cap, as the original script |
| `n_hvg`, `n_cells_per_type` | 3000, 100 | vignette values |
| `exclude_genes_regex` | `^Rp[l\|s]\|Mt` | the vignette's ribosomal/mitochondrial filter for HVGs and markers. It matches no shared gene in the mouse and axolotl settings |
| `drop_zero_ref_cells` | true | reference cells with zero counts on the genes used are dropped (`logNormCounts` stops on zero size factors) |
| `blas_threads` | 4 | BLAS and OpenMP threads, pinned whatever `--threads` says; results are byte-identical at 1, 2 and 4 threads |
| `locale` | en_US.UTF-8 | collation and ICU collator. `split()` orders the types by collation, which sets the random stream of the downsample; the published runs used ICU en_US order |
| `scale`, `min_prop` | true, 0.01 | `SPOTlight()` defaults; 1.12.2 does not apply `min_prop` |
| `spatial_mode` | real | recorded only; SPOTlight uses no coordinates |

Per-setting overrides:

| Settings | Change | Why |
|---|---|---|
| `lymph_*` | `exclude_genes_regex: ^(RPL\|RPS\|MT-)` | the vignette filter written for human symbols (469 lymph-node genes match, including 11 `RPS6K*` kinase genes that are not ribosomal) |
| `kidney_*` | trained on the 26 raw snRNA labels (`source_label_key: name`), argmax recoded to the 20 reference types with the kidney label map; size factors, HVGs and markers on the full 27,133-gene reference, then restricted to the genes shared with the query; zero-count query cells left out and written `unassigned` (there are none); no ribosomal/mitochondrial filter | the original kidney procedure; with it the runner reproduces the published Hour4L run exactly (with the vignette filter, 98.4% of labels) |

On the kidney `probs.csv` sums the raw proportions into the 20 types (TAL = MTAL + CTAL1 + CTAL2, and so on),
so its argmax can differ from `pred.csv` (2.3% of Hour4L cells). `native.csv` holds both rules.

### Variants

| Variant | What changes | Role |
|---|---|---|
| `top100_markers` | top 100 markers per type, no AUC cut (the original rule) | main on the gene-panel settings (fewer than 1,000 shared genes: `merfish_*`, `kidney_*`, `snrna*` including `snrnaadult_F4C`) |
| `default` | the vignette's mean.AUC > 0.8 | main on the whole-transcriptome settings (`lymph_*`, `regen_*`, `dev_*`); sensitivity on the panel settings, not in the paper's figures |
| `no_spatial`, `permuted_spatial` | identical to `default` by construction | not used |

The job list picks the variant per setting by the shared-gene count in the input manifest.

### Seeds

Stochastic through the reference downsampling (`sample()` with R's generator, seeded from `--seed`); the NMF
start is SPOTlight's deterministic marker-based seed. The original scripts used `set.seed(1)`, so seed 1
reproduces the published runs. The paper uses ten seeds; `default_seeds` are 0-4.

### Resources

CPU, 4 threads. Measured: merfish_F4C_k17 30 s and 1.1 GiB; kidney_Hour4L 82 s and 4.5 GiB (48 s of it input
loading). The lymph node was not measured on 1.12.2; its `scoreMarkers` step took 13.8 GiB with an older
SPOTlight, and the RAM limit is 20 GiB.

## Run it

From the repository root, with a site file made from `runner/site.example.yaml`:

```bash
python runner/run.py --site runner/site.yaml --method SPOTlight --setting merfish_F4C_k17 --variant top100_markers --seed 1 --dry-run
python runner/run.py --site runner/site.yaml --method SPOTlight --setting merfish_F4C_k17 --variant top100_markers --seed 0,1,2
python runner/run.py --site runner/site.yaml --method SPOTlight --setting lymph_s4_s19 --variant default --seed 0
```

## Relation to the original scripts

The original benchmark script is
[`SPOTlight/spotlight_train_apply_score.R`](../../SPOTlight/spotlight_train_apply_score.R) (MERFISH, lymph node,
development; the folder README describes it, and
[`train_spolight_reference.sh`](../../SPOTlight/train_spolight_reference.sh) runs its MERFISH reference-size
sweep). Its kidney version is
[`SPOTlight/spotlight_train_apply_score_kidney_fixed.R`](../../SPOTlight/spotlight_train_apply_score_kidney_fixed.R).
The adapter follows both, step for step.

| Original script | Benchmark | Why |
|---|---|---|
| `set.seed(1)` | `set.seed(--seed)` | seed replicates; seed 1 reproduces the published runs |
| top 100 markers per type everywhere | top 100 on the gene panels; the vignette's mean.AUC > 0.8 on the whole-transcriptome settings | the package's documented rule where whole transcriptomes are available, the original rule on the panels |
| no ribosomal/mitochondrial filter | the vignette filter (no effect on the shared genes); a human-symbol version on the lymph node; none on the kidney | follows the vignette where it matters and keeps the published kidney run reproducible |
| stops when a type has no marker | fallback to its top 10 markers | `trainNMF` cannot train without markers; happens only with the vignette rule |
| reference restricted to the shared genes by the caller | `shared_only: true` (kidney: the original full-transcriptome procedure) | the same gene space as the published runs |
| locale of the calling shell | en_US collation set by the adapter (stops if it cannot) | the type order sets the downsampling stream |
