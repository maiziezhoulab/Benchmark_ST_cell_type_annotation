# SingleR

SingleR (Aran et al. 2019, Nature Immunology; https://github.com/dviraran/SingleR) labels each query cell by
Spearman correlation with the reference types on marker genes, then fine-tunes among the closest types. The
benchmark uses SingleR 2.10.0 on Seurat LogNormalize values. SingleR is reference-based and does not use the
spatial coordinates (Table 1 of the paper: spatial information no).

## How the benchmark runs it

- Adapter [`runner/adapters/singler.R`](../../runner/adapters/singler.R), method file
  [`runner/methods/SingleR.yaml`](../../runner/methods/SingleR.yaml).
- Environment: no conda env and no export in `runner/envs/`. System R 4.5.0 (`rscript` in `site.yaml`) with
  an R 4.5 library (`r_libs.r45`) holding SingleR 2.10.0, Seurat 5.3.1, SeuratObject 5.2.0,
  SingleCellExperiment 1.30.1, beachmat 2.24.0 and BiocParallel 1.42.2, the library of the published runs.
- Inputs: raw integer counts with the full gene sets (`shared_only: false`; LogNormalize uses the library size
  over all genes and SingleR intersects the genes itself, 296 common genes on the kidney), and the reference
  label column `cell_type`.
- Outputs: `probs.csv` = SingleR's per-type `scores`; `native.csv` = `labels`, `pruned.labels`,
  `delta.next` and `max_score`.
- Label: `pred.csv` is SingleR's `labels`, the method's own label.

### Parameters

| Parameter | Default | Meaning |
|---|---|---|
| `shared_only` | false | full gene sets, as in the published runs |
| `normalization_method`, `scale_factor` | LogNormalize, 10000 | `NormalizeData` on reference and query |
| `scale_data` | true | `ScaleData()` as in the original scripts. SingleR reads only the log counts, so it cannot change the result; it costs time and memory on large references (most of the 70 GiB on the kidney) |
| `de_method` | wilcox | `SingleR(de.method = "wilcox")` |
| `num_threads` | threads | `num.threads` = `--threads`; the published runs used one thread, and the labels do not depend on it |
| `label_field` | labels | which SingleR field goes into `pred.csv` (`labels` or `pruned.labels`) |
| `spatial_mode` | real | accepted for the spatial analysis; no effect |

All other SingleR defaults are kept (`genes = "de"`, `quantile = 0.8`, `fine.tune = TRUE`,
`tune.thresh = 0.05`, `prune = TRUE`). No per-setting overrides.

### Variants

| Variant | What changes | Role |
|---|---|---|
| `default` | `pred.csv` = `labels` | main |
| `pruned` | `pred.csv` = `pruned.labels` (NA becomes `unassigned`) | not used |

### Seeds

Deterministic: classification is per cell with no random step. `set.seed(--seed)` has no effect. The paper uses
one run per section.

### Resources

CPU only, 8 threads. Measured: merfish_F4C_k17 39 s and 1.4 GiB; snrna_F4C 2 min and 22.5 GiB;
regen_rep12_rep3 1.5 min and 13.2 GiB; lymph_s6_s19 5 min and 36 GiB; kidney_Hour4L 13 min and 70 GiB.
Most of the memory goes to `ScaleData` on all reference genes. The RAM limit for lymph_s4_s19 is 80 GiB.

## Run it

From the repository root, with a site file made from `runner/site.example.yaml`:

```bash
python runner/run.py --site runner/site.yaml --method SingleR --setting regen_rep12_rep3 --seed 0 --dry-run
python runner/run.py --site runner/site.yaml --method SingleR --setting regen_rep12_rep3 --seed 0
python runner/run.py --site runner/site.yaml --method SingleR --setting kidney_Hour4L --variant pruned --seed 0
```

## Relation to the original scripts

The SingleR calls are copied from [`SingleR/singleR_mouse.r`](../../SingleR/singleR_mouse.r), which the
rerun reproduces 100% for MERFISH at reference sizes 1, 5, 10 and 17. `SingleR_Kidney.r`,
`humanLymph_SingleR.r`, `Development_SingleR.r`, `regeneration_SingleR.r` and `SingleR_scNucleus.r` in the
same folder make the same calls:

```r
NormalizeData(normalization.method = "LogNormalize", scale.factor = 10000); ScaleData()   # reference and query
SingleR(test = query_sce, ref = ref_sce, labels = cell_types, de.method = "wilcox")
```

The exact script behind the published kidney labels was not kept; `SingleR_Kidney.r` makes the same calls.

| Original script | Benchmark | Why |
|---|---|---|
| Counts taken from the h5ad `X`. For the kidney query and for both lymph-node objects this held normalised values | raw integer counts from the standard inputs | SingleR expects counts before LogNormalize. On the kidney only the query changes and the per-cell Spearman correlations are unaffected, so the kidney labels reproduce 100%. On the lymph node the reference changes too, which changes the Wilcoxon marker genes, so the lymph-node labels differ from the published run |
| Kidney labels recoded in the script (MTAL/CTAL1/CTAL2 to TAL, EC1/EC2 to EC, and so on) | `cell_type` of the standard kidney reference, recoded with the same map in `runner/settings/kidney.yaml` | identical labels for all 126,578 nuclei |
| one thread (`SerialParam`) | `num.threads` = `--threads` | resources only; MERFISH with 8 threads reproduces the 1-thread labels |
| `pred` taken from `labels` | `labels` for every dataset; `pruned.labels` in `native.csv` and in variant `pruned` | one label rule for all datasets |
| `write.csv` of the SingleR result; `peakRAM()`, `Sys.time()` | `pred.csv`, `probs.csv`, `native.csv`; profiling removed | one output contract; the runner measures time and memory |
| no seed | `set.seed(--seed)` | SingleR is deterministic |

The comments in the lymph-node script name SingleR 2.4.1; the version of the published runs is 2.10.0.
