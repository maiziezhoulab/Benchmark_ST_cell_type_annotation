# Seurat

Seurat label transfer (Stuart et al. 2019, Cell; https://github.com/satijalab/seurat) finds anchors, pairs of
mutual nearest neighbours between the reference and the query in a shared PCA space, and transfers the
reference labels through a weighted vote over the anchors. The benchmark uses Seurat 5.3.1 (SeuratObject
5.2.0). Seurat is reference-based and does not use the spatial coordinates (Table 1 of the paper: spatial
information no).

## How the benchmark runs it

- Adapter [`runner/adapters/seurat.R`](../../runner/adapters/seurat.R), method file
  [`runner/methods/Seurat.yaml`](../../runner/methods/Seurat.yaml).
- Environment: no conda env and no export in `runner/envs/`. System R 4.5.0 (`rscript` in `site.yaml`) with
  an R 4.5 library (`r_libs.r45`) holding Seurat 5.3.1 and SeuratObject 5.2.0, the versions of the published
  runs.
- Inputs: raw integer counts with the full reference and query gene sets (`shared_only: false`), and the
  reference label column `cell_type`. Seurat normalises inside the adapter (`NormalizeData`, LogNormalize).
- Outputs: `probs.csv` = the `prediction.score.<type>` columns of `TransferData`, renamed back to the
  reference type names; `native.csv` = `predicted.id`, `prediction.score.max` and `n_types_at_max` (types
  tied at the top score).
- Label: `pred.csv` is `predicted.id`, Seurat's own label.

### Parameters

| Parameter | Default | Meaning |
|---|---|---|
| `shared_only` | false | full gene sets, as in the published runs. The 2,000 variable genes are chosen on the full reference and `FindTransferAnchors` keeps those present in the query (kidney: 111 of 2,000) |
| `dims` | 30 | `dims = 1:30` in `FindTransferAnchors` and `TransferData` |
| `k_filter` | "NA" | `FindTransferAnchors(k.filter)`. "NA" is the Seurat 5 default (no anchor filtering); Seurat 4.x used 200 |
| `spatial_mode` | real | accepted for the spatial analysis; Seurat never sees the coordinates, so it has no effect |

The other steps use Seurat defaults: `FindVariableFeatures` (vst, 2,000 genes), `ScaleData`, `RunPCA`, and
`FindTransferAnchors(reference.reduction = "pca")`. No per-setting overrides.

### Variants

| Variant | What changes | Role |
|---|---|---|
| `default` | as above | main |
| `shared_genes` | reference and query restricted to the shared genes first | not used |
| `kfilter200` | `k.filter = 200`, the Seurat 4.x default | not used; agrees 98.2% with the published kidney labels (see below) |

### Seeds

Deterministic: Seurat seeds its own random steps (`RunPCA(seed.use = 42)` and the annoy neighbour search).
`set.seed(--seed)` is called but has no effect. The paper uses one run per section.

### Resources

CPU only; the Seurat steps used here are single-threaded (`threads: 4`). Measured: merfish_F4C_k17 36 s and
1.4 GiB; snrna_F4C 1.2 min and 5.8 GiB; lymph_s6_s19 2 min and 5.6 GiB; kidney_Hour4L 4.3 min and 15 GiB.
`kfilter200` is slower (MERFISH 11 min, kidney 34 min and 17 GiB).

## Run it

From the repository root, with a site file made from `runner/site.example.yaml`:

```bash
python runner/run.py --site runner/site.yaml --method Seurat --setting merfish_F4C_k17 --seed 0 --dry-run
python runner/run.py --site runner/site.yaml --method Seurat --setting merfish_F4C_k17 --seed 0
python runner/run.py --site runner/site.yaml --method Seurat --setting kidney_Hour4L --variant kfilter200 --seed 0
```

## Relation to the original scripts

The Seurat calls are copied from [`Seurat/seurat_Mouse.r`](../../Seurat/seurat_Mouse.r) (`run_one_series()`).
`Kidney_Seurat.r`, `Seurat_HumanLymph.r`, `Seurat_development.r`, `Seurat_regeneration.r` and
`Seurat_scNucleus.r` in the same folder make the same calls with Seurat defaults:

```r
NormalizeData(); FindVariableFeatures(); ScaleData(); RunPCA()      # query and reference
FindTransferAnchors(reference = ref, query = query, dims = 1:30, reference.reduction = "pca")
TransferData(anchorset = anchors, refdata = <reference label>, dims = 1:30)
```

The adapter keeps the query's own `FindVariableFeatures`, `ScaleData` and `RunPCA`, as the scripts did. The
kidney script processes the reference first; the order does not matter because every step is deterministic.

| Original script | Benchmark | Why |
|---|---|---|
| Counts read from CSV and cast to integer; for the lymph-node and axolotl data the CSVs held normalised values, so the cast truncated them | raw integer counts from the standard inputs | Seurat normalises counts itself. For MERFISH and the kidney the CSVs held raw counts and the inputs are identical |
| `dims = 1:30` in the code | `dims: 30` in the method file | parameters live in the method file; same value |
| `k.filter` left at the installed Seurat's default | `k.filter` set explicitly, default "NA" (the Seurat 5 default) | the default changed in Seurat 5.0.0. The published MERFISH labels match the Seurat 5 default 100%. The published kidney labels match `k.filter = 200` 98.2% and the Seurat 5 default 87.4% (variant `kfilter200`) |
| `write.csv(predictions)` | `pred.csv`, `probs.csv`, `native.csv`; score columns mapped back to the original type names | one output contract for all methods |
| runtime and memory profiling, one process per series | removed; one setting per process | the runner measures wall time and peak memory |
| BLAS threads set to 1 in the kidney script only | BLAS threads = `--threads` | resources only; results do not depend on it |
| no seed | `set.seed(--seed)` | no effect, Seurat seeds itself |
