# SpatialDWLS

SpatialDWLS (Dong and Yuan 2021, Genome Biology; https://github.com/RubD/Giotto) deconvolves spatial data with
dampened weighted least squares (DWLS) on a marker-gene signature matrix. It first selects the cell types
present in each cluster of locations, then deconvolves each location restricted to those types. The benchmark
runs Giotto Suite 4.2.2's `runDWLSDeconv` through Giotto's documented workflow. SpatialDWLS is reference-based
and does not use the spatial coordinates (Table 1 of the paper: spatial information no): `runDWLSDeconv` reads
only the expression, the signature and a cluster column, and the clusters come from an expression
nearest-neighbour graph.

## How the benchmark runs it

- Adapter [`runner/adapters/spatialdwls.R`](../../runner/adapters/spatialdwls.R) (with
  `adapters/_lib/giotto_dwls_patch.R`), method file
  [`runner/methods/SpatialDWLS.yaml`](../../runner/methods/SpatialDWLS.yaml).
- Environment: no export in `runner/envs/`. A conda env with R 4.4.3 (`${env_roots.rebuilt_envs}/giotto-r44`)
  with Giotto 4.2.2, GiottoClass 0.4.10, GiottoUtils 0.2.5 and GiottoVisuals 0.2.13 installed from GitHub
  source (drieslab commits ce7c20c, fbc47b6, bf4fe69, 5117780). Later commits of these versions need R 4.5.
  No Python is needed.
- Inputs: raw counts restricted to the shared genes (`shared_only: true`, see below), the reference label
  column `cell_type`, and the query (its coordinates are loaded into the Giotto object but not used).
- Outputs: `probs.csv` = the DWLS proportions; `native.csv` = `leiden_clus` (the query clusters DWLS pools
  over), `n_tied_max`, and the flags `dwls_na` and `dwls_all_zero`. `versions.json` counts every solver call,
  so a run in which DWLS never solved cannot pass.
- Label: `pred.csv` is the argmax of the proportions (ties to the first type in reference order). Cells with
  NA or all-zero proportions get `unassigned`.

### Workflow

Reference: `normalizeGiotto`, `findMarkers_one_vs_all(method = "scran", min_feats = 3)`, the top 10 markers per
type, `makeSignMatrixDWLSfromMatrix` on the normalised reference. Query: `normalizeGiotto(scalefactor = 6000)`,
`addStatistics`, `calculateHVF`, `runPCA`, `createNearestNetwork(dimensions_to_use = 1:10, k = 15)`, Leiden
clustering (resolution 0.4, 1,000 iterations), then `runDWLSDeconv(n_cell = 50, cutoff = 2)`.

### Parameters

| Parameter | Default | Meaning |
|---|---|---|
| `shared_only` | true | the reference is restricted to the shared genes before normalisation and marker selection, a change from the vignette. With the full reference Giotto's solver crashes on the kidney (`nearPD`/`eigen`). It changes something only where the reference has more genes than the query (kidney, snRNA) |
| `marker_min_feats`, `markers_per_type` | 3, 10 | scran markers |
| `scalefactor` | 6000 | query normalisation, as in Giotto's Visium tutorial |
| `use_hvf`, `nn_dimensions`, `nn_k` | true, 1:10, 15 | PCA on the variable genes, then the kNN network |
| `leiden_resolution`, `leiden_n_iterations` | 0.4, 1000 | query clustering that defines DWLS's cluster column |
| `n_cell`, `cutoff` | 50, 2 | `runDWLSDeconv` defaults |
| `patch_giotto` | true | four small fixes of Giotto internals (below); false runs Giotto verbatim, which crashes on some settings |
| `spatial_mode` | real | recorded only; permuted coordinates give byte-identical outputs |

Changes from the documented workflow: `filterGiotto` is skipped (its Visium thresholds would remove most cells
of a 300-500-gene panel, and no query cell may be dropped), and `doLeidenClusterIgraph` replaces
`doLeidenCluster` (the same algorithm in R/igraph, so no Python env is needed).

Patches in `_lib/giotto_dwls_patch.R` (verbatim Giotto 4.2.2 source with each change marked; these bugs are
still in Giotto 4.2.3): P1, a cluster or cell with fewer than 2 signature genes crashes Giotto, so it gets NA
(as Giotto does for cells without signature expression); P2, a single-type cluster is compared (`==`) instead
of assigned (`<-`) to 1, fixed to the assignment; P3, a one-cell cluster drops to a vector, fixed with
`drop = FALSE`; P4, when the dampening constant comes out empty (all cross-validation fits NaN) and the solve
then fails on non-finite input, the cell gets Giotto's own no-result value instead of stopping the run. P4
acts in every snRNA-to-MERFISH run (0.7-4.9% of query cells, all `unassigned`) and in a few kidney runs (1-4
cells). Giotto also solves, without a message, some cells of clusters with an empty dampening constant without
any dampening; this is not patched.

### Variants

| Variant | What changes | Role |
|---|---|---|
| `default` | as above | main |
| `no_spatial`, `permuted_spatial` | `spatial_mode` none or permuted; identical to `default` by construction | not used |

### Seeds

Stochastic only through the query clustering: `runPCA` and Leiden are seeded with `--seed` (Giotto's default
would be 1234). The DWLS solve itself is deterministic. The clustering also changes with the thread count at
full size (kidney_Hour12L: 495 clusters at 4 threads, 496 at 1 thread), so pass `--threads 4` to match the
benchmark runs; the method file's default is 8. The paper uses ten seeds; `default_seeds` are 0, 1, 2.

### Resources

CPU; the per-cell DWLS loop is single-threaded. Measured at 4 threads: merfish_F4C_k17 27 min and 1.6 GiB;
regen_rep12_rep3 12 min and 18.4 GiB; kidney_Hour4L 2.5 h and 4.0 GiB; lymph_s6_s19 44 min and 43 GiB. The
largest kidney section takes about 3.7 h.

## Run it

From the repository root, with a site file made from `runner/site.example.yaml`:

```bash
python runner/run.py --site runner/site.yaml --method SpatialDWLS --setting merfish_F4C_k17 --seed 0 --threads 4 --dry-run
python runner/run.py --site runner/site.yaml --method SpatialDWLS --setting merfish_F4C_k17 --seed 0,1,2 --threads 4
python runner/run.py --site runner/site.yaml --method SpatialDWLS --setting kidney_Hour4L --seed 0 --threads 4
```

## Relation to the original scripts

[`spatialDWLS/`](../../spatialDWLS/) in this repository holds the MERFISH version of the custom wrapper behind
the published SpatialDWLS runs: [`run_dwls_sweep.sh`](../../spatialDWLS/run_dwls_sweep.sh) exports the
held-out section once ([`export_cells_no_binning.py`](../../spatialDWLS/export_cells_no_binning.py)) and, for
each reference size, the reference ([`export_reference_from_h5ad.py`](../../spatialDWLS/export_reference_from_h5ad.py))
before calling [`run_dwls.R`](../../spatialDWLS/run_dwls.R); the folder README describes them. The wrapper
falls back to NNLS when `DWLS::solveDampenedWLS` fails. The benchmark reruns SpatialDWLS with Giotto's
documented workflow (vignettes `deconvolution.Rmd` and `visium_mouse_brain.Rmd` of the Giotto website) and the
Giotto versions of the
wrapper's environment.

| Documented workflow | Benchmark | Why |
|---|---|---|
| signature from the full single-cell reference | reference restricted to the shared genes first | the solver crashes on the kidney otherwise; no change where the reference genes are the shared genes |
| `filterGiotto()` on the spatial data | not run | its thresholds are Visium-specific and would drop most query cells |
| `doLeidenCluster()` (Python leidenalg) | `doLeidenClusterIgraph()`, same resolution and iterations | no Python env needed |
| Giotto default seed 1234 | `--seed` for `runPCA` and Leiden | seed replicates |
| Giotto internals as released | patches P1-P4 | Giotto crashes or mis-assigns otherwise; completed runs that never hit P4 are byte-identical with and without it |

Kept as documented although debatable: the signature is built from the log-normalised reference while
`runDWLSDeconv` un-logs the spatial data, and `n_cell = 50` (meant for multi-cell spots) sets the step-2
threshold to 1/50.
