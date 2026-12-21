# BANKSY

BANKSY (Singhal et al. 2024, Nature Genetics; https://github.com/prabhakarlab/Banksy) augments each cell's
expression with neighbourhood-averaged expression and an azimuthal Gabor filter of its neighbours, then
clusters the cells in that joint space. The weight `lambda` sets how much the neighbourhood counts
(`lambda = 0` is BANKSY's non-spatial model). The benchmark uses Banksy 1.4.0. BANKSY is reference-free: it
clusters the query section alone and never reads the reference. It uses the spatial coordinates (Table 1 of
the paper: spatial information yes).

## How the benchmark runs it

- Adapter [`runner/adapters/banksy.R`](../../runner/adapters/banksy.R) (with `adapters/_lib/reffree_utils.R`),
  method file [`runner/methods/BANKSY.yaml`](../../runner/methods/BANKSY.yaml).
- Environment: no conda env and no export in `runner/envs/`. System R 4.5.0 (`rscript` in `site.yaml`) with
  an R 4.5 library (`r_libs.r45`) holding Banksy 1.4.0, SpatialExperiment 1.18.1, scuttle 1.18.0, mclust 6.1.2
  and leidenAlg 1.1.5, the library of the published runs.
- Inputs: the query only (`load_inputs(query_only = TRUE)`): raw counts of all query genes, made dense as in
  the original scripts, and the query coordinates.
- Outputs: no `probs.csv` (BANKSY gives no per-cluster scores). `native.csv` holds every `clust_*` column
  BANKSY produced (one per lambda, and per resolution in the grid variants), the `grid_res<r>` columns of the
  grid variants and the size factors.
- Label: `pred.csv` holds cluster IDs `cluster_<k>` from the `lambda = 0.2` column. These are clusters, not
  reference types; the runner skips the vocabulary checks (`label_space: reference_free`) and the evaluation
  scores them with clustering and structure-aware metrics.

### Parameters

| Parameter | Default | Meaning |
|---|---|---|
| `lambda` | [0, 0.2] | both lambdas are computed, as in the original scripts |
| `pred_lambda` | 0.2 | the lambda whose clusters go into `pred.csv` (the paper's column `clust_M1_lam0.2_...`) |
| `k_geom` | [15, 30] | neighbourhood sizes for the mean and the Gabor features |
| `compute_agf`, `use_agf` | true | use the azimuthal Gabor features |
| `npcs` | 20 | BANKSY default, passed explicitly |
| `run_umap` | true | the clustering does not use the UMAP; kept because it is part of the published runtime |
| `dense_counts` | true | `as.matrix(counts)` as in the original scripts; RAM grows with genes x cells |
| `connect_clusters` | true | `connectClusters()` relabels clusters across lambdas; partitions are unchanged |
| `cluster_algo`, `resolution`, `k_neighbors` | leiden, 1.0, 50 | BANKSY's own Leiden defaults |
| `n_clusters` | null | number of clusters for mclust, passed by the job (oracle variants) |
| `spatial_mode` | real | `none` sets `lambda = 0`; `permuted` lets the runner permute the query coordinates |

### Choosing the number of clusters

The published runs used mclust with G = the true number of cell types in the query section. The adapter never
reads the truth, so that setting is the `oracle` variant and the job passes the number (`--param
n_clusters=<K>`, for example 59 for merfish_F4C_k17 and 17 for regen_rep12_rep3). The revision adds a
cluster number chosen without the truth labels: `kgrid` clusters the same embedding at the 19 Leiden
resolutions 0.2 to 2.0 (step 0.1), and [`runner/tools/select_resolution.py`](../../runner/tools/select_resolution.py)
picks r*, the lowest resolution whose mean pairwise ARI over seeds 2024, 1 and 2 is within 0.02 of the
maximum (grid values where any of these seeds gives one cluster are excluded). `kstab` then runs the other
seeds at r*.

### Variants

| Variant | What changes | Role |
|---|---|---|
| `kgrid` | Leiden grid of 19 resolutions on one embedding, re-seeded before each; a selection run (its `grid_res<r*>` column is the result for seeds 2024, 1, 2) | main, truth-free cluster number |
| `kstab` | Leiden at r* (`--param resolution=<r*>`) for seeds 3, 4, 10-14 | main, truth-free cluster number |
| `oracle` | mclust with G = the true number of query types, passed by the job | the configuration of the published runs; labelled upper bound; not in the paper's figures |
| `oracle_pm2` | mclust with G = K-2 ... K+2 in one call; all five columns in `native.csv`, `pred.csv` = G = K; report the mean and range over the five | sensitivity, non-kidney settings only; not in the paper's figures |
| `fixedK` | Leiden on the same embedding, resolution found by bisection to the K the job passes (the same seed's K with real coordinates); run with `--param spatial_mode=none` or `permuted` | spatial-information analysis at a fixed cluster number; not in the paper's figures |
| `default` | Leiden at resolution 1.0 | not used |
| `no_spatial`, `permuted_spatial` | `default` with `lambda = 0` or permuted coordinates | not used |
| `oracle_no_spatial`, `oracle_permuted_spatial` | `oracle` with `lambda = 0` or permuted coordinates | not used |

A run with only `lambda = 0` does not reproduce the `lambda = 0` column of a two-lambda run with the same seed,
because the random draws for PCA, UMAP and clustering come in a different order (ARI 0.77 on the MERFISH smoke
test).

### Seeds

Stochastic: PCA, UMAP, mclust initialisation and Leiden use R's random number generator. The adapter calls
`set.seed(--seed)` right before `computeBanksy`, as in the original multi-seed script; the grid variants also
pass `clusterBanksy(seed = --seed)`, which re-seeds before every Leiden or mclust call, so each grid column
equals a separate call at that resolution. Different seeds give different partitions. The paper uses ten seeds
(2024, 1, 2, 3, 4, 10-14); the method file's `default_seeds` are the first five.

### Resources

CPU only, single-threaded apart from BLAS (`threads: 4`). Measured: merfish_F4C_k17 1-4 min and 1.4 GiB;
regen_rep12_rep3 5-8 min and 28 GiB (27,184 genes made dense). The lymph-node limit is 160 GiB, estimated from
the published runs.

## Run it

From the repository root, with a site file made from `runner/site.example.yaml`:

```bash
python runner/run.py --site runner/site.yaml --method BANKSY --setting merfish_F4C_k17 --variant oracle --param n_clusters=59 --seed 2024 --dry-run
python runner/run.py --site runner/site.yaml --method BANKSY --setting merfish_F4C_k17 --variant kgrid --seed 2024,1,2
python runner/tools/select_resolution.py --root <reruns_root> --method BANKSY --setting merfish_F4C_k17 \
    --out rstar_banksy.tsv --emit-joblist kstab_jobs.tsv     # r*, plus a job list of the kstab runs at r*
python runner/run.py --site runner/site.yaml --joblist kstab_jobs.tsv
```

## Relation to the original scripts

The BANKSY calls follow [`BANKSY/MouseSpinal_BANKSY.r`](../../BANKSY/MouseSpinal_BANKSY.r):
`SpatialExperiment` from dense counts and coordinates, `computeLibraryFactors`,
`normalizeCounts(log = FALSE)`, `computeBanksy(compute_agf = TRUE, k_geom = c(15, 30))`,
`runBanksyPCA(use_agf = TRUE, lambda = c(0, 0.2))`, `runBanksyUMAP`, `clusterBanksy(algo = "mclust",
mclust.G = G)` and `connectClusters`. `Kidney_BANKSY.r`, `human_lymph_BANKSY.r`, `Regeneration_BANSKY.r` and
`Development_BANKSY.r` in the same folder make the same calls. With seed 1 and the true cluster number the
runner reproduces the published MERFISH and regeneration clusters label for label.

| Original script | Benchmark | Why |
|---|---|---|
| `readH5AD`, `as.Seurat`, subset to the query section | the standard query input; the reference is not loaded | one set of inputs for all methods; the original scripts never used a reference either |
| Lymph node (`human_lymph_BANKSY.r`): the log-normalised `X` passed as counts | raw counts (`layers['raw']` of the source) | BANKSY normalises counts itself |
| Regeneration (`Regeneration_BANSKY.r`): `make.unique` on cell and gene names | cell and gene IDs never renamed | every query cell is scored |
| `mclust.G = length(unique(<truth column>))` inside the script | the cluster number or resolution is a parameter; the true K comes from the job (`oracle`) | the adapter never reads the truth; truth-free variants added |
| no seed in `MouseSpinal_BANKSY.r` | `set.seed(--seed)` right before `computeBanksy`, as in the original multi-seed script | reproducible reruns |
| `npcs` not set | `npcs = 20` passed explicitly | the BANKSY default; no change |
| `peakRAM`; the full `colData` written as CSV | removed; `pred.csv` and `native.csv` | the runner measures time and memory; one output contract |
