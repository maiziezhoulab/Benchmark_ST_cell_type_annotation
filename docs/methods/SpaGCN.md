# SpaGCN

SpaGCN (Hu et al. 2021, Nature Methods; https://github.com/jianhuupenn/SpaGCN) smooths gene expression over a
graph built from the spatial distances between cells, then clusters the smoothed features with a deep embedded
clustering (DEC) model initialised by Louvain, and optionally refines each cell's cluster to its neighbours'
majority. The benchmark uses SpaGCN 1.2.7 without histology. SpaGCN is reference-free (clusters of the query
section; the reference is never read) and uses the spatial coordinates (Table 1 of the paper: spatial
information yes).

## How the benchmark runs it

- Adapter [`runner/adapters/spagcn.py`](../../runner/adapters/spagcn.py), method file
  [`runner/methods/SpaGCN.yaml`](../../runner/methods/SpaGCN.yaml).
- Environment: `env_ST`, rebuilt from the export of the published runs' environment:
  [`runner/envs/env_ST.yml`](../../runner/envs/env_ST.yml) (also `env_ST.explicit.txt`, `env_ST.pip.txt`).
  Python 3.8.18, SpaGCN 1.2.7, torch 2.4.1, scanpy 1.9.8, scikit-learn 1.3.2, louvain 0.8.2, numba 0.58.1;
  the only difference is igraph 0.11.6 instead of 0.11.8.
- Inputs: the query only, raw counts of all query genes and the query coordinates. The adapter normalises
  (`normalize_total` to 1e4, `log1p`) as SpaGCN's tutorial does.
- Outputs: `probs.csv` = SpaGCN's soft assignment q before refinement, columns `cluster_<k>`; `native.csv` =
  `pred` (unrefined), `refined_pred` and `q_max`. The grid variants add `grid_res<r>` (refined) and
  `gridraw_res<r>` (unrefined) columns.
- Label: `pred.csv` is `refined_pred` as `cluster_<k>`, the label scored in the published evaluation. These are
  clusters, not reference types; the evaluation uses clustering and structure-aware metrics.
- CPU only: SpaGCN 1.2.7 never moves its model to a GPU.

### Parameters

| Parameter | Default | Meaning |
|---|---|---|
| `required_threads` | 16 | the adapter refuses any other `--threads`. SpaGCN's partition changes with the thread count (likely through the nearest-neighbour search behind the Louvain initialisation), so seeds and spatial conditions are comparable only at one thread count on one machine type |
| `p` | 0.5 | share of a cell's expression that comes from its neighbourhood; `search_l` finds the kernel width `l` that gives it |
| `search_l` | start 0.01, end 1000, tol 0.01, max_run 100 | as in every original script |
| `cluster_rule` | resolution | how the number of clusters is set (see Variants) |
| `resolution` | 0.4 | Louvain initialisation resolution for `cluster_rule: resolution` (SpaGCN's default) |
| `search_res_kwargs` | start 0.7, step 0.1, tol 5e-3, lr 0.05, 20 epochs | `spg.search_res`, used when the job passes a cluster number |
| `train_kwargs` | init louvain, tol 5e-3, lr 0.05, 200 epochs | `clf.train` |
| `refine`, `refine_shape` | true, square | `spg.refine`; the published label is the refined one |
| `reseed_before_train` | false | true for `merfish_*` and `snrna*` (per-setting override), where the MERFISH script re-seeds before `clf.train` |
| `prefilter_min_cells`, `target_sum` | 1, 10000 | gene filter and normalisation |
| `spatial_mode` | real | `none` = identity adjacency and no refinement; `permuted` = coordinates permuted by the runner |
| `graph` | spatial | `expression` (only in the `*expression_graph` variants) builds the same kernel on distances in a 30-PC expression embedding |

### Variants

SpaGCN's "resolution" is the Louvain resolution that initialises the DEC model; the final number of clusters
after training and refinement can differ. The original scripts searched this resolution towards the true number
of query types. The revision instead chooses it without the truth: `kgrid` trains at the 19 resolutions 0.2 to
2.0 (re-seeded before each, so each point equals a separate run), and
[`runner/tools/select_resolution.py`](../../runner/tools/select_resolution.py) picks r*, the lowest resolution
whose mean pairwise ARI over seeds 2024, 1 and 2 is within 0.02 of the maximum. On the kidney the grid has 7
resolutions (0.2 to 2.0, step 0.3) of short 20-epoch trials without refinement, the trial recipe inside
`spg.search_res`, followed by one full run at r* for every seed.

| Variant | What changes | Role |
|---|---|---|
| `kgrid` | resolution grid, selection run | main, truth-free cluster number |
| `kstab` | one full run at r* (`--param resolution=<r*>`) | main, truth-free cluster number |
| `oracle` | `search_res` towards the true number of query types, passed by the job | the configuration of the published runs; labelled upper bound; not in the paper's figures |
| `oracle_pm2_m2` ... `oracle_pm2_p2` | `search_res` towards the true K - 2 ... K + 2 (`oracle_pm2_0` = `oracle`); report the mean and range of the five | sensitivity, non-kidney settings only; not in the paper's figures |
| `fixedK` | `search_res` towards the K of the same seed's real-coordinates run; run with `--param spatial_mode=none` or `permuted` | spatial-information analysis at a fixed cluster number; not in the paper's figures |
| `fixedK_expression_graph` | as `fixedK` on the expression graph | spatial-information analysis; not in the paper's figures |
| `kgrid_expression_graph`, `kstab_expression_graph`, and `kgrid`/`kstab` with `spatial_mode` none or permuted | the cluster number re-chosen per condition | spatial-information analysis, secondary (not run on the kidney); not in the paper's figures |
| `default`, `expression_graph` | fixed resolution 0.4 | not used |

`search_res` optimises a 20-epoch proxy and can miss its target (MERFISH oracle: 19 clusters for a target of
59); `versions.json` records the target and whether it was reached.

### Seeds

Stochastic: randomized PCA, the Louvain initialisation and the DEC training use the seeded `random`, numpy and
torch generators. The adapter seeds them from `--seed` before `search_res`, and again before `train` where
`reseed_before_train` is set. At a fixed thread count the CPU training is deterministic per seed. The paper uses
ten seeds (2024, 1, 2, 3, 4, 10-14); `default_seeds` are the first five.

### Resources

CPU, 16 threads. Measured: smoke 10-23 s; merfish 43 s to 4 min and 1.7 GiB; regeneration 1.5-2.5 min and
3 GiB; lymph node 47 min and 29.4 GiB (oracle). The kidney is expensive: dense n x n float32 matrices give a
peak of 200 GiB on kidney_Hour4L (about 4.5 h at resolution 0.4, 8-9 h for the oracle search), up to about
410 GiB on the largest section. The method file asks for 470 GiB on `kidney_*`, so the runner refuses those
jobs on smaller machines.

## Run it

From the repository root, with a site file made from `runner/site.example.yaml`:

```bash
python runner/run.py --site runner/site.yaml --method SpaGCN --setting dev_s54_s44 --variant kgrid --seed 2024 --threads 16 --dry-run
python runner/run.py --site runner/site.yaml --method SpaGCN --setting dev_s54_s44 --variant kgrid --seed 2024,1,2 --threads 16
python runner/run.py --site runner/site.yaml --method SpaGCN --setting dev_s54_s44 --variant kstab --param resolution=<r*> --seed 3,4 --threads 16
```

## Relation to the original scripts

The adapter makes the calls of [`SpaGCN/SpaGCN_Mouse.py`](../../SpaGCN/SpaGCN_Mouse.py) (MERFISH, one section
at a time, seed 2024); `kidney_SpaGCN.py`, `regeneration_SpaGCN.py` and `SpaGCN_develop.py` in the same folder
make the same calls: `calculate_adj_matrix(histology=False)`, `prefilter_genes`, `prefilter_specialgenes`,
`normalize_total` + `log1p`, `search_l(0.5, ...)`, `search_res(...)`, `clf.train(init_spa=True,
init="louvain", ...)`, `predict()` and `refine(shape="square")`. The lymph-node run used a seed-loop version of
the same code, and the development run's exact script was not kept; `SpaGCN_develop.py` makes the same calls.

| Original script | Benchmark | Why |
|---|---|---|
| Lymph node, development and regeneration: `normalize_total` + `log1p` applied to an `X` that was already log-normalised | raw counts in `X`, normalised once | SpaGCN's preprocessing expects counts. MERFISH and the kidney already used counts |
| `search_res` towards the true number of query types | the cluster rule belongs to the variant (truth-free grid, or a K passed by the job) | the adapter never reads the truth |
| fixed seed 2024 (and other seeds in the lymph-node loop) | seed = `--seed` | reproducible seed replicates |
| torch's default thread count | threads fixed at 16 and enforced | the partition depends on the thread count |
| `prefilter_specialgenes` drops genes whose names start with "ERCC"; in the axolotl data these are genes (ERCC1, ERCC2, ERCC3, ERCC5 and others: 4 in development, 10 in regeneration) | axolotl genes are keyed by AMEX ID in the standard inputs, so none is dropped | they are genes, not ERCC spike-ins |
| `refine` recomputed the distance matrix | `refine` reuses the adjacency's distance matrix | the same matrix; saves one n x n matrix (43 GB on a kidney section) |
| `clf.embed` saved; timing with RSS or `tracemalloc` | not saved; the runner measures time and memory | one output contract |

`torch.set_float32_matmul_precision("high")` in `kidney_SpaGCN.py` is not repeated; it affects float32 matrix
products on GPUs only, and SpaGCN runs on the CPU.
