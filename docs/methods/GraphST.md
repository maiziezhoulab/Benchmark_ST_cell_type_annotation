# GraphST

GraphST (Long et al. 2023, Nature Communications; https://github.com/JinmiaoChenLab/GraphST) learns spot
representations with a graph neural network and self-supervised contrastive learning on a spatial
nearest-neighbour graph. In its deconvolution mode it also learns a mapping matrix from reference cells to query
locations, and cell types are projected through that mapping. The benchmark uses the official GraphST 1.1.1 code
in deconvolution mode. GraphST is reference-based and uses the spatial coordinates (Table 1 of the paper: spatial
information yes).

## How the benchmark runs it

- Adapter [`runner/adapters/graphst.py`](../../runner/adapters/graphst.py), method file
  [`runner/methods/GraphST.yaml`](../../runner/methods/GraphST.yaml).
- GraphST code: not bundled (the GraphST repository is AGPL-3.0). The adapter imports the package from
  `repos.graphst_code` in `site.yaml` and checks every `.py` file against the sha256 pins in the method file
  (`graphst_code_pins`, identical to PyPI GraphST 1.1.1). Any other tree stops the job before any work.
  Bytecode is neither written into nor read from that tree.
- Environment: `GraphST`, rebuilt from the export of the environment of all published GraphST runs, plus
  scikit-misc 0.1.4, which scanpy's seurat_v3 HVG call needs:
  [`runner/envs/GraphST.yml`](../../runner/envs/GraphST.yml) (also `GraphST.explicit.txt`, `GraphST.pip.txt`).
  Python 3.8.20, torch 1.13.0+cu117, scanpy 1.9.8, anndata 0.9.2, numpy 1.22.4, scipy 1.10.1,
  scikit-learn 1.3.2, POT 0.9.5. The published runs loaded scikit-misc from a user folder; its version there is
  not known.
- Inputs: raw counts with the full reference and query gene sets (`shared_only: false`; GraphST selects 3,000
  HVGs per object and intersects them), the query coordinates, the reference label column `cell_type`.
- Outputs: `probs.csv` = the projected per-type scores of `project_cell_to_spot`. For each query cell the top
  10% of reference cells by mapping weight are kept, summed per type and normalised, so rows sum to 1; this is
  a share of mapping mass, not a calibrated probability. `native.csv` = `top_col`, `top_value`, `n_tied_max`,
  `all_zero`.
- Label: `pred.csv` is `top_col`, the argmax over all type columns of the projected scores (mapping weights
  aggregated by reference type).

### Parameters

| Parameter | Default | Meaning |
|---|---|---|
| `graphst_kwargs` | epochs 1200, lr 0.001, lr_sc 0.01, weight_decay 0, dim_output 64, alpha 10, beta 1, theta 0.1, lamda1 10, lamda2 1, datatype 10X | `GraphST.GraphST(...)`: 1,200 epochs as in the original scripts (package default 600), the rest package defaults written out. `datatype='10X'` (dense graph) in every setting, as in the original runs |
| `n_neighbors` | 3 | spatial kNN graph of `construct_interaction` |
| `retain_percent` | 0.15 | passed as in the original scripts; the official `project_cell_to_spot` ignores it and keeps 10% (`versions.json` records both) |
| `device` | cuda | `cpu` for `lymph_*` (below) |
| `x_dtype` | as loaded | counts cast to the dtype the original runs had: float64 for the snRNA reference and the axolotl data (scanpy then normalises in float64). This is numeric precision only, but GraphST is seed-unstable enough that it can change labels |
| `ref_to_query_genes` | not set | `snrna*`: the reference is restricted to the query panel genes before `GraphST.preprocess`, so all 432 shared genes survive the HVG step (otherwise about 141); the query keeps its 500 genes |
| `spatial_mode` | real | `none` = empty graph (self-loops only); `permuted` = the runner's coordinate permutation, graph rebuilt |
| `graph` | spatial | `expression` builds the same 3-neighbour graph in an exact 30-PC expression space (variant `expression_graph`) |
| `excluded_settings` | `kidney_*` | GraphST is not run on the kidney (below) |

On an object with at most 3,000 genes the adapter skips the seurat_v3 HVG call inside the official `preprocess`:
it would flag every gene anyway, and its loess fit fails on small queries. The rest of `preprocess` runs
unchanged.

The kidney is left out. The official code holds several dense query x query float64 matrices (about 86 GB each
at 103,460 cells) and a dense reference x query mapping matrix with its optimiser state (52 GB per float32 copy);
the original kidney runs also ran out of memory. The method file asks for 1,000 GiB on `kidney_*`, so the runner
refuses those jobs before any run folder exists. The paper ranks GraphST over seven settings for this reason.

### Variants

| Variant | What changes | Role |
|---|---|---|
| `default` | as above | main |
| `default` with `--param spatial_mode=none` or `permuted` | empty graph, or permuted coordinates | spatial-information analysis; not in the paper's figures |
| `expression_graph` | spatial graph replaced by a 3-neighbour graph in the query's own expression space | spatial-information analysis; not in the paper's figures |
| `official_hvg` | `snrna*` without the reference gene restriction (about 141 overlap genes); same as `default` elsewhere | not used |
| `modified_code_check` | the locally modified GraphST copy that some published runs used (HVGs after normalise + log1p with `flavor="seurat"`; an mclust fallback used only for clustering) | check only, not a benchmark configuration |

### Seeds

Stochastic: Xavier initialisation and per-epoch feature permutation. `GraphST.GraphST(random_seed=--seed)` seeds
Python, numpy, torch and CUDA and makes cuDNN deterministic; the adapter does the same before preprocessing. The
published single runs used seed 30 (MERFISH), 2024 (snRNA, lymph node, development) and 2026 (regeneration);
`--seed 30` reproduces the published MERFISH labels exactly. The paper uses ten seeds (2024, 1, 2, 3, 4, 10-14);
`default_seeds` are the first five.

### Resources

One GPU on the other settings: merfish_F4C_k17 160 s, 10.8 GiB RAM, 9.6 GiB GPU; snrna_F4C 190 s, 13.6 GiB
RAM, 13.0 GiB GPU; regeneration 180 s; development 18 s. The lymph node runs on the CPU because its dense
tensors do not fit a 48 GB GPU (the published lymph-node run was also on the CPU): about 78 s per epoch at 16
threads, so about 26 h per 1,200-epoch run, and about 205 GiB RAM for section 6 to 19. The method file asks for
310 GiB on lymph_s4_s19. GraphST's lymph-node runtime is therefore a CPU time.

## Run it

From the repository root, with a site file made from `runner/site.example.yaml`:

```bash
python runner/run.py --site runner/site.yaml --method GraphST --setting merfish_F4C_k17 --seed 30 --gpu 0 --dry-run
python runner/run.py --site runner/site.yaml --method GraphST --setting merfish_F4C_k17 --seed 2024,1,2 --gpu 0
python runner/run.py --site runner/site.yaml --method GraphST --setting dev_s54_s44 --seed 2024 --param spatial_mode=permuted --gpu 0
```

## Relation to the original scripts

The adapter follows the label-transfer pipeline of [`GraphST/GraphST_regeneration.py`](../../GraphST/GraphST_regeneration.py)
and [`GraphST/development_GraphST.py`](../../GraphST/development_GraphST.py); the MERFISH, snRNA and lymph-node
runs made the same calls:

```python
GraphST.preprocess(st); GraphST.construct_interaction(st); GraphST.add_contrastive_label(st)
GraphST.preprocess(sc); st, sc = filter_with_overlap_gene(st, sc); GraphST.get_feature(st)
model = GraphST.GraphST(st, sc, epochs=1200, random_seed=<seed>, device=<device>, deconvolution=True)
st, sc = model.train_map(); project_cell_to_spot(st, sc, retain_percent=0.15)
top_col = st.obs[<type columns>].idxmax(axis=1)
```

| Original script | Benchmark | Why |
|---|---|---|
| some published runs used a locally modified `preprocess.py` (normalise and log1p before HVG, `flavor="seurat"`) | the official 1.1.1 code, sha256-pinned | the published method. For MERFISH the two give identical inputs (all 500 genes are HVGs either way); elsewhere the overlap genes differ |
| Lymph node, development and regeneration: the log-normalised `X` passed to `GraphST.preprocess`, which selects seurat_v3 HVGs on counts and normalises again | raw counts in `X` | `preprocess` expects counts. MERFISH and snRNA already used counts |
| MERFISH script: `obs.iloc[:, 18:]` skipped the first type column (DH-ex-Cpne4) | argmax over all type columns | off-by-one; no cell of the published k = 17 run had that type as its maximum, so that run is unaffected |
| fixed seeds 30, 2024 or 2026 | seed from `--seed` | seed replicates |
| snRNA: HVGs on the whole-transcriptome atlas left about 141 of the 432 shared genes | the reference restricted to the query genes first | keeps every shared panel gene |
| `embedding.h5ad` (43 GB for the lymph node); timing of `train_map` only | not written; the runner times the whole run | one output contract and runtime record |
