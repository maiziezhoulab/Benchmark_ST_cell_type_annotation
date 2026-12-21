# Spatial-ID

Spatial-ID (Shen et al. 2022, Nature Communications; https://github.com/TencentAILabHealthcare/spatialID) works in
two stages. Stage 1 trains a deep neural network (DNN) on the single-cell reference and uses it to give every
query cell a pseudo-label. Stage 2 builds a k-nearest-neighbour graph on the query coordinates and trains a
graph model (a graph autoencoder, a denoising autoencoder and a classifier) on those pseudo-labels; its
classifier gives the final label. The benchmark runs the SpatialID 1.0.4 package code used by the original
benchmark scripts, with the stage-2 trainer those scripts used per dataset. Spatial-ID is reference-based and
uses the spatial coordinates (Table 1 of the paper: spatial information yes).

## How the benchmark runs it

- Adapter [`runner/adapters/spatialid.py`](../../runner/adapters/spatialid.py), method file
  [`runner/methods/SpatialID.yaml`](../../runner/methods/SpatialID.yaml).
- Code: the adapter imports the code tree of the original runs from `repos.spatialid_code` in `site.yaml` and
  checks every file against the sha256 pins in the method file. That tree is the `spatialid` package at
  STOmics/SpatialID commit 8cda5b2 (released as 1.0.4) with small plumbing edits (`spatial.py` can return the
  embeddings, `trainer.py` adds float casts, `transfer.py` casts the query to float32 and skips extra QC
  columns), plus the custom stage-2 trainer `spatial_train.py`. The MERFISH settings also need the compiled
  trainer `cell_type_annotation_model.pyc` (`repos.spatialid_trainer_pyc`), whose source was not kept. Neither
  the code tree nor the `.pyc` is in this repository; of the tree, only the pinned
  [`spatial_train.py`](../../Spatial-ID/spatial_train.py) is. The official 1.0.4 wheel and its
  modules are shipped in [`runner/data/SpatialID/`](../../runner/data/SpatialID/) for the `official_trainer`
  variant.
- Environment: `spatialid`, rebuilt from the recipe of the environment of the published runs:
  [`runner/envs/spatialid.yml`](../../runner/envs/spatialid.yml) (also `spatialid.explicit.txt`,
  `spatialid.pip.txt`). Python 3.8.20, torch 1.8.0+cu111, torch-geometric 1.7.2 with the matching PyG wheels,
  scanpy 1.9.8, anndata 0.9.2, numpy 1.22.4, pandas 2.0.3, scikit-learn 1.3.2, plus the CUDA runtime and
  cuSPARSE 11.7 libraries that `torch_sparse` links.
- Inputs: raw counts with the full reference and query gene sets (`shared_only: false`), the query coordinates,
  the reference label column `cell_type`.
- Stage 1: `Transfer.learn_sc` (200 epochs, lr 3e-4, batch 409). Its `min_cell`, `min_gene` and `max_cell`
  filters act on a copy inside the package and so have no effect, in the original runs and here alike.
- Stage 2: DNN pseudo-labels on the query, `normalize_total` + `log1p` + z-score, a 30-neighbour graph with
  self-loops and distance edge weights, then the trainer. The custom `spatial_train.py` (hard-label
  cross-entropy, AdamW, keeps the state with the lowest training loss) is the trainer in the lymph-node,
  development, regeneration, snRNA and kidney settings. The compiled trainer (distillation loss on the soft
  pseudo-labels, constant learning rate) is the trainer in MERFISH, as in the original MERFISH script.
- Outputs: `probs.csv` = softmax of the stage-2 classifier logits. For the compiled trainer the adapter
  replicates its `valid()` pass once and takes the label and the scores from it, so argmax(probs) equals the
  label; the literal `valid()` agreed on every cell in every smoke test. `native.csv` = `pseudo_class` (the
  stage-1 label), `q_max`, and on the kidney `pred_source_label`. `versions.json` records the share of cells
  whose stage-2 label equals the stage-1 label.
- Label: `pred.csv` is `celltype_pred`, the native stage-2 label (argmax of its logits).

With `spatial_train.py`, stage 2 returned the stage-1 label for every cell in the lymph-node, development and
regeneration runs checked, including the original development run (1,477 of 1,477 cells). The
spatial stage changes labels on the kidney, on MERFISH with the compiled trainer, and with the official trainer.

### Parameters

| Parameter | Default | Meaning |
|---|---|---|
| `trainer` | `spatial_train` | `compiled` on `merfish_*`; `official` only through the variant below |
| `stage1` | 200 epochs, lr 0.0003, batch 409, device cuda | `device: cpu` on `merfish_*`, `snrna*`, `kidney_*`, as the original scripts forced it |
| `stage2.train` | PCA 200, k 30, edge weights, feature size 64, w_cls 10, w_dae 1, w_gae 1, 200 epochs | the configuration of the original stage-2 scripts |
| `stage2.drop_mask` | true | the scripts' dropout mask with rate 0 (it only draws from the RNG) |
| `spatial_mode` | real | `none` = the stage-1 DNN predictions, before the graph; `permuted` = the runner's coordinate permutation, graph rebuilt |
| `required_threads` | 16 | the adapter refuses any other `--threads` where stage 1 runs on the CPU and for `official_trainer` |
| `tier2_only` / `tier2_host` | false / false | `kidney_*` sets `tier2_only: true`; such a job runs only with `--param tier2_host=true` on a large-memory machine |
| `stage1_keep` / `stage1_from` | false / not set | keep a run's stage-1 DNN, or reuse it in another run if every identity key (reference, seed, threads, code, environment, device, host) matches |

Per-setting overrides: `merfish_*` moves the coordinates to the section minimum, as the MERFISH script did.
`lymph_*` uses batch 4096 in stage 1 and the lymph-node branch of the stage-2 script (a filter that removes no
cell in human data, no drop mask). `kidney_*` trains stage 1 on the 26 source labels (`name`) and recodes the
prediction to the 20 reference types with the map of the paper's kidney analysis (`Figure6C.ipynb`); the
scores of the source columns are summed per type.

### Variants

| Variant | What changes | Role |
|---|---|---|
| `default` | as above | main |
| `default` with `--param spatial_mode=none` or `permuted` | stage-1 predictions, or permuted coordinates | spatial-information analysis; not in the paper's figures |
| `official_trainer` (also with `spatial_mode=permuted`) | the official SpatialID 1.0.4 `Transfer.annotation()` with its released defaults (PCA 200, w_cls 20, learning-rate decay 0.95) after the same stage 1; lymph node, development and regeneration only; labels only, no `probs.csv` | spatial-information analysis, not a benchmark row; not in the paper's figures |
| `compiled_trainer` | the compiled MERFISH trainer in a non-MERFISH setting; refused on `lymph_*`, equal to `default` on `merfish_*` | sensitivity (one run, dev_s54_s44, seed 2024); not in the paper's figures |
| `stage2_repro` | stage 2 alone from a given stage-1 checkpoint | check only, not a benchmark row |

### Seeds

Stochastic. The adapter seeds stage 1 and stage 2 from `--seed` (Python, numpy, torch, CUDA, deterministic
cuDNN). The original stage 2 was seeded with 0 (lymph node, snRNA, kidney, MERFISH) or 2024 (development,
regeneration); stage 1 was unseeded except in regeneration. The original MERFISH script ran k = 1 to 17 in one
process, so its k = 17 run started from the RNG state the earlier runs left. The paper uses ten seeds per query
section (2024, 1, 2, 3, 4, 10-14); `default_seeds` are the first five. Threads are pinned at 16 because a DNN
trained on the CPU changes with the thread count.

### Resources

At 16 threads: merfish_F4C_k17 42 min (41 min of it stage 1 on the CPU); dev_s54_s44 7-10 min, 5.2 GiB, 2.1 GiB
GPU; regen_rep12_rep3 13-15 min, 14.6 GiB, 4.9 GiB GPU; lymph node about 30 GiB and 16 GiB GPU (the method file
asks for 50 GiB on lymph_s4_s19). snRNA (about 6.5 h) and the kidney (12-18 h for stage 1 plus 0.4 h, 160 GiB)
are estimates. The runner's summed RSS counts the memory that stage 1's 16 forked data-loader workers share once
per worker, so it reads 6-12 times the real footprint; the memory figures above are proportional set sizes, and
`mem_gb` in the method file is that value times about 1.3.

## Run it

From the repository root, with a site file made from `runner/site.example.yaml`:

```bash
python runner/run.py --site runner/site.yaml --method SpatialID --setting dev_s54_s44 --seed 2024 --gpu 0 --threads 16 --dry-run
python runner/run.py --site runner/site.yaml --method SpatialID --setting merfish_F4C_k17 --seed 2024,1,2 --gpu 0 --threads 16
python runner/run.py --site runner/site.yaml --method SpatialID --setting regen_rep12_rep3 --variant official_trainer --seed 2024 --param spatial_mode=permuted --gpu 0 --threads 16
```

## Relation to the original scripts

The original runs used one stage-1 script (`*_DNN.py`) and one stage-2 script (`*_annotation.py`) per dataset.
The repository folder [`Spatial-ID/`](../../Spatial-ID/) holds the lymph-node pair
([`DNN_HumanLymph.py`](../../Spatial-ID/DNN_HumanLymph.py),
[`humanLymph_annotation.py`](../../Spatial-ID/humanLymph_annotation.py)), the development pair
([`dnn_develop_Spatial-ID.py`](../../Spatial-ID/dnn_develop_Spatial-ID.py),
[`development_annotation.py`](../../Spatial-ID/development_annotation.py)), the MERFISH pair
([`mouseSpinal_DNN.py`](../../Spatial-ID/mouseSpinal_DNN.py), [`mouse.py`](../../Spatial-ID/mouse.py), which
imports the compiled trainer), the snRNA pair ([`DNN_scNucleus.py`](../../Spatial-ID/DNN_scNucleus.py),
[`scNucleus_annotation.py`](../../Spatial-ID/scNucleus_annotation.py)), the regeneration pair
([`DNN_regeneration.py`](../../Spatial-ID/DNN_regeneration.py),
[`regeneration_annotation.py`](../../Spatial-ID/regeneration_annotation.py)), a kidney stage-1 script
([`DNN_Kidney_memory.py`](../../Spatial-ID/DNN_Kidney_memory.py)), the kidney stage-2 script
([`Kidney_annotation.py`](../../Spatial-ID/Kidney_annotation.py)) and the stage-2 trainer
[`spatial_train.py`](../../Spatial-ID/spatial_train.py) that the other stage-2 scripts import. These are the copies
that were kept; several of the stage-1 and stage-2 scripts were last edited after the published runs.

| Original script | Benchmark | Why |
|---|---|---|
| Lymph node and development: log-normalised `X`, which stage 2 (`humanLymph_annotation.py`, `development_annotation.py`) normalises and log-transforms again | raw counts | the package expects counts; MERFISH, snRNA and kidney already used counts |
| `spatial_train.py` remaps the pseudo-labels to 0..C-1 when a class never occurs, then names the predictions with the unremapped class list | model class j is mapped back to its own pseudo class | a bug that shifts every later class name; no effect when every class occurs, and `versions.json` records when the fix applied |
| fixed seeds 0 or 2024, stage 1 mostly unseeded | both stages seeded from `--seed` | seed replicates |
| input and output `h5ad` files written to disk (over 70 GB on the kidney); stage 1 also ran `sc2st()` and `annotation()` | inputs passed in memory; stage 1 stops after `learn_sc` | no numeric change; stage 2 recomputes the pseudo-labels itself |
| truth-based accuracy lines in the stage-2 scripts | removed | the adapter never sees the truth |
| no thread setting | threads pinned at 16 where stage 1 runs on the CPU | reproducible stage-1 weights; an explicit torch thread call made the data-loader workers crash in torch 1.8 |
| source category order of the labels; float64 snRNA reference | sorted categories; float32 inputs | small deviations, kept as documented; the order only permutes the DNN output indices |
