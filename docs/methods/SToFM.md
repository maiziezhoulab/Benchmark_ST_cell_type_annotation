# SToFM

SToFM (Zhao et al. 2025, ICML 2025, arXiv 2507.11588; https://github.com/PharMolix/SToFM) is a spatial
transcriptomics foundation model. A cell encoder (a BERT model on Geneformer-style ranked gene tokens) embeds each
cell. Each section is then cut into spatial sub-slices of about 1,000 cells, Leiden "virtual cells" summarise the
wider tissue, and an SE(2) Transformer with a distance-based attention bias produces the final cell embeddings.
The benchmark uses upstream PharMolix/SToFM at commit 2354d57, with the edits of the original benchmark scripts, and
the released checkpoint. SToFM is reference-based and uses the spatial coordinates of both the reference and the
query (Table 1 of the paper: spatial information yes). The paper runs it on the lymph-node data only.

## How the benchmark runs it

- Adapter [`runner/adapters/stofm.py`](../../runner/adapters/stofm.py) (shared helpers in
  [`runner/adapters/_lib/fm_common.py`](../../runner/adapters/_lib/fm_common.py)), method file
  [`runner/methods/SToFM.yaml`](../../runner/methods/SToFM.yaml).
- Code: the SToFM code tree of the original runs, from `repos.stofm` in `site.yaml`, imported read-only. The 15
  imported files (the `model` package, `fine_tune_embedding.py`, `preprocessing/preprocess_lymph.py` and the bundled
  Geneformer 0.0.1) are checked against sha256 pins; a different tree stops the run. That tree is not in this
  repository, and [`SToFM/fine_tune_embedding.py`](../../SToFM/fine_tune_embedding.py) here is a different version
  of the pinned script.
- Checkpoint: `ckpt/` of that tree (the release linked in the SToFM README): the SE(2) Transformer (12 layers,
  hidden size 256), the cell BERT and its projection, all md5-pinned. Gene dictionaries: shipped in
  [`runner/data/SToFM/`](../../runner/data/SToFM/) and md5-pinned.
- Environment: `SToFM`, the environment of the original runs, used read-only: Python 3.10.19, torch 2.6.0+cu124,
  transformers 4.57.1, scanpy 1.11.5, anndata 0.11.4. A pinned overlay (`python_overlay`: igraph 0.11.9,
  leidenalg 0.10.2, texttable 1.7.0) replaces the packages the original runs took from a user site-packages
  folder. On sections 6 and 19 the model inputs are byte-identical either way. There is no export file in
  `runner/envs/`.
- Inputs: raw counts on the shared genes (`shared_only: true`), `obsm['spatial']` of reference and query, the
  reference label column `cell_type`. Each section is one slice. Genes are mapped to Ensembl IDs with Geneformer's
  `gene_name_id_dict` (the gene-mapping fix of the original scripts), scaled to 10,000, divided by the gene medians
  and ranked (2,048 tokens).
- Embeddings: virtual cells and sub-slice neighbours are computed on the CPU, the path the original environment
  (without rapids) took. Every cell must fall in exactly one sub-slice, or the run stops.
- Main mode (`head_tuning`): the package's downstream path, frozen cell encoder and frozen SE(2) Transformer
  (`get_embeddings.py`), then the task head the paper describes (appendix C.2): three fully connected layers with
  LeakyReLU, trained on 90% of the reference, early stopping on the other 10%.
- Checks: all SE(2) and cell-encoder tensors equal the checkpoint; the trainable set is asserted.
- Outputs: `probs.csv` = softmax of the head's logits (the original script wrote labels only). `native.csv` =
  `pred_label`, `prob_max`, `prob_second`, `n_tied_max`, `best_epoch`, `subslice`.
- Label: `pred.csv` is the argmax of the head's class probabilities.

### Parameters

| Parameter | Default | Meaning |
|---|---|---|
| `mode` | set by the variant | `head_tuning` or `subslice_finetune`; running without `--variant` stops with an error |
| `split_num`, `leiden_res`, `leiden_alpha` | 1000, 1.0, 0.2 | `get_embeddings.py` defaults; alpha 0.2 on the coordinates equals the paper's alpha 0.8 on expression |
| `head_hidden`, `head_leaky_slope` | [256, 256], 0.01 | head widths and slope; not given by the paper, fixed before any full-size run |
| `lr`, `warmup_steps`, `batch_size`, `grad_accum_steps` | 1e-4, 500, 16, 4 | AdamW with a linear schedule, by analogy with the paper's only training configuration (pretraining) |
| `weight_decay` | 0.01 | the PyTorch AdamW default |
| `epochs`, `patience`, `selection_metric` | 100, 10, `macro_f1` | early stopping on the validation macro-F1 |
| `val_fraction` / `validation_source` | 0.1 / `reference_split` | `input_block` = train on all reference cells and validate on the setting's labelled validation block, embedded as its own slice |
| `spatial_mode` | real | `permuted` = the runner's query-coordinate permutation; `none` is refused, because the coordinates define the sub-slices, the virtual cells and the attention bias |
| `min_vocab_genes` | 1000 | inputs whose genes do not map are refused (mouse data would need a homologue map) |

In `subslice_finetune` the reference validation cells stay in the sub-slices as unlabelled context (they never
enter the loss), so that validation is transductive within the reference section; the section-7 sensitivity run
tests how optimistic it is.

### Variants

| Variant | What trains | Role |
|---|---|---|
| `head_tuning` | the three-layer head on frozen embeddings | main |
| `head_tuning` with `--param spatial_mode=permuted` | as above, query coordinates permuted | spatial-information analysis; not in the paper's figures |
| `partial_finetune_yuling0926` | `subslice_finetune` with the original fine-tuning script's settings: SE(2) layers 9-11 + an MLP head (512, dropout 0.3), class weights, lr 5e-5 (backbone) and 1e-3 (head), best balanced accuracy | main, the partial fine-tuning configuration |
| `head_tuning_valblock` | as `head_tuning`, validated on section 7 (`lymph_s6v7_s19_nounk`) | sensitivity (seed 0); not in the paper's figures |
| `partial_finetune_yuling0926_valblock`, `head_tuning_yuling0926` | the original script's design with section-7 validation; its head-only setting | not used |

The suffix `_yuling0926` marks the variants that copy the settings of the original fine-tuning script
(`fine_tune_embedding.py`); the ids are the names used on the command line and in the run folders.

The paper's Methods text describes SToFM only as partial fine-tuning (the final three SE(2) layers and an MLP head),
which is the partial fine-tuning variant above. `head_tuning` follows the package and the SToFM paper, which
evaluate head tuning on frozen embeddings.

### Seeds

Stochastic. `--seed` seeds Python, numpy, torch and CUDA; Leiden keeps scanpy's `random_state=0`. On full-size
inputs the virtual-cell PCA uses a deterministic solver, so the embeddings do not depend on the seed and seeds vary
the head only. The original scripts used 42 (plus the process rank). The paper uses ten seeds on lymph_s4_s19:
0, 5-9 and 15-18 for `head_tuning`, 0-9 for `partial_finetune_yuling0926`. `default_seeds` are 0-4.

### Resources

One A6000 shared with other jobs: `head_tuning` 0.36 h (16 min of it the cell encoder),
partial fine-tuning 0.50 h (100 epochs). Peak RAM about 3 GB (10 GiB requested on lymph_s4_s19); peak
GPU memory 28.5 GB at the cell-encoder step, so run one SToFM job per GPU.

## Run it

From the repository root, with a site file made from `runner/site.example.yaml`:

```bash
python runner/run.py --site runner/site.yaml --method SToFM --setting lymph_s4_s19 --variant head_tuning --seed 0 --gpu 0 --dry-run
python runner/run.py --site runner/site.yaml --method SToFM --setting lymph_s4_s19 --variant head_tuning --seed 0,1,2 --param spatial_mode=permuted --gpu 0
python runner/run.py --site runner/site.yaml --method SToFM --setting lymph_s4_s19 --variant partial_finetune_yuling0926 --seed 0 --gpu 0
```

## Relation to the original scripts

The repository folder [`SToFM/`](../../SToFM/) holds the upstream README and a version of
[`fine_tune_embedding.py`](../../SToFM/fine_tune_embedding.py). The pinned tree's `preprocess_lymph.tokenize`,
`model.extraction`, `model.se2transformer` and the `Pooler`, `MLPClassifier`, `get_class_weights` and
`run_model_on_graphs` of its `fine_tune_embedding.py` are called as they are; the script's training loop is
mirrored line by line in `subslice_finetune`.

| Original script | Benchmark | Why |
|---|---|---|
| the published run unfroze SE(2) layers 9-11 and used older inputs | the standard inputs; `head_tuning` and the fine-tuning settings (`partial_finetune_yuling0926`) as separate variants | `head_tuning` is the package's own downstream path |
| best weights saved to disk | kept in memory | no checkpoints outside the run's work folder |
| two GPUs, 4 sub-slices each | one GPU, 4 sub-slices x 2 accumulated | same effective batch and number of optimiser steps |
| seed 42 + rank | `--seed` | seed replicates |
| igraph and leidenalg from a user site-packages folder | a pinned overlay with the same versions | the runner hides user sites; inputs identical on sections 6 and 19, virtual cells on section 7 differ (Leiden ARI 0.879) |
| labels only | softmax probabilities as well | scores for the score-based analyses |

Kept as in the original scripts: `load_data` normalises `X` but nothing reads it; the cell encoder truncates to
`<cls>` + 2,047 genes; the released SE(2) checkpoint has 12 layers (the paper's table lists 4).
