# scGPT

scGPT (Cui et al. 2024, Nature Methods; https://github.com/bowang-lab/scGPT) is a transformer foundation model
pretrained on large single-cell RNA-seq collections. Each cell is a sequence of gene tokens with binned
expression values, and a CLS embedding summarises the cell. The benchmark uses scgpt 0.2.4 (commit 0cd3c73,
with a small `return_attn` patch) and the whole-human checkpoint `scGPT_human`, in four ways: reference mapping
(zero-shot embeddings and a nearest-neighbour vote), head tuning, partial fine-tuning and full fine-tuning.
scGPT is reference-based and does not use the spatial coordinates (Table 1 of the paper: spatial information no).
The paper runs it on the lymph-node data only.

## How the benchmark runs it

- Adapter [`runner/adapters/scgpt.py`](../../runner/adapters/scgpt.py) (shared helpers in
  [`runner/adapters/_lib/fm_common.py`](../../runner/adapters/_lib/fm_common.py)), method file
  [`runner/methods/scGPT.yaml`](../../runner/methods/scGPT.yaml).
- Code and checkpoint: the scGPT code tree from `repos.scgpt` in `site.yaml`, used read-only, and the checkpoint
  folder `repos.scgpt_model_dir` (`best_model.pt`, `vocab.json`, `args.json`, each checked against an md5 in the
  method file).
- Environment: `scGPT`, the environment of the published runs: Python 3.9.0, torch 2.1.2, scanpy 1.10.3,
  faiss-gpu 1.7.2. The `scgpt` package (0.2.4) is not installed in it; the adapter imports it from the code tree
  at `repos.scgpt`. flash-attn 2.5.7 is installed, but scgpt 0.2.4 does not load it. There is no export file for
  it in `runner/envs/`; the install commands are in [Installation](../installation.md).
- Inputs: raw counts on the shared genes (`shared_only: true`), restricted to genes in the scGPT vocabulary, and
  the reference label column `cell_type`. Coordinates are never read.
- Trained modes: scGPT's `Preprocessor` (normalise to 10,000, log1p, 51 bins), sequences of up to 3,001 tokens
  with a CLS token and no zero genes, `TransformerModel` with a three-layer classification head and the CLS
  objective only, Adam lr 1e-4, step decay 0.9 per epoch, gradient clipping 1.0, 10 epochs. A random 10% of the
  reference is held out for validation, and the epoch with the lowest validation loss predicts the query.
- Reference mapping: `embed_data`-style CLS embeddings of reference and query (length 1,200), a faiss L2 index,
  k = 10, majority vote.
- Pretrained weights: the checkpoint stores the attention weights as `Wqkv.*`; without flash-attn 1.x the model
  calls them `in_proj_*`. The adapter renames them as `scgpt.utils.load_pretrained` does and asserts the load: only
  the new classification head may be missing, only the unused pretraining heads may be left over, and every loaded
  tensor equals the checkpoint.
- Outputs: `probs.csv` = softmax of the classifier logits (reference mapping: vote fractions). `native.csv` =
  `pred_label`, `score_max`, `score_second`, `n_tied_max`, and `best_epoch` (reference mapping: `knn_mean_l2`).
- Label: `pred.csv` is the argmax of the classifier scores; for reference mapping it is the native majority-vote
  label.

### Parameters

| Parameter | Default | Meaning |
|---|---|---|
| `mode` | not set | set by the variant; running without `--variant` stops with an error |
| `epochs`, `lr`, `dropout`, `schedule_ratio` | 10, 1e-4, 0.2, 0.9 | the package tutorial's values |
| `batch_size` / `micro_batch_size` | 32 / 16 | one GPU, two micro-batches of 16 accumulated, the same global batch as the published two-GPU run |
| `shuffle_each_epoch` | true | reshuffle each epoch, as the sampler of the published two-GPU run |
| `n_bins`, `max_seq_len`, `include_zero_gene` | 51, 3001, false | tokenisation |
| `data_is_raw` | true | raw counts in: normalise, log1p, then bin |
| `valid_fraction` / `validation_source` | 0.1 / `reference_split` | `input_block` = train on all reference cells and validate on the setting's labelled validation block (`val.h5ad`) |
| `n_unfrozen_layers` | 2 | the top transformer layers that train in `partial_finetune` |
| `embed_max_length`, `knn_k` | 1200, 10 | reference mapping |
| `dataloader_workers` | 0 | in-memory tensors; no effect on results |

On `lymph_s4_s19`, `full_finetune` and `partial_finetune_frozen_embeddings` use micro-batches of 8 x 4: section
4's longest cells fill all 3,001 tokens and micro-batch 16 runs out of a 48 GB GPU. The global batch and every
other setting stay the same.

### Variants

| Variant | What trains | Role |
|---|---|---|
| `reference_mapping` | nothing (zero-shot) | main |
| `head_tuning` | the classification head only (about 1% of the parameters) | main |
| `partial_finetune` | the top 2 of 12 transformer layers + the head | main, the "partial fine-tuning" configuration |
| `full_finetune` | all parameters | not in the paper |
| `partial_finetune_frozen_embeddings` | all transformer layers + the head; gene and value encoders frozen | not used (one check run) |
| `partial_finetune_valblock` | as `partial_finetune`, validated on section 7 (`lymph_s6v7_s19_nounk`) | sensitivity (one run, seed 0); not in the paper's figures |
| `head_tuning_valblock`, `full_finetune_valblock` | as their base modes, validated on section 7 | not used |

The Methods text of the paper describes partial fine-tuning as freezing the gene and value encoders and training
every transformer layer, which is `partial_finetune_frozen_embeddings`; the paper's partial fine-tuning results use
`partial_finetune` (top two layers + head), the same rule as for scCello and Nicheformer.

### Seeds

Stochastic. `--seed` seeds Python, numpy (scGPT's binning breaks ties at random), torch and CUDA with deterministic
cuDNN, and is the `random_state` of the validation split. The original scripts used 0 or 42. The paper uses ten
seeds (0-9) on lymph_s4_s19; `default_seeds` are 0-4.

### Resources

One A6000 GPU, 10 epochs on the section-6 reference (upper bounds from a shared machine): reference mapping about
0.2 h, head tuning 4.4 h, partial fine-tuning 5.0 h, full fine-tuning 7.8 h. Peak RAM 26 GB (trained modes) and
5 GB (reference mapping); GPU memory 37.8 GB (full), 7.9 GB (partial), 5.6 GB (head), 11 GB (reference mapping).
On lymph_s4_s19 the method file asks for 65 GiB RAM and 40 GiB GPU.

## Run it

From the repository root, with a site file made from `runner/site.example.yaml`:

```bash
python runner/run.py --site runner/site.yaml --method scGPT --setting lymph_s4_s19 --variant reference_mapping --seed 0 --gpu 0 --dry-run
python runner/run.py --site runner/site.yaml --method scGPT --setting lymph_s4_s19 --variant partial_finetune --seed 0,1,2 --gpu 0
python runner/run.py --site runner/site.yaml --method scGPT --setting lymph_s6v7_s19_nounk --variant partial_finetune_valblock --seed 0 --gpu 0
```

## Relation to the original scripts

The repository folder [`scGPT/`](../../scGPT/) holds [`reference_mapping.py`](../../scGPT/reference_mapping.py)
(the script of the published reference-mapping run), [`head_tuning.py`](../../scGPT/head_tuning.py) (the
published head-tuning run used an earlier copy of it on two GPUs) and
[`fine_tune_lymph.py`](../../scGPT/fine_tune_lymph.py), a two-GPU script with `freeze = False` and the same weight
loader. The single-GPU script of the published "partial fine-tuning" run is
[`extract_embedding.py`](../../scGPT/extract_embedding.py) (`freeze = False`, the same weight loader). The script of
the original top-two-layer run is not in the repository.

| Original script | Benchmark | Why |
|---|---|---|
| Exact-name weight loader (`head_tuning.py`, lines 849-863): the checkpoint's 24 attention tensors (`Wqkv`) have other names in the model and are skipped, so the trained modes start from partly random attention weights. `reference_mapping.py` loads the checkpoint through scGPT's `load_pretrained`, which renames these tensors | attention weights renamed and loaded; the load is asserted | the rename is the package's own rule; without it the pretrained attention is lost |
| `extract_embedding.py`, the script of the published "partial fine-tuning" run, trains all parameters (`freeze = False`) | the trainable set follows the mode name and is asserted at the first optimiser step | the mode name says what trains; training all parameters is the `full_finetune` variant |
| log-normalised `X` binned without log1p | raw counts, normalised, log1p, binned | standard inputs; binning is per cell and rank-based, so the bins are the same |
| seeds 0 or 42 | `--seed` | seed replicates |
| two-GPU run, 2 x 16 cells per step | one GPU, 16 x 2 accumulated, reshuffled each epoch | same global batch and sampling on one GPU |
| classes from the reference and query labels together | the reference types only (15 on the lymph node) | the query must not define the classes |
