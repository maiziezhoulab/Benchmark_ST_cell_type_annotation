# scCello

scCello (Yuan et al. 2024, arXiv 2408.12373; https://github.com/DeepGraphLearning/scCello) is a transcriptome
foundation model that uses the cell ontology graph during pretraining: cells of the same type are pulled together
and ontology relations between types are preserved. Cells are tokenised as ranked gene lists (Geneformer style)
and encoded by a six-layer BERT model. The benchmark uses the pretrained checkpoint `katarinayuan/scCello-zeroshot`
(Hugging Face revision e59304e5) in two modes, head tuning and partial fine-tuning. scCello is reference-based and
does not use the spatial coordinates (Table 1 of the paper: spatial information no). The paper runs it on the
lymph-node data only.

## How the benchmark runs it

- Adapter [`runner/adapters/sccello.py`](../../runner/adapters/sccello.py) (shared helpers in
  [`runner/adapters/_lib/fm_common.py`](../../runner/adapters/_lib/fm_common.py)), method file
  [`runner/methods/scCello.yaml`](../../runner/methods/scCello.yaml).
- Code: the scCello code tree of the published runs, from `repos.sccello_reported` in `site.yaml`, imported as it
  is and checked file by file against sha256 pins (8 modules, the two training scripts, the two JSON training
  configurations). A different tree stops the run before training. Both scripts are in this repository
  unchanged: [`scCello/head_tuning.py`](../../scCello/head_tuning.py) and
  [`scCello/fine_tune_with_umap.py`](../../scCello/fine_tune_with_umap.py). The rest of the pinned tree is not
  in this repository.
- Token vocabulary: upstream scCello's `token_dictionary.pkl`, `gene_median_dictionary.pkl` and
  `vocab_id2name.csv`, shipped in [`runner/data/scCello/`](../../runner/data/scCello/) and md5-pinned.
- Checkpoint: downloaded at the pinned revision into each run's work folder, or read from a local copy given as
  `checkpoint_dir` in `site.yaml`. The weights and config are md5-pinned.
- Environment: `scCello`, rebuilt from the export of the environment of the published runs: Python 3.12, torch
  2.6.0+cu124, transformers 4.52.4, datasets 3.6.0. There is no export file for it in `runner/envs/`.
- Inputs: raw counts on the shared genes (`shared_only: true`) and the reference label column `cell_type`.
  scCello's own `from_h5ad_adata` maps symbols to Ensembl IDs, keeps vocabulary genes, scales each cell to 10,000,
  divides by the gene medians and ranks the non-zero genes; the collator truncates to 2,048 tokens.
- Training: the Hugging Face `Trainer` built by the original scripts' `build_supervised_trainer`, the model built
  by their `load_model_supervised`. A stratified 10% of the reference is evaluated after each epoch, and the
  weights of the epoch with the best validation macro-F1 predict the query (upstream scCello's rule).
- Weights and freezing are checked: every checkpoint tensor the classifier has is loaded and equal; the trainable
  set is asserted at the first optimiser step.
- Outputs: `probs.csv` = softmax of the logits, applied once. `native.csv` = `pred_label`, `prob_max`,
  `prob_second`, `n_tied_max`, `best_epoch`.
- Label: `pred.csv` is the argmax of the class probabilities.

### Parameters

| Parameter | Default | Meaning |
|---|---|---|
| `mode`, `training_config` | set by the variant | running without `--variant` stops with an error |
| `num_train_epochs` | 20 (head tuning), 10 (partial fine-tuning) | the package defaults; the published runs used 25 and 15 |
| `learning_rate`, batch, warm-up, schedule, weight decay | 5e-3 (head) or 5e-5 (partial), 24, 500 steps, linear, 1e-3 | from the JSON configurations, unchanged |
| `unfreeze_layers` | 0 (head), 2 (partial) | top encoder layers that train |
| `val_fraction` / `validation_source` | 0.1 / `reference_split` | `input_block` = train on all reference cells and validate on the setting's labelled validation block |
| `pad_to_max_length` | false | pad each batch to its longest cell; logits match padding to 2,048 to within 2.5e-6, 4.5-7 times faster; `true` restores the published padding |
| `dataloader_num_workers` | 4 | the JSON had 12; collation is deterministic, so batches are unchanged |
| `normalize`, `pass_cell_cls`, `use_class_weights` | 0, 0, 0 | the original defaults |

### Variants

| Variant | What trains | Role |
|---|---|---|
| `head_tuning` | the linear classifier only (BERT frozen) | main |
| `partial_finetune` | BERT layers 4-5, the pooler, the embedding LayerNorm and the classifier | main |
| `partial_finetune_valblock` | as `partial_finetune`, validated on section 7 (`lymph_s6v7_s19_nounk`) | sensitivity (one run, seed 0); not in the paper's figures |
| `head_tuning_valblock` | as `head_tuning`, validated on section 7 | not used |
| `head_tuning_reported_epochs`, `partial_finetune_reported_epochs` | the published 25 and 15 epochs | not used |

The partial fine-tuning depth matches the paper's Methods text. It is the same top-two-layers + head rule used for
scGPT and Nicheformer, and equals the depth of the published run. The benchmark keeps that depth because it is
the common rule, and uses the package-default epochs instead of the published 25 and 15.

### Seeds

Stochastic. `--seed` goes to scCello's `helpers.set_seed` and to the `Trainer` (`seed`, `data_seed`); the original
runs used 42. The paper uses ten seeds (0-9) on lymph_s4_s19; `default_seeds` are 0-4.

### Resources

One A6000 GPU, full lymph-node run: head tuning about 0.6 h, partial fine-tuning about 0.5 h (about 2.4 h each
with every batch padded to 2,048 tokens). Peak RAM about 11 GB with 4 data-loader workers; GPU memory 27.2 GB
(partial) and 7.9 GB (head). The method file asks for 30 GiB RAM on lymph_s4_s19.

## Run it

From the repository root, with a site file made from `runner/site.example.yaml`:

```bash
python runner/run.py --site runner/site.yaml --method scCello --setting lymph_s4_s19 --variant head_tuning --seed 0 --gpu 0 --dry-run
python runner/run.py --site runner/site.yaml --method scCello --setting lymph_s4_s19 --variant partial_finetune --seed 0,1,2 --gpu 0
python runner/run.py --site runner/site.yaml --method scCello --setting lymph_s6v7_s19_nounk --variant partial_finetune_valblock --seed 0 --gpu 0
```

## Relation to the original scripts

The repository folder [`scCello/`](../../scCello/) holds [`head_tuning.py`](../../scCello/head_tuning.py), the
head-tuning script of the pinned tree (the published head-tuning run used an earlier script with the same model and
trainer functions), and [`fine_tune.py`](../../scCello/fine_tune.py). The partial fine-tuning script of the
published run is [`fine_tune_with_umap.py`](../../scCello/fine_tune_with_umap.py); it equals `fine_tune.py` in
`load_model_supervised` and `build_supervised_trainer` and adds UMAP plots.

| Original script | Benchmark | Why |
|---|---|---|
| each epoch evaluated on one half of the query section; the last epoch kept | a stratified 10% split of the reference; the best epoch by validation macro-F1 | the query must not be seen during training; this is upstream scCello's own selection rule |
| epochs 25 (head) and 15 (partial) | 20 and 10, the package defaults | the package defaults; the published values are the `*_reported_epochs` variants |
| training labels mapped with the query's type map; reference cells of types absent from the query dropped | the 15 reference types define the classes | the query must not define the classes; with identical type sets nothing changes |
| softmax applied twice when saving probabilities (`preprocess_logits_for_metrics`, then `_save_predictions_as_csv`); labels unaffected | softmax applied once | the saved scores are probabilities |
| `group_by_length=True` makes transformers 4.52.4 shuffle rows in `predict` | prediction with a sequential sampler, and a run-time check of the row order | rows stay aligned with cell IDs; the published per-cell files came from a sequential loader and agree 0.781 (head) and 0.823 (partial) with the reruns |
| seed 42; online logging; `torchrun` with one process | `--seed`; logging off; a one-process group in the run folder | no numerical change apart from the seed |
| every batch padded to 2,048 tokens | padded to the longest cell in the batch | same outputs at prediction; in training a different random draw, like another seed |
