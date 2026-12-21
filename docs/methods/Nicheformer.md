# Nicheformer

Nicheformer (Tejada-Lapuerta et al. 2025, Nature Methods, doi 10.1038/s41592-025-02814-z;
https://github.com/theislab/nicheformer) is a transformer foundation model pretrained on dissociated single-cell
and spatial transcriptomics data from human and mouse. A cell is a sequence of up to 1,500 gene tokens ranked by
expression after division by a technology-specific mean, preceded by assay, modality and species tokens. The
benchmark uses the released checkpoint `nicheformer.ckpt` with the `nicheformer` package at commit 485cadb (the
copy of the published runs, whose local edits do not change the computation) in two modes, head tuning and
partial fine-tuning. Nicheformer is reference-based and does not use the spatial coordinates (Table 1 of the
paper: spatial information no; the model runs without niche context tokens). The paper runs it on the lymph-node
data only.

## How the benchmark runs it

- Adapter [`runner/adapters/nicheformer.py`](../../runner/adapters/nicheformer.py) (shared helpers in
  [`runner/adapters/_lib/fm_common.py`](../../runner/adapters/_lib/fm_common.py)), method file
  [`runner/methods/Nicheformer.yaml`](../../runner/methods/Nicheformer.yaml).
- Code and checkpoint: the theislab/nicheformer repository from `repos.nicheformer` in `site.yaml` (its `src/`
  is put first on the path, read-only), with `data/nicheformer.ckpt`, the model's 20,310-gene order
  (`data/model_means/model.h5ad`) and the technology means, all md5-pinned.
- Gene map: the symbol to Ensembl map of the published runs (16,451 genes), rebuilt offline and shipped as
  [`runner/data/Nicheformer/gene_map_symbol_to_ensembl.tsv`](../../runner/data/Nicheformer/gene_map_symbol_to_ensembl.tsv).
  Model genes absent from the data are zero.
- Environment: `nicheformer_env`, the environment of the published runs: Python 3.9, torch 2.8.0+cu128,
  pytorch-lightning 2.6.0 and the `nicheformer` package installed in editable mode. There is no export file for it
  in `runner/envs/`.
- Inputs: raw counts on the shared genes (`shared_only: true`) and the reference label column `cell_type`.
  `NicheformerDataset` normalises each cell to 10,000, divides by the technology mean, ranks the non-zero genes and
  keeps 1,500 tokens.
- Model and training: `Nicheformer.load_from_checkpoint` and `NicheformerFineTune` with the settings of the
  original scripts (classification from the mean of layer 11, no niche context, batch 32, gradient accumulation
  10, clipping 1.0, float32, cosine warm-up schedule). A stratified 10% of the reference is the validation split,
  and the epoch with the lowest validation loss predicts the query.
- Checks: all 164 checkpoint tensors are loaded and equal (the original call used `strict=False`, which would hide
  a mismatch); the trainable set is asserted at the first backward pass.
- Outputs: `probs.csv` = softmax of the logits (the original scripts kept logits only). `native.csv` =
  `pred_label`, `prob_max`, `prob_second`, `n_tied_max`, `best_epoch`.
- Label: `pred.csv` is the argmax of the class logits.

### Parameters

| Parameter | Default | Meaning |
|---|---|---|
| `mode` | set by the variant | running without `--variant` stops with an error |
| `technology_mean` | `dissociated` | normalises every gene as in pretraining; `xenium` (the published runs' choice) was compared in head-tuning runs on lymph_s6_s19 |
| `technology_mean_nan` | `zero` | NaN means set to 0 and then treated as 1, as the package's tokenisation notebooks do; `keep` reproduces the published tokens |
| `technology_mean_round` | false | not rounded, as in the published training |
| `assay_token`, `modality_token`, `specie_token` | 9, 4, 5 | Xenium, spatial, human, as in the published runs; the package has no Open-ST token |
| `max_seq_len`, `aux_tokens`, `chunk_size` | 1500, 30, 1000 | the package's fine-tuning configuration |
| `lr`, `head_lr`, `backbone_lr` | 1e-4, 1e-4, 1e-4 | the package's single learning rate, AdamW, weight decay 1e-3 |
| `freeze_layers` | 0-9 | partial fine-tuning: embeddings, positional embedding and layers 0-9 frozen; layers 10-11 and the head train |
| `max_epochs` / `early_stopping_patience` | 100 / 3 (partial only) | Lightning's `EarlyStopping` defaults on the validation loss; head tuning runs all 100 epochs |
| `val_fraction` / `validation_source` | 0.1 / `reference_split` | `input_block` = train on all reference cells and validate on the setting's labelled validation block |
| `head_feature_cache` | true in `head_tuning` | the frozen representation is computed once per cell; exact, because the frozen backbone is deterministic in eval mode |
| `num_workers` | 2 | the package used 4; the dataset is precomputed, so batches are unchanged |

### Variants

| Variant | What trains | Role |
|---|---|---|
| `head_tuning` | the linear head only | main |
| `partial_finetune` | layers 10-11 + head, lr 1e-4 | main |
| `partial_finetune_valblock` | as `partial_finetune`, validated on section 7 (`lymph_s6v7_s19_nounk`) | sensitivity (one run, seed 0); not in the paper's figures |
| `partial_finetune_lr1e5` | as `partial_finetune` with the published backbone lr 1e-5 | sensitivity (one run, lymph_s6_s19_nounk, seed 0); not in the paper's figures |
| `partial_finetune_layers9_11` | the published configuration: layers 9-11 at lr 1e-5 + head at 1e-4 | not used |
| `head_tuning_valblock` | as `head_tuning`, validated on section 7 | not used |

The Methods text of the paper describes partial fine-tuning as the published configuration (the first nine layers
frozen, the final three trained with a lower backbone learning rate), which is `partial_finetune_layers9_11`. The
partial fine-tuning rows use `partial_finetune` (top two layers + head, the package's single learning rate), the
same depth rule as for scGPT and scCello.

### Seeds

Stochastic. `--seed` goes to `pl.seed_everything(seed, workers=True)` and to Python, numpy, torch and CUDA; the
original scripts used 42. The paper uses ten seeds (0-9) on lymph_s4_s19; `default_seeds` are 0-4.

### Resources

One A6000 GPU, full lymph-node run: head tuning about 0.8 h (cached representation, 100 epochs); partial
fine-tuning about 7.5 h (25-30 epochs of 14-17 min before early stopping). Without the cache, head tuning takes
about 29 h. Peak RAM 12.7 GB, GPU memory 23.3 GB. The method file asks for 40 GiB RAM on lymph_s4_s19.

## Run it

From the repository root, with a site file made from `runner/site.example.yaml`:

```bash
python runner/run.py --site runner/site.yaml --method Nicheformer --setting lymph_s4_s19 --variant head_tuning --seed 0 --gpu 0 --dry-run
python runner/run.py --site runner/site.yaml --method Nicheformer --setting lymph_s4_s19 --variant partial_finetune --seed 0,1,2 --gpu 0
python runner/run.py --site runner/site.yaml --method Nicheformer --setting lymph_s6_s19 --variant head_tuning --seed 0 --param technology_mean=xenium --gpu 0
```

## Relation to the original scripts

The repository folder [`Nicheformer/`](../../Nicheformer/) holds the two training scripts of the published runs,
[`head_tuning.py`](../../Nicheformer/head_tuning.py) (head tuning) and
[`Lymph_Partial_fineTune_embedding.py`](../../Nicheformer/Lymph_Partial_fineTune_embedding.py) (partial
fine-tuning), and the lymph-node tokenisation notebook
[`human_lymph_tokenization.ipynb`](../../Nicheformer/human_lymph_tokenization.ipynb) (outputs cleared), which
writes the AnnData file both scripts read. The notebook is the copy that was kept; it was last saved after the
published head-tuning run had started. The adapter calls the same package functions in the same order and
copies the partial fine-tuning freezing loop and its two-group optimiser.

| Original script | Benchmark | Why |
|---|---|---|
| tokenisation input made from an already log-normalised `X`, normalised and log-transformed again | raw counts | `NicheformerDataset` does its own normalisation |
| the Xenium technology mean, NaN for 18,575 of 20,310 genes, passed to `NicheformerDataset` without `nan_to_num` (`head_tuning.py` line 76, `Lymph_Partial_fineTune_embedding.py` line 80), so every NaN gene became a token | the dissociated mean, NaN set to 0 | the Xenium mean leaves 92% of the model's genes without a mean; the dissociated mean normalises every gene as in pretraining |
| partial fine-tuning of layers 9-11, backbone lr 1e-5 | layers 10-11 + head, one lr 1e-4 | the common top-two-layers rule and the package's single learning rate; the published setting is kept as variants |
| trained on all of section 6, validated on section 7, weights of the last of 100 epochs | a 10% split of the reference; best epoch by validation loss; early stopping for partial fine-tuning | section 7 is not part of the standard inputs; the section-7 design is the `*_valblock` sensitivity row |
| classes from the reference, validation and query labels together | the 15 reference types | the query must not define the classes |
| `pl.seed_everything(42)` | `--seed` | seed replicates |

Kept as in the original scripts: the cosine schedule is stepped per optimiser step with a period set by
`max_epochs=100` (about two epochs here) and a floor of 1e-5; the library's mean pooling includes padded positions
(with the NaN fix, about 80% of the pooled positions are padding); `organ='brain'` is only a logging tag.
