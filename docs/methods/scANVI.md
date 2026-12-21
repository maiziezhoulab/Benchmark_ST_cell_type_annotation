# scANVI

scANVI (Xu et al. 2021, Molecular Systems Biology; part of scvi-tools, https://github.com/scverse/scvi-tools) is
a semi-supervised variational autoencoder. The benchmark first trains scVI on the reference and query together
(with the technology as batch), then initialises scANVI from it with the reference cells labelled and the query
cells marked `Unknown`, and predicts the query labels. It uses scvi-tools 1.1.6.post2. scANVI is
reference-based and does not use the spatial coordinates (Table 1 of the paper: spatial information no).

## How the benchmark runs it

- Adapter [`runner/adapters/scanvi.py`](../../runner/adapters/scanvi.py), method file
  [`runner/methods/scANVI.yaml`](../../runner/methods/scANVI.yaml).
- Environment: the `DestVI` env, rebuilt from the export of the environment the published scANVI runs used:
  [`runner/envs/DestVI.yml`](../../runner/envs/DestVI.yml) (also `DestVI.explicit.txt`, `DestVI.pip.txt`).
  Python 3.9, scvi-tools 1.1.6.post2, torch 2.8.0 (CUDA 12.8), scanpy 1.10.3.
- Inputs: raw counts restricted to the shared genes (`shared_only: true`, the inner join that `anndata.concat`
  made in the original scripts) and the reference label column `cell_type` (kidney: the 26 original snRNA
  labels, below).
- Outputs: `probs.csv` = `predict(soft=True)`; `native.csv` = `C_scANVI`, `score_max`, `n_tied_max`, plus on the
  kidney `pred_summed_argmax` and the 26 `source_prob::<label>` columns.
- Label: `pred.csv` is `C_scANVI = predict()` for the query cells, the method's own label. `Unknown` is never a
  class of the classifier.
- GPU required; the adapter stops rather than fall back to the CPU.

### Workflow and parameters

`layers['counts']` = raw counts; `normalize_total(1e4)` + `log1p` (used only for the HVG step);
`highly_variable_genes(flavor="seurat_v3", layer="counts", batch_key="tech", subset=True)`;
`SCVI.setup_anndata(layer="counts", batch_key="tech")`; `SCVI(n_layers=2, n_latent=30, ...)`, `train()`;
`SCANVI.from_scvi_model(unlabeled_category="Unknown")`, `train(...)`; `predict()`.

| Parameter | Default | Meaning |
|---|---|---|
| `hvg_flavor`, `hvg_n_top`, `hvg_kwargs` | seurat_v3, 2000, {} | HVG step; skipped when `hvg_n_top` is at least the number of shared genes (it would keep every gene, and its loess fit fails on small query batches) |
| `n_layers`, `n_latent` | 2, 30 | as in every original script |
| `scvi_model_kwargs` | nb likelihood, no batch norm, layer norm both | SCVI options of the kidney, snRNA and regeneration scripts |
| `scvi_train_kwargs` | {} | scvi-tools' default epoch heuristic |
| `scanvi_train_kwargs` | 20 epochs, 100 samples per label, batch 256 | SCANVI training |
| `normalize_target_sum` | 10000 | for the HVG input only |
| `float32_matmul_precision` | high | as in the original scripts |
| `drop_zero_count_ref_cells` | true | 29 pooled-kidney nuclei without counts on the shared genes are removed (NaN in scvi otherwise) |
| `spatial_mode` | real | scANVI never reads coordinates; `none` drops them, `permuted` lets the runner permute them |

Per-setting overrides, each following that dataset's original script: `merfish_*` uses 500 HVGs, SCVI defaults
and SCANVI batch 128 (`scVI/scANVI_Mouse.py`); `lymph_*` uses SCVI defaults and SCANVI batch 128
(`scANVI_lymph.py`); `snrna*` and `regen_*` use 3,000 HVGs; `dev_*` follows the notebook that wrote the
published development labels (SCVI defaults, up to 400 epochs with early stopping, patience 20; SCANVI batch 128
and no per-label sampling), not the later rewrite `scANVI_Developmental.py`; `kidney_*` trains on the 26 original
snRNA labels (`obs['name']`, as `scANVI_Kidney.py`) and recodes the prediction to the 20 reference types with
the mapping of [`Analysis/Figure6C.ipynb`](../../Analysis/Figure6C.ipynb). On the kidney `probs.csv` sums the 26
probabilities into the 20 types.

When a `train()` call with batch size 128 fails because the last minibatch holds a single cell (BatchNorm cannot
train on it, and scvi-tools 1.1.6 keeps that minibatch), the adapter resets the seeds, rebuilds the model and
retries with batch sizes 127, 129, 126 and 130. Any other error fails the run. `versions.json` records the batch
size used.

### Variants

| Variant | What changes | Role |
|---|---|---|
| `default` | as above | main |
| `labels20` | kidney only: the reference labelled with the 20 recoded types (kidney_Hour4L seed 0: accuracy 0.638 against 0.647 for `default`) | not used |

### Seeds

Stochastic: `scvi.settings.seed = --seed` plus torch, numpy and random, set once before the models. The original
scripts hard-coded seed 0. The paper uses ten seeds; `default_seeds` are 0-4.

### Resources

One GPU (about 0.5 GB), 2-3 GB RAM. Full runs take 5-12 min alone: MERFISH 5-8 min, snRNA 8-10 min, kidney
10-12 min, lymph node about 10 min, development about 2 min, regeneration about 5 min.

## Run it

From the repository root, with a site file made from `runner/site.example.yaml`:

```bash
python runner/run.py --site runner/site.yaml --method scANVI --setting merfish_F4C_k17 --seed 0 --gpu 0 --dry-run
python runner/run.py --site runner/site.yaml --method scANVI --setting merfish_F4C_k17 --seed 0,1,2 --gpu 0
python runner/run.py --site runner/site.yaml --method scANVI --setting lymph_s4_s19 --seed 0 --gpu 0
```

## Relation to the original scripts

The adapter follows the scripts in [`scVI/`](../../scVI/): `scANVI_Mouse.py`, `scANVI_scNucleus.py`,
`scANVI_Kidney.py`, `scANVI_lymph.py` and `scANVI_regeneration.py`. For the development data it follows the
notebook that wrote the published labels, [`scVI/scVI_Development.ipynb`](../../scVI/scVI_Development.ipynb)
(cells 6 and 9; outputs cleared); its configuration reaches accuracy 0.584-0.597
over seeds 0-2 against 0.596 published.

| Original script | Benchmark | Why |
|---|---|---|
| Lymph node and regeneration (`scANVI_lymph.py`, `scANVI_regeneration.py`): the log-normalised `X` passed as counts | raw counts in `X` | scVI models counts |
| Kidney, snRNA and regeneration scripts: `layers["counts"]` replaced by the log-normalised `X` after the HVG step, so SCVI trained on log values | the counts layer stays raw | scVI models counts |
| query given a placeholder label column so that `concat` kept it | reference labels assigned after the concat; the query has no label column | the query must carry no labels; same result |
| seed 0, set once before the MERFISH reference-size loop, so the k = 17 model started from an advanced random state | seed from `--seed`, set before the models | seed replicates |
| Kidney: reference per time point in the published runs | the kidney reference pools all six time points | one shared kidney reference for all methods |
| UMAP and neighbour plotting | skipped | they do not change the labels |
| only `C_scANVI` saved | `probs.csv` with the class probabilities as well | used for the open-set analysis |
