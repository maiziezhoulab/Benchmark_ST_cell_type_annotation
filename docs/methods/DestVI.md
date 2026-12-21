# DestVI

DestVI (Lopez et al. 2022, Nature Biotechnology; part of scvi-tools, https://github.com/scverse/scvi-tools)
trains a conditional variational autoencoder (CondSCVI) on the labelled reference, then fits a spatial model
that explains each location as a mixture of reference cell types, each with its own continuous state. The
benchmark uses scvi-tools 1.1.6.post2. DestVI is reference-based and, as run here, does not use the spatial
coordinates (Table 1 of the paper: spatial information no; the spatial smoothing of the DestVI paper is a
post-processing step that is not used).

## How the benchmark runs it

- Adapter [`runner/adapters/destvi.py`](../../runner/adapters/destvi.py), method file
  [`runner/methods/DestVI.yaml`](../../runner/methods/DestVI.yaml).
- Environment: `DestVI`, rebuilt from the export of the environment of the published DestVI and scANVI runs,
  with the same versions: [`runner/envs/DestVI.yml`](../../runner/envs/DestVI.yml) (also `DestVI.explicit.txt`,
  `DestVI.pip.txt`). Python 3.9, scvi-tools 1.1.6.post2, torch 2.8.0 (CUDA 12.8), scanpy 1.10.3. scANVI uses the
  same environment.
- Inputs: raw counts in `X` (passed as the `counts` layer), restricted to the shared genes (`shared_only:
  true`, as the kidney and snRNA scripts intersected the genes), and the reference label column `cell_type`
  (kidney: the 26 original snRNA labels, below).
- Outputs: `probs.csv` = the proportions from `get_proportions()`; `native.csv` = `score_max`, `n_tied_max`,
  `all_zero`, plus on the kidney `pred_source_label` (argmax over the 26 labels), `pred_summed_argmax` and the
  26 `source_prop::<label>` columns.
- Label: `pred.csv` is the argmax (`idxmax`) of the proportions, the rule used for the published labels.
- GPU required; the adapter stops rather than fall back to the CPU.

### Parameters

| Parameter | Default | Meaning |
|---|---|---|
| `shared_only` | true | reference and query restricted to the shared genes |
| `float32_matmul_precision` | high | `torch.set_float32_matmul_precision("high")`, as in every original script |
| `drop_zero_count_ref_cells` | true | reference cells with no count on the shared genes are removed (29 pooled-kidney nuclei, none elsewhere); one such cell makes CondSCVI return NaN |
| `condscvi_model_kwargs` | n_hidden 128, n_latent 5, n_layers 2, dropout 0.05 | scvi-tools 1.1.6 defaults, written out so a newer version cannot change them |
| `condscvi_train_kwargs` | 300 epochs, lr 1e-3, batch 128 | `sc_model.train()` defaults |
| `destvi_model_kwargs` | vamp_prior_p 15, l1_reg 0 | `from_rna_model` defaults |
| `destvi_train_kwargs` | 2500 epochs, lr 3e-3, batch 128, KL warm-up 200 | 2500 epochs as in the original scripts; the rest defaults |
| `train_on_source_labels`, `source_label_key`, `label_recode` | true, null, {} | train on another label column and recode the argmax afterwards (kidney) |
| `spatial_mode` | real | DestVI as run here never reads coordinates; `none` drops them, `permuted` lets the runner permute them |

Per-setting override for `kidney_*`, as in [`DestVI/kidney_DestVI.py`](../../DestVI/kidney_DestVI.py):
CondSCVI is trained with lr 1e-4 (the only original script with a non-default learning rate) on the 26 original
snRNA labels (`labels_key="name"`). The argmax over the 26 labels is then recoded to the 20 reference types
(MTAL/CTAL1/CTAL2 to TAL, DCT-CNT to CNT, EC1/EC2 to EC, PC1/PC2 to PC, NewPT1 to Inj_PT, NewPT2 to FR_PT,
Mø/Tcell to Immune), the mapping of [`Analysis/Figure6C.ipynb`](../../Analysis/Figure6C.ipynb) that made the
published kidney labels. The adapter checks that this map turns every reference cell's raw label into its
`cell_type`. `probs.csv` sums the 26 proportions into the 20 types, so its argmax can differ from `pred.csv`;
`native.csv` holds both rules.

### Variants

| Variant | What changes | Role |
|---|---|---|
| `default` | as above | main |
| `condscvi_default_lr` | kidney only: CondSCVI with the scvi-tools default lr 1e-3 instead of 1e-4 | sensitivity (kidney); not in the paper's figures |
| `labels20` | kidney only: CondSCVI trained on the 20 recoded types | not used |

### Seeds

Stochastic: training is seeded through `scvi.settings.seed = --seed` plus torch, numpy and random. A non-None
`scvi.settings.seed` also makes cuDNN deterministic, so reruns with the same seed are bitwise identical. The
original scripts used seed 0, except the regeneration run, which was unseeded (its seeding call is commented
out). The paper uses ten seeds; `default_seeds` are 0-4.

### Resources

One GPU, under 2 GB RAM and 0.5 GB GPU memory on MERFISH and the kidney. Full runs: MERFISH 15-25 min alone,
snRNA about 30 min, development about 5 min, regeneration about 25 min, lymph node about 1.8 h, kidney about
6 h per section (the published kidney runs took 8-20 h per section).

## Run it

From the repository root, with a site file made from `runner/site.example.yaml`:

```bash
python runner/run.py --site runner/site.yaml --method DestVI --setting merfish_F4C_k17 --seed 0 --gpu 0 --dry-run
python runner/run.py --site runner/site.yaml --method DestVI --setting merfish_F4C_k17 --seed 0,1,2 --gpu 0
python runner/run.py --site runner/site.yaml --method DestVI --setting kidney_Hour4L --variant condscvi_default_lr --seed 0 --gpu 0
```

## Relation to the original scripts

The adapter follows the scripts in [`DestVI/`](../../DestVI/): `DestVI_Mouse.py`, `DestVI_scNucleus.py`,
`kidney_DestVI.py`, `DestVI_HumanLymph.py`, `DestVI_Regeneration.py` and `DestVI_Development.ipynb`. They make
the same calls:

```python
scvi.settings.seed = 0; torch.set_float32_matmul_precision("high")
CondSCVI.setup_anndata(sc_adata, layer="counts", labels_key=<label>)
sc_model = CondSCVI(sc_adata, weight_obs=False); sc_model.train()
DestVI.setup_anndata(st_data, layer="counts")
st_model = DestVI.from_rna_model(st_data, sc_model); st_model.train(max_epochs=2500)
proportions = st_model.get_proportions()
```

| Original script | Benchmark | Why |
|---|---|---|
| Lymph node and development: the log-normalised `X` passed as `counts` | raw counts in `X` | the model expects counts |
| `DestVI_HumanLymph.py` calls `DestVI.from_rna_model` before `sc_model.train()`, so DestVI is built from an untrained CondSCVI | CondSCVI is always trained before `from_rna_model`, as in the other scripts and the scvi-tools documentation | the documented order |
| Kidney: the pooled reference from another file | the standard pooled kidney reference (all six time points), restricted to the shared genes | one shared kidney reference for all methods |
| seed 0 (regeneration unseeded) | seed from `--seed` | seed replicates |
| label categories in file order | sorted categories | fixed column order of the proportions |
| model timing and GPU `max_memory_allocated` only; plotting steps | the runner times the whole run (the GPU peak is kept as `adapter_peak_gpu_alloc_mib`); no plots | one runtime record for all methods |
