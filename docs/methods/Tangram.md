# Tangram

Tangram (Biancalani et al. 2021, Nature Methods; https://github.com/broadinstitute/Tangram) learns a
probabilistic mapping of every reference cell onto the query locations by gradient descent, so that the mapped
expression matches the spatial expression. Cell-type scores per location are then obtained by projecting the
reference labels through the mapping. The benchmark uses tangram_sc 1.0.4 in mode `cells`. Tangram is
reference-based and does not use the spatial coordinates in this mode (Table 1 of the paper: spatial information
no).

## How the benchmark runs it

- Adapter [`runner/adapters/tangram.py`](../../runner/adapters/tangram.py), method file
  [`runner/methods/Tangram.yaml`](../../runner/methods/Tangram.yaml).
- Environment: no export in `runner/envs/`. The reruns use the conda env `loki_env`
  (`${env_roots.producer_envs}/loki_env`: tangram_sc 1.0.4, torch 2.3.1 with CUDA 12.1, scanpy 1.10.3).
- Inputs: raw counts with the full reference and query gene sets (`shared_only: false`), normalised once in
  the adapter (`normalize_total` + `log1p`, query then reference); reference label column `cell_type`.
- Outputs: `probs.csv` = `tangram_ct_pred`, the projected per-type scores; `native.csv` = `score_max`,
  `n_tied_max`, `all_zero` and `top_cell_label` (the label of the most probable reference cell per location,
  an alternative labelling rule).
- Label: `pred.csv` is the argmax of `tangram_ct_pred`, the mapping weights aggregated by reference type (the
  rule of the published evaluation).

### Parameters

| Parameter | Default | Meaning |
|---|---|---|
| `shared_only` | false | normalisation and HVG selection see the full gene sets, as in the original scripts |
| `hvg_n_top`, `hvg_flavor`, `hvg_layer` | 3000, seurat_v3, null | 3,000 HVGs with `flavor='seurat_v3'` on the log-normalised reference, as the original scripts did (scanpy defines seurat_v3 for counts; variant `hvg_on_counts` uses the counts); training genes = HVGs shared with the query |
| `mode`, `density_prior` | cells, uniform | `map_cells_to_space(mode='cells', density_prior='uniform')` |
| `num_epochs`, `learning_rate`, `map_kwargs` | 1000, 0.1, tangram 1.0.4 defaults | pinned so that an upgrade cannot change them silently (`scale` true, `lambda_g1` 1, `lambda_count` 1, `lambda_f_reg` 1, the other lambdas 0) |
| `make_float32` | false | cast before mapping (kidney only, as in the kidney script) |
| `device` | cuda | GPU; the kidney runs on the CPU |
| `query_norm_passes` | 1 | normalise the query once; larger values only reproduce an old bug for checking |
| `mem_guard`, `mem_guard_bytes_per_element` | true, 28 | refuse to start when n_ref x n_query x 28 B exceeds 90% of the free GPU memory or RAM |
| `spatial_mode` | real | `none` drops `obsm['spatial']`, `permuted` lets the runner permute it; mode `cells` never reads coordinates |

Per-setting overrides: `merfish_*` has no HVG step (`hvg_n_top: null`, all 500 panel genes), as in the
original MERFISH script; `kidney_*` uses `make_float32: true` and `device: cpu`, as in
[`Tangram/kidney_Tangram.py`](../../Tangram/kidney_Tangram.py), because the 126,578 x ~105,000 mapping
matrix does not fit a 48 GB GPU.

### Variants

| Variant | What changes | Role |
|---|---|---|
| `default` | as above | main |
| `hvg_on_counts` | seurat_v3 HVGs computed on the raw counts (the mapping still uses the log-normalised data); no change on MERFISH | sensitivity; not in the paper's figures |
| `hvg_on_lognorm` | alias of `default` (same parameters), kept for existing run folders | not used (same as main) |
| `clusters` | Tangram's mode for large references (maps per-type mean profiles) | not used |

### Seeds

Stochastic: the mapping matrix starts from `np.random.normal`. Tangram's own `random_state=0` is ignored
(falsy), so the adapter seeds numpy and torch (including CUDA) from `--seed`. The training-gene order comes from
a Python set and so depends on `PYTHONHASHSEED`, which the runner sets to the seed; this changes only the
floating-point summation order. The same seed gives the same labels on CPU and GPU. The paper uses ten seeds,
except the kidney, where Tangram runs once per section (seed 0) because of its cost.

### Resources

Mode `cells` needs about n_ref x n_query x 28 bytes. MERFISH: about 95 s, 4 GB RAM, 6.6 GB GPU. Lymph node
section 6 to 19 (38,555 x 39,167 cells): about 10 min and 42 GB of a 48 GB GPU, one job per GPU. By the same
rule lymph_s4_s19 (77,868 x 39,167 cells) needs about 80 GiB of GPU memory. Kidney (CPU, pooled reference):
85-154 h and 285-493 GiB per section in the revision runs; the method file asks for 320-550 GiB per section.
Its time limit for the kidney settings is 100 h, so give a longer one with `--timeout-h`.

## Run it

From the repository root, with a site file made from `runner/site.example.yaml`:

```bash
python runner/run.py --site runner/site.yaml --method Tangram --setting merfish_F4C_k17 --seed 0 --gpu 0 --dry-run
python runner/run.py --site runner/site.yaml --method Tangram --setting merfish_F4C_k17 --seed 0,1,2 --gpu 0
python runner/run.py --site runner/site.yaml --method Tangram --setting dev_s54_s44 --variant hvg_on_counts --seed 0 --gpu 0
```

## Relation to the original scripts

Original scripts in [`Tangram/`](../../Tangram/): `tangram_scNucleus.ipynb` (snRNA), `kidney_Tangram.py`
(kidney, already with the pooled reference), `tangram_humanLymph.py`, `development_Tangram.py`, the published
MERFISH series script [`tangram_pain.py`](../../Tangram/tangram_pain.py) and the regeneration script
[`regeneration_Tangram.py`](../../Tangram/regeneration_Tangram.py). `MouseSpinal_Tangram.py` is a later version
of the MERFISH script. All make the same calls:

```python
sc.pp.normalize_total(query); sc.pp.log1p(query); sc.pp.normalize_total(ref); sc.pp.log1p(ref)
sc.pp.highly_variable_genes(ref, n_top_genes=3000, flavor='seurat_v3')       # not in the MERFISH script
tg.pp_adatas(ref, query, genes=None)
tg_map = tg.map_cells_to_space(ref, query, density_prior='uniform', device=...)
tg.project_cell_annotations(adata_sp=query, adata_map=tg_map, annotation=<label>)
```

| Original script | Benchmark | Why |
|---|---|---|
| Lymph node, development and regeneration: `normalize_total` + `log1p` on an `X` that was already log-normalised | raw counts, normalised once | the HVG step and the mapping see singly normalised data |
| MERFISH series (`tangram_pain.py`): the same query object was normalised again on every pass of the reference-size loop, so at size k it had been transformed k times, k = 17 included | the query is normalised exactly once | `MouseSpinal_Tangram.py`, the later version of that script, also normalises a fresh copy of the query on each pass |
| Kidney: the published per-time-point runs came from an earlier script with a reference per time point | the kidney reference pools all six time points, as `kidney_Tangram.py` already did | one shared kidney reference for all methods |
| unseeded | numpy and torch seeded from `--seed` | reproducible reruns |
| MERFISH on `cpu` | MERFISH on `cuda` (kidney stays on the CPU) | speed; the same seed gives the same labels on both |
| reference type order from the h5ad | sorted types | fixed column order of `tangram_ct_pred` |
| timing of `map_cells_to_space` only | the runner times the whole run | one runtime record for all methods |
