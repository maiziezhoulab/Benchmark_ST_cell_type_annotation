# cell2location

cell2location (Kleshchevnikov et al. 2022, Nature Biotechnology; https://github.com/BayraktarLab/cell2location)
first learns a gene-expression signature per reference cell type with a negative binomial regression model,
then decomposes each spatial location into cell-type abundances with a Bayesian hierarchical model. The
benchmark uses cell2location 0.1.5 with scvi-tools 1.3.3 and follows the documented two-step workflow.
cell2location is reference-based and does not use the spatial coordinates (Table 1 of the paper: spatial
information no).

## How the benchmark runs it

- Adapter [`runner/adapters/cell2location.py`](../../runner/adapters/cell2location.py), method file
  [`runner/methods/cell2location.yaml`](../../runner/methods/cell2location.yaml).
- Environment: `c2l`, built for these reruns because the environment of the published runs no longer exists:
  [`runner/envs/c2l.yml`](../../runner/envs/c2l.yml) (also `c2l.explicit.txt` for the conda packages and
  `c2l.pip.txt` for the pip packages). cell2location 0.1.5, scvi-tools 1.3.3, pyro-ppl 1.9.1,
  torch 2.3.1+cu121, lightning 2.5.5.
- Inputs: raw counts restricted to the shared genes (`shared_only: true`), the reference label column
  `cell_type`, and a reference batch column per setting.
- Outputs: `probs.csv` = the 5% posterior quantile of the abundances, `q05_cell_abundance_w_sf`; `native.csv`
  = the argmax of the posterior mean abundances (an alternative rule), `score_max`, `n_tied_max`, `all_zero`
  and `q05_total_abundance`. `versions.json` counts the cells where the two argmax rules disagree.
- Label: `pred.csv` is the argmax of `q05_cell_abundance_w_sf`.
- GPU required: the adapter stops if a GPU was assigned but CUDA is not visible, so 30,000 full-batch epochs
  never fall back to the CPU silently.

### Workflow and parameters

The values are those of the tutorial "Mapping human lymph node cell types to 10X Visium with Cell2location"
(cell2location.readthedocs.io), except `N_cells_per_location`.

| Parameter | Default | Meaning |
|---|---|---|
| `filter_genes` | 5 / 0.03 / 1.12 | the tutorial's reference gene filter (`cell_count_cutoff`, `cell_percentage_cutoff2`, `nonz_mean_cutoff`); switched off on the gene panels (below) |
| `ref_batch_key`, `ref_categorical_covariate_keys` | null, [] | reference batch (the tutorial's `Sample`), set per setting |
| `ref_max_epochs`, `ref_batch_size`, `ref_lr` | 250, 2500, 0.002 | `RegressionModel.train` |
| `ref_sample_kwargs` | 1000 samples, batch 2500 | reference `export_posterior`; signatures from `means_per_cluster_mu_fg` |
| `N_cells_per_location` | 1 | expected cells per location. The tutorial's 30 is for Visium spots; every setting here is at single-cell resolution (the published runs also used 1) |
| `detection_alpha` | 20 | tutorial value |
| `max_epochs`, `batch_size`, `lr` | 30000, full data, 0.002 | spatial model training (`smoke_params` uses 3,000 epochs) |
| `sample_kwargs` | 1000 samples, batch n_obs | spatial `export_posterior` |
| `drop_mt_genes` | `^(MT\|mt\|Mt)-` | mitochondrial genes removed from the query, as in the tutorial (37 genes in the lymph node, none elsewhere; axolotl AMEX IDs cannot be matched by name) |
| `spatial_mode` | real | the model uses no coordinates; `none` drops them, `permuted` lets the runner permute them |

Per-setting overrides: `merfish_*` uses `ref_batch_key: section` and no gene filter; `regen_*` uses
`ref_batch_key: section`; `kidney_*` uses `ref_batch_key: orig.ident` and no gene filter; `snrna*` uses
`orig.ident` as batch, `dataset` as covariate, and no gene filter. The tutorial filter is meant for
whole-transcriptome references. On panels of fewer than 1,000 genes it drops weakly expressed marker genes
(MERFISH keeps 361 of 500, the kidney 216 of 296), and on MERFISH the dropped genes include markers of
microglia and oligodendrocyte progenitors, whose recall falls with the filter.

### Variants

| Variant | What changes | Role |
|---|---|---|
| `default` | as above | main |
| `no_gene_filter` | no reference gene filter anywhere | sensitivity on the whole-transcriptome settings (`lymph_*`, `dev_*`, `regen_*`); same as `default` on the panels; not in the paper's figures |
| `tutorial_gene_filter` | the tutorial filter everywhere | sensitivity on the panel settings (`merfish_*`, `snrna*`, `kidney_*`); same as `default` elsewhere; not in the paper's figures |

### Seeds

Stochastic: the variational training is seeded through `scvi.settings.seed`, `pyro.set_rng_seed` and
torch/numpy/random from `--seed`. Seeds 0 and 1 agree on 98% of MERFISH cells. The paper uses ten seeds;
`default_seeds` are 0, 1, 2.

### Resources

One GPU (peak 0.4-0.9 GiB on the smoke tests, about 12 GiB estimated for the lymph node). Full runs train
30,000 full-batch epochs: about 50-55 min for MERFISH and snRNA, 0.7 h development, 1.5 h regeneration,
1.5-2.5 h lymph node and about 1.4 h per kidney section (measured under CPU contention, so upper bounds). RAM
peaks during the posterior export: about 95 GB on kidney_Hour4L; the method file asks for 85-145 GiB per kidney
section and 75 GiB for lymph_s4_s19.

## Run it

From the repository root, with a site file made from `runner/site.example.yaml`:

```bash
python runner/run.py --site runner/site.yaml --method cell2location --setting merfish_F4C_k17 --seed 0 --gpu 0 --dry-run
python runner/run.py --site runner/site.yaml --method cell2location --setting merfish_F4C_k17 --seed 0,1,2 --gpu 0
python runner/run.py --site runner/site.yaml --method cell2location --setting merfish_F4C_k17 --variant tutorial_gene_filter --seed 0 --gpu 0
```

## Relation to the original scripts

[`cell2location/`](../../cell2location/) in this repository holds the pipeline of the published runs, a
reference-size sweep: [`run_cell2l_sweep.sh`](../../cell2location/run_cell2l_sweep.sh) calls
[`cell2l_pipeline.py`](../../cell2location/cell2l_pipeline.py) once per reference size, and the folder README
describes both. That pipeline is not reused: it used the model class
without the per-location gene effect (NoMG), 50 reference and 300 spatial epochs, `detection_alpha = 50` and a
`--seed` option that had no effect. The benchmark follows the documented
workflow instead.

| Published pipeline or tutorial | Benchmark | Why |
|---|---|---|
| published pipeline: NoMG model, 50/300 epochs, `detection_alpha = 50` | the tutorial's default model, 250/30,000 epochs, `detection_alpha = 20` | the documented workflow |
| tutorial: `N_cells_per_location = 30` | 1 | single-cell-resolution data |
| tutorial: gene filter on every reference | no filter on the gene panels; the filter is a sensitivity variant there | the filter removes panel marker genes |
| published pipeline: `--seed` without effect | seed applied to scvi-tools, pyro, torch, numpy and random | seed replicates |
| kidney: reference per time point in the published runs | the kidney reference pools all six time points | one shared kidney reference for all methods |
