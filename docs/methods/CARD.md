# CARD

CARD (Ma and Zhou 2022, Nature Biotechnology; https://github.com/YMa-lab/CARD) deconvolves each spatial
location into reference cell types with non-negative matrix factorisation and a conditional autoregressive
(CAR) prior that makes neighbouring locations share similar compositions. The benchmark uses CARD 1.1. It is a
reference-based method and it uses the query's spatial coordinates (Table 1 of the paper: spatial information
yes).

## How the benchmark runs it

- Adapter [`runner/adapters/card.R`](../../runner/adapters/card.R), method file
  [`runner/methods/CARD.yaml`](../../runner/methods/CARD.yaml).
- Environment: no export in `runner/envs/`. The published runs and the reruns use a conda env with R 4.4.3
  (OpenBLAS 0.3.30) and an R 4.4 library holding CARD 1.1, MuSiC 1.0.0, wrMisc 1.15.4,
  SingleCellExperiment 1.28.1 and Matrix 1.7-4. In `site.yaml` the env is `${env_roots.producer_envs}/r-gis`
  and the library is `r_libs.r44`. The runner reproduces the published MERFISH proportions exactly in this
  environment.
- Inputs: raw integer counts of the reference and the query, with the full gene sets (`shared_only: false`;
  CARD intersects the genes itself), the reference label column `cell_type` (passed to CARD as `cellType`) and
  the query coordinates `x`, `y`.
- Outputs: `probs.csv` = `Proportion_CARD` (one column per reference type, rows sum to 1); `native.csv` =
  `argmax_type`, `max_proportion` and `n_types_at_max` (the number of types tied at the maximum).
- Label: `pred.csv` is the argmax of `Proportion_CARD`, ties going to the first column. Locations that CARD
  drops (no counts on its informative genes) would be `unassigned`; none occurred in the benchmark.

### Parameters

| Parameter | Default | Meaning |
|---|---|---|
| `shared_only` | false | pass the full gene sets, as the original scripts did. With `true`, the kidney smoke test gives the same labels and proportions within 0.003 |
| `minCountGene`, `minCountSpot` | 0, 0 | `createCARDObject` filters, as in the original scripts |
| `sample_info` | sample1 | the reference is treated as one sample |
| `spatial_mode` | real | `real` or `permuted` (see Variants). `none` is refused, see below |

No per-setting parameter overrides. The method file only raises the RAM limit per setting (`resources`).

### Variants

| Variant | What changes | Role |
|---|---|---|
| `default` | as above | main |
| `permuted_spatial` | the runner permutes the query coordinates (seeded, written to `coord_perm.tsv`) before CARD sees them | spatial-information analysis; not in the paper's figures |

There is no "no spatial" variant. CARD has no argument that switches the CAR prior off. Setting its kernel to
zero makes every proportion NaN (the CAR precision matrix becomes singular), an all-ones kernel is a different
prior rather than "no space", and fixing the autocorrelation at 0 still lets the coordinates change 4.4% of
the labels on the MERFISH smoke test. The adapter therefore stops with an error for `spatial_mode: none`.

### Seeds

CARD is deterministic: `CARD_deconvolution` calls `set.seed(20200107)` itself, so `--seed` has no effect on
the default variant. The paper uses one run per section. In `permuted_spatial` the seed sets the coordinate
permutation.

### Resources

CPU only (16 threads by default, used by OpenBLAS). Peak RAM is about 5 GiB plus four dense
n_query x n_query matrices of doubles, so it grows with the square of the query size. Measured:
merfish_F4C_k17 43 s and 2.5 GiB; snrna_F4C 126 s and 8.8 GiB; regen_rep12_rep3 91 s and 8.7 GiB;
lymph_s6_s19 8 min and 75 GiB; kidney_Hour4L 83 min and 324 GiB. Three kidney sections (Day14L, Week6L,
Week6R) need more than 453 GiB. The per-setting limits in the method file follow this quadratic rule; run
kidney sections one at a time.

## Run it

From the repository root, with a site file made from `runner/site.example.yaml`:

```bash
python runner/run.py --site runner/site.yaml --method CARD --setting merfish_F4C_k17 --seed 0 --dry-run
python runner/run.py --site runner/site.yaml --method CARD --setting merfish_F4C_k17 --seed 0
python runner/run.py --site runner/site.yaml --method CARD --setting merfish_F4C_k17 --variant permuted_spatial --seed 0,1,2
```

## Relation to the original scripts

The adapter follows [`CARD/MouseSpinal_CARD.r`](../../CARD/MouseSpinal_CARD.r), the 17-section MERFISH run
(reference = the 17 batch-0503 sections except the query). `Kidney_CARD.r`, `humanLymph_CARD.r`,
`development_CARD.r`, `regeneration_CARD.r` and `scNucleus.r` in the same folder make the same calls:
`createCARDObject(ct.varname = "cellType", ct.select = unique(cellType), sample.varname = "sampleInfo",
minCountGene = 0, minCountSpot = 0)` followed by `CARD_deconvolution()` with its defaults.

| Original script | Benchmark | Why |
|---|---|---|
| Counts read from the h5ad `X` or the Seurat `data` slot; for the lymph-node and axolotl data this slot held normalised or log values | raw integer counts from the standard inputs | CARD models counts. For MERFISH, where `X` was already raw, the rerun reproduces the published proportions exactly |
| The reference-size series of the published MERFISH runs used [`CARD/Script.r`](../../CARD/Script.r) | the reference is exactly the setting's `ref.h5ad` and never contains the query section | the reference must not contain the query |
| Kidney: one reference per time point | the kidney reference pools the snRNA-seq of all six time points (126,578 nuclei), the same for every method | one shared kidney reference for all methods; kidney reruns therefore differ from the published kidney runs by design |
| `make.unique` on cell and gene names, `FindVariableFeatures(nfeatures = 3000)` (`Kidney_CARD.r`) | not done | names are already unique in the standard inputs, and the variable genes were never passed to CARD |
| Proportions written with `write.csv`; argmax taken later by a separate script | argmax inside the adapter, ties to the first column | one output contract for all methods |
| `peakRAM()`, `system.time()` | removed | the runner measures wall time and peak memory |
| no seed | `set.seed(--seed)` | no effect, CARD seeds itself |

Not changed: `minCountGene = 0`, `minCountSpot = 0`, one reference sample, `ct.select` in order of first
appearance, and the `CARD_deconvolution` defaults (its phi grid, `isigma = 0.1`, `epsilon = 1e-4`, 1,000
iterations).
