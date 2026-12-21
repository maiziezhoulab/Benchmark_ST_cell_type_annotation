# RCTD

RCTD (Cable et al. 2022, Nature Biotechnology; https://github.com/dmcable/spacexr) fits each spatial location
as a mixture of reference cell types with a Poisson model that also estimates a platform effect between the
reference and the spatial data. The benchmark uses spacexr 2.2.1 in doublet mode, as in the published runs.
RCTD is reference-based. It does not use the spatial coordinates: they are stored in the `SpatialRNA` object,
but no fitting step in doublet mode reads them (Table 1 of the paper: spatial information no).

## How the benchmark runs it

- Adapter [`runner/adapters/rctd.R`](../../runner/adapters/rctd.R), method file
  [`runner/methods/RCTD.yaml`](../../runner/methods/RCTD.yaml).
- Environment: no conda env and no export in `runner/envs/`. The published runs and the reruns use system
  R 4.5.0 (`rscript` in `site.yaml`) with an R 4.5 library (`r_libs.r45`) holding spacexr 2.2.1,
  future 1.67.0, doParallel 1.0.17, foreach 1.5.2 and quadprog 1.5-8, with system OpenBLAS 0.3.20. Matrix 1.7-3
  comes with R 4.5.0.
- Inputs: raw integer counts with the full reference and query gene sets (`shared_only: false`; RCTD computes
  the total UMI per cell over all genes and selects shared informative genes itself), the reference label
  column `cell_type`, and the query coordinates.
- Outputs: `probs.csv` = the full-mode weights `results$weights` (one column per reference type,
  unnormalised); `native.csv` = the `results_df` columns `spot_class`, `first_type`, `second_type`,
  `first_class`, `second_class`, `min_score`, `singlet_score`, `conv_all`, `conv_doublet`, plus the two
  doublet weights `weight_first_type` and `weight_second_type`.
- Label: `pred.csv` is `first_type` for every fitted cell, the method's own label and the rule used for the
  published labels. It is not the argmax of the weights, and the `reject` and doublet classes are not used.
  Cells removed by RCTD's UMI filter in `create.RCTD` get `unassigned` and `spot_class =
  not_fitted_UMI_filter` in `native.csv`.
- spacexr does not allow "/" in type names. The adapter maps "/" to "_" before fitting (as the original
  scripts did) and maps the names back in every output.

### Parameters

| Parameter | Default | Meaning |
|---|---|---|
| `shared_only` | false | full gene sets, as in the published runs. Variant `shared_genes` restricts both to the shared genes |
| `doublet_mode` | doublet | the only mode the adapter accepts |
| `max_cores` | threads | number of RCTD workers = the runner's `--threads`. Labels do not depend on it; the weights differ by at most 1.7e-5 between thread counts, so compare `probs.csv` only at equal threads |
| `spatial_mode` | real | accepted for the spatial analysis; recorded, no effect in doublet mode |
| `ref_min_UMI` | 20 | `min_UMI` of `Reference()` |
| `CELL_MIN_INSTANCE` | 2 | reference types with fewer cells are dropped; also passed to `create.RCTD` |
| `UMI_min` | 1 | `create.RCTD(UMI_min)` |
| `set_config` | true | edit the RCTD config after `create.RCTD`, as most original scripts did: |
| `config_UMI_min_sigma` | 55 | `config$UMI_min_sigma` (cells with at least this many UMI are used to fit sigma) |
| `config_UMI_min_cap` | 20 | `config$UMI_min <- min(config$UMI_min, 20)` |
| `config_UMI_max` | Inf | `config$UMI_max` |

Per-setting overrides, each copying the original script of that dataset:

| Settings | Change | Source |
|---|---|---|
| `merfish_*` | `set_config: false` (spacexr defaults: `UMI_min_sigma` 300, `UMI_max` 2e7) | `RCTD/RCTD_MouseSpinal.r` makes no config change |
| `kidney_*` | `ref_min_UMI: 1`, `CELL_MIN_INSTANCE: 1`, `config_UMI_min_cap: 0` | `RCTD/Kidney_createObject.r` (`min_UMI = 1`, no type filter) and `RCTD/kidney_RCTD.r` |

The defaults are the values of the lymph-node, axolotl and snRNA scripts (for example
`RCTD/development_RCTD.r`, `RCTD/scNucleus.r`). For the lymph node, `UMI_min_sigma` is 55 as in the script of
the published lymph run, [`RCTD/humanLymph_runTime.r`](../../RCTD/humanLymph_runTime.r) (line 119);
`RCTD/HumanLymph_rctd.r` sets 80.

### Variants

| Variant | What changes | Role |
|---|---|---|
| `default` | as above | main |
| `shared_genes` | reference and query restricted to the shared genes before RCTD | not used |

### Seeds

RCTD is run with several seeds. The seed (`set.seed(--seed)` before anything else) controls two random steps:
the subsample of up to 1,000 cells used to fit the platform-effect parameter sigma (`choose_sigma_c`), and the
downsampling of any reference type with more than 10,000 cells to 10,000 in `Reference()` (in the benchmark
this happens only in the kidney reference). Everything after sigma is fixed, so two seeds give identical
predictions whenever they pick the same sigma value. In the revision this happened in most single-section
settings, and it is expected.

The published kidney reference was subsampled without a seed, so its subsample cannot be recreated. With the
same environment the runner reproduces the published MERFISH labels exactly and 98.3% of the kidney labels.

### Resources

CPU only, 16 threads by default. Each worker holds the fitting data, so peak RAM grows with `--threads`.
Measured: merfish_F4C_k17 5 min and 1.3 GiB (8 threads); snrna_F4C 8.9 GiB; regen_rep12_rep3 3.4 GiB;
lymph_s6_s19 10.5 min and 8.6 GiB; kidney_Hour4L 43 min and 14 GiB (16 threads). The method file sets the
RAM limit per setting (25 GiB for lymph_s4_s19, 20 GiB for the kidney).

## Run it

From the repository root, with a site file made from `runner/site.example.yaml`:

```bash
python runner/run.py --site runner/site.yaml --method RCTD --setting kidney_Hour4L --seed 0 --dry-run
python runner/run.py --site runner/site.yaml --method RCTD --setting kidney_Hour4L --seed 0 --threads 16
python runner/run.py --site runner/site.yaml --method RCTD --setting lymph_s4_s19 --seed 0,1,2
```

## Relation to the original scripts

The RCTD calls are copied in the same order and with the same arguments from the scripts in
[`RCTD/`](../../RCTD/): `RCTD_MouseSpinal.r` (MERFISH, including `make_reference_from_series()`),
`Kidney_createObject.r` and `kidney_RCTD.r` (kidney), and `HumanLymph_rctd.r`, `development_RCTD.r`,
`scNucleus.r` with the matching `*_createObject.r` files for the other datasets. The sequence is
`Reference()` with the type filter, `SpatialRNA(coords, counts)`, `create.RCTD()`, the config edits,
`plan(sequential)`, `options(future.globals.maxSize = 5 * 1024^3)` and `run.RCTD(doublet_mode = "doublet")`.

| Original script | Benchmark | Why |
|---|---|---|
| Counts read from CSV and cast to integer; for the lymph-node and axolotl data the CSVs held normalised values, so the cast truncated them | raw integer counts from the standard inputs | RCTD models counts. For MERFISH and the kidney the CSVs already held raw counts and the inputs are identical |
| "/" replaced by "_" in type names and never mapped back | the same replacement before fitting, reversed in the outputs | RCTD sees the same names; outputs carry the reference names |
| `max_cores` 4 (kidney 1) | `max_cores` = `--threads` | per-cell fits are independent; the MERFISH run with 8 cores reproduces the 4-core labels |
| none | a free port for the parallel workers when `max_cores > 1` | concurrent jobs seeded alike otherwise asked for the same port and failed; no effect on results |
| no seed in the MERFISH, kidney and lymph-node scripts | `set.seed(--seed)` first | reproducible reruns |
| `saveRDS` of the reference and RCTD object; results CSV without barcodes | `pred.csv`, `probs.csv`, `native.csv` with cell IDs; cells removed by the UMI filter kept as `unassigned` | one output contract for all methods |
| `Rprofmem`, `peakRAM`, `Sys.time()` profiling | removed | the runner measures wall time and peak memory |

Kept as in the original scripts: `OMP/OPENBLAS/MKL_NUM_THREADS = 1` inside the adapter (avoids BLAS
oversubscription in the workers), `Reference()` defaults (`n_max_cells = 10000`, `require_int = TRUE`) and
all other `create.RCTD` defaults (`gene_cutoff`, `fc_cutoff`, `counts_MIN = 10`, the confidence and doublet
thresholds).
