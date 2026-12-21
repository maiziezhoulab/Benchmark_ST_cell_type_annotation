# TACCO

TACCO (Mages et al. 2023, Nature Biotechnology; https://github.com/simonwm/tacco) transfers reference
annotations to the query with optimal transport (OT) on cell-type profiles. The benchmark calls
`tc.tl.annotate` with its default method `'OT'`, using tacco 0.4.0.post1. TACCO is reference-based and does
not use the spatial coordinates (Table 1 of the paper: spatial information no).

## How the benchmark runs it

- Adapter [`runner/adapters/tacco.py`](../../runner/adapters/tacco.py), method file
  [`runner/methods/TACCO.yaml`](../../runner/methods/TACCO.yaml).
- Environment: no export in `runner/envs/`. The reruns use the conda env `TACCO_env`
  (`${env_roots.producer_envs}/TACCO_env`: tacco 0.4.0.post1, python 3.13.7).
  In it the runner reproduces the published MERFISH labels (k = 17 reference) and the published kidney Hour4L
  labels (with the matching time-point reference) 100%.
- Inputs: raw counts in `X` for reference and query, with the full gene sets (`shared_only: false`; TACCO
  intersects the genes itself), and the reference label column `cell_type`. The adapter does not normalise;
  TACCO's own preprocessing inside `annotate` runs as in the original scripts.
- Outputs: `probs.csv` = `obsm['ClusterName']`, TACCO's per-type annotation weights (rows sum to 1);
  `native.csv` = `max_col`, `max_val`, `n_tied_max` (types tied at the maximum) and `all_zero`.
- Label: `pred.csv` is the argmax (`idxmax`) of `obsm['ClusterName']`, the `max_col` rule of the published
  runs. Cells that TACCO drops as zero-count (all-NaN rows) would get `unassigned`; none occurred.

### Parameters

| Parameter | Default | Meaning |
|---|---|---|
| `shared_only` | false | full gene sets, as in the original scripts |
| `spatial_mode` | real | accepted for the spatial analysis. `none` drops `obsm['spatial']`, `permuted` lets the runner permute it; TACCO never reads coordinates, so both give the same result as `real` |
| `annotate_kwargs` | {} | extra arguments for `tc.tl.annotate` (defaults: method `'OT'`, no bisections) |

Per-setting override: `kidney_*`, `lymph_*`, `dev_*` and `regen_*` add `assume_valid_counts: true`, as the
original scripts for those datasets did (`Kidney_TACCO.py`, `lymph_tacco.py`, `development_TACCO.py`,
`regeneration_TACCO.py`). The flag only skips TACCO's count check, so it changes nothing on raw integer
counts. The MERFISH and snRNA notebooks passed no extra arguments.

### Variants

| Variant | What changes | Role |
|---|---|---|
| `default` | as above | main |

### Seeds

TACCO is deterministic. The adapter seeds `random` and `numpy` from `--seed` and records it, but ten seeds
gave byte-identical results in the original development run. The paper uses one run per section.

### Resources

CPU only, 16 threads. Fast and small: merfish_F4C_k17 4 s and 0.4 GiB; kidney_Hour4L (pooled reference)
10 s and 1.8 GiB; lymph_s6_s19 10 s and 1.5 GiB. The RAM limit is 4 GiB (5 GiB for lymph_s4_s19, 16 GiB for
the axolotl regeneration settings, an estimate).

## Run it

From the repository root, with a site file made from `runner/site.example.yaml`:

```bash
python runner/run.py --site runner/site.yaml --method TACCO --setting kidney_Hour4L --seed 0 --dry-run
python runner/run.py --site runner/site.yaml --method TACCO --setting kidney_Hour4L --seed 0
python runner/run.py --site runner/site.yaml --method TACCO --setting merfish_F4C_k17 --seed 0
```

## Relation to the original scripts

The method call is copied from the scripts in [`TACCO/`](../../TACCO/): `Mouse_TACCO.ipynb` cell 2
(MERFISH), `MouseSpinal_scNucleus.ipynb` cell 4 (snRNA), `Kidney_TACCO.py`, `lymph_tacco.py`,
`development_TACCO.py` and `regeneration_TACCO.py`. All make the same call:

```python
puck = make_float32(puck); ref = make_float32(ref)
tc.tl.annotate(puck, ref, <label>, result_key='ClusterName', counts_location='X'
               [, assume_valid_counts=True])
max_col = puck.obsm['ClusterName'].idxmax(axis=1)
```

| Original script | Benchmark | Why |
|---|---|---|
| Each script moved the counts into `X` itself. The lymph-node script did so only if a `counts` layer existed; the lymph source has only `layers['raw']`, so the published lymph run annotated the log-normalised `X`, and `assume_valid_counts=True` skips TACCO's check that the values are counts | raw counts from the standard inputs for every dataset | TACCO expects counts |
| Kidney: reference of the query's time point | the kidney reference pools the snRNA-seq of all six time points (126,578 nuclei), the same for every method | one shared kidney reference for all methods. With the matching time-point subset the rerun reproduces the published Hour4L labels 100%, so this is the only change with an effect on the kidney |
| type order of the h5ad categorical | reference types sorted | fixed column order in `probs.csv` and a fixed tie-break; no ties occurred in the runs checked |
| only `max_col` and `max_val` saved | `probs.csv` and the `native.csv` diagnostics saved as well | the weights are used for the open-set analysis |
| `tracemalloc` / `ru_maxrss` around `annotate` | removed | the runner measures wall time and peak memory of the whole job |
| no seed | seeded and recorded | TACCO is deterministic; no effect |
