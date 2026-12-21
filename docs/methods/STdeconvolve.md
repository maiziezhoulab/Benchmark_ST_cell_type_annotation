# STdeconvolve

STdeconvolve (Miller et al. 2022, Nature Communications; https://github.com/JEFworks-Lab/STdeconvolve) fits a
latent Dirichlet allocation (LDA) topic model to the query's counts. Each topic plays the role of a cell type
and each location is a mixture of topics. The benchmark uses STdeconvolve 1.3.2. It is reference-free (topics,
not reference types; the reference is never read) and does not use the spatial coordinates (Table 1 of the
paper: spatial information no; the coordinates are only used for plotting).

## How the benchmark runs it

- Adapter [`runner/adapters/stdeconvolve.R`](../../runner/adapters/stdeconvolve.R) (with
  `adapters/_lib/reffree_utils.R`), method file
  [`runner/methods/STdeconvolve.yaml`](../../runner/methods/STdeconvolve.yaml).
- Environment: no export in `runner/envs/`. A conda env with R 4.4.3 (`${env_roots.rebuilt_envs}/STdeconvolve`),
  rebuilt with the versions of the published runs: STdeconvolve 1.3.2 from GitHub
  JEFworks-Lab/STdeconvolve@13b1953 (branch `package`; Bioconductor's last release is 1.8.0), topicmodels
  0.2-17, slam, clue and scatterpie from conda-forge, and peakRAM 1.0.2 from CRAN.
- Inputs: the query only, raw counts of all query genes (`load_inputs(query_only = TRUE)`).
- Outputs: `probs.csv` = the topic proportions theta (`getBetaTheta(perc.filt = 0.05, betaScale = 1000)`),
  columns `topic_<k>`; `native.csv` = `in_corpus` (whether the cell passed the filters), `n_tied_max` and
  `K_chosen`. `versions.json` records the perplexity of every K.
- Label: `pred.csv` is the argmax topic `topic_<k>` (ties to the first), as in the published evaluation.
  Cells removed by STdeconvolve's filters (`cleanCounts`, or no counts left on the corpus genes) get
  `unassigned`. Topics are not reference types; the runner skips the vocabulary checks and the evaluation uses
  clustering and structure-aware metrics.

### Parameters

| Parameter | Default | Meaning |
|---|---|---|
| `round_counts` | true | `round(counts)` as in the MERFISH script; no effect on integer counts |
| `min_lib_size` | 10 | `cleanCounts(min.lib.size)`; 0 for `kidney_*` and `lymph_*` (per-setting override, as in `Kidney_STdeconvolve.r` and `HumanLymph_STdeconvolve.r`) |
| `min_reads`, `min_detected` | 0, 0 | `cleanCounts` filters |
| `remove_above`, `remove_below`, `n_top_od` | 1.0, 0.05, 500 | `restrictCorpus`: drop genes in more than 100% or fewer than 5% of locations, keep the 500 most overdispersed |
| `perc_rare_thresh` | 0 | `fitLDA(perc.rare.thresh)` |
| `perc_filt`, `beta_scale` | 0.05, 1000 | `getBetaTheta`: topics below 5% in a location are set to 0 |
| `k_select`, `ks`, `opt` | perplexity, 2-9, min | the number of topics K is the one with the lowest perplexity over K = 2...9, as in the published runs |
| `n_topics` | null | a fixed K, passed by the job when `k_select: fixed` |
| `lda_ncores` | 1 | `fitLDA(ncores)`. More cores fit the K values in parallel and give the same models, but the wall time is then not comparable with the published one |
| `spatial_mode` | real | recorded only; STdeconvolve uses no coordinates |

### Variants

| Variant | What changes | Role |
|---|---|---|
| `default` | K by lowest perplexity per run | main (for seeds whose own K equals the setting's K*) |
| `kpool` | fixed K = K*, the K with the lowest mean perplexity over seeds 0-9 of the setting, passed by the job (`--param n_topics=<K*>`) | main (for seeds whose own K differs from K*) |
| `oracle` | fixed K = the true number of query types, passed by the job | not used |
| `no_spatial`, `permuted_spatial` | bookkeeping only; identical to `default` by construction | not used |

Different seeds of one setting can end at different K. The revision therefore pools the perplexities of seeds
0-9 and uses one K* per setting: a seed whose own K equals K* keeps its `default` run, every other seed gets a
`kpool` run at K*. [`runner/tools/select_k_pooled.py`](../../runner/tools/select_k_pooled.py) computes K* from
the runs' `versions.json` and writes that job list; no true label is read.

### Seeds

Stochastic: the VEM initialisation of the LDA fit is seeded with `fitLDA(seed = --seed)`. Seed 0 is fitLDA's
default, so seed 0 reproduces the published runs. topicmodels turns the seed into an odd number internally,
so seeds 2k and 2k+1 give identical fits: the ten seeds 0-9 used in the paper give five distinct results.

### Resources

CPU only, `threads: 4` (one LDA core by default). Measured: merfish_F4C_k17 102 s and 0.3 GiB;
regen_rep12_rep3 11.5 min and 3.6 GiB; kidney_Hour4L 13 min and 1.2 GiB; lymph_s6_s19 16 min and 15.6 GiB.

## Run it

From the repository root, with a site file made from `runner/site.example.yaml`:

```bash
python runner/run.py --site runner/site.yaml --method STdeconvolve --setting merfish_F4C_k17 --seed 0 --dry-run
python runner/run.py --site runner/site.yaml --method STdeconvolve --setting merfish_F4C_k17 --seed 0,1,2
python runner/run.py --site runner/site.yaml --method STdeconvolve --setting merfish_F4C_k17 --variant kpool --param n_topics=9 --seed 3
```

`n_topics=9` in the last line is an example; use the setting's K* from the pooled selection.

## Relation to the original scripts

The adapter copies the calls of [`STdeconvolve/mouse_spinal_STdeconvolve.r`](../../STdeconvolve/mouse_spinal_STdeconvolve.r):
`round(counts)`, `cleanCounts(min.lib.size, min.reads = 0, min.detected = 0)`,
`restrictCorpus(removeAbove = 1.0, removeBelow = 0.05, nTopOD = 500)`, removal of empty genes and locations,
`fitLDA(t(as.matrix(corpus)), Ks = 2:9, perc.rare.thresh = 0)`, `optimalModel(opt = "min")` and
`getBetaTheta(perc.filt = 0.05, betaScale = 1000)`. `regeneration_STdeconvolve.r`, `development_STdeconvolve.r`,
`Kidney_STdeconvolve.r` and `HumanLymph_STdeconvolve.r` make the same calls; only `min.lib.size` differs.

| Original script | Benchmark | Why |
|---|---|---|
| `readH5AD`, `as.Seurat`, subset to the query section | the standard query input (the same count layer as before); the reference is not loaded | one set of inputs for all methods |
| Regeneration (`regeneration_STdeconvolve.r`): `make.unique` on cell and gene names | IDs never renamed | every query cell is scored |
| `fitLDA` default seed 0 | `fitLDA(seed = --seed)` | seed 0 reproduces the published runs; other seeds are replicates |
| K fixed to the perplexity rule in the script | K selection is a parameter (perplexity, or a fixed K from the job) | allows the pooled K* and keeps the truth out of the adapter |
| filtered cells missing from the output | filtered cells written as `unassigned` | every query cell appears in `pred.csv` |
| `peakRAM`, `system.time`, `tryCatch` | removed | the runner measures time and memory; errors fail the run |
