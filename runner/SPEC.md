# Runner specification

One runner and one adapter per method. Every run goes through the runner, so every result has the same inputs,
outputs and runtime record.

Paths below are relative to the folder that holds `runner/`. `derived/...` shows the default layout; the actual
folders are the `paths:` keys of `site.yaml` (`inputs_root`, `truth_root`, `reruns_root`, `reruns_smoke_root`,
`code_store_root`). The user guide is in [`docs/`](../docs/index.md).

## Rules

1. Write only under the `site.yaml` paths (data and outputs) and `runner/` (code).
   - Method environments, R libraries, code trees and checkpoints are used read-only, by path.
2. The adapter never sees the ground truth.
   - `query.h5ad` has no label column.
   - The truth (`query_truth.csv`, the evaluation label map and every truth-derived count) lives outside the input
     tree, under `site.yaml` `paths.truth_root` (`derived/truth/`). Only the evaluation reads it, through
     `common/truth.py`. See "Truth isolation".
   - Nothing adapter-visible locates the labelled source datasets either: no source path, no source label column
     (their obs hold the truth of the query cells). The source records are on the truth side too.
3. Raw counts in `X` for both reference and query (integers, CSR). Normalisation, if any, happens inside the
   adapter, exactly as the method's documentation prescribes. Some original scripts passed normalised or
   log-transformed values where a method expects counts; the method pages in `docs/methods/` list those cases.
4. Every run is fully specified by its job record, and the code it executed is kept. The record holds: method,
   setting, variant, seed, parameters, env, input manifest md5s, and the sha256 of the adapter and of every other
   file it could execute. The files themselves go into the code store (see "Code provenance"). Nothing is
   hard-coded in adapters.
5. Seeds. The adapter sets every RNG it touches (python `random`, numpy, torch including CUDA, scvi
   `settings.seed`, R `set.seed`) from `--seed`. Deterministic methods still accept `--seed` and record it.
6. Lean outputs. Save only the standard outputs below, with no checkpoints and no embeddings unless the job asks
   for them, to save disk space.

## Directory layout

```
runner/
  SPEC.md                 this file
  README.md               how to run (user-facing)
  run.py                  CLI: run one job (or a list) with monitoring
  monitor.py              wall time, peak RSS of the process tree, peak GPU memory, host load and contention
  manifest.py             md5 manifests of inputs; verify before a run; truth-free check of an input tree
  code_store.py           content-addressed store of the code each run executed (show / restore / cat)
  common/io.py            python helpers for adapters: load_inputs(), write_outputs()
  common/io.R             the same for R adapters (reads the MTX export)
  common/truth.py         evaluation side only: where the truth lives (never copied into a run)
  methods/<method>.yaml   env / interpreter / adapter / default params / resources / stochastic flag
                          (methods/_TEMPLATE.yaml documents every field)
  settings/<family>.yaml  how the standard inputs of each setting are built (sources, sections, label keys)
  adapters/<method>.{py,R}, adapters/_lib/   adapters and their shared helpers
  inputs/export_inputs.py builds derived/inputs/<setting_id>/ and the truth tree from the settings files
  inputs/verify_inputs.py independent check of the inputs against the source files
  envs/<env>.*            env exports (conda env export, conda list --explicit, pip freeze); their sha256 goes into job.json
  data/                   third-party data files some adapters read (docs/third_party.md)
  tools/                  selection helpers for the reference-free methods (read finished runs only)
  tests/run_tests.sh      the runner's test suite (synthetic inputs)
  site.yaml               per-machine paths (dataset roots, env roots, R libs, code trees, truth and code-store
                          roots); the only file to edit on another server (template: site.example.yaml)
derived/inputs/<setting_id>/          adapter-visible; holds no truth
  ref.h5ad  query.h5ad  shared_genes.txt  manifest.json
  [val.h5ad]  labelled validation block (only settings with `validation_ref:`, e.g. lymph_s6v7_s19_nounk; see below)
  mtx/      ref_counts.mtx.gz ref_genes.tsv ref_cells.tsv ref_obs.csv query_counts.mtx.gz query_genes.tsv query_cells.tsv query_obs.csv   (for R adapters)
  smoke/    the same files for a small stratified subset (smoke tests)
derived/truth/<setting_id>/           evaluation side only (site.yaml paths.truth_root)
  query_truth.csv  [label_map.json]  truth_manifest.json   (including source_records: source paths and columns)
  smoke/    the same for the smoke subset
derived/truth/_shared/refs/<ref_id>/ref_sources.json   source paths and columns of a shared reference
derived/truth/_export_cache/source_md5.json            the exporter's source-md5 cache (it names the sources)
derived/reruns/<setting_id>/<method>/<variant>/seed_<s>/
  pred.csv  probs.csv  native.csv  versions.json  params.json  runtime.json  job.json  run.log
derived/code_store/                   site.yaml paths.code_store_root
  blobs/<sha256>  snapshots/<snapshot_id>.json
```

## Standard inputs (`derived/inputs/<setting_id>/`)

- `ref.h5ad`:
  - `X` = raw counts;
  - `obs['cell_type']` = the reference label actually used (atlas clusters for the snRNA settings, snRNA types for
    the kidney);
  - `obs['section']` where relevant;
  - `obsm['spatial']` if the reference is spatial;
  - `var_names` = harmonised gene symbols.
- `query.h5ad`:
  - `X` = raw counts;
  - `obs['section']`;
  - `obsm['spatial']`;
  - no truth column;
  - `obs_names` = globally unique cell IDs. They must never be renamed by `make.unique`-style suffixing: outputs
    of the original scripts that concatenated reference and query renamed duplicated query IDs, which broke the
    join with the truth.
- `query_truth.csv` is not in the input dir: `cell_id,truth`, in `<truth_root>/<setting_id>[/smoke]/`, same order
  as `query.h5ad`.
- `val.h5ad` (only for a setting with `validation_ref:` in its settings file): a labelled validation block, i.e.
  reference-side data, not query truth.
  - Cells of another labelled section, with the schema of `ref.h5ad`: `X` raw counts, `obs['cell_type']` (in the
    reference vocabulary; checked), `obs['orig_id']`, `obs['section']`, `obsm['spatial']`, the same `var_names` as
    `ref.h5ad`.
  - A symlink to `_shared/refs/<validation ref_id>/ref.h5ad` (the smoke level links the shared smoke subset).
    There is no MTX copy: the only consumers are Python adapters.
  - The exporter checks that its IDs are disjoint from the reference and the query, that none of its sections is
    a query section, that its types are reference types, and that its genes equal the reference genes. These
    checks are hard, and `manifest.json` `checks.validation_block` records them.
  - `manifest.json` `validation` = {file, role, ref_id, shared_dir, description, sections, n_cells, n_types,
    type_counts, build_key}, plus `n.val_cells`. Its source record (label and section columns) is on the truth side
    (`truth_manifest.json` `source_records.validation_source`), as for the reference.
  - Use: only for model selection and early stopping, when the method's variant asks for it (the foundation
    models' `*_valblock` variants: train on `ref.h5ad`, validate on `val.h5ad`, predict `query.h5ad`). It is not
    training data and never a query. `load_inputs()` does not read it: an adapter locates it with
    `resolve_input(input_dir, "val.h5ad")` and reads it with anndata. `ref.h5ad`, `query.h5ad` and the truth of
    such a setting are those of the setting without the block (`lymph_s6v7_s19_nounk` = `lymph_s6_s19_nounk` +
    `val.h5ad`), so any other method run on it gets the same inputs.
- `shared_genes.txt`: the intersection of ref and query genes. `load_inputs(shared_only=True)` subsets both to it.
  That is the default for reference-based methods; reference-free methods use all query genes.
- `manifest.json`:
  - md5 and size of every file;
  - n cells and n genes;
  - the source files by name, md5, size and role (no path);
  - the exporter's sha256 and data id;
  - creation time;
  - `layout.version: 3` (no evaluation data and no source locator in the input tree).
  - It carries no truth-derived field. The truth type counts, the reference-absent types, the harmonisation and
    label-map rules, the truth checks and the comparisons with the published outputs are in `truth_manifest.json`
    on the evaluation side.
  - It carries nothing that locates a labelled source dataset: the source paths, the source label and section
    columns (`ref.source`, `query.source`), `dataset_roots_from` and the settings-file path are in
    `truth_manifest.json` `source_records`. The shared references' `ref_manifest.json` follow the same rule (their
    records: `<truth_root>/_shared/refs/<ref_id>/ref_sources.json`).
  - Kidney settings share one pooled reference file; the manifest points to it rather than copying it.
- `smoke/`: at most 2,000 reference cells (stratified by type, at least 5 per type where possible) and at most 500
  query cells, from the same files.

## Settings (`setting_id`)

Each file `settings/<family>.yaml` defines the settings of one dataset family (merfish, snrna, pool, pool_cardsec,
lymph, kidney, axolotl). [`docs/settings.md`](../docs/settings.md) lists every setting with its reference, query,
cell counts and role in the paper, and [`inputs/README.md`](inputs/README.md) the evaluation facts per setting.

| Family | setting_id pattern | Reference | Query |
|---|---|---|---|
| MERFISH, within batch | `merfish_F4C_k17` | 17 batch-0503 sections except 0503_F4_C | 0503_F4_C |
| MERFISH, reference size | `merfish_series_k<k>` | the first k sections of one fixed order | 0503_F4_C |
| MERFISH, leave one mouse out | `merfish_lomo_<mouse>_<level>` | the batch-0503 sections of the other 4 mice (14-15) | the cervical or thoracic section of that mouse (10 queries) |
| MERFISH, independent batch | `merfish_b0415_<mouse>_<level>` | batch 0415 (17 sections, 5 other mice) | the same 10 queries |
| MERFISH, leave types out | `merfish_lto_F4_C_<type>` | the leave-one-mouse-out F4 reference minus one type | 0503_F4_C |
| snRNA-seq -> MERFISH | `snrna_F4C`, `snrna_lomo_<mouse>_<level>`, `snrna_ls_<mouse>_<level>` | Russ et al. atlas (`obj_integrated_sc_nucleus.h5ad`) | one batch-0503 section |
| snRNA-seq adult only | `snrnaadult_F4C` | the Sathyamurthy et al. nuclei of the atlas | 0503_F4_C |
| Cross-platform spinal cord | `pool_<ref side>_<query side>`, per query section `poolcs_<pair>__<section>` | MERFISH batch 0415 or Xenium side A, 143 genes, neurons | MERFISH batch 0503 or Xenium side B |
| Lymph node Open-ST | `lymph_s4_s19` (main), `lymph_s6_s19`, `lymph_*_nounk`, `lymph_s6v7_s19_nounk` | section 4 or 6 with `unknown`, or another section without it | section 19 (or a rotated section) |
| Kidney Xenium | `kidney_<tp><side>` (12) | pooled `snRNA_cleaned.h5ad`, all 6 time points | one Xenium section |
| Axolotl development | `dev_s54_s44`, `dev_s44_s54`, `dev_s57_s44` | one stage (`layers['counts']`) | another stage |
| Axolotl regeneration | `regen_<ref>_<query>`, `regen_lto_rep12_rep3_<type>` | two 5-DPI sections | the third |

The kidney reference pools the snRNA-seq data of all six time points for every method. Some original scripts used
a reference of the query's own time point instead.

## Adapter contract

```
<interpreter> <run_dir>/_work/runner_snapshot/adapters/<method>.<py|R> \
    --input <inputs_root>/<setting_id>[/smoke] --out <run_dir> --seed <int> \
    --params <run_dir>/params.json --threads <n>
```

- The adapter reads the inputs with `common/io.{py,R}` and runs the method as documented, with the parameters in
  `params.json`. All parameter defaults live in `methods/<method>.yaml`, never in code.
- It executes from the run's code snapshot, a copy of `runner/common/` and `runner/adapters/` (including `_lib/`,
  without `common/truth.py`) in `<run_dir>/_work/runner_snapshot/`. `RUNNER_ROOT` points there; adapters load
  `io.py`/`io.R` and `adapters/_lib/*` through it, so editing `runner/` during a run cannot change what runs.
- It writes:
  - `pred.csv`: `cell_id,pred_label` for every query cell, in the reference vocabulary. Use `unassigned` when the
    method returns nothing for a cell, and never drop cells.
  - `probs.csv` (if the method has per-type scores): `cell_id`, then one column per reference type. These are the
    native scores (probabilities, proportions, correlations) the label was derived from.
  - `native.csv` (optional): method-native per-cell fields needed later (e.g. RCTD `first_type`, `second_type`,
    `spot_class`, `singlet_score`; SingleR `labels`, `pruned.labels`, `delta.next`; Seurat
    `prediction.score.max`).
  - `versions.json`: the method and key dependency versions, plus the interpreter version. `write_outputs()` adds
    a `runner` block (snapshot and adapter sha256, `setting_overrides_applied`; Python also `require_cuda` and
    torch's peak CUDA allocation).
- Output-to-label rule: `pred.csv` holds what the published pipeline used (RCTD doublet-mode `first_type`, SingleR
  `labels`, Tangram `project_cell_annotations` argmax, GraphST `top_col`, the TACCO default, cell2location
  `q05_cell_abundance_w_sf` argmax), and `native.csv` keeps the alternatives, so a different rule (for example one
  that lets a method abstain) can be applied without rerunning.
- Exit code 0 only if `pred.csv` covers every query cell.

### What the runner gives the adapter

The environment is recorded in `job.json` `env.vars_set` (the full list is also in `methods/_TEMPLATE.yaml`,
`env_vars`):
- `CUDA_VISIBLE_DEVICES` (the assigned GPU, else empty), `CUDA_DEVICE_ORDER=PCI_BUS_ID`, the thread variables
  (`OMP/MKL/OPENBLAS/NUMEXPR/NUMBA/..._NUM_THREADS`, `MC_CORES`) = `--threads`, `PYTHONHASHSEED=<seed>`,
  `PYTHONNOUSERSITE=1`, `PYTHONUNBUFFERED=1`, `MPLBACKEND=Agg`;
- `RUNNER_ROOT` (the snapshot), `RUNNER_SEED`, `RUNNER_THREADS`, `RUNNER_RUN_DIR`, `RUNNER_INPUT`,
  `RUNNER_METHOD`, `RUNNER_LABEL_SPACE`;
- `RUNNER_REQUIRE_CUDA`: `1` for a GPU job (see "GPU use"), else `0`;
- `RUNNER_SETTING_OVERRIDES_APPLIED` (JSON list of the matched `setting_overrides` patterns),
  `RUNNER_SNAPSHOT_SHA256`, `RUNNER_ADAPTER_SHA256`: `write_outputs()` copies them into `versions.json`
  (`job.json` stays the authority);
- `RUNNER_ADAPTER_START_FILE`: `io.py` / `io.R` write the time of their first load there (the launcher overhead
  in `runtime.json`);
- `NUMBA_CACHE_DIR`: managed by the runner. It is site.yaml `numba_cache_dir` (for example
  `/tmp/numba_cache_${user}`, one directory per user), or `<run_dir>/_work/numba_cache` if that key is null. A
  method file's `env_vars` value is ignored and recorded in `job.json` `env.method_env_vars_ignored`;
- `R_PARALLEL_PORT`: a TCP port that is free at launch, chosen per job (from 11000 + pid mod 20000), so concurrent
  R jobs seeded alike do not collide in `parallel::makeCluster`; a method file can set its own. (The RCTD adapter
  also picks a free port itself, `adapters/_lib/adapter_utils.R` `set_parallel_port()`.)
- `RUNNER_COORD_PERM` for `spatial_mode: permuted` (below).
- Removed: `PYTHONPATH`, `PYTHONHOME`, `PYTHONSTARTUP`, `R_HOME`, `R_LIBS`, `R_LIBS_USER` (then set from the
  method file's `r_libs_user`), `R_PROFILE_USER`, and `RUNNER_SITE` (site.yaml knows where the truth is).

The run dir (the adapter's `--out`) holds `params.json` and a `job.json`. While the adapter runs, that
`job.json` does not name the site file: `runner.site_file` reads `(recorded after the adapter exits)`, and a
`--site` value in `runner.argv` reads `<site.yaml>`. The full record is written after the adapter has exited, so
the adapter cannot find `site.yaml` (and through it the truth root) from its own run record.

### Method-file features the adapter must honour

- `spatial_mode` (a parameter in `default_params`, used to test whether a method uses the coordinates): `real`
  (default); `none` (the adapter drops or ignores the coordinates, method-specific); `permuted`. For `permuted`
  the runner writes `<run_dir>/coord_perm.tsv` (`cell_id`, `coords_from`) with
  `numpy.random.default_rng(seed).permutation(n_query)`, using the job's (model) seed, over the whole query
  (every query of the spatial analysis is a single section). `io.py` and `io.R` give query cell i the
  coordinates of cell `coords_from[i]`, in every `obsm` key containing `spatial` and in the coordinate obs
  columns. Only the query is permuted; expression and IDs are untouched; Python and R apply the identical
  permutation. A non-real mode is part of the run dir, `<variant>+spatial_<mode>`, except when the variant name
  already contains `spatial`.
  - The query cell order itself is spatially autocorrelated: the fraction of consecutive cells with the same
    true label is 0.17 against 0.06 at random for MERFISH F4_C, and 0.25 against 0.09 for regeneration. `none`
    and `permuted` therefore leave that locality in the cell order. No current method uses the order.
- `label_space: reference_free` (BANKSY, STdeconvolve): the labels are clusters or topics. The runner exports
  `RUNNER_LABEL_SPACE` and skips the reference-vocabulary checks on `pred.csv` and `probs.csv`. Such adapters load
  only the query with `load_inputs(input, query_only=True)`: Python returns `(None, query, None)`, R returns the
  query fields with the reference fields `NULL`. The reference is never read.
- `device: cpu` in the resolved params of a `gpu: true` method (e.g. Tangram on the kidney, through
  `setting_overrides`) makes the job a CPU job (see "GPU use").
- `setting_overrides` and `resources`: see "Parameters" and "Resources".

## Runner (`run.py`)

```
python runner/run.py --method TACCO --setting kidney_Hour4L --seed 0 [--variant default] [--smoke] [--gpu 0] [--threads 16] [--dry-run]
python runner/run.py --joblist jobs.tsv --gpus 0,1,2 --max-parallel 3
python runner/run.py --joblist timing.tsv --gpus 0,1 --exclusive --pin-cpus      # comparable wall times
```

1. Resolve the site paths (`site.yaml`), `methods/<m>.yaml` (params, resources) and the input dir. Then, before
   any run dir is created:
   - check that the resolved params and the method's `env_vars` name no source dataset and not the truth root:
     reject (rc 4);
   - scan every file of the code snapshot for truth access and for the source-dataset paths and file names:
     reject (rc 4) on a hit;
   - verify the input manifest (md5): stop on a mismatch (rc 3), so inputs copied from another machine are caught
     if any file differs. Files the manifest does not list are reported as a warning;
   - check that the input tree carries no evaluation data, no manifest locates a labelled source, and the query
     carries no label: reject (rc 4);
   - skip a finished job (step 7). A finished job is skipped even if it is above the RAM budget;
   - refuse a job whose expected RAM is above the budget (rc 2; see "Resources").
2. Create the run dir. Write `params.json`, `coord_perm.tsv` (permuted runs only) and `job.json` (everything
   needed to repeat the run; without the site file until the adapter has exited). Copy `common/` and `adapters/`
   into `_work/runner_snapshot/`, scan the copy again, put it into the code store, and record the sha256 of the
   copy that executes.
3. Launch the adapter from the snapshot, as a subprocess in the method's env:
   - `conda run -p <env> --no-capture-output …` for Python;
   - `Rscript` with the `R_LIBS_USER` from the method file for R.
   - Set `CUDA_VISIBLE_DEVICES`, `OMP_NUM_THREADS` and friends to `--threads`, and the variables in "What the
     runner gives the adapter".
   - With `--exclusive`, a GPU job first waits for its GPU to be idle. A job with a CPU list first measures, for
     1 s, how busy those CPUs and their SMT siblings are (see "Timing protocol").
4. Monitor while it runs, polling every 1 s:
   - wall time;
   - peak RSS summed over the process tree (psutil);
   - peak GPU memory of the process tree (`nvidia-smi --query-compute-apps`);
   - the host's load average, other runner jobs on the host (every 5 s) and other processes on the job's GPU.
   - The wall time is the full run time, including loading and preprocessing, the same stages for every method.
5. Write `runtime.json`:
   - `wall_s`, `peak_rss_mib`, `peak_gpu_mib`, `gpu_model`, `cpu_model`, `host`, `n_threads`;
   - `start`, `end`, `exit_code`;
   - `launcher_overhead_s`, `host_load`, `contention`, `timing` (see "Timing protocol"), `gpu_required`,
     `adapter_peak_gpu_alloc_mib`, `monitor_errors`.
6. Validate the outputs: `pred.csv` has every query cell; `probs.csv` columns ⊆ the reference types (not for
   `reference_free`); a GPU job used its GPU. Write `run.log`, containing stdout and stderr.
7. Skip jobs whose run dir already has a valid `pred.csv` and `runtime.json` (status `ok`), unless `--force` is
   given. The runner warns when the finished run differs from the current job in its params, its adapter sha256,
   its input data md5s, or (for runs that have a snapshot) the code fingerprint over the adapter,
   `adapters/_lib/*` and `common/*`.

### Parameters and their precedence

From low to high (`run.py` `resolve_params`; `job.json` `params_precedence`):

`default_params` < method-level `setting_overrides` (inside `default_params`) < variant `params` < variant-level
`setting_overrides` (`variants.<v>.params.setting_overrides` or `variants.<v>.setting_overrides`) <
`smoke_params` (with its own `setting_overrides`; `--smoke` only) < job/CLI (`--param`, `--params-json`, the
job-list `params` column).

- A variant is an explicit choice, so a key it sets is never replaced by a method-level setting override. A
  setting-specific value inside a variant goes into a variant-level override.
- `setting_overrides` = `{fnmatch pattern on setting_id: {key: value}}`. Matches apply in file order, later
  matches win, and a value replaces the whole value (no deep merge). The other levels deep-merge dicts.
- The runner resolves everything. `params.json` holds the final values and no table. `job.json`
  `setting_overrides_applied` lists the matched patterns: `<pattern>` (method level), `<variant>:<pattern>`
  (variant level), `smoke:<pattern>`. The adapter gets the same list as `RUNNER_SETTING_OVERRIDES_APPLIED`, and
  `write_outputs()` records it in `versions.json`.

### Resources: memory, GPU memory, time

In the method file (`resources:`; all keys optional, see `_TEMPLATE.yaml`):

| key | meaning |
|---|---|
| `mem_gb` | expected peak RAM (GB) of one full-size job |
| `smoke_mem_gb` | the same for a `--smoke` job. Default: site `default_job_mem_gb`. The full-size `mem_gb` never gates a smoke job |
| `gpu_mem_gb` | expected GPU memory (GB). With `--jobs-per-gpu > 1`, the jobs of a list that share a GPU stay within its size (the list's own jobs only; other users' GPU memory is not counted). Ignored for smoke jobs |
| `timeout_h` | time limit when neither the job/CLI nor the method's top-level `timeout_h` sets one |
| `setting_overrides` | `{pattern: {mem_gb, smoke_mem_gb, gpu_mem_gb, timeout_h}}`, fnmatch on setting_id; the last match wins |

- Without `mem_gb` the job is assumed to need site `default_job_mem_gb` (16 GB in the template), and a job list
  prints a warning naming the method. No job is ever scheduled as if it needed nothing.
- Budget: `--max-mem-gb`, else 90% of the host's total RAM. `--max-mem-gb 0` disables the checks below.
  - A job whose expected RAM is above the budget is refused before anything starts: rc 2, `REFUSED: …`, with the
    advice to run it on a larger machine. This holds for a single job and for a job list (the whole list is
    refused). A `--dry-run` shows the same refusal with rc 2 (a job list: `DRY-RUN: REFUSED` after listing the
    jobs). A finished job is skipped before this check, so it is never refused.
  - A job list starts a job only if (a) the expected RAM of this list's running jobs plus the job's stays within
    the budget, and (b) the host's available RAM (`psutil.virtual_memory().available`, so other users' jobs
    count), minus what this list's running jobs are still expected to allocate (their expected RAM minus the RSS
    of their process trees now), is at least the job's expected RAM. (b) is re-evaluated before every launch, so
    jobs that have just started and not yet allocated their memory are counted. Otherwise the job waits, with a
    message every 10 min and no time limit; later jobs that fit may start first.
- Time limit: job/CLI `--timeout-h` > a matching `resources.setting_overrides.<pattern>.timeout_h` > the method's
  top-level `timeout_h` > `resources.timeout_h`. `job.json` `timeout_source` says which one applied. At the limit
  the whole process tree is killed: status `timeout`, rc 6. Smoke jobs get the same limit.

### GPU use

- A job is a GPU job (`gpu_required` in `job.json` and `runtime.json`) when the method has `gpu: true` and its
  resolved params do not say `device: cpu`.
- A GPU job gets one GPU (`--gpu`, else site `default_gpu`; in a job list, a free GPU from `--gpus`) and
  `RUNNER_REQUIRE_CUDA=1`. The Python adapters stop when CUDA is not visible instead of running on the CPU
  (`yf_py_helpers.torch_setup`, or `rio.require_cuda()`).
- After an exit code 0, a GPU job whose process tree never held 50 MiB or more on its GPU (`peak_gpu_mib < 50`)
  gets status `invalid_output` (rc 5, "never used the GPU"). If nvidia-smi was unavailable, a warning is recorded
  in `validation.warnings` instead.
- A CPU method (`gpu: false`) and a `device: cpu` job get `CUDA_VISIBLE_DEVICES=""`, `RUNNER_REQUIRE_CUDA=0`, no
  GPU slot, and are never flagged.
- To run a GPU method on the CPU, set `device: cpu` (where the adapter supports it). `--gpu none` alone hides the
  GPUs but keeps `RUNNER_REQUIRE_CUDA=1`, so an adapter that checks CUDA (all Python GPU adapters) stops.

### Truth isolation

- Where the truth is. The exporter writes `<paths.truth_root>/<setting_id>[/smoke]/`:
  - `query_truth.csv` (`cell_id,truth`, query order);
  - `label_map.json` (snRNA settings);
  - `truth_manifest.json`: md5s, the md5 of the `query.h5ad` the truth belongs to, the `evaluation` block and the
    truth checks.

  The truth side also holds the source records: `truth_manifest.json` `source_records` (the source files with
  their paths, `ref_source` and `query_source` with the label and section columns, `dataset_roots_from`, the
  settings file), `<truth_root>/_shared/refs/<ref_id>/ref_sources.json` for each shared reference, and the
  exporter's source-md5 cache `<truth_root>/_export_cache/source_md5.json`.

  `<truth_root>/_summary.tsv` has the per-setting truth facts. Evaluation code finds all of it with
  `common/truth.py`: `truth_path(setting_id, smoke=False)`, `truth_manifest(...)`, `label_map_path(...)`,
  `truth_dir(...)`, `truth_root()`. The truth root is read from site.yaml (or `$RUNNER_SITE`).
- What the runner rejects (rc 4, `REJECTED`, before any run dir is created):
  - An input dir (or its `smoke/`) that holds any of the following (`manifest.truth_free_problems`); the message
    says to re-export:
    - a file whose name contains `truth` or `label_map`;
    - a symlink or manifest pointer into the truth root;
    - a manifest with a truth-derived field (`evaluation`, `truth_type_counts`, `query_truth_type_counts`,
      `query_truth_types`, `n_truth_types`, `reference_absent`, `truth_types_not_in_ref_vocabulary`,
      `columns_predicting_truth`, `truth_complete`, `truth_source`, `reported_outputs`);
    - a manifest that locates a labelled source dataset (`manifest.source_locator_problems`): a `sources[*]`
      entry with a `path`, a `label_col`, `section_col` or `dataset_roots_from` key anywhere, a
      `settings_file.path`, or a string that contains a configured dataset path. This applies to the input
      manifests and to the `ref_manifest.json` of every shared reference that a symlink or manifest pointer of the
      input dir leads to. An input tree written by an earlier exporter version that still names its sources
      (layout 2) is therefore rejected; re-exporting migrates it.
  - A query (h5ad `obs`/`obsm`; for R methods also `mtx/query_obs.csv`) with a label-like column name, or with a
    column whose values are mostly reference types.
  - Adapter-visible code that names the truth or its location. Every file of the snapshot (`adapters/*`,
    `adapters/_lib/*`, `common/*` except `truth.py`) is scanned for `query_truth`,
    `truth_path|root|dir|manifest|type_counts`, `TRUTH_FILE`, `derived/truth`, `['evaluation']`,
    `("evaluation"`, `$evaluation`, a quoted `"truth"` path component and `label_map.json`, and for the literal
    strings of `run.dataset_literals(site)`: every configured source-dataset path (site `datasets:` and
    `runner/settings/_datasets.yaml`, except paths that contain the runner itself), the file names of those that
    are files (e.g. `MERFISH_spinal_cord_resolved_0718.h5ad`), and the truth root. The scan covers all adapters,
    so one hit rejects every job, whatever its method. The message names the file and line.
  - Job parameters (the resolved params, recursively) and the method's `env_vars` values that contain one of
    those literals. Code trees and checkpoints (`repos:`) must therefore not sit inside a dataset folder.
- What the adapter is not given:
  - the input tree has no truth, and no manifest in it (or in a linked shared reference) names a source file or a
    source label column;
  - `common/truth.py` is not in the snapshot;
  - `RUNNER_SITE` is removed from the adapter's environment, and the snapshot holds no `site.yaml`;
  - the run dir's `job.json` does not name the site file while the adapter runs;
  - `io.py` has no truth file name.
- Limits. This stops accidental and careless access. It is not a sandbox. The adapter runs as the same user and
  knows its input path, so code that assembles a path from pieces (e.g. `RUNNER_INPUT/../../runner/site.yaml`,
  or the parent runner's command line in `/proc`) could still reach site.yaml, the truth tree or a source
  dataset; the scan only catches the literal forms, so adapter code needs a review for that.
  `<inputs_root>/_logs/` holds only the exporter's own log (no source path) and `<inputs_root>/_summary.tsv` no
  truth-derived column.

### Machines that only run jobs

A machine that only runs jobs needs no `paths.truth_root`. The runner then still rejects truth-named files,
truth-derived manifest fields and source locators, but cannot check links into a truth root; its code scan uses
the dataset paths of that site (usually none) and never the truth root. `runner/tests/run_tests.sh` gives such a
site a test truth root (`derived/runner_tests/truth`), so the suite runs there too. Copy the setting folders and
`_shared/refs/` of an inputs root to such a machine (see `inputs/README.md`); results come back as run dirs and
can be placed under the reruns root unchanged.

### Code provenance (code store)

The runner code was not under version control while the benchmark ran, and `_work/` (with the snapshot) is
deleted on success. So every run also stores the code it executed in the content-addressed store
`paths.code_store_root` (`derived/code_store/`; default `<inputs_root>/../code_store`):
- `blobs/<sha256>`: each file content once, read-only;
- `snapshots/<snapshot_id>.json`: `{relpath: sha256}` of one snapshot. `snapshot_id` = sha256 of that canonical
  JSON.

What goes in, per run:
- the snapshot files (`common/*` except `truth.py`; `adapters/*` including `_lib/`);
- the runner's own files (`run.py`, `monitor.py`, `manifest.py`, `code_store.py`, `common/io.py`, `common/io.R`);
- the method file.

Where it is recorded:
- `job.json` `adapter.sha256` is the sha256 of the snapshot copy that executed (`sha256_source`);
- `job.json` `runner_snapshot` has {`sha256`, `store`, `listing`, `files_sha256`}; `runner.files_sha256`,
  `method_file.sha256`;
- `job.json` `env.exports_sha256` has the sha256 of the env's export files in `runner/envs/<env name>.*` (present
  for `c2l`, `DestVI`, `env_ST`, `GraphST` and `spatialid`);
- `versions.json` `runner` repeats `snapshot_sha256` and `adapter_sha256`. The runner compares
  `runner.snapshot_sha256`, and the `adapter_file_sha256` that the Python helper adapters report, with
  `job.json`; a mismatch is a warning in `runtime.json` `validation.warnings`.

`python runner/code_store.py restore <snapshot_id> DIR` rebuilds the exact code of a run; `show <snapshot_id>`
lists it; `cat <sha256>` prints one file. A new code version costs about 400 KB. Keep the store as long as the
runs.

The public copy of the runner differs from the copy that made the paper's runs only in comments and
documentation, so its file sha256 differ from those recorded in the paper's job records.

### Timing protocol

Wall times reported in the paper come only from runs made this way:

```
python runner/run.py --joblist timing.tsv --gpus 0,1 --exclusive --pin-cpus [--exclusive-max-wait-h 2]
```

- `--exclusive`: one job at a time (`--max-parallel` is ignored; one job per GPU). Each GPU job waits until its
  GPU has no compute process of any user and at most 500 MiB in use. With `--exclusive-max-wait-h h` it starts
  anyway after h hours, and the `timing` verdict then records the co-tenants. A single job accepts `--exclusive`
  too; pin it with `--cpus`. `--exclusive` does not wait for CPU jobs of other runners; `no_other_runner_jobs`
  records them.
- `--pin-cpus`: each parallel slot gets its own block of CPUs: slot k gets CPUs k·B to k·B + threads − 1, where B
  is the largest thread count of the list (so blocks never overlap with mixed thread counts). The list is refused
  (rc 2) before any job starts if the slots do not fit on the host's CPUs. Pinning does not isolate the CPUs:
  other users' threads still run on them and on their SMT siblings (hence `pinned_cpus_idle`).
- `runtime.json` `timing`: `clean` is true when no criterion failed; `failed` lists the failed ones. The
  `criteria`:
  - `exclusive_mode`: the run was made with `--exclusive`;
  - `cpus_pinned`: the job had a CPU list (`null` = not required, if site `timing.require_pinned_cpus: false`);
  - `no_other_runner_jobs`: no other `run.py --method …` process (any user) was seen during the run (checked every
    5 s);
  - `no_gpu_cotenants`: no other process was on the job's GPU during the run (GPU jobs only, else `null`). A GPU
    job whose co-tenancy could not be checked (nvidia-smi unavailable) fails it;
  - `background_load_ok`: the 1-min load average at launch ≤ `max_load`, and never above the number of physical
    cores during the run. `max_load` is site `timing.max_load`; if that is null, it is the physical cores −
    threads, at least 1 (on a host with 32 cores and 64 SMT threads, 16 for a 16-thread job). An SMT thread is not
    a core: at load averages of 26 to 38 on such a host, identical jobs differed 1.3 to 2.0 times in wall time;
  - `pinned_cpus_idle`: for a job with a CPU list, the job's CPUs and their SMT siblings
    (`/sys/devices/system/cpu/cpuN/topology/thread_siblings_list`) were on average at most
    `timing.idle_cpu_max_pct` busy (default 10%) in the second before launch (`psutil.cpu_percent`). `null`
    without a CPU list or with `idle_cpu_max_pct: null`. The measurement is in `timing.pinned_cpus_before_launch`
    (CPUs, mean and max busy %).
- `timing.thresholds` records the limits used: `max_background_load1` (and its source), `max_load1_during_run`,
  `n_cpus_physical`, `n_cpus_logical`, `idle_cpu_max_pct`.
- Raw data:
  - `host_load`: load1 at start, min, max and mean; load5; `n_cpus_logical`, `n_cpus_physical`;
  - `contention`: other runner jobs (max, mean, fraction of checks, the jobs seen) and GPU co-tenants (processes
    max, MiB max, fraction of samples, the processes seen).
- `launcher_overhead_s`: the time from the launch until the adapter first loads `io.py`/`io.R`. It covers
  `conda run` (about 0.9 s), interpreter start-up and the imports before that. `wall_s` still includes it;
  subtract it to compare methods' own times.
- The job-list `summary.tsv` has a `timing_clean` column.

## Inputs and run dirs from earlier versions

- Input trees written by earlier versions of the exporter kept the truth inside the input dir (layout 1) or named
  their source datasets in the manifests (layout 2). The runner rejects both (rc 4). `export_inputs.py --setting
  <id>` (or `--all`) migrates them to layout 3 without touching any data file.
- A run dir whose `job.json` was written by another version of the runner (or a run made with a different copy
  of the adapter files) is still skipped as done; the runner warns that it differs in `params`, `adapter_sha256`
  or `code_sha256`. Use `--force` if that matters. Skip-if-done compares the data files' md5s, not the manifest
  md5, so a migration does not make finished runs look stale.
- `run.py` and `common/truth.py` resolve `${user}` (and nested `${...}` placeholders) in site.yaml the same way.
- A `NUMBA_CACHE_DIR` in a method file's `env_vars` is ignored (the runner sets it).
