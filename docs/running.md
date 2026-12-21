# Running the benchmark

Every run of a method goes through `runner/run.py`. One run is one method on one setting with one parameter
variant and one seed. The runner checks the inputs, starts the method's adapter in the method's own environment,
monitors time and memory, checks the outputs, and writes a record that is enough to repeat the run.

Before the first run, install the environments and write `runner/site.yaml` ([Installation](installation.md)),
then export the inputs of the settings you need ([Datasets](datasets.md)).

## Quick start

```bash
PY=/path/to/conda/envs/runner/bin/python
cd /path/to/Benchmark_ST_cell_type_annotation        # the folder that holds runner/

# show what would run: command, parameters, run folder, time limit, expected RAM
$PY runner/run.py --method TACCO --setting kidney_Hour4L --seed 0 --dry-run

# run it
$PY runner/run.py --method TACCO --setting kidney_Hour4L --seed 0

# a smoke run on the small subset of the same setting (method's default seeds)
$PY runner/run.py --method TACCO --setting kidney_Hour4L --smoke

# a GPU method, three seeds, 16 threads
$PY runner/run.py --method Tangram --setting lymph_s4_s19 --seed 0,1,2 --gpu 0 --threads 16
```

`--method` takes the `name:` of a file in `runner/methods/` (`SpatialID` for Spatial-ID, `scANVI` for scANVI).
`--setting` takes a setting id from `runner/settings/*.yaml` ([Settings](settings.md)). The method pages in
[methods/](methods/index.md) give the variants and example commands of each method.

## Command-line options

Single job:

| Option | Meaning |
|---|---|
| `--method M` | method name (file `runner/methods/M.yaml`) |
| `--setting S` | setting id; the inputs are read from `<paths.inputs_root>/S/` |
| `--seed` | an integer or a comma list; each seed is one run. Without it, the method's `default_seeds` are used |
| `--variant V` | a named parameter set from the method file (default: `default`) |
| `--gpu` | GPU index in nvidia-smi order, a comma list, or `none`. Without it a GPU job uses site `default_gpu` |
| `--cpus 0-15` | pin the job to these CPUs (also `0,2,4` or mixed) |
| `--param KEY=VALUE` | override one parameter; the value is parsed as YAML; repeatable |
| `--params-json '{...}'` | override parameters with a JSON object |

Job list:

| Option | Meaning |
|---|---|
| `--joblist FILE` | run the jobs of a tab-separated file (below); cannot be combined with `--method`/`--setting` |
| `--gpus 0,1,2` | the GPUs the list may use (default: site `gpus`; `none` for no GPU) |
| `--max-parallel N` | at most N jobs at once (default 1) |
| `--jobs-per-gpu N` | at most N jobs on one GPU at once (default 1) |
| `--max-mem-gb G` | RAM budget in GB (default 90% of the host's RAM; `0` switches the RAM checks off). Also applies to a single job |
| `--pin-cpus` | give each parallel slot its own block of CPUs |

Timing runs:

| Option | Meaning |
|---|---|
| `--exclusive` | timing mode: one job at a time; each GPU job waits until its GPU has no other process |
| `--exclusive-max-wait-h H` | with `--exclusive`: start anyway after waiting H hours |

Common:

| Option | Meaning |
|---|---|
| `--smoke` | use `<setting>/smoke/` (at most 2,000 reference and 500 query cells); outputs go to `paths.reruns_smoke_root` |
| `--threads N` | thread count for `OMP`, `MKL`, `OPENBLAS`, `NUMEXPR`, `NUMBA` and similar variables, and `MC_CORES` |
| `--dry-run` | resolve and check everything, print what would run, start nothing |
| `--force` | rerun even if the run folder holds a valid result |
| `--timeout-h H` | kill the whole process tree after H hours (status `timeout`) |
| `--site FILE` | site file (default `$RUNNER_SITE`, else `runner/site.yaml`) |
| `--out-root X` | write run folders under X instead of `paths.reruns_root`; smoke runs then go to `X/_smoke/` |
| `--inputs-root Y` | read inputs from Y instead of `paths.inputs_root` |
| `--verify full\|size` | check the input manifest by md5 (`full`, default) or by file size only |
| `--poll S` | sampling interval of the monitor in seconds (default site `poll_interval_s`) |
| `--keep-work` | keep `<run_dir>/_work/` (with the code snapshot) after a successful run |

A hidden option, `--verified-by-parent`, is used by job lists for their child processes.

## Seeds and variants

The adapter seeds every random number generator it touches (Python `random`, numpy, torch including CUDA, scvi
`settings.seed`, R `set.seed`) from `--seed`, plus the method's own seed argument. Deterministic methods also
accept `--seed` and record it. In the paper the stochastic methods ran with ten seeds per query section, given
explicitly in the job lists; `default_seeds` in a method file only applies when a job gives no seed. Each method
page lists the seeds of the paper.

A variant is a named set of parameters in the method file, for example `head_tuning` or `kstab`. Variants with a
non-default `spatial_mode` (`none` or `permuted`, used to test whether a method uses the coordinates) get their
own run folder, `<variant>+spatial_<mode>`, unless the variant name already contains `spatial`.

## Parameter precedence

From low to high:

`default_params` < method-level `setting_overrides` < variant `params` < variant-level `setting_overrides` <
`smoke_params` (with `--smoke` only) < `--param`, `--params-json` and the job-list `params` column.

- `setting_overrides` maps an fnmatch pattern on the setting id to `{key: value}`. Matches apply in file order,
  a later match wins, and a value replaces the whole old value. The other levels merge dictionaries key by key.
- A key that a variant sets is never replaced by a method-level setting override, because a variant is an
  explicit choice. A setting-specific value inside a variant goes into the variant's own `setting_overrides`.
- `params.json` in the run folder holds the final values. `job.json` `setting_overrides_applied` lists the
  matched patterns (`<pattern>`, `<variant>:<pattern>`, `smoke:<pattern>`) and `params_precedence` the order.

## Job lists

```bash
$PY runner/run.py --joblist jobs.tsv --gpus 0,1 --max-parallel 3 [--jobs-per-gpu 1] [--pin-cpus] [--dry-run]
```

`jobs.tsv` is tab-separated with a header line. Only `method` and `setting` are required; lines that start with
`#` are ignored.

```
method	setting	seed	variant	smoke	threads	params	timeout_h
TACCO	kidney_Hour4L	0
Tangram	lymph_s4_s19	0,1,2	default		16	num_epochs=500
SpaGCN	dev_s54_s44	3	kstab			resolution=0.6	4
```

An empty `seed` means the method's `default_seeds`. `params` is `k=v;k=v` or a JSON object. `smoke` is true for
`1`, `true`, `yes`, `y` or `smoke`.

Before anything starts, the runner checks the whole list once:

- every input folder is md5-verified and checked for truth; one bad manifest stops the list (exit code 3), an
  input that carries truth or locates a source dataset rejects it (exit code 4);
- every job's resolved parameters and `env_vars`, and the adapter code, are checked for truth access and dataset
  paths (exit code 4);
- a job whose expected RAM is above the budget refuses the whole list (exit code 2);
- GPU methods without GPUs, or `--pin-cpus` blocks that do not fit on the host's CPUs, stop the list (exit code 2).

Scheduling: at most `--max-parallel` jobs run at once. A GPU job waits for a GPU with fewer than `--jobs-per-gpu`
jobs and, when the method file sets `resources.gpu_mem_gb`, with enough of that GPU's memory left (counting only
this list's jobs). CPU methods and `device: cpu` jobs take no GPU slot. Each job runs as its own `run.py` child
process, so its measurements count only its own processes.

The list writes its logs to `<reruns_root>/_joblists/<list>_<timestamp>/`: a copy of the list, `jobNNNN.out`
with the runner messages of each job, and `summary.tsv` (status, exit code, wall time, peak RSS, peak GPU memory,
`timing_clean`, start, end, run folder per job). `summary.tsv` is also written on Ctrl-C or when the list stops on
an error; running jobs are then stopped. With `--dry-run` the list prints each job with `gpu=yes/no` and the RAM
it is counted at, then applies the same refusals.

## Memory and time limits

The expected RAM of a job is `resources.mem_gb` of the method file (per setting through
`resources.setting_overrides`), `resources.smoke_mem_gb` for a smoke job, else site `default_job_mem_gb` (with a
warning). The budget is `--max-mem-gb`, else 90% of the host's RAM.

- A job whose expected RAM is above the budget is refused before anything starts (exit code 2, `REFUSED`), also
  in `--dry-run`. A finished job is skipped before this check, so it is never refused.
- A job list starts a job only when its running jobs plus the new job stay within the budget, and when the
  host's available RAM (other users' processes count), minus what this list's running jobs have not allocated
  yet, is at least the new job's RAM. Otherwise the job waits, with a message every 10 minutes, and later jobs
  that fit may go first. So a burst of large jobs cannot start together.

The time limit is, from first to last: `--timeout-h` or the job-list `timeout_h`, a matching
`resources.setting_overrides.<pattern>.timeout_h`, the method's top-level `timeout_h`, `resources.timeout_h`.
`job.json` `timeout_source` says which one applied. At the limit the whole process tree is killed (status
`timeout`, exit code 6).

## GPU use

A job is a GPU job when the method has `gpu: true` and its resolved parameters do not say `device: cpu`. It gets
one GPU, `CUDA_DEVICE_ORDER=PCI_BUS_ID` and `RUNNER_REQUIRE_CUDA=1`; the Python adapters then stop when CUDA is
not visible instead of falling back to the CPU. A GPU job that exits 0 but never held 50 MiB on its GPU gets
status `invalid_output`. CPU methods and `device: cpu` jobs get `CUDA_VISIBLE_DEVICES=""`. To run a GPU method on
the CPU, set `device: cpu` where the adapter supports it (`--param device=cpu`); `--gpu none` alone hides the
GPUs, and the adapter then stops.

## Outputs of a run

```
<reruns_root>/<setting>/<method>/<variant>/seed_<s>/
  pred.csv  probs.csv  native.csv  versions.json  params.json  job.json  runtime.json  run.log  [coord_perm.tsv]
```

| File | Content |
|---|---|
| `pred.csv` | `cell_id,pred_label` for every query cell. `pred_label` is a reference type, or `unassigned` when the method returns nothing for a cell. For BANKSY, SpaGCN and STdeconvolve it is a cluster or topic ID |
| `probs.csv` | `cell_id`, then one column per reference type: the method's own scores (probabilities, proportions, correlations, mapping weights) that the label was taken from. Only for methods that have such scores; for the reference-free methods the columns are clusters or topics and the vocabulary check is skipped |
| `native.csv` | optional method-specific fields per cell, for example RCTD `first_type`, `second_type`, `spot_class`, `singlet_score`, SingleR `labels`, `pruned.labels`, `delta.next`, or the per-resolution cluster columns of BANKSY and SpaGCN. The method pages list them |
| `versions.json` | interpreter and package versions reported by the adapter, plus a `runner` block: code snapshot and adapter sha256, `setting_overrides_applied`, and for Python GPU adapters the CUDA check and torch's peak allocation |
| `params.json` | the resolved parameters the adapter received |
| `job.json` | everything needed to repeat the run: method, setting, variant, seed, smoke, parameters and their precedence, threads, GPU, CPUs, time limit and its source, resources, input folder with manifest md5 and per-file md5s, adapter path and sha256, method file sha256 and resolved content, environment (prefix, interpreter, `R_LIBS_USER`, conda history and export sha256s, variables set or removed), the adapter command line, the runner's argv and file sha256s, the code snapshot id, host, user and time |
| `runtime.json` | `status`, `exit_code`, `start`, `end`, `wall_s`, `launcher_overhead_s`, `peak_rss_mib`, `peak_gpu_mib`, `adapter_peak_gpu_alloc_mib`, GPU and CPU model, host, threads, `gpu_required`, `host_load`, `contention`, `timing`, `exclusive`, `monitor_errors`, `validation`, the listing of the work folder and a 1-second timeline of RSS and GPU memory |
| `run.log` | the adapter's stdout and stderr (`run.log.prev` holds the previous attempt after `--force`) |
| `coord_perm.tsv` | only for `spatial_mode: permuted`: `cell_id,coords_from`, the permutation of the query coordinates |

The measures in `runtime.json`:

- `wall_s` runs from the launch to the end of the launched process. It includes interpreter start-up, `conda run`
  (about 1 s), loading and preprocessing. `launcher_overhead_s` is the part before the adapter first loaded
  `io.py` or `io.R`; subtract it to compare the methods' own times.
- `peak_rss_mib` is the largest RSS summed over the whole process tree (adapter, children and workers) in the
  1-second samples. The `conda run` launcher (about 55 MiB) is not counted; `peak_rss_incl_launcher_mib` includes
  it. The value is never below `max_single_proc_rss_mib_kernel`, the kernel's exact peak of the largest single
  process, which catches short peaks the sampling misses. Forked workers that share pages are counted once per
  process, since RSS is not PSS.
- `peak_gpu_mib` is the largest GPU memory of the tree's processes reported by `nvidia-smi --query-compute-apps`.
  It includes the CUDA context (about 300 MiB with torch 2.4 on an A6000, so a 2,048 MiB tensor reads 2,352 MiB).
  `adapter_peak_gpu_alloc_mib` is torch's own peak allocation without the context; `peak_gpu_device_used_mib` and
  `gpu_uuids_used` are cross-checks.
- `timing` says whether the wall time is comparable with other runs (see [Timing runs](#timing-runs)).

Exit codes and status:

| Exit code | `status` | Meaning |
|---|---|---|
| 0 | `ok` (or skipped) | finished, outputs valid |
| 1 | `failed` | the adapter exited with a non-zero code |
| 2 | | usage or configuration error, or `REFUSED`: the job's expected RAM is above the budget |
| 3 | | `STOP`: the input manifest does not match the files |
| 4 | | `REJECTED`: truth in the input folder or query, a manifest that locates a source dataset, adapter code or job parameters that name the truth or a source dataset, or a missing input file |
| 5 | `invalid_output` | the adapter exited 0, but a query cell is missing, a label is outside the reference vocabulary, a `probs.csv` column is not a reference type, or a GPU job never used its GPU |
| 6 | `timeout` | killed at the time limit |
| 130 | `interrupted` | Ctrl-C or SIGTERM; the process tree was killed |

`_work/` is the adapter's working directory, where stray files land; it also holds the code snapshot. It is kept
when a run fails and deleted after a successful run (unless `--keep-work`), with its listing recorded in
`runtime.json`.

## Skip-if-done and --force

A run folder with a valid `pred.csv` and a `runtime.json` with status `ok` is skipped. The runner warns when the
finished run used different parameters, a different adapter sha256, different input md5s or, for runs that have
a code snapshot, different `common/` or `adapters/_lib/` code. Use `--force` to rerun in that case. `--force`
deletes the old outputs when the new run starts and keeps the old log as `run.log.prev`. Failed and invalid runs
are never skipped.

## Timing runs

Wall times that are compared across methods come only from runs made in timing mode:

```bash
$PY runner/run.py --joblist timing.tsv --gpus 0,1 --exclusive --pin-cpus [--exclusive-max-wait-h 2]
$PY runner/run.py --method TACCO --setting kidney_Hour4L --seed 0 --exclusive --cpus 0-15 --threads 16
```

- `--exclusive` runs one job at a time (`--max-parallel` is ignored). Each GPU job waits until its GPU has no
  compute process of any user and at most 500 MiB in use. With `--exclusive-max-wait-h` it starts anyway after
  that many hours, and the verdict records the other processes. It does not wait for CPU jobs of other runners.
- `--pin-cpus` gives parallel slot k the CPUs k·B to k·B + threads − 1, where B is the largest thread count of the
  list, so blocks never overlap. Pinning does not keep other users' threads off those CPUs.
- `runtime.json` `timing.clean` is true when no criterion failed, and `timing.failed` lists the ones that did:
  - `exclusive_mode`: the run used `--exclusive`;
  - `cpus_pinned`: the job had a CPU list (not required when site `timing.require_pinned_cpus` is false);
  - `no_other_runner_jobs`: no other `run.py --method` process of any user ran during the job (checked every 5 s);
  - `no_gpu_cotenants`: no other process was on the job's GPU (GPU jobs only; fails if this could not be checked);
  - `background_load_ok`: the 1-minute load average at launch was at most `max_load`, and never above the number
    of physical cores during the run. `max_load` is site `timing.max_load`, or physical cores minus the job's
    threads (at least 1). An SMT thread is not a full core: at load averages of 26 to 38 on a 32-core machine,
    identical jobs differed 1.3 to 2.0 times in wall time;
  - `pinned_cpus_idle`: the job's CPUs and their SMT siblings were on average at most `timing.idle_cpu_max_pct`
    busy (default 10%) in the second before launch.
- `timing.thresholds` records the limits used; `host_load` and `contention` hold the raw data. The job-list
  `summary.tsv` has a `timing_clean` column.

## Code provenance

`_work/` is deleted after a successful run, so the runner also stores the code each run executed in a
content-addressed store (`paths.code_store_root`): each file content once under `blobs/<sha256>`, and one
`snapshots/<snapshot_id>.json` per set of files. It stores the adapter snapshot (`adapters/`, `adapters/_lib/`,
`common/` without `truth.py`), the runner's own files and the method file. `job.json` `runner_snapshot.sha256` is
the snapshot id.

```bash
$PY runner/code_store.py show <snapshot_id>
$PY runner/code_store.py restore <snapshot_id> /path/to/dir     # the exact code a run executed
$PY runner/code_store.py cat <sha256>
```

Each run records the sha256 of the runner and adapter code it used. The public copy of the runner differs from
the copy that made the paper's runs in comments, documentation and the wording of messages and help text; the
code logic is the same. Those hashes therefore differ. A run made with
the public copy in a folder that already holds a run of the paper is still skipped as done, with a warning about
the adapter sha256 and code fingerprint.

## Helper tools for the reference-free methods

`runner/tools/` holds two scripts that read only finished run folders, never the truth:

- `select_resolution.py` chooses the clustering resolution of BANKSY and SpaGCN without labels: from the runs of
  seeds 2024, 1 and 2 over a resolution grid, it takes the lowest resolution whose mean pairwise ARI between the
  seeds is within 0.02 of the best (grid points where any seed has a single cluster are excluded).
- `select_k_pooled.py` chooses one number of topics per setting for STdeconvolve: the K with the lowest mean
  perplexity over seeds 0 to 9. It writes a job list that reruns, at that K, every seed whose own choice differed.

Both write their own sha256 into their outputs. The copies that made the paper's selections had sha256
`ca9d5f01a944be1d74effcb35a54b7df72e752f55772d2caa1ff2a6f08d82731` (`select_resolution.py`) and
`5ecd137b5b0791979b0f9f912d62904b49f3ef275bd7e1ba0a3476dca1ddd6e0` (`select_k_pooled.py`). The public copies
differ in comments and in the wording of help, messages and output headers, and `select_k_pooled.py` needs
`--out` and `--list` where the original copy had built-in paths. The job rows they write are the same, but
their sha256 differs and `select_k_pooled.py --check` reports a difference against outputs made with the
original copy. Run either script with `--help` for its options.

`runner/tools/pool/` holds the scripts that built the two cross-platform source files (`merfish_pool_pair`,
`pool_xenium_pair`) and `runner/settings/pool_cardsec.yaml`. They read the datasets and their labels, not run
folders; [runner/tools/pool/README.md](../runner/tools/pool/README.md) lists the steps and their inputs.

## Test suite

```bash
export RUNNER_PY=/path/to/conda/envs/runner/bin/python
bash runner/tests/run_tests.sh --gpus 0,1     # or --no-gpu to skip the GPU sections
```

Set `RUNNER_PY` to the Python of the runner environment; without it the script uses `python` on the `PATH`. The GPUs come from `--gpus`, else site `gpus` (the first two are used). The suite builds tiny
synthetic inputs and runs:

- the Python, R and GPU dummy methods, the code store and its restore, the timing and contention record;
- a job list on one or two GPUs, the skip path and the stale-result warning, `--exclusive`;
- a GPU job that stays on the CPU, and `device: cpu`;
- a corrupted manifest, a query that carries truth, an input folder with the truth inside, and probe adapters that
  try to reach the truth or a source dataset (through a manifest, a linked reference manifest, a hard-coded path,
  job parameters, or the adapter's view of `job.json`);
- failure paths and time limits, an R method in a conda R environment, and `io.R` without `jsonlite`;
- parameter precedence and the RAM checks (including `smoke_mem_gb`, the dry-run refusal, skip before refusal and a
  burst of jobs);
- the job-list pre-checks and the clean-timing verdict.

It prints PASS or FAIL per check (104 checks with one GPU, 105 with two) and exits non-zero if any check failed.
It writes only under `derived/inputs/_synthetic*/`, `<truth_root>/_synthetic*/` and `derived/runner_tests/` of the
folder that holds `runner/`. A site without `paths.truth_root` gets a test truth root there. It takes a few
minutes.

The runner contract in full (adapter interface, environment variables, input checks) is in
[`runner/SPEC.md`](../runner/SPEC.md); how to add a method is in [`runner/README.md`](../runner/README.md).
