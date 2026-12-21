# Benchmark runner

Every run of a method goes through `runner/run.py`, so all results share the same inputs, outputs and runtime
record. The runner:
- checks the input manifest (md5);
- refuses inputs that carry truth (a truth file or truth-derived field in the input tree, a label in the query) or
  that locate the labelled source datasets (a source path or label column in a manifest), and adapter code or job
  parameters that name the truth or a source dataset;
- refuses a job that needs more RAM than the machine can give;
- launches the method's adapter in the method's own environment, from a snapshot of the code, and keeps that code
  in the code store;
- measures wall time, peak RSS of the process tree, peak GPU memory, and the host's load and contention;
- validates the outputs, including that a GPU job used its GPU.

The contract is in [`SPEC.md`](SPEC.md), the input export in [`inputs/README.md`](inputs/README.md). The user guide
is in [`docs/`](../docs/index.md): [installation](../docs/installation.md), [datasets](../docs/datasets.md),
[running](../docs/running.md), [settings](../docs/settings.md) and one page per [method](../docs/methods/index.md).

## Install

The runner has its own small environment (Python 3.11 with psutil, PyYAML, anndata, h5py, pandas, numpy and
scipy). Methods run in their own environments ([installation guide](../docs/installation.md)).

```bash
conda env create -p /path/to/conda/envs/runner -f runner/env_runner.yml
# or: python3.11 -m venv runner_venv && runner_venv/bin/pip install -r runner/requirements.txt
PY=/path/to/conda/envs/runner/bin/python
```

`runner/site.yaml` holds the machine's paths and settings. Copy `site.example.yaml` to `site.yaml` and edit it,
or point `--site` or `$RUNNER_SITE` to your copy (the input exporter reads `datasets:` only from
`runner/site.yaml`). Nothing else is machine-specific. The file sets:
- `paths`: `inputs_root`, `reruns_root`, `reruns_smoke_root`, `truth_root` (evaluation side only; SPEC "Truth
  isolation") and `code_store_root`;
- `conda_exe`, `rscript`, environment roots, R libraries, datasets, code trees and checkpoints (`repos`) and GPUs;
- `default_job_mem_gb`: the RAM assumed for a method without `resources.mem_gb` (16);
- `numba_cache_dir`: the `NUMBA_CACHE_DIR` the runner gives every adapter (for example
  `/tmp/numba_cache_${user}`, where `${user}` is the current user). Null means one per run, in `_work/`;
- `timing`: `max_load` (null: physical cores minus threads), `require_pinned_cpus` and `idle_cpu_max_pct`
  (default 10), used for the clean-timing verdict.

If a method's environment lives somewhere else on a machine, set it in `method_overrides:` in `site.yaml`, not in
the method file. A machine that only runs jobs can leave out `truth_root` (the test suite then uses a test truth
root). `${user}` and nested `${...}` placeholders work in every path, `truth_root` included. The dataset paths
under `datasets:` (and in `runner/settings/_datasets.yaml`) are also what the runner forbids in adapter code and
job parameters (SPEC "Truth isolation"), so do not put code trees or checkpoints inside those folders.

## Run one job

```bash
cd /path/to/Benchmark_ST_cell_type_annotation          # the folder that holds runner/
$PY runner/run.py --method TACCO --setting kidney_Hour4L --seed 0 --dry-run   # show the command, params, run dir, timeout, RAM
$PY runner/run.py --method TACCO --setting kidney_Hour4L --seed 0             # run it
$PY runner/run.py --method TACCO --setting kidney_Hour4L --smoke              # smoke subset; seeds = method default_seeds
$PY runner/run.py --method Tangram --setting lymph_s4_s19 --seed 0,1,2 --gpu 1 --threads 16
$PY runner/run.py --method TACCO --setting kidney_Hour4L --variant default --param annotate_kwargs='{bisections: 4}' --force
$PY runner/run.py --method TACCO --setting kidney_Hour4L --seed 0 --exclusive --cpus 0-15 --threads 16   # a timing run
```

Options:
- `--seed` takes an integer or a comma list. With no seed, the method's `default_seeds` are used.
- `--variant` picks a named parameter set from the method file (default: `default`).
- `--param k=v` (repeatable) and `--params-json '{...}'` override single parameters. They win over everything
  else (precedence below).
- `--gpu k` uses GPU index k in nvidia-smi order. The runner sets `CUDA_DEVICE_ORDER=PCI_BUS_ID`. Methods with
  `gpu: false`, and GPU methods whose resolved params say `device: cpu`, always get `CUDA_VISIBLE_DEVICES=""`.
- `--threads n` sets `OMP/MKL/OPENBLAS/NUMEXPR/NUMBA/..._NUM_THREADS` and `MC_CORES`. `--cpus 0-15` also pins the
  job to those CPUs.
- `--timeout-h h` kills the whole process tree after h hours. The status is then `timeout`. Without it, the method
  file's limit applies (`timeout_h`, `resources.timeout_h`, per setting; SPEC "Resources").
- `--max-mem-gb G` sets the RAM budget (default: 90% of the host's RAM; `0` switches the check off). A job whose
  expected RAM is above it is refused with rc 2 (also in `--dry-run`); a finished job is skipped first, so it is
  never refused. The expected RAM is `resources.mem_gb` of the method file (per setting),
  `resources.smoke_mem_gb` for `--smoke`, else site `default_job_mem_gb`.
- `--exclusive` (timing mode) waits until the job's GPU is idle; `--exclusive-max-wait-h h` starts anyway after h
  hours. See SPEC "Timing protocol".
- `--force` reruns a job that already has a valid result. The old outputs are deleted when the new run starts;
  the old `run.log` is kept as `run.log.prev`.
- `--out-root X` / `--inputs-root Y` use other run and input roots (tests, scratch runs); smoke runs then go to
  `X/_smoke/`.
- `--verify size` checks only the file sizes of the inputs (default `full`: md5).
- `--keep-work` keeps `<run_dir>/_work/` (including the code snapshot) on success.

Parameter precedence (low to high): `default_params` < method-level `setting_overrides` < variant `params` <
variant-level `setting_overrides` < `smoke_params` < `--param` / `--params-json` / job-list `params`. A key a
variant sets is never replaced by a method-level setting override. `params.json` holds the final values, and
`job.json` `setting_overrides_applied` lists the matched patterns. Details: SPEC "Parameters and their
precedence".

Skip-if-done: a run dir with a valid `pred.csv` and `runtime.json` (status `ok`) is skipped. The runner warns
when the finished run used different params, a different adapter sha256, different input data md5s or, for runs
that have a code snapshot, different `common/` or `adapters/_lib/` code. Use `--force` in that case. Failed or
invalid runs are never skipped. Runs made with the original copy of the runner, whose files differ from the
public copy in comments only, get this warning because their sha256 differ.

## Run a job list

```bash
$PY runner/run.py --joblist jobs.tsv --gpus 0,1,2 --max-parallel 3 [--jobs-per-gpu 1] [--pin-cpus] [--max-mem-gb G] [--exclusive] [--smoke] [--dry-run]
```

`jobs.tsv` is tab-separated with a header. Only `method` and `setting` are required. Lines starting with `#` are
ignored.

```
method	setting	seed	variant	smoke	threads	params	timeout_h
TACCO	kidney_Hour4L	0
Tangram	lymph_s4_s19	0,1,2	default		16	num_epochs=500
_dummy_gpu	_synthetic	1			2	{"hold_s": 6}
```

- Empty seed: the method's `default_seeds` are used. `params` is `k=v;k=v` or a JSON object.
- Checks first, once, before anything starts:
  - every input dir is md5-verified and truth-checked; one bad manifest stops the whole list (rc 3), a
    truth-carrying or source-locating input rejects it (rc 4);
  - every job's resolved params and `env_vars` are checked, and the adapter-visible code is scanned, for truth
    access and source-dataset paths (rc 4);
  - a job whose expected RAM is above the budget refuses the whole list (rc 2);
  - GPU methods without GPUs (`--gpus none`, or no site `gpus`), or `--pin-cpus` blocks that do not fit on the
    host's CPUs, stop the list (rc 2).
- Scheduling: at most `--max-parallel` jobs run at once. A GPU method waits for a GPU with fewer than
  `--jobs-per-gpu` jobs, and, when the method file sets `resources.gpu_mem_gb`, with enough of the GPU's memory
  left for it (counting the `gpu_mem_gb` of this list's jobs on that GPU). CPU methods and `device: cpu` jobs do
  not use a GPU slot.
- Memory: a job starts only when this list's running jobs plus this job stay within the budget, and the host's
  available RAM (other users' jobs count), minus what this list's running jobs have not allocated yet, is at
  least the job's RAM. So jobs that have just started are counted before they allocate, and a burst of large jobs
  cannot start together. Otherwise it waits (a message every 10 min) and later jobs that fit may go first.
  - A method without `resources.mem_gb` is counted at site `default_job_mem_gb`, with a warning.
  - A smoke job is counted at `resources.smoke_mem_gb`, else `default_job_mem_gb`, never at the full-size
    `mem_gb`.
- CPU pinning: `--pin-cpus` gives each parallel slot its own block of CPUs (block size = the largest thread count
  of the list). It does not keep other users' threads off those CPUs.
- Timing runs: `--exclusive` runs one job at a time and waits for an idle GPU for each GPU job. Use it with
  `--pin-cpus` for every wall time that is reported (SPEC "Timing protocol").
- Isolation: each job runs as its own `run.py` child process, so each job's measurements count only its own
  processes.
- Logs go to `<reruns_root>/_joblists/<list>_<timestamp>/`:
  - `jobs.tsv`: a copy of the list;
  - `jobNNNN.out`: the runner messages per job;
  - `summary.tsv`: status, wall time, peak RSS, peak GPU memory and `timing_clean` per job (also written on
    Ctrl-C or when the list stops on an error; running jobs are then stopped).
- `--dry-run` lists each job with `gpu=yes/no` (after `device: cpu`) and the RAM it is counted at, then applies
  the same refusals as the real run: rc 2 with `DRY-RUN: REFUSED` (RAM) or `DRY-RUN: …` (no GPUs,
  `--pin-cpus`).

## Where outputs go

```
<reruns_root>/<setting>/<method>/<variant>/seed_<s>/   (smoke: <reruns_smoke_root>/...; with --out-root X: X/..., X/_smoke/...)
  pred.csv       cell_id,pred_label for every query cell (reference vocabulary or 'unassigned')
  probs.csv      cell_id + one column per reference type (if the method has scores)
  native.csv     method-native per-cell fields (optional)
  versions.json  interpreter + package versions (written by the adapter via io.py / io.R), plus a 'runner'
                 block: snapshot and adapter sha256, setting_overrides_applied (Python: also require_cuda, torch peaks)
  params.json    the resolved parameters passed to the adapter
  coord_perm.tsv the query coordinate permutation (spatial_mode: permuted only)
  job.json       everything needed to repeat the run: method, setting, variant, seed, smoke, params,
                 setting_overrides_applied, params_precedence, threads, gpu, gpu_required, cpus, timeout_h (+ source),
                 resources (mem_gb + source, gpu_mem_gb), exclusive, input dir + manifest md5 + per-file md5s,
                 adapter path + sha256 (of the snapshot copy that ran), method file sha256 + resolved content,
                 env (launcher, prefix, interpreter, R_LIBS_USER, conda-meta/history sha256, env export sha256s,
                 variables set/removed/ignored), adapter command line, runner argv, runner file sha256s,
                 runner_snapshot (code-store snapshot id, per-file sha256), host, user, created
  runtime.json   status, exit_code, start, end, wall_s, launcher_overhead_s, peak_rss_mib, peak_gpu_mib,
                 adapter_peak_gpu_alloc_mib, gpu_model, cpu_model, host, n_threads, gpu_required, host_load,
                 contention, timing (clean or not, and why), exclusive (+ wait), monitor_errors
                 (+ cross-checks, validation result, 1-s timeline)
  run.log        adapter stdout + stderr (run.log.prev = the previous attempt)
```

The code a run executed is in the code store (`paths.code_store_root`):
`$PY runner/code_store.py restore <job.json runner_snapshot.sha256> DIR` rebuilds it (SPEC "Code provenance").

Exit code and `status`:

| rc | status | meaning |
|---|---|---|
| 0 | `ok` (or skipped) | finished, outputs valid |
| 1 | `failed` | adapter exited ≠ 0 |
| 2 | | usage or config error, or `REFUSED`: the job's expected RAM is above the budget (`--max-mem-gb`, default 90% of RAM) |
| 3 | | `STOP`: input manifest mismatch |
| 4 | | `REJECTED`: truth in the query or in the input tree (truth file, truth-derived manifest field, link into the truth root), a manifest (input or linked `ref_manifest.json`) that locates a labelled source (source path, label column), adapter-visible code or job params/`env_vars` that name the truth or a source dataset, or input file missing |
| 5 | `invalid_output` | adapter exited 0 but a query cell is missing, a label is outside the vocabulary, probs columns are not reference types, or a GPU job never used its GPU (< 50 MiB) |
| 6 | `timeout` | killed after the time limit (`--timeout-h` or the method file's) |
| 130 | `interrupted` | Ctrl-C or SIGTERM; the process tree was killed |

On failure, `<run_dir>/_work/` is kept. `_work/` is the adapter's working directory, where stray files land; it
also holds the code snapshot. On success it is deleted and its listing is recorded in `runtime.json` (lean
outputs); the code store keeps the snapshot.

### What the numbers mean

- `wall_s` runs from the launch to the reaping of the launched process. It includes interpreter start-up,
  `conda run` (about 1 s), loading and preprocessing, so the reported times are full run times.
  `launcher_overhead_s` is the part before the adapter first loaded `io.py`/`io.R`.
- `peak_rss_mib` is the maximum, over 1-s samples, of the RSS summed over the whole process tree (adapter plus
  all children and workers).
  - The `conda run` launcher itself (about 55 MiB) is not counted. It is included in
    `peak_rss_incl_launcher_mib`.
  - The value is floored at `max_single_proc_rss_mib_kernel`, the kernel's exact peak of the largest single
    process, because 1-s sampling can miss the peak of very short runs.
  - Forked workers that share pages are counted once per process, since RSS is not PSS.
- `peak_gpu_mib` is the maximum, over samples, of `nvidia-smi --query-compute-apps` `used_memory` summed over the
  tree's PIDs.
  - It includes the CUDA context: about 300 MiB with torch 2.4 on an A6000, so a 2048 MiB tensor reads 2352 MiB.
  - `adapter_peak_gpu_alloc_mib` is torch's own peak allocation without the context (Python adapters that use
    torch).
  - `peak_gpu_device_used_mib` (the device total, all processes) and `gpu_uuids_used` are cross-checks.
- `timing` says whether the wall time is comparable with other runs: `clean` only with `--exclusive`, pinned CPUs
  that were idle (with their SMT siblings) just before launch, no other runner job on the host, no other process
  on the job's GPU (checked), and a host load within the physical cores; `failed` lists what was not met,
  `thresholds` the limits used. The raw data are in `host_load` and `contention` (SPEC "Timing protocol").

## Smoke test and tests

- `--smoke` runs on `<inputs_root>/<setting>/smoke/`: at most 2,000 reference and 500 query cells.
- Method files can shorten smoke runs through `smoke_params`, and set their RAM through `resources.smoke_mem_gb`.
- Run `--smoke` on a new machine before full runs of a method.

The runner's own test suite builds tiny synthetic inputs under `derived/inputs/_synthetic*`, with their truth
under `<truth_root>/_synthetic*`. It runs:
- the Python, R and GPU dummies, the code store and its restore, the timing and contention record;
- a job list on one or two GPUs, the skip path and the stale-result warning, `--exclusive`;
- a GPU job that stays on the CPU, and `device: cpu`;
- a corrupted manifest, a truth-carrying query, an input dir in the old truth layout, three truth-probe adapters;
- the source-dataset route: a probe adapter that looks for the source file in the manifest, an input manifest
  that still names its sources (layout 2), a linked `ref_manifest.json` with source paths, a hard-coded dataset
  path and file name in `adapters/_lib`, dataset and truth paths in job parameters, the exporter's layout-3 split,
  and the adapter's view of `job.json`;
- failure paths and timeouts, an R method in a conda R env, and io.R without jsonlite;
- the parameter precedence and the memory gate (including `smoke_mem_gb`, the dry-run refusal,
  skip-before-refusal, the code-store race, and the RAM gate under a burst);
- the job-list pre-checks (no GPUs, `--pin-cpus` capacity) and the clean-timing verdict (physical cores, a site
  `max_load`, the pinned-CPU idle check).

It writes only under `derived/inputs/_synthetic*/`, `<truth_root>/_synthetic*/` and `derived/runner_tests/`
(including its own code store), all relative to the folder that holds `runner/`.

```bash
export RUNNER_PY=/path/to/conda/envs/runner/bin/python   # without it the script uses python on the PATH
bash runner/tests/run_tests.sh --gpus 2    # a few minutes; --no-gpu skips the GPU sections
```

- The GPUs come from `--gpus`, else site.yaml `gpus` (the first two are used). R and conda paths come from
  site.yaml and the method files.
- 104 tests with one GPU, 105 with two (the 2-GPU job-list test), fewer with `--no-gpu`.
- A site without `paths.truth_root` (a machine that only runs jobs) gets a test truth root,
  `derived/runner_tests/truth`, so the suite runs there too.

## Add a method

1. Method file. Copy `methods/_TEMPLATE.yaml` to `methods/<Method>.yaml`. Every field is documented in the
   template.
   - Set `language`, `env` (conda prefix; use `${env_roots.<name>}` from site.yaml), `interpreter` and
     `launcher`.
   - For R, also set `r_libs_user`.
   - Set `adapter`, `gpu`, `stochastic` and `default_seeds`. Set `label_space: reference_free` for a method whose
     labels are clusters or topics.
   - Put all parameter defaults in `default_params`, never in the adapter. Put alternatives under `variants`,
     and per-setting values under `setting_overrides` (the runner resolves them).
   - Add `resources: {mem_gb: …}` with per-setting `setting_overrides` where the need grows (and
     `smoke_mem_gb`, `gpu_mem_gb`, `timeout_h` where useful). Without `mem_gb` the site default is assumed, with
     a warning.
   - Never put a per-user or per-machine path in `env_vars`. `NUMBA_CACHE_DIR` is set by the runner.
2. Adapter. Copy `adapters/_dummy.py` or `adapters/_dummy.R` to `adapters/<Method>.{py,R}`. The adapter must:
   - load `common/io.py` / `common/io.R` through `RUNNER_ROOT` (the run's code snapshot), as the dummies do;
   - read the CLI and params with `rio.parse_args()` / `runner_parse_args()`;
   - seed everything with `rio.set_seeds(seed)` / `runner_set_seed(seed)`, plus the method's own seed argument;
   - load with `load_inputs(input, shared_only=params["shared_only"])`:
     - Python returns `(ref, query, ref_types)`: raw-count AnnData objects, subset to `shared_genes.txt`;
     - R returns `ref_counts`/`query_counts` (dgCMatrix, genes × cells), `ref_obs`, `query_obs`, `ref_spatial`,
       `query_spatial` and `ref_types`;
     - reference-free methods use `load_inputs(input, query_only=True)`;
   - honour `spatial_mode` (SPEC "Method-file features");
   - on a GPU job, stop if CUDA is not visible (`rio.require_cuda()` or `yf_py_helpers.torch_setup`), never fall
     back to the CPU; honour `device: cpu` if the method can run on the CPU;
   - normalise inside the adapter, exactly as the method's documentation prescribes (inputs are raw integer
     counts);
   - finish with `write_outputs(out, pred, probs=..., native=..., versions={...})`. This validates coverage and
     vocabulary and writes `pred.csv` last.
   - Never read the truth, never name it, and never open a source dataset. The input dir holds no truth and names
     no source file. The runner scans every file under `adapters/` and `common/` for truth patterns
     (`query_truth`, `truth_path`, `TRUTH_FILE`, `['evaluation']`, a quoted `"truth"`, `label_map.json`, …) and
     for the configured source-dataset paths and file names (site `datasets:`), and checks the job's params and
     `env_vars` for them. While any file matches, it rejects every job (SPEC "Truth isolation"). A method whose
     original code reads the full source dataset (e.g. GraphST, Spatial-ID) must be ported to read only
     `load_inputs()`.
   - Never rename cell IDs. The reference label column is `cell_type`.
3. Test. `--dry-run`, then `--smoke`, then one full setting. Record the runtime and memory in `expected_runtime`
   and `resources`.
