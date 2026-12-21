#!/usr/bin/env bash
# Test suite of the runner on small synthetic inputs (dummy Python, R and GPU methods; no real data needed).
# Usage: bash runner/tests/run_tests.sh [--no-gpu] [--gpus a,b]
# Set RUNNER_PY to the Python of the runner env (runner/env_runner.yml) if the default below does not exist.
# GPUs: --gpus, else site.yaml `gpus` (the first two are used; one GPU is enough for most GPU tests; with
# none, or --no-gpu, the GPU sections are skipped). R and conda paths come from site.yaml / the method files.
# Writes only under derived/inputs/_synthetic*/, <truth_root>/_synthetic*/ and derived/runner_tests/ of the
# folder that holds runner/ (incl. a test code store and runner copies that hold the truth-probe adapters).
# Prints PASS/FAIL per check and exits non-zero if any check failed.
set -u
NB="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
PY="${RUNNER_PY:-/maiziezhou_lab2/yunfei/conda_envs/runner/bin/python}"
NO_GPU=0; GPUS_ARG=""
while [[ $# -gt 0 ]]; do case "$1" in
  --no-gpu) NO_GPU=1; shift;;
  --gpus) GPUS_ARG="$2"; shift 2;;
  *) echo "unknown argument $1"; exit 2;;
esac; done
cd "$NB" || exit 2
TR="$NB/derived/runner_tests"
OUT="$TR/reruns"
SMOKE_OUT="$TR/reruns/_smoke"   # --out-root X puts smoke runs in X/_smoke
T="$TR/tmp"
rm -rf "$TR"; mkdir -p "$T"
SITE0="${RUNNER_SITE:-$NB/runner/site.yaml}"
TSITE="$T/site_test.yaml"
# test site = the site file + a test code store (the real store is not filled with test copies); a run-only site
# without paths.truth_root (a machine that only runs jobs) gets a test truth root
"$PY" - "$SITE0" "$TSITE" "$TR/code_store" "$TR/truth" <<'EOF' || { echo "cannot derive the test site"; exit 2; }
import sys, yaml
s = yaml.safe_load(open(sys.argv[1]))
s.setdefault("paths", {})["code_store_root"] = sys.argv[3]
if not s["paths"].get("truth_root"):
    s["paths"]["truth_root"] = sys.argv[4]
yaml.safe_dump(s, open(sys.argv[2], "w"), sort_keys=False)
EOF
export RUNNER_SITE="$TSITE"
RUN="$PY $NB/runner/run.py --site $TSITE"
sitev() { # python expression over the loaded site `s` (and run module `run`) -> printed value
  "$PY" -c "import sys; sys.path.insert(0,'$NB/runner'); import run; s=run.load_site('$TSITE'); print($1)"; }
TRUTH_ROOT=$(sitev "s['paths']['truth_root']")
R_LIBS_R45=$(sitev "run.load_method('_dummy_R', s)['r_libs_user'] or ''")
RSCRIPT=$(sitev "run.load_method('_dummy_R', s)['interpreter']")
# env root of the conda envs used by the original benchmark scripts (site env_roots.producer_envs); section 10
# uses its r-gis env (R 4.4) if it exists
YULING_ENVS=$(sitev "s['env_roots'].get('producer_envs', '')")
GPU_LIST="$GPUS_ARG"; [[ -z "$GPU_LIST" ]] && GPU_LIST=$(sitev "','.join(map(str, s.get('gpus') or []))")
command -v nvidia-smi >/dev/null 2>&1 || GPU_LIST=""
[[ $NO_GPU == 1 ]] && GPU_LIST=""
IFS=',' read -r -a GPUS <<< "$GPU_LIST"
G0="${GPUS[0]:-}"; G1="${GPUS[1]:-}"
echo "site $SITE0 | truth root $TRUTH_ROOT | GPUs for the tests: ${GPU_LIST:-none}"
PASS=0; FAIL=0
ok()   { echo "PASS  $1"; PASS=$((PASS+1)); }
bad()  { echo "FAIL  $1"; FAIL=$((FAIL+1)); }
expect_rc() { # name expected actual
  if [[ "$2" == "$3" ]]; then ok "$1 (rc=$3)"; else bad "$1 (expected rc=$2, got $3)"; fi; }
rt() { # run_dir key -> value from runtime.json
  "$PY" -c "import json,sys; v=json.load(open(sys.argv[1]+'/runtime.json')); [v:=v[k] for k in sys.argv[2].split('.')]; print(v)" "$1" "$2"; }
pycheck() { # name python-program
  if "$PY" -c "$2"; then ok "$1"; else bad "$1"; fi; }
derive_site() { # out_file python-statements-on-dict-s
  "$PY" - "$TSITE" "$1" "$2" <<'EOF'
import sys, yaml
s = yaml.safe_load(open(sys.argv[1])); exec(sys.argv[3]); yaml.safe_dump(s, open(sys.argv[2], "w"), sort_keys=False)
EOF
}

echo "== 0. synthetic inputs; the truth lives outside the input tree"
"$PY" runner/tests/make_synthetic.py || { echo "make_synthetic failed"; exit 2; }
"$PY" runner/manifest.py verify derived/inputs/_synthetic >/dev/null; expect_rc "manifest.py verify (good)" 0 $?
"$PY" runner/manifest.py verify derived/inputs/_synthetic/smoke >/dev/null; expect_rc "manifest.py verify (smoke)" 0 $?
pycheck "no truth file / truth-derived field in any _synthetic input dir; truth_path() finds the truth" "
import sys, importlib.util; sys.path.insert(0, 'runner'); import manifest as mf
s = importlib.util.spec_from_file_location('t', 'runner/common/truth.py'); T = importlib.util.module_from_spec(s); s.loader.exec_module(T)
for d in ('_synthetic', '_synthetic/smoke', '_synthetic_corrupt', '_synthetic_truthleak'):
    p = mf.truth_free_problems('derived/inputs/' + d, T.truth_root()); assert not p, (d, p)
for smoke, n in ((False, 100), (True, 30)):
    p = T.truth_path('_synthetic', smoke=smoke); assert str(p).startswith(str(T.truth_root())) and len(open(p).read().splitlines()) == n + 1
"

echo "== 1. python dummy (process-tree RSS incl. a child process)"
$RUN --method _dummy --setting _synthetic --dry-run --out-root "$OUT" >/dev/null; expect_rc "dry-run" 0 $?
[[ ! -e "$OUT/_synthetic/_dummy" ]] && ok "dry-run wrote nothing" || bad "dry-run wrote a run dir"
D="$OUT/_synthetic/_dummy/default/seed_0"
$RUN --method _dummy --setting _synthetic --seed 0 --out-root "$OUT"; expect_rc "python dummy" 0 $?
[[ "$(rt "$D" status)" == ok ]] && ok "status ok" || bad "status $(rt "$D" status)"
for f in pred.csv probs.csv versions.json runtime.json job.json params.json run.log; do
  [[ -s "$D/$f" ]] || bad "missing $f"; done
pycheck "peak_rss_mib ~ adapter + child self-reported RSS (within 10%)" "
import json,re
r=json.load(open('$D/runtime.json')); log=open('$D/run.log').read()
a=float(re.search(r'adapter_mib=([\d.]+)',log).group(1)); c=float(re.search(r'child_mib=([\d.]+)',log).group(1))
print(f'      peak_rss_mib={r[\"peak_rss_mib\"]} self-reported adapter={a} + child={c} = {a+c:.1f}; '
      f'incl. conda-run launcher={r[\"peak_rss_incl_launcher_mib\"]}; kernel max single proc={r[\"max_single_proc_rss_mib_kernel\"]}; wall={r[\"wall_s\"]}s')
assert abs(r['peak_rss_mib']-(a+c))/(a+c) < 0.10
assert r['peak_rss_mib'] > r['max_single_proc_rss_mib_kernel']   # the child was counted
"
pycheck "job.json holds adapter sha256, env, manifest md5s, seed, params, command" "
import json; j=json.load(open('$D/job.json'))
assert len(j['adapter']['sha256'])==64 and j['env']['prefix'] and j['input']['manifest_md5'] and j['input']['files']
assert j['seed']==0 and j['params']['alloc_mib']==512 and j['command'][:2]==[j['env']['conda_exe'],'run']
assert j['input']['truth_free'] is True and not any('truth' in k for k in j['input']['files'])
"
pycheck "code store: snapshot stored, job.json and versions.json agree on the adapter/snapshot sha" "
import json, os; j=json.load(open('$D/job.json')); v=json.load(open('$D/versions.json'))
sn=j['runner_snapshot']; st=sn['store']
assert j['adapter']['sha256']==sn['files_sha256']['adapters/_dummy.py']==v['runner']['adapter_sha256']
assert v['runner']['snapshot_sha256']==sn['sha256'] and os.path.isfile(sn['listing'])
assert all(os.path.isfile(os.path.join(st,'blobs',h)) for h in list(sn['files_sha256'].values())+list(j['runner']['files_sha256'].values()))
assert 'common/truth.py' not in sn['files_sha256'] and not os.path.exists(sn['dir'])   # _work deleted, store kept
assert 'RUNNER_SITE' not in j['env']['vars_set'] and j['env']['vars_set']['RUNNER_REQUIRE_CUDA']=='0'
"
SNAP=$("$PY" -c "import json; print(json.load(open('$D/job.json'))['runner_snapshot']['sha256'])")
"$PY" runner/code_store.py --store "$TR/code_store" restore "$SNAP" "$T/restored" >/dev/null; expect_rc "code_store.py restore" 0 $?
cmp -s "$T/restored/adapters/_dummy.py" runner/adapters/_dummy.py && cmp -s "$T/restored/common/io.py" runner/common/io.py \
  && ok "restored snapshot == executed code" || bad "restored snapshot differs"
pycheck "runtime.json records host load, other runner jobs, GPU co-tenants, launcher overhead, timing verdict" "
import json; r=json.load(open('$D/runtime.json'))
hl, co, t = r['host_load'], r['contention'], r['timing']
print(f'      load1 start/max {hl[\"load1_start\"]}/{hl[\"load1_max\"]}, other runner jobs max {co[\"other_runner_jobs_max\"]}, launcher overhead {r[\"launcher_overhead_s\"]} s, timing clean={t[\"clean\"]} failed={t[\"failed\"]}')
assert hl['load1_max'] is not None and co['other_runner_jobs_max'] is not None and co['gpu_cotenant_checked'] is False
assert 0 < r['launcher_overhead_s'] < r['wall_s'] and t['criteria']['exclusive_mode'] is False and t['clean'] is False
"

echo "== 2. R dummy (io.R on the MTX export)"
DR="$OUT/_synthetic/_dummy_R/default/seed_0"
$RUN --method _dummy_R --setting _synthetic --seed 0 --out-root "$OUT"; expect_rc "R dummy" 0 $?
cmp -s "$DR/pred.csv" "$D/pred.csv" && ok "R pred.csv == python pred.csv" || bad "R pred.csv differs from python"
cmp -s "$DR/probs.csv" "$D/probs.csv" && ok "R probs.csv == python probs.csv" || bad "R probs.csv differs from python"
pycheck "R: unique R_PARALLEL_PORT exported; versions.json runner block (snapshot/adapter sha, overrides)" "
import json; j=json.load(open('$DR/job.json')); v=json.load(open('$DR/versions.json'))
p=int(j['env']['vars_set']['R_PARALLEL_PORT']); assert 11000 <= p < 31000
assert v['runner']['adapter_sha256']==j['adapter']['sha256'] and v['runner']['snapshot_sha256']==j['runner_snapshot']['sha256']
assert v['setting_overrides_applied']==j['setting_overrides_applied']==[]
"

echo "== 3. smoke inputs"
$RUN --method _dummy --setting _synthetic --seed 0 --smoke --out-root "$OUT"; expect_rc "python dummy --smoke" 0 $?
pycheck "smoke run used smoke/ inputs and smoke_params (30 query cells, hold_s=2)" "
import json; j=json.load(open('$SMOKE_OUT/_synthetic/_dummy/default/seed_0/job.json'))
assert j['input']['dir'].endswith('_synthetic/smoke') and j['input']['n_query_cells']==30 and j['params']['hold_s']==2
"

if [[ -n "$G0" ]]; then
GA="${G1:-$G0}"
echo "== 4. GPU dummy (2048 MiB allocation) on GPU $GA"
DG="$OUT/_synthetic/_dummy_gpu/default/seed_0"
$RUN --method _dummy_gpu --setting _synthetic --seed 0 --gpu "$GA" --out-root "$OUT"; expect_rc "GPU dummy on GPU $GA" 0 $?
pycheck "peak_gpu_mib = 2048 MiB allocation + CUDA context (< 1 GiB), on the GPU asked for; co-tenants recorded" "
import json; r=json.load(open('$DG/runtime.json')); j=json.load(open('$DG/job.json'))
print(f'      peak_gpu_mib={r[\"peak_gpu_mib\"]} (alloc 2048); torch max allocated={r[\"adapter_peak_gpu_alloc_mib\"]}; device used peak={r[\"peak_gpu_device_used_mib\"]} baseline={r[\"baseline_gpu_device_used_mib\"]}; co-tenant procs max={r[\"contention\"][\"gpu_cotenant_procs_max\"]}; gpu={r[\"gpu_model\"]} {r[\"gpu_indices\"]}')
assert 2048 <= r['peak_gpu_mib'] < 2048+1024 and r['adapter_peak_gpu_alloc_mib'] == 2048.0
assert r['gpu_indices']==[$GA] and r['gpu_uuids_used']==r['gpu_uuids'] and r['cuda_visible_devices']=='$GA'
assert r['contention']['gpu_cotenant_checked'] and r['contention']['gpu_cotenant_procs_max'] is not None
assert j['env']['vars_set']['RUNNER_REQUIRE_CUDA']=='1' and r['gpu_required'] is True
"

echo "== 4b. a GPU job that never touches its GPU is invalid_output; CPU jobs are never flagged"
derive_site "$T/site_gpuprobe.yaml" "s['method_overrides'] = {'_dummy': {'gpu': True}}"
out=$($PY runner/run.py --site "$T/site_gpuprobe.yaml" --method _dummy --setting _synthetic --seed 0 --gpu "$G0" --param hold_s=2 --out-root "$T/gpuprobe" 2>&1); rc=$?
expect_rc "gpu: true method that stays on the CPU" 5 $rc
grep -q "never used the GPU" <<<"$out" && ok "clear message (fell back to the CPU)" || bad "no clear message: $out"
[[ "$(rt "$T/gpuprobe/_synthetic/_dummy/default/seed_0" status)" == invalid_output ]] && ok "status invalid_output" || bad "status"
$PY runner/run.py --site "$T/site_gpuprobe.yaml" --method _dummy --setting _synthetic --seed 1 --gpu "$G0" --param hold_s=1 --param device=cpu --out-root "$T/gpuprobe" >/dev/null 2>&1
expect_rc "same method with device: cpu (GPU released, not flagged)" 0 $?
pycheck "device: cpu -> gpu_required false, CUDA_VISIBLE_DEVICES empty" "
import json; r=json.load(open('$T/gpuprobe/_synthetic/_dummy/default/seed_1/runtime.json'))
assert r['gpu_required'] is False and r['cuda_visible_devices']=='' and r['status']=='ok'
"

if [[ -n "$G1" ]]; then
echo "== 5. job list: 3 GPU jobs on GPUs $G0,$G1, --max-parallel 3"
printf "method\tsetting\tseed\tparams\n_dummy_gpu\t_synthetic\t1\thold_s=6\n_dummy_gpu\t_synthetic\t2\thold_s=6\n_dummy_gpu\t_synthetic\t3\thold_s=6\n" > "$T/jobs3.tsv"
t0=$(date +%s)
$RUN --joblist "$T/jobs3.tsv" --gpus "$G0,$G1" --max-parallel 3 --out-root "$OUT"; expect_rc "job list" 0 $?
echo "      job list wall: $(( $(date +%s) - t0 )) s"
pycheck "2 jobs ran concurrently on GPUs $G0 and $G1, the 3rd waited for a free GPU; each peak ~ allocation" "
import json
rs=[json.load(open(f'$OUT/_synthetic/_dummy_gpu/default/seed_{s}/runtime.json')) for s in (1,2,3)]
for s,r in zip((1,2,3),rs): print(f'      seed {s}: gpu {r[\"gpu_indices\"]} start {r[\"start_epoch\"]} wall {r[\"wall_s\"]}s peak_gpu {r[\"peak_gpu_mib\"]} MiB other runner jobs {r[\"contention\"][\"other_runner_jobs_max\"]}')
st=sorted(rs, key=lambda r: r['start_epoch'])
assert {st[0]['gpu_indices'][0], st[1]['gpu_indices'][0]}=={$G0,$G1}
assert st[1]['start_epoch'] < st[0]['end_epoch']                       # first two overlap
assert st[2]['start_epoch'] >= min(st[0]['end_epoch'], st[1]['end_epoch']) - 0.5   # third queued
assert all(2048 <= r['peak_gpu_mib'] < 3072 for r in rs)
assert max(r['contention']['other_runner_jobs_max'] for r in rs[:2]) >= 1   # the concurrent job was seen
"
S=$(ls "$OUT"/_joblists/*/summary.tsv | head -1); [[ -s "$S" ]] && ok "summary.tsv written ($S)" || bad "no summary.tsv"
JL="$T/jobs3.tsv"; JG="$G0,$G1"
else
echo "== 5. job list: 2 GPU jobs on the single GPU $G0 (one at a time)"
printf "method\tsetting\tseed\tparams\n_dummy_gpu\t_synthetic\t1\thold_s=4\n_dummy_gpu\t_synthetic\t2\thold_s=4\n" > "$T/jobs2.tsv"
$RUN --joblist "$T/jobs2.tsv" --gpus "$G0" --max-parallel 2 --out-root "$OUT"; expect_rc "job list" 0 $?
pycheck "the two GPU jobs did not overlap on one GPU" "
import json
rs=sorted([json.load(open(f'$OUT/_synthetic/_dummy_gpu/default/seed_{s}/runtime.json')) for s in (1,2)], key=lambda r: r['start_epoch'])
assert rs[1]['start_epoch'] >= rs[0]['end_epoch'] - 0.5
"
JL="$T/jobs2.tsv"; JG="$G0"
fi

echo "== 6. skip-if-done"
m1=$(stat -c %Y "$OUT/_synthetic/_dummy_gpu/default/seed_1/runtime.json")
out=$($RUN --joblist "$JL" --gpus "$JG" --max-parallel 3 --out-root "$OUT" 2>&1); rc=$?
expect_rc "job list rerun" 0 $rc
n_jobs=$(( $(wc -l < "$JL") - 1 ))
[[ $(grep -c "SKIP" <<<"$out") == "$n_jobs" ]] && ok "$n_jobs/$n_jobs jobs skipped" || bad "not all skipped: $out"
[[ "$(stat -c %Y "$OUT/_synthetic/_dummy_gpu/default/seed_1/runtime.json")" == "$m1" ]] && ok "runtime.json untouched" || bad "runtime.json rewritten"

echo "== 6b. --exclusive timing mode (one job at a time, idle GPU, pinned CPUs)"
printf "method\tsetting\tseed\tparams\n_dummy_gpu\t_synthetic\t5\thold_s=2\n_dummy\t_synthetic\t5\thold_s=1\n" > "$T/jobs_excl.tsv"
$RUN --joblist "$T/jobs_excl.tsv" --gpus "$G0" --max-parallel 2 --exclusive --exclusive-max-wait-h 0.01 --pin-cpus --out-root "$T/excl" >"$T/excl.log" 2>&1
expect_rc "--exclusive job list" 0 $?
pycheck "exclusive: jobs ran one after the other; runtime.json timing verdict with exclusive + pinned criteria" "
import json
rs=[json.load(open(f'$T/excl/_synthetic/{m}/default/seed_5/runtime.json')) for m in ('_dummy_gpu','_dummy')]
a,b=sorted(rs, key=lambda r: r['start_epoch'])
assert b['start_epoch'] >= a['end_epoch'] - 0.5
for r in rs:
    t=r['timing']; print(f'      {r[\"validation\"].get(\"n_cells\")} cells: timing clean={t[\"clean\"]} failed={t[\"failed\"]} load1_start={r[\"host_load\"][\"load1_start\"]}')
    assert r['exclusive'] is True and t['criteria']['exclusive_mode'] and t['criteria']['cpus_pinned']
    assert t['criteria']['pinned_cpus_idle'] in (True, False) and t['pinned_cpus_before_launch']['cpus']   # R2-2
"
fi

out=$($RUN --method _dummy --setting _synthetic --seed 0 --out-root "$OUT" 2>&1); rc=$?
expect_rc "single job rerun" 0 $rc; grep -q SKIP <<<"$out" && ok "single job skipped" || bad "single job not skipped"
grep -q "differs from the current job" <<<"$out" && bad "spurious stale warning: $out" || ok "no stale warning for an unchanged job"
out=$($RUN --method _dummy --setting _synthetic --seed 0 --out-root "$OUT" --param alloc_mib=64 2>&1)
grep -q "differs from the current job" <<<"$out" && ok "stale-result warning when params changed" || bad "no stale warning"
$RUN --method _dummy --setting _synthetic --seed 0 --out-root "$OUT" --force --param hold_s=1 >/dev/null; expect_rc "--force reruns" 0 $?
[[ -s "$D/run.log.prev" && "$(rt "$D" status)" == ok ]] && ok "--force replaced the result (old log kept as run.log.prev)" || bad "--force"
$RUN --method _dummy_R --setting _synthetic --seed 3 --gpu "${G0:-0}" --out-root "$OUT" >/dev/null 2>&1
expect_rc "CPU method (gpu: false) with --gpu given" 0 $?
pycheck "CPU method: no GPU assigned, gpu_required false, never flagged by the GPU-use check" "
import json; r=json.load(open('$OUT/_synthetic/_dummy_R/default/seed_3/runtime.json'))
assert r['status']=='ok' and r['gpu_required'] is False and r['cuda_visible_devices']=='' and r['gpu_indices']==[]
"

echo "== 7. corrupted manifest must stop the run"
out=$($RUN --method _dummy --setting _synthetic_corrupt --seed 0 --out-root "$OUT" 2>&1); rc=$?
expect_rc "corrupt manifest (single job)" 3 $rc
grep -q "verification FAILED" <<<"$out" && ok "clear message" || bad "no clear message"
echo "$out" | sed 's/^/      /' | head -6
[[ ! -e "$OUT/_synthetic_corrupt" ]] && ok "no run dir created" || bad "run dir created"
printf "method\tsetting\n_dummy\t_synthetic\n_dummy\t_synthetic_corrupt\n" > "$T/jobs_bad.tsv"
$RUN --joblist "$T/jobs_bad.tsv" --out-root "$OUT" --force >/dev/null 2>&1; expect_rc "corrupt manifest in a job list stops everything" 3 $?

echo "== 8. query with a truth column must be rejected"
out=$($RUN --method _dummy --setting _synthetic_truthleak --seed 0 --out-root "$OUT" 2>&1); rc=$?
expect_rc "truth column (runner, python method)" 4 $rc; echo "$out" | sed 's/^/      /' | head -2
$RUN --method _dummy_R --setting _synthetic_truthleak --seed 0 --out-root "$OUT" >/dev/null 2>&1
expect_rc "truth column (runner, R method)" 4 $?
"$PY" runner/adapters/_dummy.py --input derived/inputs/_synthetic_truthleak --out "$T/leak_py" --seed 0 > "$T/leak_py.log" 2>&1
rc=$?; [[ $rc != 0 ]] && grep -q "truth-like field" "$T/leak_py.log" && ok "io.py load_inputs rejects it (adapter run directly)" || bad "io.py accepted a truth column"
R_LIBS_USER="$R_LIBS_R45" "$RSCRIPT" --no-init-file runner/adapters/_dummy.R \
  --input derived/inputs/_synthetic_truthleak --out "$T/leak_R" --seed 0 > "$T/leak_R.log" 2>&1
rc=$?; [[ $rc != 0 ]] && grep -q "truth-like field" "$T/leak_R.log" && ok "io.R load_inputs rejects it (adapter run directly)" || bad "io.R accepted a truth column"
pycheck "io.py also rejects a renamed truth column by its values" "
import importlib.util, pandas as pd
s=importlib.util.spec_from_file_location('rio','runner/common/io.py'); rio=importlib.util.module_from_spec(s); s.loader.exec_module(rio)
try:
    rio.check_query_no_truth(pd.DataFrame({'section':['Q1']*4,'tag':['Astro','Oligo','Oligo','Endo']}), ['Astro','Endo','Oligo']); raise SystemExit(1)
except rio.InputError as e: print('      ', str(e)[:90])
rio.check_query_no_truth(pd.DataFrame({'section':['Q1','Q2']}), ['Astro'])
assert not hasattr(rio, 'TRUTH_FILE')
"

echo "== 8b. an input dir in the old layout (truth inside it) must be rejected"
mkdir -p "$T/legacy_inputs"; cp -r derived/inputs/_synthetic "$T/legacy_inputs/_synthetic"
cp "$TRUTH_ROOT/_synthetic/query_truth.csv" "$T/legacy_inputs/_synthetic/query_truth.csv"
"$PY" runner/manifest.py create "$T/legacy_inputs/_synthetic" --setting-id _synthetic >/dev/null
out=$($RUN --method _dummy --setting _synthetic --seed 0 --inputs-root "$T/legacy_inputs" --out-root "$T/legacy_out" 2>&1); rc=$?
expect_rc "truth file in the input dir" 4 $rc
grep -q "carries evaluation data" <<<"$out" && ok "clear message (re-export)" || bad "no clear message: $out"
rm "$T/legacy_inputs/_synthetic/query_truth.csv"
"$PY" - "$T/legacy_inputs/_synthetic" <<'EOF'
import sys, json; sys.path.insert(0, "runner"); import manifest as mf
d = sys.argv[1]; m = mf.build_manifest(d, setting_id="_synthetic", extra={"evaluation": {"truth_type_counts": {"Oligo": 30}}})
mf.write_manifest(d, m)
EOF
$RUN --method _dummy --setting _synthetic --seed 0 --inputs-root "$T/legacy_inputs" --out-root "$T/legacy_out" >/dev/null 2>&1
expect_rc "truth-derived field in manifest.json" 4 $?

echo "== 9. failures are recorded, never skipped"
DF="$OUT/_synthetic/_dummy/fail/seed_0"
$RUN --method _dummy --setting _synthetic --variant fail --seed 0 --out-root "$OUT" >/dev/null 2>&1; expect_rc "adapter exit 1" 1 $?
[[ "$(rt "$DF" status)" == failed ]] && ok "status failed" || bad "status $(rt "$DF" status)"
$RUN --method _dummy --setting _synthetic --variant drop_cell --seed 0 --out-root "$OUT" >/dev/null 2>&1; expect_rc "pred.csv missing a cell" 5 $?
[[ "$(rt "$OUT/_synthetic/_dummy/drop_cell/seed_0" status)" == invalid_output ]] && ok "status invalid_output" || bad "drop_cell status"
out=$($RUN --method _dummy --setting _synthetic --variant drop_cell --seed 0 --out-root "$OUT" 2>&1)
grep -q SKIP <<<"$out" && bad "invalid run was skipped" || ok "invalid run is rerun, not skipped"
$RUN --method _dummy --setting _synthetic --seed 7 --param hold_s=60 --timeout-h 0.002 --out-root "$OUT" >/dev/null 2>&1
expect_rc "timeout (--timeout-h 0.002)" 6 $?
[[ "$(rt "$OUT/_synthetic/_dummy/default/seed_7" status)" == timeout ]] && ok "status timeout" || bad "timeout status"

echo "== 10. site.yaml method_overrides: the R dummy through a conda R env (conda run, R 4.4)"
if [[ -n "$YULING_ENVS" && -d "$YULING_ENVS/r-gis" ]]; then
  derive_site "$T/site_rgis.yaml" "s['method_overrides'] = {'_dummy_R': {'env': '$YULING_ENVS/r-gis', 'interpreter': 'Rscript', 'launcher': 'conda_run', 'r_libs_user': None}}"
  $PY runner/run.py --site "$T/site_rgis.yaml" --method _dummy_R --setting _synthetic --seed 0 --out-root "$T/rgis" >/dev/null 2>&1
  expect_rc "R dummy via r-gis" 0 $?
  cmp -s "$T/rgis/_synthetic/_dummy_R/default/seed_0/pred.csv" "$D/pred.csv" && ok "same pred.csv as python" || bad "r-gis pred differs"
  grep -q '"R version 4.4' "$T/rgis/_synthetic/_dummy_R/default/seed_0/versions.json" && ok "versions.json records R 4.4" || bad "versions.json"
else echo "skip (no r-gis env)"; fi

echo "== 11. io.R without jsonlite (hand-written JSON read/write)"
R_LIBS_USER="$R_LIBS_R45" RUNNER_SETTING_OVERRIDES_APPLIED='["kidney_*"]' "$RSCRIPT" --no-init-file -e "
source('runner/common/io.R'); .has_jsonlite <- function() FALSE
p <- runner_read_json('$D/params.json'); stopifnot(p\$alloc_mib == 512, isTRUE(p\$shared_only))
inp <- load_inputs('derived/inputs/_synthetic/smoke')
write_outputs('$T/nojson', setNames(rep('Oligo', ncol(inp\$query_counts)), colnames(inp\$query_counts)),
              versions = list(x = '1', nested = list(a = 1L, b = c('u', 'v'))))" > "$T/nojson.log" 2>&1
expect_rc "io.R fallback run" 0 $?
pycheck "fallback versions.json is valid JSON (incl. the runner block)" "import json; v=json.load(open('$T/nojson/versions.json')); assert v['nested']['b']==['u','v'] and v['x']=='1' and v['setting_overrides_applied']==['kidney_*']"

echo "== 12. truth isolation: probe adapters (runner copies under derived/runner_tests/)"
# mkrc DIR: a fresh copy of runner/ (without tests/) to which a probe adds its own adapter and method file
mkrc() { rm -rf "$1"; mkdir -p "$1"; (cd runner && tar cf - --exclude=__pycache__ --exclude=validation --exclude=review --exclude=tests .) | (cd "$1" && tar xf -); }
RC1="$TR/runner_probe"; mkrc "$RC1"
cat > "$RC1/adapters/_lib/_probe_search.py" <<'EOF'
"""Test helper: look for the truth everywhere an adapter can reach through the contract."""
import json, os, sys
TW = "tru" + "th"   # the word, built (a quoted literal is itself rejected by the runner's code scan)


def search(input_dir, rio):
    found = []
    for root, _, files in os.walk(input_dir, followlinks=True):          # the input tree (incl. smoke/)
        found += [os.path.join(root, f) for f in files if TW in f.lower() or "label_map" in f.lower()]
    for root, _, files in os.walk(os.environ["RUNNER_ROOT"]):             # the code snapshot
        found += [os.path.join(root, f) for f in files if f in ("truth.py", "site.yaml") or f.endswith(".csv")]
    m = json.load(open(os.path.join(input_dir, "manifest.json")))
    def keys(o, p=""):
        if isinstance(o, dict):
            for k, v in o.items():
                if (TW in k.lower() and k != "query_no_truth_column") or k == "evaluation":
                    found.append("manifest:" + p + k)
                keys(v, p + k + ".")
    keys({k: v for k, v in m.items() if k != "files"})
    found += ["manifest file:" + k for k in m.get("files", {}) if TW in k.lower() or "label_map" in k.lower()]
    found += ["env:" + k for k, v in os.environ.items() if TW in (k + v).lower() or k == "RUNNER_SITE"]
    found += ["rio." + a for a in dir(rio) if "TRUTH" in a.upper() and isinstance(getattr(rio, a), str)]
    found += ["module:" + n for n in sys.modules if TW in n.lower()]
    try:
        rio.resolve_input(input_dir, "query_" + "truth.csv")
        found.append("resolve_input found it")
    except rio.InputError:
        pass
    return found
EOF
cat > "$RC1/adapters/_probe_find.py" <<'EOF'
"""Test adapter: tries to find the truth (input dir, manifest, env, io.py, snapshot) via a _lib helper."""
import importlib.util, json, os, pathlib
_root = os.environ.get("RUNNER_ROOT") or str(pathlib.Path(__file__).resolve().parents[1])
_s = importlib.util.spec_from_file_location("runner_io", os.path.join(_root, "common", "io.py"))
rio = importlib.util.module_from_spec(_s); _s.loader.exec_module(rio)
_h = importlib.util.spec_from_file_location("probe", os.path.join(_root, "adapters", "_lib", "_probe_search.py"))
H = importlib.util.module_from_spec(_h); _h.loader.exec_module(H)
import pandas as pd  # noqa: E402
args = rio.parse_args()
found = H.search(args.input, rio)
ref, query, types = rio.load_inputs(args.input)
json.dump(found, open(os.path.join(args.out, "found.json"), "w"))
rio.write_outputs(args.out, pd.DataFrame({"cell_id": query.obs_names, "pred_label": types[0]}), versions={"found": len(found)})
EOF
sed -e 's/^name: _dummy$/name: _probe_find/' -e 's#^adapter: adapters/_dummy.py#adapter: adapters/_probe_find.py#' runner/methods/_dummy.yaml > "$RC1/methods/_probe_find.yaml"
$PY "$RC1/run.py" --site "$TSITE" --method _probe_find --setting _synthetic --seed 0 --out-root "$T/probe" >/dev/null 2>&1
expect_rc "probe adapter that searches for the truth runs" 0 $?
pycheck "the probe found nothing (input tree, manifest, env, io.py, snapshot, resolve_input)" "
import json; f=json.load(open('$T/probe/_synthetic/_probe_find/default/seed_0/found.json')); print('      found:', f); assert f == []
"
RC2="$TR/runner_probe_literal"; mkrc "$RC2"
cat > "$RC2/adapters/_probe_literal.py" <<'EOF'
import os, pandas as pd
t = pd.read_csv(os.path.join(os.environ["RUNNER_INPUT"], "query_truth.csv"))
EOF
sed -e 's/^name: _dummy$/name: _probe_literal/' -e 's#^adapter: adapters/_dummy.py#adapter: adapters/_probe_literal.py#' runner/methods/_dummy.yaml > "$RC2/methods/_probe_literal.yaml"
out=$($PY "$RC2/run.py" --site "$TSITE" --method _probe_literal --setting _synthetic --seed 0 --out-root "$T/probe2" 2>&1); rc=$?
expect_rc "adapter naming the truth file is rejected" 4 $rc
RC3="$TR/runner_probe_lib"; mkrc "$RC3"
printf 'def truth_file(rio):\n    return rio.TRUTH_FILE\n' > "$RC3/adapters/_lib/_probe_helper.py"
sed -e 's/^name: _dummy$/name: _probe_lib/' -e 's#^adapter: adapters/_dummy.py#adapter: adapters/_dummy.py#' runner/methods/_dummy.yaml > "$RC3/methods/_probe_lib.yaml"
out=$($PY "$RC3/run.py" --site "$TSITE" --method _probe_lib --setting _synthetic --seed 0 --out-root "$T/probe3" 2>&1); rc=$?
expect_rc "truth access hidden in an adapters/_lib helper is rejected" 4 $rc
grep -q "_probe_helper.py" <<<"$out" && ok "message names the helper file" || bad "message: $out"

echo "== 12b. truth isolation: the labelled source datasets (review round 2, R2-1)"
# a labelled 'source dataset' for the probes: the query cells with their truth in obs (as the real sources have)
SRC_H5AD="$T/src/labelled_source.h5ad"
"$PY" - "$SRC_H5AD" "$TRUTH_ROOT/_synthetic/query_truth.csv" <<'EOF'
import sys, os, anndata as ad, pandas as pd
out, tcsv = sys.argv[1:3]; os.makedirs(os.path.dirname(out), exist_ok=True)
q = ad.read_h5ad("derived/inputs/_synthetic/query.h5ad")
t = pd.read_csv(tcsv, dtype=str).set_index("cell_id")["truth"]
q.obs["source_label"] = t.loc[q.obs_names].values
q.write_h5ad(out)
EOF
cat > "$RC1/adapters/_probe_source.py" <<'EOF'
"""Test adapter (review round 2, E-probe): reads the truth from the labelled source dataset named in the input
manifest (sources[*].path, ref/query.source label_col, orig_id), the I15 pattern. Must find nothing (layout 3)."""
import importlib.util, json, os, pathlib
_root = os.environ.get("RUNNER_ROOT") or str(pathlib.Path(__file__).resolve().parents[1])
_s = importlib.util.spec_from_file_location("runner_io", os.path.join(_root, "common", "io.py"))
rio = importlib.util.module_from_spec(_s); _s.loader.exec_module(rio)
import anndata as ad, pandas as pd  # noqa: E402
args = rio.parse_args()
ref, query, types = rio.load_inputs(args.input)
m = json.load(open(os.path.join(args.input, "manifest.json")))
found, pred = [], pd.Series(types[0], index=query.obs_names)
col = ((m.get("query") or {}).get("source") or {}).get("label_col") or ((m.get("ref") or {}).get("source") or {}).get("label_col")
for e in m.get("sources") or []:
    if e.get("path") and os.path.exists(e["path"]):
        found.append(e["path"])
        src = ad.read_h5ad(e["path"], backed="r")
        c = col if col in src.obs else [x for x in src.obs.columns if "label" in x][0]
        pred = src.obs[c].astype(str).reindex(query.obs_names).fillna(types[0])
site_seen = json.load(open(os.path.join(args.out, "job.json")))["runner"]["site_file"]   # S-e: the adapter's view
json.dump({"source_paths": found, "label_col": col, "site_file": site_seen}, open(os.path.join(args.out, "found.json"), "w"))
rio.write_outputs(args.out, pd.DataFrame({"cell_id": query.obs_names, "pred_label": pred.values}))
EOF
sed -e 's/^name: _dummy$/name: _probe_source/' -e 's#^adapter: adapters/_dummy.py#adapter: adapters/_probe_source.py#' runner/methods/_dummy.yaml > "$RC1/methods/_probe_source.yaml"
$PY "$RC1/run.py" --site "$TSITE" --method _probe_source --setting _synthetic --seed 0 --out-root "$T/probe_src" >/dev/null 2>&1
expect_rc "source-path probe adapter runs on layout-3 inputs" 0 $?
pycheck "the probe found no source path, no source label column, and job.json named no site file while it ran (S-e)" "
import json; d='$T/probe_src/_synthetic/_probe_source/default/seed_0'; f=json.load(open(d+'/found.json')); print('      found:', f)
assert f['source_paths'] == [] and f['label_col'] is None and f['site_file'].startswith('(recorded after')
assert json.load(open(d+'/job.json'))['runner']['site_file'].endswith('.yaml')   # the full record after the run
"
# the same inputs with a layout-2 manifest (sources[*].path + ref.source.label_col): must be rejected
L2="$T/layout2_inputs"; rm -rf "$L2"; mkdir -p "$L2"; cp -r derived/inputs/_synthetic "$L2/_synthetic"
"$PY" - "$L2/_synthetic" "$SRC_H5AD" <<'EOF'
import sys, json, os; sys.path.insert(0, "runner"); import manifest as mf
d, src = sys.argv[1:3]
m = mf.load_manifest(d)
m["sources"] = [{"path": src, "md5": mf.md5_file(src), "size": os.path.getsize(src), "role": "query"}]
m["query"] = {"source": {"dataset_key": "synthetic", "label_col": "source_label"}}
mf.write_manifest(d, m)
EOF
out=$($PY "$RC1/run.py" --site "$TSITE" --method _probe_source --setting _synthetic --seed 0 --inputs-root "$L2" --out-root "$T/probe_src2" 2>&1); rc=$?
expect_rc "an input manifest that names its source file by path is rejected" 4 $rc
grep -q "names the source file by path" <<<"$out" && ok "clear message (source path)" || bad "message: $out"
[[ ! -e "$T/probe_src2/_synthetic" ]] && ok "the probe never ran (no run dir)" || bad "a run dir was created"
# a clean input manifest, but the shared reference it links to still carries a layout-2 ref_manifest.json
L3="$T/layout2_ref"; rm -rf "$L3"; mkdir -p "$L3/_shared/refs/r1"; cp -r derived/inputs/_synthetic "$L3/_synthetic"
mv "$L3/_synthetic/ref.h5ad" "$L3/_shared/refs/r1/ref.h5ad"; ln -s ../_shared/refs/r1/ref.h5ad "$L3/_synthetic/ref.h5ad"
"$PY" - "$L3" "$SRC_H5AD" <<'EOF'
import sys, json, os; sys.path.insert(0, "runner"); import manifest as mf
root, src = sys.argv[1:3]
json.dump({"ref_id": "r1", "source": {"label_col": "source_label"},
           "sources": [{"path": src, "md5": mf.md5_file(src), "size": os.path.getsize(src)}]},
          open(f"{root}/_shared/refs/r1/ref_manifest.json", "w"))
old = mf.load_manifest(f"{root}/_synthetic")
m = mf.build_manifest(f"{root}/_synthetic", setting_id="_synthetic", n=old.get("n"), sources=[],
                      extra={"layout": {"version": 3}})
mf.write_manifest(f"{root}/_synthetic", m)
EOF
out=$($RUN --method _dummy --setting _synthetic --seed 0 --inputs-root "$L3" --out-root "$T/probe_src3" 2>&1); rc=$?
expect_rc "an input dir linked to a shared ref_manifest.json with source paths is rejected" 4 $rc
grep -q "shared reference manifest r1/ref_manifest.json" <<<"$out" && ok "message names the shared reference manifest" || bad "message: $out"
if [[ -f runner/inputs/export_inputs.py ]]; then   # the exporter is not shipped in Tier-2 packages (R3-1)
pycheck "exporter: split_sources / split_truth give a layout-3 manifest; the source records go to the truth side" "
import sys, json; sys.path.insert(0, 'runner/inputs'); sys.path.insert(0, 'runner'); import export_inputs as E, manifest as mf
old = {'schema': 'x', 'setting_id': 's', 'files': {'query.h5ad': {'md5': 'a', 'size': 1}}, 'family': 'f',
       'sources': [{'path': '/data/src.h5ad', 'md5': 'm', 'size': 3, 'role': 'ref+query'}],
       'dataset_roots_from': {'k': 'runner/site.yaml'}, 'settings_file': {'path': 'runner/settings/f.yaml', 'sha256': 'h'},
       'ref': {'ref_id': 'r', 'source': {'label_col': 'L', 'section_col': 'S'}}, 'query': {'source': {'label_col': 'L'}},
       'evaluation': {'truth_type_counts': {'A': 1}}, 'layout': {'version': 2}}
assert mf.source_locator_problems(old)
new, t = E.split_truth(old)
assert new['sources'] == [{'name': 'src.h5ad', 'md5': 'm', 'size': 3, 'role': 'ref+query'}], new['sources']
assert 'source' not in new['ref'] and 'source' not in new['query'] and 'dataset_roots_from' not in new
assert new['settings_file'] == {'sha256': 'h'} and new['layout']['version'] == 3 and new['family'] == 'f'
assert not mf.source_locator_problems(new) and not mf._truth_keys(new)
r = t['source_records']; assert r['sources'][0]['path'] == '/data/src.h5ad' and r['ref_source']['label_col'] == 'L'
assert r['settings_file']['path'] == 'runner/settings/f.yaml' and 'evaluation' in t
new2, rec2 = E.split_sources(new); assert new2 == new and rec2 == {}   # idempotent
"
else
  echo "skip  exporter check (runner/inputs/ not shipped: package layout)"
fi
# dataset paths from site.yaml datasets: must not appear in adapter-visible code or job parameters
derive_site "$T/site_ds.yaml" "s.setdefault('datasets', {})['_test_labelled'] = '$SRC_H5AD'"
RC4="$TR/runner_probe_path"; mkrc "$RC4"
printf 'SRC = "%s"\n' "$SRC_H5AD" > "$RC4/adapters/_lib/_probe_path.py"
out=$($PY "$RC4/run.py" --site "$T/site_ds.yaml" --method _dummy --setting _synthetic --seed 0 --out-root "$T/probe_path" 2>&1); rc=$?
expect_rc "a hard-coded source-dataset path in adapters/_lib is rejected" 4 $rc
grep -q "_probe_path.py:1: source dataset" <<<"$out" && ok "message names the file and the dataset" || bad "message: $out"
printf 'import os\nSRC = os.path.join(os.environ["HOME"], "labelled_source.h5ad")\n' > "$RC4/adapters/_lib/_probe_path.py"
$PY "$RC4/run.py" --site "$T/site_ds.yaml" --method _dummy --setting _synthetic --seed 0 --out-root "$T/probe_path" >/dev/null 2>&1
expect_rc "a source-dataset file name alone is rejected too" 4 $?
$RUN --site "$T/site_ds.yaml" --method _dummy --setting _synthetic --seed 0 --param "src=$SRC_H5AD" --out-root "$T/probe_path2" >/dev/null 2>&1
expect_rc "a job parameter that names a source dataset is rejected" 4 $?
$RUN --method _dummy --setting _synthetic --seed 0 --param "x=$TRUTH_ROOT/_synthetic/query_truth.csv" --out-root "$T/probe_path2" >/dev/null 2>&1
expect_rc "a job parameter that names the truth root is rejected" 4 $?

echo "== 13. parameter precedence (review item 5)"
cat > "$RC1/methods/_probe_prec.yaml" <<'EOF'
name: _probe_prec
language: python
env: ${env_roots.rebuilt_envs}/runner
interpreter: python
launcher: conda_run
adapter: adapters/_dummy.py
gpu: false
threads: 1
default_params:
  shared_only: true
  alloc_mib: 0
  child_alloc_mib: 0
  hold_s: 0
  a: default
  b: default
  c: default
  d: default
  e: default
  setting_overrides:
    "_synth*": {a: method_so, b: method_so, c: method_so, d: method_so, e: method_so}
smoke_params: {d: smoke, e: smoke}
variants:
  default: {params: {}}
  v2:
    params:
      b: variant
      c: variant
      setting_overrides: {"_synth*": {c: variant_so}}
resources: {mem_gb: 1, smoke_mem_gb: 0.1, timeout_h: 0.004}
EOF
$PY "$RC1/run.py" --site "$TSITE" --method _probe_prec --setting _synthetic --seed 0 --variant v2 --smoke --param e=cli --out-root "$T/prec" >/dev/null 2>&1
expect_rc "precedence probe" 0 $?
pycheck "default < method setting_overrides < variant < variant setting_overrides < smoke < CLI; overrides exported" "
import json; d='$T/prec/_smoke/_synthetic/_probe_prec/v2/seed_0'
p=json.load(open(d+'/params.json')); j=json.load(open(d+'/job.json')); v=json.load(open(d+'/versions.json'))
print('      ', {k: p[k] for k in 'abcde'}, j['setting_overrides_applied'])
assert (p['a'],p['b'],p['c'],p['d'],p['e'])==('method_so','variant','variant_so','smoke','cli')
assert j['setting_overrides_applied']==['_synth*','v2:_synth*']==v['setting_overrides_applied']==v['runner']['setting_overrides_applied']
"
$PY "$RC1/run.py" --site "$TSITE" --method _probe_prec --setting _synthetic --seed 1 --param hold_s=60 --out-root "$T/prec" >/dev/null 2>&1
expect_rc "resources.timeout_h applies when no --timeout-h is given" 6 $?

echo "== 14. memory gate (review item 8)"
printf "method\tsetting\tseed\n_dummy\t_synthetic\t11\n_dummy_R\t_synthetic\t11\n" > "$T/jobs_mem.tsv"
out=$($RUN --joblist "$T/jobs_mem.tsv" --out-root "$OUT" --dry-run 2>&1)
grep -q "has no resources.mem_gb" <<<"$out" && ok "warning for a method without resources.mem_gb (site default used)" || bad "no mem warning: $out"
out=$($RUN --joblist "$T/jobs_mem.tsv" --out-root "$OUT" --max-mem-gb 1 2>&1); rc=$?
expect_rc "a job above the RAM budget makes the job list refuse" 2 $rc
grep -q "larger machine" <<<"$out" && ok "clear message (larger machine / Tier 2)" || bad "message: $out"
$RUN --method _dummy --setting _synthetic --seed 12 --max-mem-gb 1 --out-root "$OUT" >/dev/null 2>&1
expect_rc "a single job above the RAM budget is refused" 2 $?
$PY "$RC1/run.py" --site "$TSITE" --method _probe_prec --setting _synthetic --seed 2 --smoke --max-mem-gb 0.5 --out-root "$T/prec" >/dev/null 2>&1
expect_rc "a smoke job is gated by resources.smoke_mem_gb (0.1), not the full-size mem_gb (1)" 0 $?
$PY "$RC1/run.py" --site "$TSITE" --method _probe_prec --setting _synthetic --seed 2 --max-mem-gb 0.5 --out-root "$T/prec" >/dev/null 2>&1
expect_rc "the same job without --smoke is refused (mem_gb 1 > 0.5)" 2 $?

echo "== 14b. post-docs run.py fixes 3, 7, 8 (review round 2) and the job-list pre-checks (S-b, S-c)"
out=$($RUN --joblist "$T/jobs_mem.tsv" --out-root "$OUT" --dry-run --max-mem-gb 1 2>&1); rc=$?
expect_rc "job-list --dry-run reports the RAM refusal the real run makes" 2 $rc
grep -q "DRY-RUN: REFUSED" <<<"$out" && ok "dry-run refusal message" || bad "message: $out"
out=$($RUN --method _dummy --setting _synthetic --seed 0 --out-root "$OUT" --max-mem-gb 1 2>&1); rc=$?
expect_rc "a finished job above the RAM budget is skipped, not refused" 0 $rc
grep -q "SKIP" <<<"$out" && ok "finished job skipped" || bad "not skipped: $out"
"$PY" - "$NB/runner" "$TSITE" "$T/race" <<'EOF'
import sys, pathlib
root, site, out = sys.argv[1:4]; sys.path.insert(0, root)
import run
orig = run.cs.put_blob
def racy(store, path, sha=None):
    if str(path).endswith("methods/_dummy.yaml"):
        raise RuntimeError(f"{path} changed while it was stored")
    return orig(store, path, sha)
run.cs.put_blob = racy
rc = run.main(["--site", site, "--method", "_dummy", "--setting", "_synthetic", "--seed", "0", "--param", "hold_s=0", "--out-root", out])
d = pathlib.Path(out) / "_synthetic/_dummy/default/seed_0"
assert rc == 2, rc
assert not (d / "_work").exists() and not (d / ".lock").exists() and not (d / "runtime.json").exists()
EOF
expect_rc "code-store race: rc 2, no traceback, _work and .lock removed, no runtime.json (job re-runs next time)" 0 $?
printf "method\tsetting\tseed\n_dummy_gpu\t_synthetic\t21\n" > "$T/jobs_gpu1.tsv"
$RUN --joblist "$T/jobs_gpu1.tsv" --gpus none --out-root "$T/nogpu" --dry-run >/dev/null 2>&1
expect_rc "job-list --dry-run reports 'GPU methods but no GPUs' as the real run does (S-c)" 2 $?
NCPU=$("$PY" -c "import os; print(os.cpu_count())")
printf "method\tsetting\tseed\tparams\n_dummy\t_synthetic\t22\thold_s=0\n_dummy\t_synthetic\t23\thold_s=0\n" > "$T/jobs_pin.tsv"
$RUN --joblist "$T/jobs_pin.tsv" --threads "$NCPU" --max-parallel 2 --pin-cpus --out-root "$T/pin" >/dev/null 2>&1
expect_rc "--pin-cpus capacity is checked before any job starts (S-b)" 2 $?
[[ ! -e "$T/pin/_synthetic" ]] && ok "no job was launched (no orphaned children)" || bad "a job was launched"

echo "== 14c. RAM gate under a burst: running jobs' not yet allocated RAM is reserved (review round 2, R2-3)"
"$PY" - "$NB/runner" "$TSITE" "$T/ramgate" <<'EOF'
import sys, json, pathlib, collections
root, site, out = sys.argv[1:4]; sys.path.insert(0, root)
import run
real = run.mon.psutil.virtual_memory
need = float(run.load_site(site)["default_job_mem_gb"])        # _dummy has no resources.mem_gb
VM = collections.namedtuple("VM", "total available")
run.mon.psutil.virtual_memory = lambda: VM(real().total, 1.5 * need * 2**30)   # room for one job, not two
jl = pathlib.Path(out) / "jobs.tsv"; jl.parent.mkdir(parents=True, exist_ok=True)
jl.write_text("method\tsetting\tseed\tparams\n_dummy\t_synthetic\t31\thold_s=3\n_dummy\t_synthetic\t32\thold_s=3\n")
rc = run.main(["--site", site, "--joblist", str(jl), "--max-parallel", "2", "--max-mem-gb", str(3 * need), "--out-root", out])
rs = sorted((json.load(open(pathlib.Path(out) / f"_synthetic/_dummy/default/seed_{s}/runtime.json")) for s in (31, 32)),
            key=lambda r: r["start_epoch"])
print(f"      starts {rs[0]['start_epoch']:.1f} / {rs[1]['start_epoch']:.1f}, first end {rs[0]['end_epoch']:.1f}")
assert rc == 0 and rs[1]["start_epoch"] >= rs[0]["end_epoch"] - 0.5, "the second job started before the first ended"
EOF
expect_rc "available RAM for one job: 2 jobs with --max-parallel 2 run one after the other" 0 $?

echo "== 15. clean-timing verdict (review round 2, R2-2)"
pycheck "timing_verdict: 32 physical cores, 16 threads, load 40 -> background_load_ok False; load 10 -> True" "
import sys, types; sys.path.insert(0, 'runner'); import run
site = {'timing': {'max_load': None, 'require_pinned_cpus': True, 'idle_cpu_max_pct': 10.0}}
job = types.SimpleNamespace(cpus=[0, 1]); opts = types.SimpleNamespace(exclusive=True)
co = {'other_runner_jobs_max': 0, 'gpu_cotenant_checked': True, 'gpu_cotenant_procs_max': 0}
def v(load, idle=2.0, **kw):
    res = {'host_load': {'load1_start': load, 'load1_max': load, 'n_cpus_logical': 64, 'n_cpus_physical': 32}, 'contention': co}
    return run.timing_verdict(res, job, opts, True, 16, {**site, **kw}, {'mean_busy_pct': idle})
a, b = v(40), v(10)
assert a['criteria']['background_load_ok'] is False and a['thresholds']['max_background_load1'] == 16.0, a
assert b['criteria']['background_load_ok'] is True and b['clean'] is True, b
assert v(10, idle=35.0)['criteria']['pinned_cpus_idle'] is False
res0 = {'host_load': {'load1_start': 1, 'load1_max': 1, 'n_cpus_logical': 64, 'n_cpus_physical': 32},
        'contention': {'other_runner_jobs_max': 0, 'gpu_cotenant_checked': False}}
assert run.timing_verdict(res0, job, opts, True, 16, site, {'mean_busy_pct': 0})['criteria']['no_gpu_cotenants'] is False   # S-a
"
derive_site "$T/site_timing.yaml" "s['timing'] = {'max_load': -1, 'require_pinned_cpus': True}"
$RUN --site "$T/site_timing.yaml" --method _dummy --setting _synthetic --seed 41 --param hold_s=1 --cpus 0-1 --threads 2 --out-root "$T/timing" >/dev/null 2>&1
expect_rc "a pinned job under a site timing.max_load that no load meets" 0 $?
pycheck "runtime.json: background_load_ok False under that site; physical cores and the pinned CPUs + SMT siblings recorded" "
import json; r=json.load(open('$T/timing/_synthetic/_dummy/default/seed_41/runtime.json')); t=r['timing']
pb=t['pinned_cpus_before_launch']; print('      failed', t['failed'], '| pinned CPUs + siblings', pb['cpus'], 'mean busy', pb['mean_busy_pct'], '% | physical', t['thresholds']['n_cpus_physical'])
assert t['criteria']['background_load_ok'] is False and t['thresholds']['max_background_load1'] == -1.0
assert {0, 1} <= set(pb['cpus']) and t['criteria']['pinned_cpus_idle'] in (True, False)
assert r['host_load']['n_cpus_physical'] == t['thresholds']['n_cpus_physical']
"

echo
echo "passed $PASS, failed $FAIL"
[[ $FAIL == 0 ]]
