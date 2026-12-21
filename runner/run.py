#!/usr/bin/env python
"""Run one method on one setting and seed (one adapter job), or a whole job list, and record the run.

For each job the runner checks the input folder (md5 manifest, no true labels), copies the adapter code into
the run folder, starts the adapter in the method's conda env, samples its memory and GPU use, and checks the
outputs. It writes pred.csv / probs.csv / native.csv (from the adapter), params.json, job.json (what ran and
with which code, env and inputs), runtime.json (time, memory, timing verdict) and run.log. See SPEC.md.

  python runner/run.py --method TACCO --setting kidney_Hour4L --seed 0 [--variant default] [--smoke]
                       [--gpu 0] [--threads 16] [--dry-run] [--force] [--param key=value ...]
  python runner/run.py --joblist jobs.tsv --gpus 0,1,2 --max-parallel 3 [--smoke] [--force] [--dry-run]
  python runner/run.py --joblist timing.tsv --gpus 0,1 --exclusive --pin-cpus      # comparable wall times

Exit codes: 0 ok (or skipped as done), 1 adapter failed, 2 usage/config error,
3 input manifest verification failed, 4 input rejected (truth in the query or in the input tree, adapter code
that names the truth, missing file), 5 adapter exited 0 but outputs are invalid (incl. a GPU job that never
used its GPU), 6 timeout, 130 interrupted.
"""
from __future__ import annotations

import argparse
import copy
import datetime as dt
import getpass
import importlib.util
import json
import os
import re
import shlex
import shutil
import socket
import subprocess
import sys
import time
from pathlib import Path

import yaml

RUNNER_ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(RUNNER_ROOT))
import code_store as cs  # noqa: E402
import manifest as mf  # noqa: E402
import monitor as mon  # noqa: E402


def _load_io():
    spec = importlib.util.spec_from_file_location("runner_io", RUNNER_ROOT / "common" / "io.py")
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


rio = _load_io()

EXIT = {"ok": 0, "skipped": 0, "failed": 1, "usage": 2, "manifest": 3, "input_rejected": 4,
        "invalid_output": 5, "timeout": 6, "interrupted": 130}
JOB_SCHEMA = "nbme-runner-job/1"
RUNTIME_SCHEMA = "nbme-runner-runtime/1"
OUTPUT_FILES = ["pred.csv", "probs.csv", "native.csv", "versions.json", "runtime.json", "job.json", "params.json"]
PY_REQUIRED = ["ref.h5ad", "query.h5ad", "shared_genes.txt"]
R_REQUIRED = ["shared_genes.txt"] + [f"mtx/{w}_{f}" for w in ("ref", "query")
                                     for f in ("counts.mtx.gz", "genes.tsv", "cells.tsv", "obs.csv")]
THREAD_VARS = ["OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS",
               "NUMEXPR_MAX_THREADS", "VECLIB_MAXIMUM_THREADS", "BLIS_NUM_THREADS", "NUMBA_NUM_THREADS",
               "RAYON_NUM_THREADS", "POLARS_MAX_THREADS", "TF_NUM_INTRAOP_THREADS", "MC_CORES"]
DROP_VARS = ["PYTHONPATH", "PYTHONHOME", "PYTHONSTARTUP", "R_HOME", "R_LIBS", "R_LIBS_USER", "R_PROFILE_USER",
             "CUDA_VISIBLE_DEVICES", "RUNNER_SITE"]   # RUNNER_SITE: site.yaml knows where the truth is
SECRET_RE = re.compile(r"(KEY|TOKEN|SECRET|PASSW)", re.I)
RUNNER_MANAGED_VARS = ("NUMBA_CACHE_DIR",)   # set by the runner (site numba_cache_dir or _work); a method file
                                             # value is ignored, so method files hold no per-user paths
EVAL_FILES = ("query_truth.csv", "label_map.json")   # evaluation files: never in an input dir
# Adapter-visible code must not name or locate the truth; every file of the run's code snapshot is scanned
TRUTH_ACCESS_RE = re.compile(r"query_truth|truth_(?:path|root|dir|manifest|type_counts)|TRUTH_FILE|derived/truth|"
                             r"[\[(]\s*['\"]evaluation['\"]|\$evaluation\b|"
                             r"['\"]truth['\"]|label_map\.json")   # also a quoted "truth" path part, the label map
DATASET_FILE_SUFFIXES = (".h5ad", ".h5", ".loom", ".rds", ".rda", ".zarr", ".csv", ".tsv", ".gz", ".mtx", ".txt")
SNAPSHOT_EXCLUDE = ("common/truth.py",)       # evaluation-side helper: never copied next to an adapter
GPU_MIN_MIB = 50.0                            # a GPU job whose tree never held more than this did not use the GPU


class RunnerError(Exception):
    def __init__(self, msg, code="usage"):
        super().__init__(msg)
        self.code = code


def say(msg, err=False):
    print(f"[runner {time.strftime('%H:%M:%S')}] {msg}", file=sys.stderr if err else sys.stdout, flush=True)


def now_iso():
    return dt.datetime.now().astimezone().isoformat(timespec="seconds")


# ============================================================================ config
_VAR = re.compile(r"\$\{([^}]+)\}")


def _lookup(ctx, key):
    if key.startswith("env:"):
        v = os.environ.get(key[4:])
        if v is None:
            raise RunnerError(f"environment variable {key[4:]} (placeholder ${{{key}}}) is not set")
        return v
    cur = ctx
    for part in key.split("."):
        if isinstance(cur, dict) and part in cur:
            cur = cur[part]
        else:
            raise RunnerError(f"unknown placeholder ${{{key}}} (not in site.yaml)")
    return cur


def interpolate(obj, ctx):
    """Replace ${a.b} (site keys) and ${env:VAR} in strings, recursively."""
    # A string that is exactly one placeholder takes the value's type (dict, list, number); otherwise the
    # placeholders are replaced as text. Repeated up to 20 times so a value may itself hold placeholders.
    if isinstance(obj, str):
        for _ in range(20):
            m = _VAR.fullmatch(obj)
            if m:
                val = _lookup(ctx, m.group(1))
                if not isinstance(val, str):
                    return interpolate(val, ctx)
                obj = val
                if not _VAR.search(obj):
                    return obj
                continue
            new = _VAR.sub(lambda mm: str(_lookup(ctx, mm.group(1))), obj)
            if new == obj:
                return new
            obj = new
        raise RunnerError(f"placeholder loop in '{obj}'")
    if isinstance(obj, dict):
        return {k: interpolate(v, ctx) for k, v in obj.items()}
    if isinstance(obj, list):
        return [interpolate(v, ctx) for v in obj]
    return obj


def deep_merge(a, b):
    out = copy.deepcopy(a) if isinstance(a, dict) else {}
    for k, v in (b or {}).items():
        out[k] = deep_merge(out.get(k), v) if isinstance(v, dict) and isinstance(out.get(k), dict) else copy.deepcopy(v)
    return out


def load_site(path=None) -> dict:
    p = Path(path or os.environ.get("RUNNER_SITE") or RUNNER_ROOT / "site.yaml")
    if not p.is_file():
        raise RunnerError(f"site file {p} not found: copy runner/site.example.yaml to runner/site.yaml and edit it")
    raw = yaml.safe_load(p.read_text()) or {}
    raw.setdefault("runner_root", str(RUNNER_ROOT))
    raw.setdefault("user", getpass.getuser())          # ${user} in site.yaml (e.g. numba_cache_dir)
    site = interpolate(raw, raw)
    for k in ("inputs_root", "reruns_root", "reruns_smoke_root"):
        if k not in site.get("paths", {}):
            raise RunnerError(f"site.yaml: paths.{k} is required")
    site.setdefault("conda_exe", shutil.which("conda") or "conda")
    site.setdefault("default_threads", 8)
    site.setdefault("default_gpu", 0)
    site.setdefault("gpus", [])
    site.setdefault("poll_interval_s", 1.0)
    site.setdefault("default_job_mem_gb", 16)   # job-list RAM gate for a method without resources.mem_gb
    site.setdefault("numba_cache_dir", None)     # null: <run_dir>/_work/numba_cache (per run)
    # max_load null: physical cores - threads (an SMT thread is not a full core); idle_cpu_max_pct null: no
    # idle check of the pinned CPUs
    site["timing"] = {"max_load": None, "require_pinned_cpus": True, "idle_cpu_max_pct": 10.0,
                      **(site.get("timing") or {})}
    site["_path"] = str(p.resolve())
    return site


def truth_root_of(site):
    """paths.truth_root (evaluation side), or None if the site does not set it."""
    t = (site.get("paths") or {}).get("truth_root")
    return Path(os.path.abspath(t)) if t else None


def code_store_root(site) -> Path:
    """paths.code_store_root; default <inputs_root>/../code_store."""
    c = (site.get("paths") or {}).get("code_store_root")
    return Path(os.path.abspath(c or Path(site["paths"]["inputs_root"]).parent / "code_store"))


def load_method(name: str, site: dict) -> dict:
    p = RUNNER_ROOT / "methods" / f"{name}.yaml"
    if not p.is_file():
        have = sorted(x.stem for x in (RUNNER_ROOT / "methods").glob("*.yaml") if x.stem != "_TEMPLATE")
        raise RunnerError(f"no method file {p} (have: {', '.join(have)})")
    raw = yaml.safe_load(p.read_text()) or {}
    if raw.get("name") != name:
        raise RunnerError(f"{p}: 'name' is {raw.get('name')!r}, expected {name!r}")
    raw = deep_merge(raw, (site.get("method_overrides") or {}).get(name))
    m = interpolate(raw, site)
    lang = m.get("language")
    if lang not in ("python", "R"):
        raise RunnerError(f"{p}: language must be 'python' or 'R', not {lang!r}")
    if not m.get("adapter"):
        raise RunnerError(f"{p}: 'adapter' is required")
    m.setdefault("env", None)
    m.setdefault("interpreter", "python" if lang == "python" else "Rscript")
    m.setdefault("launcher", "conda_run" if m["env"] else "direct")
    m.setdefault("interpreter_args", ["--no-init-file"] if lang == "R" else [])
    for k, d in (("r_libs_user", None), ("env_vars", {}), ("stochastic", False), ("gpu", False),
                 ("default_params", {}), ("smoke_params", {}), ("variants", {}), ("default_seeds", [0]),
                 ("threads", None), ("timeout_h", None), ("label_space", "reference"), ("resources", {})):
        if m.get(k) is None:
            m[k] = copy.deepcopy(d)
    m["variants"].setdefault("default", {"params": {}})
    if m["label_space"] not in ("reference", "reference_free"):
        raise RunnerError(f"method {name}: label_space must be 'reference' or 'reference_free'")
    if m["launcher"] not in ("conda_run", "direct"):
        raise RunnerError(f"{p}: launcher must be conda_run or direct")
    if m["launcher"] == "conda_run" and not m["env"]:
        raise RunnerError(f"{p}: launcher conda_run needs 'env' (a conda prefix)")
    m["_path"] = str(p)
    m["_sha256"] = mf.sha256_file(p)
    return m


def parse_value(s: str):
    try:
        return yaml.safe_load(s)
    except yaml.YAMLError:
        return s


def _apply_setting_overrides(params: dict, table, setting) -> tuple:
    """table = {fnmatch pattern on setting_id: {key: value}}: applied in file order, later matches win,
    values replace (no deep merge)."""
    import fnmatch
    applied = []
    if setting:
        for pat, over in (table or {}).items():
            if fnmatch.fnmatchcase(setting, pat):
                for k, v in (over or {}).items():
                    params[k] = copy.deepcopy(v)
                applied.append(pat)
    return params, applied


def _split_table(d) -> tuple:
    d = copy.deepcopy(d or {})
    return d, d.pop("setting_overrides", None) or {}


def resolve_params(m: dict, variant: str, smoke: bool, overrides: dict, setting=None,
                   applied_out: list | None = None) -> dict:
    """Precedence (low -> high):
        default_params < method-level setting_overrides (default_params.setting_overrides)
        < variant params < variant-level setting_overrides (variants.<v>.params.setting_overrides or
        variants.<v>.setting_overrides) < smoke_params < job/CLI overrides.
    A variant is an explicit choice, so a key it sets is never replaced by a method-level setting override.
    Setting overrides replace whole values; the other levels deep-merge. params.json holds the final values
    (no overrides table). applied_out gets the matched patterns: method-level as '<pattern>', variant-level
    as '<variant>:<pattern>'."""
    if variant not in m["variants"]:
        raise RunnerError(f"method {m['name']}: unknown variant {variant!r} (have {sorted(m['variants'])})")
    v = m["variants"][variant] or {}
    is_spec = isinstance(v, dict) and ("params" in v or "description" in v or "setting_overrides" in v)
    vparams = (v.get("params") or {}) if is_spec else v
    base, m_table = _split_table(m["default_params"])
    vp, v_table = _split_table(vparams)
    if is_spec and v.get("setting_overrides"):
        v_table = deep_merge(v_table, v["setting_overrides"])
    params, applied_m = _apply_setting_overrides(base, m_table, setting)
    params = deep_merge(params, vp)
    params, applied_v = _apply_setting_overrides(params, v_table, setting)
    if applied_out is not None:
        applied_out.extend(applied_m + [f"{variant}:{p}" for p in applied_v])
    if smoke:
        sp_, s_table = _split_table(m["smoke_params"])
        params = deep_merge(params, sp_)
        params, applied_s = _apply_setting_overrides(params, s_table, setting)
        if applied_out is not None:
            applied_out.extend(f"smoke:{p}" for p in applied_s)
    return deep_merge(params, overrides)


def job_needs_gpu(m: dict, params: dict) -> bool:
    """A GPU method runs on CPU when its resolved params say device: cpu (e.g. Tangram kidney)."""
    return bool(m["gpu"]) and str(params.get("device", "")).lower() != "cpu"


def job_resource(m: dict, setting, key: str):
    """(value, source) of a `resources:` key for a setting: resources.<key>, replaced by the last matching
    resources.setting_overrides.<pattern>.<key>. (None, None) if the method file does not set it."""
    import fnmatch
    r = m.get("resources") or {}
    val, src = r.get(key), (f"resources.{key}" if r.get(key) is not None else None)
    for pat, over in (r.get("setting_overrides") or {}).items():
        if setting and fnmatch.fnmatchcase(setting, pat) and (over or {}).get(key) is not None:
            val, src = over[key], f"resources.setting_overrides[{pat!r}].{key}"
    return val, src


def job_mem_gb(m: dict, setting, site=None, smoke=False) -> tuple:
    """(expected peak RAM in GB, source) for the job-list scheduler: method file `resources: {mem_gb: X,
    setting_overrides: {pattern: {mem_gb: Y}}}`; a method without it gets site default_job_mem_gb (and a
    warning), so no job is ever scheduled as if it needed nothing. A --smoke job runs on the small smoke/
    subset, so the full-size mem_gb does not apply: it uses resources.smoke_mem_gb, else site default_job_mem_gb."""
    if smoke:
        val, src = job_resource(m, setting, "smoke_mem_gb")
        if val is None:
            return float((site or {}).get("default_job_mem_gb") or 16), "smoke: site.default_job_mem_gb"
        return float(val), "smoke: " + src
    val, src = job_resource(m, setting, "mem_gb")
    if val is None:
        return float((site or {}).get("default_job_mem_gb") or 16), "site.default_job_mem_gb (method has no resources.mem_gb)"
    return float(val), src


def job_timeout_h(m: dict, setting, job_timeout_h=None) -> tuple:
    """(timeout in h or None, source): job/CLI --timeout-h > resources.setting_overrides match > method
    timeout_h > resources.timeout_h."""
    if job_timeout_h is not None:
        return float(job_timeout_h), "job/CLI"
    val, src = job_resource(m, setting, "timeout_h")
    if src and src.startswith("resources.setting_overrides"):
        return float(val), src
    if m.get("timeout_h") is not None:
        return float(m["timeout_h"]), "method timeout_h"
    return (float(val), src) if val is not None else (None, None)


def parse_seeds(s, m) -> list:
    if s is None or str(s).strip() == "":
        return [int(x) for x in m["default_seeds"]]
    return [int(x) for x in str(s).split(",") if x.strip() != ""]


def parse_cpus(s):
    if not s:
        return None
    out = set()
    for part in str(s).split(","):
        if "-" in part:
            a, b = part.split("-")
            out.update(range(int(a), int(b) + 1))
        elif part.strip():
            out.add(int(part))
    return sorted(out)


def parse_gpu(s):
    if s is None:
        return None
    s = str(s).strip()
    if s.lower() in ("", "none", "cpu", "-1"):
        return []
    return [int(x) for x in s.split(",")]


# ============================================================================ inputs
def input_dir_for(site, setting, smoke, inputs_root=None) -> Path:
    d = Path(os.path.abspath(inputs_root or site["paths"]["inputs_root"])) / setting
    return d / "smoke" if smoke else d


def reruns_root(site, smoke, out_root=None) -> Path:
    """site paths.reruns_root / reruns_smoke_root; with --out-root X: X, and X/_smoke for smoke runs."""
    if out_root:
        return Path(os.path.abspath(out_root)) / ("_smoke" if smoke else "")
    return Path(os.path.abspath(site["paths"]["reruns_smoke_root" if smoke else "reruns_root"]))


def variant_dir(variant: str, params: dict) -> str:
    """Run-dir name of a variant. A non-default spatial_mode (the spatial ablation that tests whether a
    method uses the coordinates) is always part of the path, so real / none / permuted runs of the same
    variant never share a directory."""
    mode = (params or {}).get("spatial_mode")
    if mode in (None, "", "real") or "spatial" in variant.lower():
        return variant
    return f"{variant}+spatial_{mode}"


SNAPSHOT_DIRS = ("common", "adapters")   # copied into each run; adapters source only these via RUNNER_ROOT


def snapshot_files() -> list:
    """Runner code an adapter can load (common/*, adapters/* incl. _lib/), relative to RUNNER_ROOT.
    common/truth.py (evaluation side) is never included."""
    out = []
    for d in SNAPSHOT_DIRS:
        for f in sorted((RUNNER_ROOT / d).rglob("*")):
            if f.is_file() and "__pycache__" not in f.parts and not f.name.endswith((".pyc", ".Rhistory")):
                rel = f.relative_to(RUNNER_ROOT)
                if rel.as_posix() not in SNAPSHOT_EXCLUDE:
                    out.append(rel)
    return out


def dataset_literals(site, basenames=True) -> list:
    """Strings that must not appear in adapter-visible code, job params or env_vars, because the labelled
    source datasets hold the truth of the query cells: every configured source-dataset path (site.yaml
    datasets:, runner/settings/_datasets.yaml), except paths that contain the runner itself; with
    basenames=True also the file names of those that are files (e.g. MERFISH_spinal_cord_resolved_0718.h5ad);
    and the truth root. Sorted, longest first."""
    vals = [v for v in (site.get("datasets") or {}).values() if isinstance(v, str)]
    fb = RUNNER_ROOT / "settings" / "_datasets.yaml"
    if fb.is_file():
        try:
            vals += [v for v in ((yaml.safe_load(fb.read_text()) or {}).get("datasets") or {}).values()
                     if isinstance(v, str)]
        except yaml.YAMLError:
            pass
    rr = str(RUNNER_ROOT.resolve())
    out = set()
    for v in vals:
        p = v.rstrip("/")
        if len(p) < 6 or "${" in p or rr == p or rr.startswith(p + "/"):
            continue
        out.add(p)
        if basenames and Path(p).suffix.lower() in DATASET_FILE_SUFFIXES and len(Path(p).name) >= 8:
            out.add(Path(p).name)
    tr = truth_root_of(site)
    if tr:
        out.add(str(tr))
    return sorted(out, key=lambda x: (-len(x), x))


def scan_truth_access(root: Path, rels, literals=()) -> list:
    """Lines of adapter-visible code that name the truth or its location (TRUTH_ACCESS_RE), or contain one of
    `literals` (dataset_literals: source-dataset paths and file names, the truth root). Every file of the
    snapshot is scanned (adapter, adapters/_lib/*, common/*), not only the adapter."""
    hits = []
    lits = [x for x in literals if x]
    for rel in rels:
        try:
            txt = (Path(root) / rel).read_text(errors="replace")
        except OSError:
            continue
        for i, ln in enumerate(txt.splitlines(), 1):
            mt = TRUTH_ACCESS_RE.search(ln)
            if mt:
                hits.append(f"{Path(rel).as_posix()}:{i}: '{mt.group(0)}'")
                continue
            for x in lits:
                if x in ln:
                    hits.append(f"{Path(rel).as_posix()}:{i}: source dataset / truth location '{x}'")
                    break
    return hits


def job_value_problems(m: dict, params: dict, literals) -> list:
    """Resolved params and method env_vars values that contain a dataset path/name or the truth root."""
    lits = [x for x in literals if x]
    out = []

    def walk(o, path):
        if isinstance(o, dict):
            for k, v in o.items():
                walk(v, f"{path}.{k}")
        elif isinstance(o, (list, tuple)):
            for i, v in enumerate(o):
                walk(v, f"{path}[{i}]")
        elif isinstance(o, str):
            hit = next((x for x in lits if x in o), None)
            if hit:
                out.append(f"{path} = {o!r} contains '{hit}'")
    walk(params, "params")
    walk(m.get("env_vars") or {}, "env_vars")
    return out


def check_job_values(m, params, literals, label=""):
    bad = job_value_problems(m, params, literals)
    if bad:
        raise RunnerError(f"{label}: job parameters name a source dataset or the truth location (SPEC rule 2; an "
                          "adapter reads only its input dir):\n  " + "\n  ".join(bad[:10]), "input_rejected")


def public_job_record(rec: dict) -> dict:
    """job.json as the adapter may see it before it exits: without the site file (site.yaml names the truth
    root and the dataset paths). The full record is written after the adapter has exited."""
    r = copy.deepcopy(rec)
    run = r.get("runner") or {}
    if "site_file" in run:
        run["site_file"] = "(recorded after the adapter exits)"
    argv = list(run.get("argv") or [])
    for i, a in enumerate(argv[:-1]):
        if a == "--site":
            argv[i + 1] = "<site.yaml>"
    if argv:
        run["argv"] = argv
        run["command_str"] = shlex.join([sys.executable, *argv])
    return r


def code_fingerprint(files_sha256: dict, adapter_rel: str):
    """sha256 over the files this adapter can execute (itself, adapters/_lib/*, common/*), for the stale check."""
    if not files_sha256:
        return None
    sub = {k: v for k, v in files_sha256.items()
           if k == adapter_rel or k.startswith(("common/", "adapters/_lib/")) and k not in SNAPSHOT_EXCLUDE}
    return cs.snapshot_id(sub)


def make_snapshot(dest: Path) -> dict:
    """Copy the adapter-visible runner code into the run's work dir and return {relpath: sha256}.
    The adapter executes from this copy, so editing adapters during a run cannot affect it."""
    shas = {}
    for rel in snapshot_files():
        src, dst = RUNNER_ROOT / rel, dest / rel
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(src, dst)
        shas[str(rel)] = mf.sha256_file(dst)
    return shas


def run_dir_for(site, setting, method, variant, seed, smoke, out_root=None) -> Path:
    return reruns_root(site, smoke, out_root) / setting / method / variant / f"seed_{seed}"


def _read_elem():
    try:
        from anndata.io import read_elem
    except ImportError:  # anndata < 0.11
        from anndata.experimental import read_elem
    return read_elem


_OBS_CACHE: dict = {}


def input_facts(input_dir: Path) -> dict:
    """query cell IDs, query obs (for the truth check), obsm keys, reference types. Cached per dir."""
    key = str(input_dir.resolve())
    if key in _OBS_CACHE:
        return _OBS_CACHE[key]
    import h5py
    read_elem = _read_elem()
    try:
        qp = mf.resolve(input_dir, "query.h5ad")
        rp = mf.resolve(input_dir, "ref.h5ad")
    except FileNotFoundError as e:
        raise RunnerError(str(e), "input_rejected")
    with h5py.File(qp, "r") as f:
        qobs = read_elem(f["obs"])
        obsm_keys = list(f["obsm"].keys()) if "obsm" in f else []
    with h5py.File(rp, "r") as f:
        g = f["obs"]
        if rio.LABEL_KEY not in g:
            raise RunnerError(f"{rp}: obs has no '{rio.LABEL_KEY}'", "input_rejected")
        lab = read_elem(g[rio.LABEL_KEY])
    import pandas as pd
    ref_types = rio.reference_types(pd.DataFrame({rio.LABEL_KEY: pd.Series(lab).astype(str).values}))
    facts = {"query_obs": qobs, "query_cells": [str(x) for x in qobs.index], "obsm_keys": obsm_keys,
             "ref_types": ref_types}
    _OBS_CACHE[key] = facts
    return facts


def check_inputs(input_dir: Path, language: str, verify_level: str, site=None) -> dict:
    """Manifest (md5) + truth-free input tree + truth-free query. Raises RunnerError('manifest'|'input_rejected')."""
    required = PY_REQUIRED + (R_REQUIRED if language == "R" else [])
    try:
        vsum = mf.verify_manifest(input_dir, level=verify_level, required=required)
    except mf.ManifestError as e:
        raise RunnerError(str(e), "manifest")
    tprob = mf.truth_free_problems(input_dir, truth_root_of(site or {}),
                                   forbidden=dataset_literals(site or {}, basenames=False))
    if tprob:
        raise RunnerError(
            f"input REJECTED ({input_dir}): the input tree carries evaluation data or locates a labelled source "
            f"dataset (SPEC rule 2):\n  - " + "\n  - ".join(tprob[:10])
            + "\nRe-export it (python runner/inputs/export_inputs.py --setting <id>): the exporter moves the truth "
              "and the source records to site.yaml paths.truth_root without touching the data files.", "input_rejected")
    if vsum.get("unlisted"):
        say(f"WARNING: {input_dir}: file(s) not listed in manifest.json (not verified): {vsum['unlisted'][:8]}", err=True)
    facts = input_facts(input_dir)
    try:
        rio.check_query_no_truth(facts["query_obs"], facts["ref_types"], obsm_keys=facts["obsm_keys"])
        if language == "R":
            import pandas as pd
            qcsv = pd.read_csv(mf.resolve(input_dir, "mtx/query_obs.csv"), dtype=str, keep_default_na=False)
            rio.check_query_no_truth(qcsv.iloc[:, 1:], facts["ref_types"])
    except rio.InputError as e:
        raise RunnerError(f"input REJECTED ({input_dir}): {e}", "input_rejected")
    return vsum


# ============================================================================ outputs
def validate_outputs(run_dir: Path, facts: dict, label_space: str = "reference") -> dict:
    import pandas as pd
    problems, warnings, info = [], [], {}
    q = pd.Index(facts["query_cells"])
    pred_p = run_dir / "pred.csv"
    if not pred_p.is_file():
        problems.append("pred.csv missing")
    else:
        try:
            df = pd.read_csv(pred_p, dtype=str, keep_default_na=False, na_values=[""])
            if list(df.columns[:2]) != ["cell_id", "pred_label"]:
                problems.append(f"pred.csv header must be cell_id,pred_label (is {list(df.columns)})")
            else:
                if df["pred_label"].isna().any():
                    problems.append(f"pred.csv has {int(df['pred_label'].isna().sum())} empty labels "
                                    f"(write '{rio.UNASSIGNED}')")
                v = rio.validate_pred(df[["cell_id", "pred_label"]], q,
                                      None if label_space == "reference_free" else facts["ref_types"])
                info["n_cells"] = len(v)
                info["n_unassigned"] = int((v["pred_label"] == rio.UNASSIGNED).sum())
                info["n_pred_types"] = int(v["pred_label"].nunique())
        except (rio.OutputError, pd.errors.ParserError, ValueError) as e:
            problems.append(f"pred.csv: {e}")
    pp = run_dir / "probs.csv"
    if pp.is_file():
        try:
            head = pd.read_csv(pp, nrows=0).columns.tolist()
            if not head or head[0] != "cell_id":
                problems.append("probs.csv: first column must be cell_id")
            extra = [] if label_space == "reference_free" else sorted(set(head[1:]) - set(facts["ref_types"]))
            if extra:
                problems.append(f"probs.csv columns not in the reference types: {extra[:10]}")
            ids = pd.read_csv(pp, usecols=[0], dtype=str, keep_default_na=False).iloc[:, 0]
            bad = pd.Index(ids).difference(q)
            if len(bad):
                problems.append(f"probs.csv has {len(bad)} cell_id(s) not in the query")
            info["probs_cols"] = len(head) - 1
        except (pd.errors.ParserError, ValueError) as e:
            problems.append(f"probs.csv: {e}")
    npth = run_dir / "native.csv"
    if npth.is_file():
        ids = pd.read_csv(npth, usecols=[0], dtype=str, keep_default_na=False).iloc[:, 0]
        if len(pd.Index(ids).difference(q)):
            problems.append("native.csv has cell_id(s) not in the query")
    if not (run_dir / "versions.json").is_file():
        warnings.append("versions.json missing")
    return {"ok": not problems, "problems": problems, "warnings": warnings, **info}


def check_done(run_dir: Path, facts: dict, label_space: str = "reference"):
    rt, pred = run_dir / "runtime.json", run_dir / "pred.csv"
    if not (rt.is_file() and pred.is_file()):
        return False, "not run"
    try:
        r = json.loads(rt.read_text())
    except json.JSONDecodeError:
        return False, "runtime.json unreadable"
    if r.get("status") != "ok":
        return False, f"previous status {r.get('status')!r}"
    v = validate_outputs(run_dir, facts, label_space)
    if not v["ok"]:
        return False, "previous outputs invalid: " + "; ".join(v["problems"])
    return True, "done"


def _data_files(files):
    """Input file md5s without the evaluation files. Inputs exported by older versions of the exporter still
    listed them; leaving them out keeps the stale check from flagging runs made from such inputs."""
    return {k: v for k, v in (files or {}).items() if Path(k).name not in EVAL_FILES} if files is not None else None


def job_fingerprint(rec: dict) -> dict:
    """What a finished run depends on (params, adapter, input md5s, env, code), read from its job.json; a
    skipped job compares it with the current job and warns if they differ."""
    snap = (rec.get("runner_snapshot") or {}).get("files_sha256")
    rel = None
    if rec.get("adapter", {}).get("path"):
        try:
            rel = Path(rec["adapter"]["path"]).resolve().relative_to(RUNNER_ROOT.resolve()).as_posix()
        except ValueError:
            rel = None
    return {"params": rec.get("params"), "adapter_sha256": rec.get("adapter", {}).get("sha256"),
            "input_files": _data_files(rec.get("input", {}).get("files")), "env": rec.get("env", {}).get("prefix"),
            "interpreter": rec.get("env", {}).get("interpreter"),
            "code_sha256": code_fingerprint(snap, rel) if (snap and rel) else None}


# ============================================================================ command + env
def _conda_history_sha(prefix):
    h = Path(prefix) / "conda-meta" / "history"
    return mf.sha256_file(h) if h.is_file() else None


def build_command(m, site, adapter: Path, input_dir: Path, run_dir: Path, seed, threads):
    args = ["--input", str(input_dir), "--out", str(run_dir), "--seed", str(seed),
            "--params", str(run_dir / "params.json"), "--threads", str(threads)]
    interp, iargs = m["interpreter"], list(m["interpreter_args"])
    env = m["env"]
    if env and not (Path(env) / "conda-meta").is_dir():
        raise RunnerError(f"method {m['name']}: env {env} is not a conda prefix (no conda-meta/)")
    if m["launcher"] == "conda_run":
        exe_in_env = interp if os.path.isabs(interp) else os.path.join(env, "bin", interp)
        if not os.path.exists(exe_in_env):
            raise RunnerError(f"method {m['name']}: {exe_in_env} not found")
        conda = site["conda_exe"]
        if not (os.path.isabs(conda) and os.path.exists(conda)) and not shutil.which(conda):
            raise RunnerError(f"conda executable {conda!r} not found (site.yaml conda_exe)")
        cmd = [conda, "run", "-p", env, "--no-capture-output", interp, *iargs, str(adapter), *args]
        exe = exe_in_env
    else:
        if os.path.isabs(interp):
            exe = interp
        elif env:
            exe = os.path.join(env, "bin", interp)
        else:
            exe = shutil.which(interp)
        if not exe or not os.path.exists(exe):
            raise RunnerError(f"method {m['name']}: interpreter {interp!r} not found")
        cmd = [exe, *iargs, str(adapter), *args]
    return cmd, exe


def child_env(m, seed, threads, gpus, run_dir, input_dir, site=None, needs_gpu=None, applied=None):
    """The adapter's environment. Returns (env, record for job.json, removed vars, ignored method env_vars)."""
    site = site or {}
    env = dict(os.environ)
    removed = [k for k in DROP_VARS if k in env]
    for k in removed:
        env.pop(k)
    setv = {k: str(threads) for k in THREAD_VARS}
    setv.update({
        "CUDA_DEVICE_ORDER": "PCI_BUS_ID",      # --gpu k == nvidia-smi index k
        "CUDA_VISIBLE_DEVICES": ",".join(map(str, gpus)) if (m["gpu"] and gpus) else "",
        "PYTHONNOUSERSITE": "1", "PYTHONUNBUFFERED": "1", "PYTHONHASHSEED": str(seed),
        "MPLBACKEND": "Agg",
        "RUNNER_ROOT": str(RUNNER_ROOT), "RUNNER_SEED": str(seed), "RUNNER_THREADS": str(threads),
        "RUNNER_RUN_DIR": str(run_dir), "RUNNER_INPUT": str(input_dir), "RUNNER_METHOD": m["name"],
        "RUNNER_LABEL_SPACE": m["label_space"],
        "RUNNER_REQUIRE_CUDA": "1" if (needs_gpu if needs_gpu is not None else (m["gpu"] and gpus)) else "0",
        "RUNNER_SETTING_OVERRIDES_APPLIED": json.dumps(list(applied or [])),
    })
    if m["r_libs_user"]:
        if not Path(m["r_libs_user"]).is_dir():
            raise RunnerError(f"method {m['name']}: R_LIBS_USER {m['r_libs_user']} does not exist")
        setv["R_LIBS_USER"] = m["r_libs_user"]
    if m["launcher"] == "direct" and m["env"]:
        setv["PATH"] = os.path.join(m["env"], "bin") + os.pathsep + env.get("PATH", "")
    method_vars = {k: str(v) for k, v in (m["env_vars"] or {}).items()}
    ignored = {k: method_vars.pop(k) for k in list(method_vars) if k in RUNNER_MANAGED_VARS}
    setv.update(method_vars)
    setv["NUMBA_CACHE_DIR"] = str(site.get("numba_cache_dir") or Path(run_dir) / "_work" / "numba_cache")
    if "R_PARALLEL_PORT" not in method_vars:
        setv["R_PARALLEL_PORT"] = str(free_port())   # unique per job (parallel::makeCluster)
    env.update(setv)
    record = {k: ("<redacted>" if SECRET_RE.search(k) else v) for k, v in setv.items() if k != "PATH"}
    return env, record, removed, ignored


def free_port(lo=11000, span=20000) -> int:
    """A TCP port that is free now, starting at lo + (pid % span): R's parallel picks its PSOCK port from the
    RNG, so concurrent R jobs seeded alike collide; the runner exports R_PARALLEL_PORT per job instead."""
    import socket as _s
    start = os.getpid() % span
    for k in range(span):
        port = lo + (start + k) % span
        with _s.socket(_s.AF_INET, _s.SOCK_STREAM) as sock:
            try:
                sock.bind(("", port))
                return port
            except OSError:
                continue
    raise RunnerError(f"no free TCP port in {lo}-{lo + span - 1} for R_PARALLEL_PORT")


def mem_budget_gb(opts) -> float:
    """RAM budget for the jobs of this runner: --max-mem-gb, else 90% of the host's RAM (0 = no gate)."""
    if getattr(opts, "max_mem_gb", None) is not None:
        return float(opts.max_mem_gb)
    try:
        return 0.9 * mon.psutil.virtual_memory().total / 2**30
    except Exception:  # noqa: BLE001
        return 0.0


def env_exports(prefix) -> dict:
    """sha256 of the env's explicit exports kept in runner/envs/<env name>.*, so job.json records which env
    specification the run used."""
    if not prefix:
        return {}
    name = Path(prefix).name
    return {f.relative_to(RUNNER_ROOT).as_posix(): mf.sha256_file(f)
            for f in sorted((RUNNER_ROOT / "envs").glob(f"{name}.*")) if f.is_file()}


def wait_for_idle_gpus(candidates, need=1, max_wait_h=None, label="") -> tuple:
    """--exclusive: wait until `need` of the candidate GPUs have no compute process (any user) and < 500 MiB
    used. Returns (idle gpus, waited_s); after max_wait_h the busy candidates are returned (timing not clean)."""
    t0 = time.time()
    last_log = 0.0
    while True:
        busy = mon.gpu_busy(candidates)
        idle = [g for g in candidates if g not in busy]
        if len(idle) >= need:
            return idle[:need], round(time.time() - t0, 1)
        waited = time.time() - t0
        if max_wait_h is not None and waited > max_wait_h * 3600:
            say(f"--exclusive: GPUs {candidates} still busy after {max_wait_h} h; starting {label} anyway "
                "(timing will not be clean)", err=True)
            return list(candidates)[:need], round(waited, 1)
        if waited - last_log >= 600 or last_log == 0.0:
            say(f"--exclusive: waiting for an idle GPU among {candidates} for {label} (busy: {busy})")
            last_log = waited or 1e-9
        time.sleep(15)


# ============================================================================ single job
class Job:
    def __init__(self, method, setting, seed, variant="default", smoke=False, threads=None, gpu=None,
                 params=None, timeout_h=None, cpus=None):
        self.method, self.setting, self.seed, self.variant = method, setting, int(seed), variant or "default"
        self.smoke, self.threads, self.gpu, self.params = bool(smoke), threads, gpu, params or {}
        self.timeout_h, self.cpus = timeout_h, cpus

    def label(self):
        return f"{self.method}/{self.setting}/{self.variant}/seed_{self.seed}" + (" [smoke]" if self.smoke else "")


def _lock(run_dir: Path):
    """Create run_dir/.lock ("host pid"). A lock left by a dead process on this host is removed once and
    retaken; any other existing lock stops the job."""
    lk = run_dir / ".lock"
    host = socket.gethostname()
    for _ in range(2):
        try:
            fd = os.open(lk, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
            os.write(fd, f"{host} {os.getpid()}\n".encode())
            os.close(fd)
            return lk
        except FileExistsError:
            try:
                h, pid = lk.read_text().split()
                if h == host and not mon.psutil.pid_exists(int(pid)):
                    lk.unlink()
                    continue
            except (ValueError, OSError):
                pass
            raise RunnerError(f"{run_dir} is locked by another runner ({lk.read_text().strip()}); "
                              f"delete {lk} if that run is dead")
    raise RunnerError(f"could not lock {run_dir}")


def _clean_run_dir(run_dir: Path):
    for f in OUTPUT_FILES:
        (run_dir / f).unlink(missing_ok=True)
    log = run_dir / "run.log"
    if log.exists():
        os.replace(log, run_dir / "run.log.prev")
    shutil.rmtree(run_dir / "_work", ignore_errors=True)


def _dir_listing(d: Path, limit=50):
    files, total = [], 0
    for p in sorted(d.rglob("*")):
        if p.is_file():
            s = p.stat().st_size
            total += s
            if len(files) < limit:
                files.append(f"{p.relative_to(d)} ({s} B)")
    return files, total


def _redacted_method(m: dict) -> dict:
    out = {k: copy.deepcopy(v) for k, v in m.items() if not k.startswith("_")}
    out["env_vars"] = {k: ("<redacted>" if SECRET_RE.search(k) else v) for k, v in (out.get("env_vars") or {}).items()}
    return out


def _dump_runtime(rt: dict) -> str:
    """indent=2, but the timeline as one compact [t, rss_mib, gpu_mib] triple per line."""
    tl = rt.pop("timeline_t_rss_gpu", [])
    txt = json.dumps(rt, indent=2)
    rows = ",\n    ".join(json.dumps(r) for r in tl)
    # txt ends with "\n}": cut it and append the timeline as the last key
    return txt[:-2] + f',\n  "timeline_t_rss_gpu": [\n    {rows}\n  ]\n}}\n'



def write_coord_perm(run_dir: Path, query_cells, seed: int) -> Path:
    """Permuted-coordinates control of the spatial ablation (spatial_mode: permuted), with the same
    permutation as the GraphST coordinate-permutation ablation script:
    perm = numpy.random.default_rng(seed).permutation(n); query cell i receives the coordinates of
    cell perm[i]. Written once per run so Python and R adapters apply the identical permutation
    (common/io.py and common/io.R read it via RUNNER_COORD_PERM)."""
    import numpy as np
    perm = np.random.default_rng(int(seed)).permutation(len(query_cells))
    p = run_dir / "coord_perm.tsv"
    with open(p, "w") as fh:
        fh.write("cell_id\tcoords_from\n")
        for i, j in enumerate(perm):
            fh.write(f"{query_cells[i]}\t{query_cells[j]}\n")
    return p

def pinned_cpus_busy(cpus, interval=1.0) -> dict:
    """How busy the job's pinned CPUs and their SMT siblings are just before launch (pinning does not keep
    other users' threads off them): psutil.cpu_percent over `interval` s. Siblings from
    /sys/.../topology/thread_siblings_list."""
    allc = set(cpus)
    for c in cpus:
        try:
            allc |= set(parse_cpus(Path(f"/sys/devices/system/cpu/cpu{c}/topology/thread_siblings_list")
                                   .read_text().strip()))
        except (OSError, ValueError):
            pass
    try:
        pct = mon.psutil.cpu_percent(interval=interval, percpu=True)
    except Exception as e:  # noqa: BLE001
        return {"cpus": sorted(allc), "error": repr(e)}
    vals = [pct[c] for c in sorted(allc) if c < len(pct)]
    return {"cpus": sorted(allc), "n_siblings_added": len(allc) - len(set(cpus)), "interval_s": interval,
            "mean_busy_pct": round(sum(vals) / len(vals), 1) if vals else None,
            "max_busy_pct": max(vals) if vals else None}


def timing_verdict(res: dict, job, opts, needs_gpu: bool, threads: int, site: dict, cpu_idle=None) -> dict:
    """runtime.json 'timing': is this wall time comparable with other methods' (SPEC.md, "Timing protocol")?
    clean = every applicable criterion holds: --exclusive, pinned CPUs, no other runner job seen, no other
    process on the job's GPU (and co-tenancy could be checked), background load <= max_load at launch (default:
    physical cores - threads) and <= physical cores during the run, pinned CPUs + SMT siblings idle before
    launch. A criterion that does not apply is None and does not count."""
    hl, co = res.get("host_load") or {}, res.get("contention") or {}
    n_log = hl.get("n_cpus_logical") or os.cpu_count() or 1
    n_phys = hl.get("n_cpus_physical") or n_log
    tcfg = site.get("timing") or {}
    max_bg = float(tcfg["max_load"]) if tcfg.get("max_load") is not None else max(1.0, float(n_phys - threads))
    run_max = float(n_phys)
    idle_max = tcfg.get("idle_cpu_max_pct")
    if not job.cpus or idle_max is None:
        idle_ok = None
    else:
        busy = (cpu_idle or {}).get("mean_busy_pct")
        idle_ok = busy is not None and busy <= float(idle_max)
    crit = {
        "exclusive_mode": bool(getattr(opts, "exclusive", False)),
        "cpus_pinned": bool(job.cpus) if tcfg.get("require_pinned_cpus", True) else None,
        "no_other_runner_jobs": co.get("other_runner_jobs_max") == 0,
        # a GPU job whose co-tenancy could not be checked (nvidia-smi unavailable) is not clean
        "no_gpu_cotenants": (bool(co.get("gpu_cotenant_checked")) and co.get("gpu_cotenant_procs_max") == 0)
        if needs_gpu else None,
        "background_load_ok": (hl.get("load1_start") is not None and hl["load1_start"] <= max_bg
                               and (hl.get("load1_max") or 0) <= run_max),
        "pinned_cpus_idle": idle_ok,
    }
    failed = [k for k, v in crit.items() if v is False]
    return {"clean": not failed, "failed": failed, "criteria": crit,
            "thresholds": {"max_background_load1": max_bg, "max_load1_during_run": run_max,
                           "n_cpus_physical": n_phys, "n_cpus_logical": n_log,
                           "max_load_source": "site timing.max_load" if tcfg.get("max_load") is not None
                           else "physical cores - threads",
                           "idle_cpu_max_pct": idle_max},
            "pinned_cpus_before_launch": cpu_idle,
            "protocol": "run.py --joblist ... --exclusive --pin-cpus (SPEC 'Timing protocol')"}


def _adapter_start(path: Path):
    """Epoch time the adapter wrote when it first loaded io.py / io.R (None if it never did); the file is
    removed after reading. Used for launcher_overhead_s."""
    try:
        t = float(path.read_text().split()[0])
        path.unlink()
        return t
    except (OSError, ValueError, IndexError):
        return None


def _tree_rss_gb(pid) -> float:
    """RSS (GB) of a process and all its descendants now; 0 if it is gone."""
    try:
        pr = mon.psutil.Process(pid)
        procs = [pr, *pr.children(recursive=True)]
    except mon.psutil.Error:
        return 0.0
    tot = 0
    for x in procs:
        try:
            tot += x.memory_info().rss
        except mon.psutil.Error:
            pass
    return tot / 2**30


def _too_big_msg(items, budget) -> str:
    tot = mon.psutil.virtual_memory().total / 2**30
    return (f"REFUSED: {len(items)} job(s) expect more RAM than this machine can give "
            f"(host {tot:.0f} GB, budget {budget:.0f} GB = --max-mem-gb or 90% of RAM):\n  "
            + "\n  ".join(f"{lab}: {g:g} GB ({src})" for lab, g, src in items[:20])
            + "\nRun them on a larger machine, or raise --max-mem-gb if the resources.mem_gb "
              "estimate is too high (--max-mem-gb 0 disables the RAM gate).")


def run_job(job: Job, site: dict, opts) -> int:
    m = load_method(job.method, site)
    applied_overrides: list = []
    params = resolve_params(m, job.variant, job.smoke, job.params, setting=job.setting,
                            applied_out=applied_overrides)
    threads = int(job.threads or m["threads"] or site["default_threads"])
    needs_gpu = job_needs_gpu(m, params)
    gpus = job.gpu if job.gpu is not None else ([int(site["default_gpu"])] if needs_gpu else [])
    if not needs_gpu:
        gpus = []
    input_dir = input_dir_for(site, job.setting, job.smoke, opts.inputs_root)
    run_dir = run_dir_for(site, job.setting, job.method, variant_dir(job.variant, params), job.seed, job.smoke,
                          opts.out_root)
    adapter = (RUNNER_ROOT / m["adapter"]).resolve()
    if not adapter.is_file():
        raise RunnerError(f"adapter {adapter} not found")
    adapter_rel = adapter.relative_to(RUNNER_ROOT.resolve()).as_posix()
    literals = dataset_literals(site)
    check_job_values(m, params, literals, job.label())
    hits = scan_truth_access(RUNNER_ROOT, snapshot_files(), literals)
    if hits:
        raise RunnerError("adapter-visible code (adapters/, adapters/_lib/, common/) names the truth or its location; "
                          "adapters must never read the truth (SPEC rule 2):\n  " + "\n  ".join(hits[:10]),
                          "input_rejected")
    if not input_dir.is_dir():
        raise RunnerError(f"input dir {input_dir} does not exist (export it first)", "input_rejected")

    vsum = check_inputs(input_dir, m["language"], opts.verify, site)
    facts = input_facts(input_dir)
    timeout_h, timeout_src = job_timeout_h(m, job.setting, job.timeout_h)
    mem_gb, mem_src = job_mem_gb(m, job.setting, site, smoke=job.smoke)
    gpu_mem_gb = None if job.smoke else job_resource(m, job.setting, "gpu_mem_gb")[0]
    budget = mem_budget_gb(opts)

    if not opts.force:
        done, why = check_done(run_dir, facts, m["label_space"])
        if done:
            try:
                old = json.loads((run_dir / "job.json").read_text())
            except (OSError, json.JSONDecodeError):
                old = {}
            say(f"{'DRY-RUN: would ' if opts.dry_run else ''}SKIP {job.label()}: already done ({run_dir}); "
                "--force to rerun")
            old_fp = job_fingerprint(old)
            new_fp = {"params": params, "adapter_sha256": mf.sha256_file(adapter),
                      "input_files": _data_files(vsum["files"])}
            if old_fp.get("code_sha256"):
                new_fp["code_sha256"] = code_fingerprint(
                    {r.as_posix(): mf.sha256_file(RUNNER_ROOT / r) for r in snapshot_files()}, adapter_rel)
            stale = [k for k in new_fp if old_fp.get(k) != new_fp[k]]
            if stale:
                say(f"  WARNING: the finished run differs from the current job in {stale}; "
                    "rerun with --force if that matters", err=True)
            return EXIT["skipped"]
    if budget and mem_gb > budget:   # after skip-if-done: a finished job is skipped, not refused (as in a job list)
        raise RunnerError(_too_big_msg([(job.label(), mem_gb, mem_src)], budget), "usage")

    # The adapter runs from a copy of the runner code inside the run dir; RUNNER_ROOT points there, so the
    # helpers it sources (common/, adapters/_lib/) come from the same copy.
    snap_root = run_dir / "_work" / "runner_snapshot"
    snap_adapter = snap_root / adapter_rel
    cmd, exe = build_command(m, site, snap_adapter, input_dir, run_dir, job.seed, threads)
    env, env_record, removed, ignored = child_env(m, job.seed, threads, gpus, run_dir, input_dir, site, needs_gpu,
                                                  applied_overrides)
    env["RUNNER_ROOT"] = str(snap_root)
    env_record["RUNNER_ROOT"] = str(snap_root)
    store_root = code_store_root(site)
    runner_files = {f: mf.sha256_file(RUNNER_ROOT / f) for f in
                    ("run.py", "monitor.py", "manifest.py", "code_store.py", "common/io.py", "common/io.R")
                    if (RUNNER_ROOT / f).is_file()}
    rec = {
        "schema": JOB_SCHEMA,
        "method": job.method, "setting": job.setting, "variant": job.variant, "seed": job.seed,
        "smoke": job.smoke, "params": params, "setting_overrides_applied": applied_overrides,
        "params_precedence": "default_params < method setting_overrides < variant params < variant setting_overrides "
                             "< smoke_params < job/CLI",
        "stochastic": bool(m["stochastic"]),
        "threads": threads, "gpu": gpus, "gpu_required": needs_gpu, "cpus": job.cpus,
        "timeout_h": timeout_h, "timeout_source": timeout_src,
        "resources": {"mem_gb": mem_gb, "mem_gb_source": mem_src, "gpu_mem_gb": gpu_mem_gb},
        "exclusive": bool(opts.exclusive),
        "input": {"dir": str(input_dir.resolve()), "manifest_md5": vsum["manifest_md5"],
                  "verify_level": vsum["level"] + (" (full md5 verified by the job-list parent)"
                                                   if opts.verified_by_parent else ""),
                  "files": vsum["files"], "n": vsum["n"], "truth_free": True,
                  "n_query_cells": len(facts["query_cells"]), "n_ref_types": len(facts["ref_types"])},
        "adapter": {"path": str(adapter), "sha256": mf.sha256_file(adapter), "language": m["language"],
                    "sha256_source": "runner/ file (replaced by the snapshot copy's sha256 at launch)"},
        "method_file": {"path": m["_path"], "sha256": m["_sha256"],
                        "resolved": _redacted_method(m)},
        "env": {"launcher": m["launcher"], "prefix": m["env"], "interpreter": exe,
                "interpreter_args": m["interpreter_args"], "R_LIBS_USER": m["r_libs_user"],
                "conda_exe": site["conda_exe"] if m["launcher"] == "conda_run" else None,
                "conda_meta_history_sha256": _conda_history_sha(m["env"]) if m["env"] else None,
                "exports_sha256": env_exports(m["env"]),
                "vars_set": env_record, "vars_removed": removed,
                "method_env_vars_ignored": {k: (v, "runner-managed") for k, v in ignored.items()},
                "LD_LIBRARY_PATH": os.environ.get("LD_LIBRARY_PATH")},
        "command": cmd, "command_str": shlex.join(cmd),
        "runner": {"argv": sys.argv, "command_str": shlex.join([sys.executable, *sys.argv]),
                   "python": sys.executable, "site_file": site["_path"],
                   "files_sha256": runner_files, "code_store": str(store_root)},
        "run_dir": str(run_dir), "created": now_iso(), "host": socket.gethostname(), "user": getpass.getuser(),
    }
    if opts.dry_run:
        say(f"DRY-RUN {job.label()}\n  run dir: {run_dir}\n  command: {shlex.join(cmd)}\n"
            f"  params: {json.dumps(params)}\n  CUDA_VISIBLE_DEVICES={env_record['CUDA_VISIBLE_DEVICES']!r} "
            f"threads={threads} timeout_h={timeout_h} mem_gb={mem_gb} ({mem_src})")
        return EXIT["ok"]

    waited_s = 0.0
    if opts.exclusive and gpus:
        _, waited_s = wait_for_idle_gpus(list(gpus), need=len(gpus), max_wait_h=opts.exclusive_max_wait_h,
                                         label=job.label())
    run_dir.mkdir(parents=True, exist_ok=True)
    lock = _lock(run_dir)
    try:
        _clean_run_dir(run_dir)
        (run_dir / "params.json").write_text(json.dumps(params, indent=2) + "\n")
        if params.get("spatial_mode") == "permuted":
            perm_file = write_coord_perm(run_dir, facts["query_cells"], job.seed)
            env["RUNNER_COORD_PERM"] = str(perm_file)
            rec["coord_perm"] = {"file": str(perm_file), "rng": "numpy.default_rng(seed).permutation",
                                 "seed": job.seed, "sha256": mf.sha256_file(perm_file)}
        (run_dir / "job.json").write_text(json.dumps(public_job_record(rec), indent=2, default=str) + "\n")
        work = run_dir / "_work"
        work.mkdir()
        shas = make_snapshot(snap_root)
        hits = scan_truth_access(snap_root, shas, literals)
        if hits:
            shutil.rmtree(work, ignore_errors=True)
            raise RunnerError("snapshot code names the truth or its location (SPEC rule 2):\n  "
                              + "\n  ".join(hits[:10]), "input_rejected")
        stored = cs.put_snapshot(store_root, snap_root, shas, note=f"first run: {job.label()}")
        try:
            for f, sha in runner_files.items():
                cs.put_blob(store_root, RUNNER_ROOT / f, sha)
            cs.put_blob(store_root, m["_path"], m["_sha256"])
        except RuntimeError as e:   # a runner or method file was edited after the job record: do not run
            shutil.rmtree(work, ignore_errors=True)
            raise RunnerError(f"code store: {e}; rerun the job", "usage") from None
        rec["adapter"].update(sha256=shas[adapter_rel], sha256_source="snapshot copy (what executed)",
                              snapshot_path=adapter_rel)
        rec["runner_snapshot"] = {"sha256": stored["sha256"], "store": stored["store"], "listing": stored["listing"],
                                  "dir": str(snap_root),
                                  "note": "adapter executed from this copy; _work is deleted on success, the code "
                                          "store keeps every file (python runner/code_store.py restore <sha256> DIR)",
                                  "files_sha256": shas}
        for k, v in (("RUNNER_SNAPSHOT_SHA256", stored["sha256"]), ("RUNNER_ADAPTER_SHA256", shas[adapter_rel])):
            env[k] = v
            env_record[k] = v
        start_file = work / ".runner_adapter_start"
        env["RUNNER_ADAPTER_START_FILE"] = str(start_file)
        env_record["RUNNER_ADAPTER_START_FILE"] = str(start_file)
        (run_dir / "job.json").write_text(json.dumps(public_job_record(rec), indent=2, default=str) + "\n")
        cpu_idle = pinned_cpus_busy(job.cpus) if (job.cpus and site["timing"].get("idle_cpu_max_pct") is not None) \
            else None
        say(f"START {job.label()} gpu={gpus or '-'} threads={threads} -> {run_dir}")
        interval = float(opts.poll or site["poll_interval_s"])
        with open(run_dir / "run.log", "w") as log:
            log.write(f"# runner {now_iso()} {socket.gethostname()}\n# {shlex.join(cmd)}\n")
            log.flush()
            preexec = (lambda: os.sched_setaffinity(0, job.cpus)) if job.cpus else None
            res = mon.run_monitored(cmd, env=env, cwd=work, log_fh=log, interval=interval, gpu_indices=gpus,
                                    exclude_root=(m["launcher"] == "conda_run"),
                                    timeout_s=float(timeout_h) * 3600 if timeout_h else None, preexec_fn=preexec)
            log.write(f"\n# runner: exit code {res['exit_code']}, wall {res['wall_s']} s\n")
        t_adapter = _adapter_start(start_file)
        val = validate_outputs(run_dir, facts, m["label_space"])
        if needs_gpu and res["exit_code"] == 0:
            pg = res["peak_gpu_mib"]
            if pg is None:
                val["warnings"].append("GPU job, but nvidia-smi was unavailable: GPU use not verified")
            elif pg < GPU_MIN_MIB:
                val["ok"] = False
                val["problems"].append(
                    f"GPU job (method gpu: true, device not cpu) but its processes never used the GPU: "
                    f"peak_gpu_mib={pg} < {GPU_MIN_MIB:g} MiB on CUDA_VISIBLE_DEVICES={env_record['CUDA_VISIBLE_DEVICES']!r}. "
                    "The method most likely fell back to the CPU (CUDA not visible to its env?). Fix the env, or run "
                    "it on the CPU explicitly (param device: cpu) if the method supports that.")
        try:
            vj = json.loads((run_dir / "versions.json").read_text())
        except (OSError, json.JSONDecodeError):
            vj = {}
        for key, want in (("adapter_file_sha256", shas[adapter_rel]),):
            if vj.get(key) and vj[key] != want:
                val["warnings"].append(f"versions.json {key} {vj[key][:12]} != job.json adapter sha256 {want[:12]}")
        rsnap = (vj.get("runner") or {}).get("snapshot_sha256") if isinstance(vj.get("runner"), dict) else None
        if rsnap and rsnap != stored["sha256"]:
            val["warnings"].append("versions.json runner.snapshot_sha256 != job.json runner_snapshot.sha256")
        if res["interrupted"]:
            status = "interrupted"
        elif res["timed_out"]:
            status = "timeout"
        elif res["exit_code"] != 0:
            status = "failed"
        elif not val["ok"]:
            status = "invalid_output"
        else:
            status = "ok"
        files, nbytes = _dir_listing(work)
        keep_work = status != "ok" or opts.keep_work
        if not keep_work:
            shutil.rmtree(work, ignore_errors=True)
        elif not files:
            shutil.rmtree(work, ignore_errors=True)
        hw = mon.host_info(gpus)
        timing = timing_verdict(res, job, opts, needs_gpu, threads, site, cpu_idle)
        runtime = {
            "schema": RUNTIME_SCHEMA, "status": status, "exit_code": res["exit_code"],
            "start": res["start"], "end": res["end"], "wall_s": res["wall_s"],
            "start_epoch": res["start_epoch"], "end_epoch": res["end_epoch"],
            "adapter_start_epoch": round(t_adapter, 3) if t_adapter else None,
            "launcher_overhead_s": round(t_adapter - res["start_epoch"], 2) if t_adapter else None,
            "peak_rss_mib": res["peak_rss_mib"], "peak_gpu_mib": res["peak_gpu_mib"],
            "gpu_model": hw["gpu_model"], "cpu_model": hw["cpu_model"], "host": hw["host"],
            "n_threads": threads, "cpu_affinity_n": res["cpu_affinity_n"],
            "cuda_visible_devices": env_record["CUDA_VISIBLE_DEVICES"], "gpu_indices": hw["gpu_indices"],
            "gpu_uuids": hw["gpu_uuids"], "gpu_uuids_used": res["gpu_uuids_used"],
            "gpu_required": needs_gpu,
            "adapter_peak_gpu_alloc_mib": (((vj.get("runner") or {}).get("torch_cuda") or {})
                                           .get("max_memory_allocated_mib") if isinstance(vj.get("runner"), dict) else None),
            "peak_rss_sampled_mib": res["peak_rss_sampled_mib"],
            "peak_rss_incl_launcher_mib": res["peak_rss_incl_launcher_mib"],
            "max_single_proc_rss_mib_kernel": res["max_single_proc_rss_mib_kernel"],
            "cpu_user_s": res["cpu_user_s"], "cpu_sys_s": res["cpu_sys_s"],
            "peak_gpu_device_used_mib": res["peak_gpu_device_used_mib"],
            "baseline_gpu_device_used_mib": res["baseline_gpu_device_used_mib"],
            "peak_n_procs": res["peak_n_procs"], "peak_n_threads": res["peak_n_threads"],
            "n_samples": res["n_samples"], "poll_interval_s": res["poll_interval_s"],
            "timed_out": res["timed_out"], "timeout_h": timeout_h, "leftover_procs_killed": res["leftover_procs_killed"],
            "launcher": m["launcher"], "mem_total_gib": hw["mem_total_gib"],
            "n_cpus_logical": hw["n_cpus_logical"], "nvidia_driver": hw["nvidia_driver"], "os": hw["os"],
            "host_load": res["host_load"], "contention": res["contention"],
            "exclusive": bool(opts.exclusive), "exclusive_wait_s": waited_s, "timing": timing,
            "monitor_errors": res["monitor_errors"],
            "validation": val,
            "work_dir": {"kept": keep_work and bool(files), "n_bytes": nbytes, "files": files},
            "timeline_t_rss_gpu": res["timeline"],
        }
        (run_dir / "job.json").write_text(json.dumps(rec, indent=2, default=str) + "\n")   # full record, incl. site file
        (run_dir / "runtime.json").write_text(_dump_runtime(runtime))
    finally:
        lock.unlink(missing_ok=True)
    msg = (f"{status.upper()} {job.label()} exit={res['exit_code']} wall={res['wall_s']}s "
           f"rss={res['peak_rss_mib']}MiB gpu={res['peak_gpu_mib']}MiB timing={'clean' if timing['clean'] else 'not clean'}")
    if status == "ok":
        say(msg)
    else:
        say(msg + ("\n  " + "\n  ".join(val["problems"]) if val["problems"] else ""), err=True)
        tail = (run_dir / "run.log").read_text(errors="replace").splitlines()[-25:]
        say("  run.log tail:\n    " + "\n    ".join(tail), err=True)
    return {"ok": 0, "failed": 1, "invalid_output": 5, "timeout": 6, "interrupted": 130}[status]


# ============================================================================ job list
JOBLIST_COLS = ["method", "setting", "seed", "variant", "smoke", "threads", "params", "timeout_h"]


def read_joblist(path) -> list[dict]:
    rows, header = [], None
    for i, ln in enumerate(Path(path).read_text().splitlines(), 1):
        if not ln.strip() or ln.lstrip().startswith("#"):
            continue
        parts = ln.rstrip("\n").split("\t")
        if header is None:
            header = [h.strip() for h in parts]
            unknown = set(header) - set(JOBLIST_COLS)
            if unknown or not {"method", "setting"} <= set(header):
                raise RunnerError(f"{path}: header must hold method, setting [, {', '.join(JOBLIST_COLS[2:])}]; "
                                  f"unknown: {sorted(unknown)}")
            continue
        r = dict(zip(header, [p.strip() for p in parts]))
        r["_line"] = i
        rows.append(r)
    return rows


def _parse_params_cell(s):
    s = (s or "").strip()
    if not s:
        return {}
    if s.startswith("{"):
        return json.loads(s)
    return {k.strip(): parse_value(v) for k, v in (kv.split("=", 1) for kv in s.split(";") if kv.strip())}


def _truthy(s):
    return str(s).strip().lower() in ("1", "true", "yes", "y", "smoke")


def _write_summary(logdir: Path, results) -> int:
    cols = ["i", "method", "setting", "variant", "seed", "smoke", "gpu", "status", "rc",
            "wall_s", "peak_rss_mib", "peak_gpu_mib", "timing_clean", "start", "end", "run_dir"]
    lines = ["\t".join(cols)]
    n_bad = 0
    for i, job, g, st, rc, rd in sorted(results, key=lambda x: x[0]):
        rt = {}
        try:
            rt = json.loads((rd / "runtime.json").read_text())
        except (OSError, json.JSONDecodeError):
            pass
        n_bad += st not in ("ok", "skipped")
        lines.append("\t".join(str(x) for x in (
            i, job.method, job.setting, job.variant, job.seed, int(job.smoke), "" if g is None else g, st, rc,
            rt.get("wall_s", ""), rt.get("peak_rss_mib", ""), rt.get("peak_gpu_mib", ""),
            (rt.get("timing") or {}).get("clean", ""), rt.get("start", ""), rt.get("end", ""), rd)))
    (logdir / "summary.tsv").write_text("\n".join(lines) + "\n")
    return n_bad


def run_joblist(opts, site) -> int:
    rows = read_joblist(opts.joblist)
    jobs = []
    for r in rows:
        m = load_method(r["method"], site)
        smoke = opts.smoke or _truthy(r.get("smoke", ""))
        variant = r.get("variant") or "default"
        resolve_params(m, variant, smoke, {}, setting=r.get("setting"))  # fail early on an unknown variant
        for s in parse_seeds(r.get("seed"), m):
            jobs.append((Job(r["method"], r["setting"], s, variant, smoke,
                             threads=int(r["threads"]) if r.get("threads") else opts.threads,
                             params=deep_merge(_parse_params_cell(r.get("params")), opts.param_overrides),
                             timeout_h=float(r["timeout_h"]) if r.get("timeout_h") else opts.timeout_h), m))
    say(f"job list {opts.joblist}: {len(jobs)} job(s)" + (" [--exclusive: one at a time, idle GPU]" if opts.exclusive else ""))

    # 1. verify every input dir once (full md5) and reject truth-carrying inputs, before launching anything
    seen = {}
    for job, m in jobs:
        d = input_dir_for(site, job.setting, job.smoke, opts.inputs_root)
        k = (str(d), m["language"])
        if k in seen:
            continue
        if not d.is_dir():
            raise RunnerError(f"input dir {d} does not exist (export it first)", "input_rejected")
        check_inputs(d, m["language"], opts.verify, site)
        seen[k] = True
        say(f"inputs verified ({m['language']} files): {d}")
    literals = dataset_literals(site)
    for job, m in jobs:
        check_job_values(m, resolve_params(m, job.variant, job.smoke, job.params, setting=job.setting), literals,
                         job.label())
    hits = scan_truth_access(RUNNER_ROOT, snapshot_files(), literals)
    if hits:
        raise RunnerError("adapter-visible code names the truth or its location (SPEC rule 2):\n  "
                          + "\n  ".join(hits[:10]), "input_rejected")

    # 2. skip finished jobs
    todo, results = [], []
    for i, (job, m) in enumerate(jobs, 1):
        rd = run_dir_for(site, job.setting, job.method,
                         variant_dir(job.variant, resolve_params(m, job.variant, job.smoke, job.params,
                                                                 setting=job.setting)),
                         job.seed, job.smoke, opts.out_root)
        if not opts.force:
            done, _ = check_done(rd, input_facts(input_dir_for(site, job.setting, job.smoke, opts.inputs_root)),
                                 m["label_space"])
            if done:
                say(f"[{i}/{len(jobs)}] SKIP {job.label()} (done)")
                results.append((i, job, None, "skipped", 0, rd))
                continue
        todo.append((i, job, m, rd))
    need_gpu = {i: job_needs_gpu(m, resolve_params(m, job.variant, job.smoke, job.params, setting=job.setting))
                for i, job, m, _ in todo}
    mem = {i: job_mem_gb(m, job.setting, site, smoke=job.smoke) for i, job, m, _ in todo}
    mem_need = {i: v[0] for i, v in mem.items()}
    gpu_mem_need = {i: 0.0 if job.smoke else float(job_resource(m, job.setting, "gpu_mem_gb")[0] or 0)
                    for i, job, m, _ in todo}
    for name in sorted({job.method for i, job, m, _ in todo if mem[i][1].startswith("site.")}):
        say(f"WARNING: method {name} has no resources.mem_gb: the RAM gate assumes site default_job_mem_gb = "
            f"{site['default_job_mem_gb']} GB for it (add resources: {{mem_gb: ...}} to methods/{name}.yaml)", err=True)
    try:
        import psutil
        total_gb = psutil.virtual_memory().total / 2**30
    except Exception:
        psutil = None
        total_gb = 0.0
    max_mem = mem_budget_gb(opts) if total_gb else (opts.max_mem_gb or 0.0)
    too_big = [(job.label(), mem_need[i], mem[i][1]) for i, job, m, _ in todo if max_mem and mem_need[i] > max_mem]
    gpus = opts.gpus if opts.gpus is not None else [int(g) for g in site["gpus"]]
    maxp = 1 if opts.exclusive else opts.max_parallel
    ncpu = os.cpu_count() or 1
    job_threads = {i: int(job.threads or m["threads"] or site["default_threads"]) for i, job, m, _ in todo}
    pin_block = max(job_threads.values(), default=1)   # every slot gets a block this size (mixed thread counts)
    config_err = []
    if any(need_gpu.values()) and not gpus:
        config_err.append("the job list has GPU methods but no GPUs (--gpus or site.yaml gpus)")
    if opts.pin_cpus and todo and min(maxp, len(todo)) * pin_block > ncpu:
        config_err.append(f"--pin-cpus: {min(maxp, len(todo))} slots x {pin_block} threads > {ncpu} CPUs")
    if opts.dry_run:
        for i, job, m, rd in todo:
            say(f"[{i}/{len(jobs)}] would run {job.label()} gpu={'yes' if need_gpu[i] else 'no'} "
                f"mem={mem_need[i]:g}GB ({mem[i][1]}) -> {rd}")
        if too_big:   # the real run refuses the whole list (below); say so in the dry run too
            raise RunnerError("DRY-RUN: " + _too_big_msg(too_big, max_mem), "usage")
        if config_err:   # the dry run reports what the real run would stop on
            raise RunnerError("DRY-RUN: " + "; ".join(config_err))
        return 0
    if too_big:
        raise RunnerError(_too_big_msg(too_big, max_mem), "usage")
    if config_err:   # before anything starts, so no launched job is left behind
        raise RunnerError("; ".join(config_err))

    per_gpu = 1 if opts.exclusive else opts.jobs_per_gpu
    gpu_load = {g: 0 for g in gpus}
    gpu_mem_used = {g: 0.0 for g in gpus}
    gpu_total_gb = {g["index"]: (g["memory_total_mib"] or 0) / 1024 for g in mon.gpu_inventory()}
    mem_used = 0.0
    if opts.exclusive and opts.max_parallel > 1:
        say(f"--exclusive: --max-parallel {opts.max_parallel} ignored (one job at a time)", err=True)
    slots = list(range(maxp))
    stamp = time.strftime("%Y%m%d_%H%M%S")
    logdir = reruns_root(site, opts.smoke, opts.out_root) / "_joblists" / f"{Path(opts.joblist).stem}_{stamp}"
    logdir.mkdir(parents=True, exist_ok=True)
    shutil.copy(opts.joblist, logdir / "jobs.tsv")

    running = {}   # Popen -> (i, job, m, rd, gpu, slot, t0, fh)
    pending = list(todo)
    warned_avail = {}
    # Scheduler loop: start pending jobs while a slot, RAM and (for GPU jobs) a GPU are free, then collect the
    # jobs that have finished. Each job is a child run.py for one job; the parent has already verified the
    # full md5s, so the child checks file sizes only (--verify size --verified-by-parent).
    try:
        while pending or running:
            launched = True
            while launched and pending and len(running) < maxp:
                launched = False
                avail_gb = psutil.virtual_memory().available / 2**30 if psutil else None
                # A job this list has just started has not allocated its memory yet; reserve the part of
                # each running job's expected RAM that its process tree does not hold now
                reserved = sum(max(0.0, mem_need[r[0]] - _tree_rss_gb(p.pid)) for p, r in running.items()) \
                    if (avail_gb is not None and running) else 0.0
                for k, (i, job, m, rd) in enumerate(pending):
                    g = None
                    if max_mem and mem_need[i] and running and mem_used + mem_need[i] > max_mem:
                        continue   # would exceed --max-mem-gb; wait for a running job to finish
                    if max_mem and avail_gb is not None and mem_need[i] > avail_gb - reserved:
                        # not enough free RAM on the host now (other users' jobs count too, and the not yet
                        # allocated part of this list's running jobs is reserved): wait for it
                        if time.time() - warned_avail.get(i, 0.0) > 600:
                            say(f"[{i}/{len(jobs)}] waiting: {job.label()} expects {mem_need[i]:g} GB, the host has "
                                f"{avail_gb:.0f} GB available, {reserved:.0f} GB of it reserved for the "
                                f"{len(running)} running job(s) of this list", err=True)
                            warned_avail[i] = time.time()
                        continue
                    if need_gpu[i]:
                        free = [x for x in gpus if gpu_load[x] < per_gpu and (
                            not gpu_mem_need[i] or not gpu_total_gb.get(x) or
                            gpu_mem_used[x] + gpu_mem_need[i] <= gpu_total_gb[x])]
                        if not free:
                            continue
                        if opts.exclusive:
                            idle, _ = wait_for_idle_gpus(free, need=1, max_wait_h=opts.exclusive_max_wait_h,
                                                         label=job.label())
                            g = idle[0]
                        else:
                            g = min(free, key=lambda x: (gpu_load[x], gpus.index(x)))
                    slot = slots.pop(0)
                    threads = job_threads[i]
                    cmd = [sys.executable, str(Path(__file__).resolve()), "--method", job.method,
                           "--setting", job.setting, "--seed", str(job.seed), "--variant", job.variant,
                           "--threads", str(threads), "--site", site["_path"], "--verify", "size",
                           "--verified-by-parent", "--gpu", str(g) if g is not None else "none"]
                    if job.smoke:
                        cmd.append("--smoke")
                    if opts.force:
                        cmd.append("--force")
                    if job.params:
                        cmd += ["--params-json", json.dumps(job.params)]
                    if opts.out_root:
                        cmd += ["--out-root", str(opts.out_root)]
                    if opts.inputs_root:
                        cmd += ["--inputs-root", str(opts.inputs_root)]
                    if job.timeout_h:
                        cmd += ["--timeout-h", str(job.timeout_h)]
                    if opts.poll:
                        cmd += ["--poll", str(opts.poll)]
                    if opts.keep_work:
                        cmd.append("--keep-work")
                    if opts.max_mem_gb is not None:
                        cmd += ["--max-mem-gb", str(opts.max_mem_gb)]
                    if opts.exclusive:
                        cmd.append("--exclusive")
                        if opts.exclusive_max_wait_h is not None:
                            cmd += ["--exclusive-max-wait-h", str(opts.exclusive_max_wait_h)]
                    if opts.pin_cpus:   # slot k: CPUs k*B .. k*B+threads-1, B = the list's largest thread count
                        lo = slot * pin_block
                        cmd += ["--cpus", f"{lo}-{lo + threads - 1}"]
                    fh = open(logdir / f"job{i:04d}.out", "w")
                    p = subprocess.Popen(cmd, stdout=fh, stderr=subprocess.STDOUT)
                    if g is not None:
                        gpu_load[g] += 1
                        gpu_mem_used[g] += gpu_mem_need[i]
                    mem_used += mem_need[i]
                    running[p] = (i, job, m, rd, g, slot, time.time(), fh)
                    say(f"[{i}/{len(jobs)}] START {job.label()} gpu={g if g is not None else '-'} slot={slot}")
                    pending.pop(k)
                    launched = True
                    break
            time.sleep(0.5)
            for p in list(running):
                if p.poll() is None:
                    continue
                i, job, m, rd, g, slot, t0, fh = running.pop(p)
                mem_used -= mem_need.get(i, 0.0)
                fh.close()
                if g is not None:
                    gpu_load[g] -= 1
                    gpu_mem_used[g] -= gpu_mem_need.get(i, 0.0)
                slots.append(slot)
                slots.sort()
                st = "?"
                try:
                    st = json.loads((rd / "runtime.json").read_text()).get("status", "?")
                except (OSError, json.JSONDecodeError):
                    st = "no_runtime" if p.returncode else "skipped"
                if p.returncode != 0 and st == "ok":
                    st = f"exit{p.returncode}"
                results.append((i, job, g, st, p.returncode, rd))
                say(f"[{i}/{len(jobs)}] {st.upper()} {job.label()} ({time.time() - t0:.1f}s, rc={p.returncode})"
                    + ("" if p.returncode == 0 else f"  see {logdir / f'job{i:04d}.out'}"))
    except BaseException as e:   # Ctrl-C or any error: never leave children running without a summary
        say(("interrupted" if isinstance(e, KeyboardInterrupt) else f"error ({type(e).__name__}: {e})")
            + ": stopping running jobs", err=True)
        for p in running:
            p.terminate()
        for p in running:
            p.wait()
        for p, (i, job, m, rd, g, slot, t0, fh) in running.items():
            results.append((i, job, g, "interrupted", p.returncode, rd))
        _write_summary(logdir, results)   # keep the record of what finished
        raise
    n_bad = _write_summary(logdir, results)
    say(f"job list finished: {len(results) - n_bad}/{len(results)} ok or skipped; summary {logdir / 'summary.tsv'}")
    return 0 if n_bad == 0 else 1


# ============================================================================ CLI
def build_parser():
    ap = argparse.ArgumentParser(description="Benchmark runner: runs annotation methods on benchmark settings, one job "
                                             "or a job list (see runner/README.md, runner/SPEC.md)")
    g = ap.add_argument_group("single job")
    g.add_argument("--method")
    g.add_argument("--setting")
    g.add_argument("--seed", help="int or comma list; default: the method's default_seeds")
    g.add_argument("--variant", default="default")
    g.add_argument("--gpu", help="GPU index (nvidia-smi order), comma list, or 'none'")
    g.add_argument("--cpus", help="pin to these CPUs, e.g. 0-15")
    g.add_argument("--param", action="append", default=[], metavar="KEY=VALUE",
                   help="override one parameter (YAML-parsed value); repeatable")
    g.add_argument("--params-json", help="override parameters with a JSON object")
    j = ap.add_argument_group("job list")
    j.add_argument("--joblist", help="TSV with header: method setting [seed variant smoke threads params timeout_h]")
    j.add_argument("--gpus", help="GPUs the job list may use, e.g. 0,1,2 (default: site.yaml gpus)")
    j.add_argument("--max-parallel", type=int, default=1)
    j.add_argument("--jobs-per-gpu", type=int, default=1)
    j.add_argument("--max-mem-gb", type=float, help="RAM budget, from each method's resources.mem_gb (site "
                   "default_job_mem_gb if unset; default 90%% of total RAM; 0 disables): a job whose mem_gb exceeds it "
                   "is refused (also a single job); a job list runs concurrent jobs within it and waits while the "
                   "host's available RAM is below a job's mem_gb")
    j.add_argument("--pin-cpus", action="store_true", help="pin each parallel slot to its own block of CPUs")
    c0 = ap.add_argument_group("timing runs")
    c0.add_argument("--exclusive", action="store_true", help="timing mode: one job at a time, each GPU job waits for "
                    "a GPU with no other process; runtime.json 'timing' says whether the run was clean. Use with --pin-cpus")
    c0.add_argument("--exclusive-max-wait-h", type=float, help="with --exclusive: start anyway after waiting this long")
    c = ap.add_argument_group("common")
    c.add_argument("--smoke", action="store_true", help="use <setting>/smoke inputs; outputs under reruns_smoke_root")
    c.add_argument("--threads", type=int)
    c.add_argument("--dry-run", action="store_true")
    c.add_argument("--force", action="store_true", help="rerun even if the run dir holds a valid result")
    c.add_argument("--timeout-h", type=float)
    c.add_argument("--site", help="site.yaml (default: $RUNNER_SITE or runner/site.yaml)")
    c.add_argument("--out-root", help="override the reruns root (tests); smoke runs go to <out-root>/_smoke")
    c.add_argument("--inputs-root", help="override the inputs root (tests)")
    c.add_argument("--verify", default="full", choices=["full", "size"], help="manifest check level")
    c.add_argument("--verified-by-parent", action="store_true", help=argparse.SUPPRESS)
    c.add_argument("--poll", type=float, help="poll interval in s (default site.yaml poll_interval_s)")
    c.add_argument("--keep-work", action="store_true", help="keep <run_dir>/_work even on success")
    return ap


def main(argv=None) -> int:
    ap = build_parser()
    opts = ap.parse_args(argv)
    try:
        site = load_site(opts.site)
        overrides = {}
        if opts.params_json:
            overrides = json.loads(opts.params_json)
        for kv in opts.param:
            if "=" not in kv:
                raise RunnerError(f"--param expects KEY=VALUE, got {kv!r}")
            k, v = kv.split("=", 1)
            overrides[k.strip()] = parse_value(v)
        opts.param_overrides = overrides
        if opts.joblist:
            if opts.method or opts.setting:
                raise RunnerError("use either --joblist or --method/--setting")
            opts.gpus = parse_gpu(opts.gpus) if opts.gpus is not None else None
            return run_joblist(opts, site)
        if not (opts.method and opts.setting):
            ap.print_usage(sys.stderr)
            raise RunnerError("--method and --setting are required (or --joblist)")
        m = load_method(opts.method, site)
        rc = 0
        for s in parse_seeds(opts.seed, m):
            job = Job(opts.method, opts.setting, s, opts.variant, opts.smoke, opts.threads,
                      parse_gpu(opts.gpu), overrides, opts.timeout_h, parse_cpus(opts.cpus))
            rc = max(rc, run_job(job, site, opts))
        return rc
    except RunnerError as e:
        tag = {"manifest": "STOP", "input_rejected": "REJECTED"}.get(e.code, "ERROR")
        say(f"{tag}: {e}", err=True)
        return EXIT[e.code]
    except KeyboardInterrupt:
        say("interrupted", err=True)
        return EXIT["interrupted"]


if __name__ == "__main__":
    sys.exit(main())
