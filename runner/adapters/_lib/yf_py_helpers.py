"""Shared helpers for the python adapters TACCO, Tangram, cell2location, DestVI and scANVI (the adapters, and
fm_common.py, load this file by its name).

Import from an adapter by file path (never by package name, so nothing in a method env is shadowed)::

    import importlib.util, os, pathlib
    _here = pathlib.Path(__file__).resolve().parent
    _s = importlib.util.spec_from_file_location("yf_py_helpers", _here / "_lib" / "yf_py_helpers.py")
    H = importlib.util.module_from_spec(_s); _s.loader.exec_module(H)
    rio = H.load_rio()

Only generic plumbing lives here (runner io, per-setting parameter overrides, spatial_mode,
argmax with the reported tie rule, device/threads, provenance). All method code stays in the
adapters, and every parameter value stays in methods/<Method>.yaml.
"""
from __future__ import annotations

import fnmatch
import hashlib
import importlib.util
import json
import os
import pathlib
import sys

import numpy as np
import pandas as pd

HERE = pathlib.Path(__file__).resolve()
RUNNER_ROOT = os.environ.get("RUNNER_ROOT") or str(HERE.parents[2])

# numba (scanpy, TACCO) needs a writable cache dir; per-user under the system temp dir, so the method
# files carry no user- or machine-specific path. Set before any numba import. (run.py sets NUMBA_CACHE_DIR
# itself, so this default applies only when an adapter is run by hand.)
if not os.environ.get("NUMBA_CACHE_DIR"):
    import getpass
    import tempfile
    os.environ["NUMBA_CACHE_DIR"] = os.path.join(tempfile.gettempdir(), f"numba_cache_{getpass.getuser()}")


def load_rio():
    spec = importlib.util.spec_from_file_location("runner_io", os.path.join(RUNNER_ROOT, "common", "io.py"))
    rio = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(rio)
    return rio


def sha256_file(path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def input_info(input_dir) -> dict:
    """setting_id / family / smoke flag from the input manifest (no evaluation files are read)."""
    d = pathlib.Path(input_dir)
    m = json.loads((d / "manifest.json").read_text()) if (d / "manifest.json").is_file() else {}
    sid = m.get("setting_id") or (d.parent.name if d.name == "smoke" else d.name)
    return {"setting_id": sid, "family": m.get("family"), "smoke": d.name == "smoke" or "smoke" in m}


def resolve_setting_params(params: dict, setting_id: str, log=print):
    """Per-setting values. The runner resolves `setting_overrides` itself (run.py resolve_params) and
    records the matched patterns in job.json `setting_overrides_applied`, so params.json normally has
    no table left and this returns the params unchanged with applied=None ("see job.json").

    Legacy path (a params dict that still carries the table, e.g. a validation script calling an
    adapter function directly): the same rule as the runner (fnmatch on setting_id, file order, later
    matches win, values replace).
    """
    table = params.get("setting_overrides")
    if not table:
        env = os.environ.get("RUNNER_SETTING_OVERRIDES_APPLIED")
        applied = json.loads(env) if env else None
        log(f"setting {setting_id}: overrides resolved by the runner "
            f"({applied if applied is not None else 'see job.json setting_overrides_applied'})")
        return dict(params), applied
    p = {k: v for k, v in params.items() if k != "setting_overrides"}
    applied = []
    for pat, over in table.items():
        if fnmatch.fnmatchcase(setting_id, pat):
            for k, v in (over or {}).items():
                p[k] = v            # replace (no deep merge): an override states the full value
            applied.append(pat)
    log(f"setting {setting_id}: overrides applied by the adapter (legacy) {applied or 'none'}")
    return p, applied


def recode_labels(labels: pd.Series, recode: dict) -> pd.Series:
    """Map source labels to the reference vocabulary (pandas .replace semantics: unmapped labels are
    kept), as the original kidney evaluation notebook does (`Series.replace(mapping)`)."""
    return labels.astype(str).replace(recode)


def recode_scores(scores: pd.DataFrame, recode: dict, types) -> pd.DataFrame:
    """Sum per-source-label scores into the reference types (columns = types, in that order)."""
    grp = [recode.get(str(c), str(c)) for c in scores.columns]
    out = scores.T.groupby(grp, sort=False).sum().T
    missing = [t for t in types if t not in out.columns]
    extra = [c for c in out.columns if c not in set(types)]
    if extra:
        raise ValueError(f"recoded score columns not in the reference vocabulary: {extra[:10]}")
    for t in missing:
        out[t] = 0.0
    return out[list(types)]


def check_recode(ref_obs: pd.DataFrame, source_key: str, recode: dict, label_key: str = "cell_type"):
    """The recode map must turn the source labels into exactly the reference labels of the inputs."""
    rec = recode_labels(ref_obs[source_key], recode)
    bad = (rec.values != ref_obs[label_key].astype(str).values)
    if bad.any():
        ex = ref_obs.loc[bad, [source_key, label_key]].drop_duplicates().head(5).values.tolist()
        raise ValueError(f"label_recode does not reproduce ref.obs[{label_key!r}] for {int(bad.sum())} cells, e.g. {ex}")
    return sorted(set(ref_obs[source_key].astype(str)))


SPATIAL_OBS_COLS = ("spatial_x", "spatial_y", "spatial_z", "x", "y", "z", "spatial_0", "spatial_1",
                    "spatial_2", "x_centroid", "y_centroid")


def apply_spatial_mode(query, mode: str, log=print) -> dict:
    """Spatial-ablation conditions (real / none / permuted). None of these five methods uses coordinates
    as run, so 'none' only removes them (a verifiable no-op) and 'permuted' is applied by common/io.py
    (RUNNER_COORD_PERM, written by the runner). Returns a record for versions.json."""
    mode = (mode or "real").lower()
    if mode not in ("real", "none", "permuted"):
        raise ValueError(f"spatial_mode must be real|none|permuted, not {mode!r}")
    rec = {"spatial_mode": mode, "method_uses_coordinates": False}
    if mode == "permuted":
        if not os.environ.get("RUNNER_COORD_PERM"):
            raise RuntimeError("spatial_mode=permuted but RUNNER_COORD_PERM is not set (run through run.py)")
        rec["coord_perm_file"] = os.environ["RUNNER_COORD_PERM"]
    elif mode == "none":
        dropped = [k for k in list(query.obsm.keys()) if "spatial" in str(k).lower()]
        for k in dropped:
            del query.obsm[k]
        cols = [c for c in SPATIAL_OBS_COLS if c in query.obs.columns]
        if cols:
            query.obs = query.obs.drop(columns=cols)
        rec["dropped"] = dropped + cols
    log(f"spatial_mode={mode} {rec.get('dropped', '')}")
    return rec


def argmax_labels(scores: pd.DataFrame):
    """Output-to-label rule of the published pipelines: pandas idxmax over the method's own
    column order (first maximum wins). Rows that are all-NaN get 'unassigned'. Also returns
    per-cell diagnostics of that rule for native.csv (score maximum, number of tied maxima, all-zero rows)."""
    s = scores.astype(float)
    allnan = s.isna().all(axis=1)
    filled = s.fillna(-np.inf)
    lab = filled.idxmax(axis=1).astype(object)
    lab[allnan] = "unassigned"
    mx = filled.max(axis=1)
    n_tied = filled.eq(mx, axis=0).sum(axis=1)
    n_tied[allnan] = 0
    allzero = (s.fillna(0) == 0).all(axis=1) & ~allnan
    diag = pd.DataFrame({"score_max": mx.where(~allnan), "n_tied_max": n_tied.astype(int),
                         "all_zero": allzero.astype(int)}, index=s.index)
    return lab, diag


def torch_setup(threads: int, want_gpu: bool = True, log=print):
    """Threads + device. Fails fast (no silent CPU fallback) when the runner requires CUDA
    (RUNNER_REQUIRE_CUDA=1) or when a GPU was assigned (CUDA_VISIBLE_DEVICES non-empty) and requested,
    but CUDA is not available."""
    import torch
    torch.set_num_threads(max(1, int(threads)))
    cvd = os.environ.get("CUDA_VISIBLE_DEVICES")
    required = os.environ.get("RUNNER_REQUIRE_CUDA") == "1" or (want_gpu and bool(cvd and cvd.strip()))
    if want_gpu and required and not torch.cuda.is_available():
        raise SystemExit(f"a GPU was requested (RUNNER_REQUIRE_CUDA={os.environ.get('RUNNER_REQUIRE_CUDA')!r}, "
                         f"CUDA_VISIBLE_DEVICES={cvd!r}) but torch {torch.__version__} sees no CUDA device; "
                         "refusing to fall back to the CPU")
    dev = "cuda:0" if (want_gpu and torch.cuda.is_available()) else "cpu"
    if want_gpu and dev == "cpu":
        log("WARNING: no GPU assigned and none required: running on the CPU")
    name = torch.cuda.get_device_name(0) if dev.startswith("cuda") else "cpu"
    log(f"torch {torch.__version__}: device {dev} ({name}); CUDA_VISIBLE_DEVICES={cvd!r}; "
        f"RUNNER_REQUIRE_CUDA={os.environ.get('RUNNER_REQUIRE_CUDA')!r}; threads {threads}")
    return dev, name


def provenance(adapter_file, extra=None) -> dict:
    d = {"adapter_helper": str(HERE), "adapter_helper_sha256": sha256_file(HERE),
         "adapter_file_sha256": sha256_file(adapter_file)}
    d.update(extra or {})
    return d


def peak_gpu_mib():
    try:
        import torch
        if torch.cuda.is_available():
            return round(torch.cuda.max_memory_allocated() / 2 ** 20, 1)
    except Exception:  # noqa: BLE001
        pass
    return None
