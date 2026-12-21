"""Python helpers for method adapters: read the standard inputs, write the standard outputs in the format the
runner checks (SPEC.md, "Adapter contract"). common/io.R is the R counterpart.

Import from an adapter by file path, so the generic package name ``common`` never
shadows anything in a method's env::

    import importlib.util, os, pathlib
    _root = os.environ.get("RUNNER_ROOT") or str(pathlib.Path(__file__).resolve().parents[1])
    _spec = importlib.util.spec_from_file_location("runner_io", os.path.join(_root, "common", "io.py"))
    rio = importlib.util.module_from_spec(_spec); _spec.loader.exec_module(rio)

    args = rio.parse_args()                    # --input --out --seed --params --threads
    rio.set_seeds(args.seed)
    ref, query, ref_types = rio.load_inputs(args.input, shared_only=True)
    ...
    rio.write_outputs(args.out, pred_df, probs_df=probs, native_df=None, versions={"tacco": tacco.__version__})

Needs anndata, pandas, numpy, scipy (present in every method env). The input dir holds no truth: the
evaluation data live outside the input tree and nothing here can locate them.

Run-time context set by run.py (all optional, so the adapter also runs by hand):
  RUNNER_ADAPTER_START_FILE   this module writes time.time() there when first imported (launcher overhead)
  RUNNER_SNAPSHOT_SHA256 / RUNNER_ADAPTER_SHA256 / RUNNER_SETTING_OVERRIDES_APPLIED (JSON list) /
  RUNNER_REQUIRE_CUDA=1       recorded by write_outputs() in versions.json under "runner" (job.json is the
                              authority); RUNNER_REQUIRE_CUDA is checked by require_cuda()
"""
from __future__ import annotations

import argparse
import json
import os
import platform
import re
import sys
import time
from pathlib import Path


def _mark_adapter_start():
    """First import of io.py in the adapter: record the time, so the runner can separate interpreter start-up
    and `conda run` (launch -> here) from the method's own time. O_EXCL: the first process wins."""
    f = os.environ.get("RUNNER_ADAPTER_START_FILE")
    if not f:
        return
    try:
        fd = os.open(f, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
    except OSError:
        return
    with os.fdopen(fd, "w") as fh:
        fh.write(f"{time.time():.3f} {os.getpid()} python\n")


_mark_adapter_start()

import numpy as np
import pandas as pd
import scipy.sparse as sp

LABEL_KEY = "cell_type"          # reference label column
SECTION_KEY = "section"
UNASSIGNED = "unassigned"
REF_H5AD, QUERY_H5AD, SHARED_GENES = "ref.h5ad", "query.h5ad", "shared_genes.txt"

# query.obs / query.obsm names that look like a label (the query must carry no labels)
TRUTH_NAME_RE = re.compile(
    r"(type|truth|label|annot|class|cluster|leiden|louvain|identity|lineage|cell[\W_]*state)", re.I)
# a categorical/string query column whose values are mostly reference types is a label too
TRUTH_VALUE_FRACTION = 0.5

# filled by load_inputs() so write_outputs() can validate without extra arguments
_LAST: dict = {}


class InputError(RuntimeError):
    """Standard inputs violate the SPEC (truth in the query, non-count X, missing genes...)."""


class OutputError(RuntimeError):
    """Adapter outputs violate the SPEC (a query cell missing, label outside the vocabulary...)."""


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", file=sys.stderr, flush=True)


# ----------------------------------------------------------------------------- run context
def require_cuda() -> bool:
    """If the runner assigned a GPU (RUNNER_REQUIRE_CUDA=1: method gpu: true and not device: cpu), fail early
    when torch cannot see CUDA, instead of silently training on the CPU. Returns True if CUDA is required."""
    if os.environ.get("RUNNER_REQUIRE_CUDA") != "1":
        return False
    import torch
    if not torch.cuda.is_available():
        raise RuntimeError(
            f"this job was assigned a GPU (RUNNER_REQUIRE_CUDA=1, CUDA_VISIBLE_DEVICES="
            f"{os.environ.get('CUDA_VISIBLE_DEVICES')!r}) but torch {torch.__version__} (CUDA build "
            f"{getattr(torch.version, 'cuda', None)}) sees no CUDA device; refusing to fall back to the CPU")
    return True


def runner_context() -> dict:
    """What the runner told this adapter (versions.json 'runner'); job.json is the authority."""
    ctx = {k: os.environ[e] for k, e in (("snapshot_sha256", "RUNNER_SNAPSHOT_SHA256"),
                                         ("adapter_sha256", "RUNNER_ADAPTER_SHA256"),
                                         ("method", "RUNNER_METHOD")) if os.environ.get(e)}
    raw = os.environ.get("RUNNER_SETTING_OVERRIDES_APPLIED")
    if raw is not None:
        try:
            ctx["setting_overrides_applied"] = json.loads(raw)
        except json.JSONDecodeError:
            ctx["setting_overrides_applied"] = raw
    if os.environ.get("RUNNER_REQUIRE_CUDA"):
        ctx["require_cuda"] = os.environ["RUNNER_REQUIRE_CUDA"] == "1"
    t = sys.modules.get("torch")
    if t is not None:
        try:
            if t.cuda.is_initialized():   # never initialise CUDA here (that would allocate a context)
                ctx["torch_cuda"] = {"device": t.cuda.get_device_name(0),
                                     "max_memory_allocated_mib": round(t.cuda.max_memory_allocated() / 2 ** 20, 1),
                                     "max_memory_reserved_mib": round(t.cuda.max_memory_reserved() / 2 ** 20, 1)}
            else:
                ctx["torch_cuda"] = {"initialized": False}
        except Exception as e:  # noqa: BLE001
            ctx["torch_cuda"] = {"error": repr(e)}
    return ctx


# ----------------------------------------------------------------------------- CLI / params / seeds
def parse_args(argv=None, extra=None):
    """Standard adapter CLI. Returns a Namespace with .params (dict from --params)."""
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", required=True, help="derived/inputs/<setting_id>[/smoke]")
    ap.add_argument("--out", required=True, help="run dir")
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--params", default=None, help="params.json")
    ap.add_argument("--threads", type=int, default=int(os.environ.get("RUNNER_THREADS", "1")))
    for a, kw in (extra or {}).items():
        ap.add_argument(a, **kw)
    args = ap.parse_args(argv)
    args.params = read_params(args.params)
    return args


def read_params(path) -> dict:
    if not path:
        return {}
    with open(path) as fh:
        return json.load(fh)


def set_seeds(seed: int, torch: bool | None = None) -> list:
    """Seed python random, numpy, and torch/scvi/tensorflow if imported (or torch=True)."""
    import random
    seeded = ["random", "numpy"]
    random.seed(seed)
    np.random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)  # for subprocesses; the runner sets it for this one
    if torch is None:
        torch = "torch" in sys.modules
    if torch:
        import torch as _t
        _t.manual_seed(seed)
        seeded.append("torch")
        if _t.cuda.is_available():
            _t.cuda.manual_seed_all(seed)
            seeded.append("torch.cuda")
    if "scvi" in sys.modules:
        sys.modules["scvi"].settings.seed = seed
        seeded.append("scvi.settings.seed")
    if "tensorflow" in sys.modules:
        sys.modules["tensorflow"].random.set_seed(seed)
        seeded.append("tensorflow")
    return seeded


# ----------------------------------------------------------------------------- inputs
def resolve_input(input_dir, name) -> Path:
    """File in the input dir, else the pointer in manifest.json (a shared reference, e.g. the pooled kidney one)."""
    d = Path(input_dir)
    p = d / name
    if p.exists():
        return p
    m = d / "manifest.json"
    if m.is_file():
        e = json.loads(m.read_text()).get("files", {})
        e = e.get(name) if isinstance(e, dict) else None
        if e and e.get("path"):
            q = Path(e["path"])
            q = q if q.is_absolute() else d / q
            if q.exists():
                return q
    raise InputError(f"{name} not found in {d}")


def reference_types(ref_obs: pd.DataFrame, label_key: str = LABEL_KEY) -> list:
    if label_key not in ref_obs.columns:
        raise InputError(f"ref.obs has no '{label_key}' column (columns: {list(ref_obs.columns)})")
    lab = ref_obs[label_key]
    if lab.isna().any():
        raise InputError(f"ref.obs['{label_key}'] has {int(lab.isna().sum())} missing labels")
    types = sorted(set(lab.astype(str)))
    if UNASSIGNED in types:
        raise InputError(f"'{UNASSIGNED}' is reserved and cannot be a reference type")
    return types


def check_query_no_truth(query_obs: pd.DataFrame, ref_types=None, obsm_keys=()) -> None:
    """Raise InputError if the query carries anything that looks like ground truth: a label-like column or
    obsm name, or a text column whose values are mostly reference types."""
    bad = [c for c in query_obs.columns if TRUTH_NAME_RE.search(str(c))]
    bad += [f"obsm['{k}']" for k in obsm_keys if TRUTH_NAME_RE.search(str(k))]
    if ref_types:
        rt = set(map(str, ref_types))
        for c in query_obs.columns:
            if c in bad:
                continue
            s = query_obs[c]
            if isinstance(s.dtype, pd.CategoricalDtype) or s.dtype == object or pd.api.types.is_string_dtype(s):
                v = s.dropna().astype(str)
                if len(v) and v.nunique() > 1 and v.isin(rt).mean() >= TRUTH_VALUE_FRACTION:
                    bad.append(f"{c} (values are reference types)")
    if bad:
        raise InputError(
            "query carries a truth-like field: " + ", ".join(map(str, bad))
            + ". The query must not contain labels; the truth belongs to the evaluation side (SPEC rule 2).")


def check_counts(X, what: str, n_check: int = 2_000_000) -> None:
    """X must be raw counts: non-negative integers (any normalisation happens inside the adapter, as the
    method's documentation prescribes). Checks the first n_check values."""
    data = X.data if sp.issparse(X) else np.asarray(X).ravel()
    d = np.asarray(data[:n_check])
    if d.size == 0:
        return
    if (d < 0).any():
        raise InputError(f"{what}.X has negative values: not raw counts")
    if not np.all(np.equal(np.mod(d, 1), 0)):
        raise InputError(f"{what}.X has non-integer values (e.g. {d[np.mod(d, 1) != 0][:3]}): not raw counts")



SPATIAL_OBS_COLS = ("spatial_x", "spatial_y", "spatial_z", "x", "y", "z", "spatial_0", "spatial_1", "spatial_2",
                    "x_centroid", "y_centroid")


def apply_coord_perm(query) -> bool:
    """Permuted-coordinates control of the spatial ablation. If the runner set RUNNER_COORD_PERM (job param
    spatial_mode: permuted), query cell i gets the coordinates of cell coords_from[i], in obsm
    keys containing 'spatial' and in coordinate obs columns. Expression and IDs are untouched."""
    import os
    f = os.environ.get("RUNNER_COORD_PERM")
    if not f:
        return False
    perm = pd.read_csv(f, sep="\t", dtype=str)
    if list(perm["cell_id"]) != [str(x) for x in query.obs_names]:
        raise InputError(f"{f}: cell order does not match the query")
    src = pd.Index([str(x) for x in query.obs_names]).get_indexer(perm["coords_from"])
    if (src < 0).any():
        raise InputError(f"{f}: unknown cell IDs in coords_from")
    for k in list(query.obsm.keys()):
        if "spatial" in str(k).lower():
            query.obsm[k] = np.asarray(query.obsm[k])[src].copy()
    for c in SPATIAL_OBS_COLS:
        if c in query.obs.columns:
            query.obs[c] = query.obs[c].values[src]
    print(f"[io] spatial_mode=permuted: query coordinates permuted ({f})", flush=True)
    return True


def load_inputs(input_dir, shared_only: bool = True, label_key: str = LABEL_KEY,
                check_x: bool = True, query_only: bool = False):
    """Read the standard inputs. Returns (ref, query, ref_types).

    ref, query: AnnData with raw counts in X (CSR). With shared_only=True both are subset
    to shared_genes.txt in that order (default for reference-based methods).
    ref_types:  sorted list of reference labels (ref.obs['cell_type']); the vocabulary of pred.csv.
    """
    import anndata as ad
    d = Path(input_dir)
    t0 = time.time()
    if query_only:   # reference-free methods: the reference is never read (and may be large)
        query = ad.read_h5ad(resolve_input(d, QUERY_H5AD))
        check_query_no_truth(query.obs, None, obsm_keys=list(query.obsm.keys()))
        apply_coord_perm(query)
        if not query.obs_names.is_unique:
            raise InputError("query obs_names are not unique (SPEC: globally unique cell IDs)")
        if not query.var_names.is_unique:
            raise InputError("query var_names are not unique")
        if sp.issparse(query.X) and query.X.format != "csr":
            query.X = sp.csr_matrix(query.X)
        if check_x:
            check_counts(query.X, "query")
        _LAST.clear()
        _LAST.update(input_dir=str(d), query_cells=list(map(str, query.obs_names)), ref_types=None)
        log(f"load_inputs(query_only): query {query.n_obs}x{query.n_vars} ({time.time() - t0:.1f}s)")
        return None, query, None
    ref = ad.read_h5ad(resolve_input(d, REF_H5AD))
    query = ad.read_h5ad(resolve_input(d, QUERY_H5AD))
    ref_types = reference_types(ref.obs, label_key)
    check_query_no_truth(query.obs, ref_types, obsm_keys=list(query.obsm.keys()))
    apply_coord_perm(query)
    if not query.obs_names.is_unique:
        raise InputError("query obs_names are not unique (SPEC: globally unique cell IDs)")
    if not ref.obs_names.is_unique:
        raise InputError("ref obs_names are not unique")
    for a, what in ((ref, "ref"), (query, "query")):
        if not a.var_names.is_unique:
            raise InputError(f"{what} var_names are not unique")
        if sp.issparse(a.X) and a.X.format != "csr":
            a.X = sp.csr_matrix(a.X)
        if check_x:
            check_counts(a.X, what)
    if shared_only:
        genes = [g.strip() for g in resolve_input(d, SHARED_GENES).read_text().splitlines() if g.strip()]
        for a, what in ((ref, "ref"), (query, "query")):
            miss = pd.Index(genes).difference(a.var_names)
            if len(miss):
                raise InputError(f"{len(miss)} shared genes missing from {what} (e.g. {list(miss[:5])})")
        ref = ref[:, genes].copy()
        query = query[:, genes].copy()
    _LAST.clear()
    _LAST.update(input_dir=str(d), query_cells=list(map(str, query.obs_names)), ref_types=ref_types)
    log(f"load_inputs: ref {ref.n_obs}x{ref.n_vars}, query {query.n_obs}x{query.n_vars}, "
        f"{len(ref_types)} types, shared_only={shared_only} ({time.time() - t0:.1f}s)")
    return ref, query, ref_types


# ----------------------------------------------------------------------------- outputs
def _as_frame(df, what: str) -> pd.DataFrame:
    """Accept a DataFrame indexed by cell_id or with a 'cell_id' column; return one indexed by cell_id."""
    if isinstance(df, pd.Series):
        df = df.to_frame()
    if not isinstance(df, pd.DataFrame):
        raise OutputError(f"{what} must be a pandas DataFrame/Series, not {type(df).__name__}")
    if "cell_id" in df.columns:
        df = df.set_index("cell_id")
    df = df.copy()
    df.index = df.index.astype(str)
    df.index.name = "cell_id"
    if not df.index.is_unique:
        dup = df.index[df.index.duplicated()].unique()
        raise OutputError(f"{what}: {len(dup)} duplicated cell_id(s), e.g. {list(dup[:5])}")
    return df


def reference_free() -> bool:
    """True when the runner runs a method whose labels are clusters/topics, not reference types
    (method file `label_space: reference_free`; the runner exports RUNNER_LABEL_SPACE)."""
    import os
    return os.environ.get("RUNNER_LABEL_SPACE", "reference") == "reference_free"


def validate_pred(pred_df, query_cells, ref_types) -> pd.DataFrame:
    df = _as_frame(pred_df, "pred")
    if "pred_label" not in df.columns:
        if df.shape[1] == 1:
            df.columns = ["pred_label"]
        else:
            raise OutputError(f"pred needs a 'pred_label' column (has {list(df.columns)})")
    q = pd.Index(list(map(str, query_cells)))
    missing, extra = q.difference(df.index), df.index.difference(q)
    if len(missing):
        raise OutputError(f"pred is missing {len(missing)}/{len(q)} query cells (e.g. {list(missing[:5])}); "
                          f"write '{UNASSIGNED}' instead of dropping cells")
    if len(extra):
        raise OutputError(f"pred has {len(extra)} cell_id(s) not in the query (e.g. {list(extra[:5])}); "
                          "renamed IDs? (make.unique-style suffixes are not allowed)")
    lab = df.loc[q, "pred_label"]
    empty = lab.isna() | (lab.astype(str).str.strip() == "")
    if empty.any():
        log(f"pred: {int(empty.sum())} empty labels -> '{UNASSIGNED}'")
    lab = lab.astype(object).where(~empty, UNASSIGNED).astype(str)
    bad = [] if (ref_types is None or reference_free()) else sorted(set(lab) - set(ref_types) - {UNASSIGNED})
    if bad:
        raise OutputError(f"pred has {len(bad)} label(s) outside the reference vocabulary: {bad[:10]}")
    return pd.DataFrame({"cell_id": q, "pred_label": lab.values})


def _write_csv(df: pd.DataFrame, path: Path, **kw) -> None:
    tmp = path.with_name(path.name + ".tmp")
    df.to_csv(tmp, index=False, **kw)
    os.replace(tmp, path)


def package_versions(*names) -> dict:
    from importlib import metadata
    out = {}
    for n in names:
        try:
            out[n] = metadata.version(n)
        except metadata.PackageNotFoundError:
            mod = sys.modules.get(n)
            out[n] = getattr(mod, "__version__", None) if mod else None
    return out


def write_outputs(out_dir, pred_df, probs_df=None, native_df=None, versions=None,
                  query_cells=None, ref_types=None) -> dict:
    """Validate and write pred.csv, probs.csv, native.csv, versions.json into the run dir.

    pred_df:   cell_id -> pred_label for every query cell (index or 'cell_id' column).
    probs_df:  cell_id x reference types (columns must be a subset of ref_types).
    native_df: cell_id x method-native fields (optional).
    versions:  {"method_pkg": "x.y", ...}; interpreter and core package versions are added.
    query_cells/ref_types default to what the last load_inputs() call returned.
    """
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    query_cells = query_cells if query_cells is not None else _LAST.get("query_cells")
    ref_types = ref_types if ref_types is not None else _LAST.get("ref_types")
    if query_cells is None or (ref_types is None and not reference_free()):
        raise OutputError("write_outputs needs query_cells and ref_types (call load_inputs first or pass them)")
    q = pd.Index(list(map(str, query_cells)))
    summary = {}

    pred = validate_pred(pred_df, q, ref_types)
    if probs_df is not None:
        pr = _as_frame(probs_df, "probs")
        pr.columns = pr.columns.astype(str)
        extra_cols = [] if (ref_types is None or reference_free()) else sorted(set(pr.columns) - set(ref_types))
        if extra_cols:
            raise OutputError(f"probs has column(s) that are not reference types: {extra_cols[:10]}")
        extra = pr.index.difference(q)
        if len(extra):
            raise OutputError(f"probs has {len(extra)} cell_id(s) not in the query (e.g. {list(extra[:5])})")
        n_miss = len(q.difference(pr.index))
        if n_miss:
            log(f"probs: {n_miss} query cells without scores (written as empty)")
        cols = list(pr.columns) if (ref_types is None or reference_free()) else [t for t in ref_types if t in pr.columns]
        pr = pr.reindex(index=q, columns=cols)
        pr.insert(0, "cell_id", q)
        _write_csv(pr, out / "probs.csv", float_format="%.6g")
        summary["probs_cols"] = len(cols)
        summary["probs_missing_rows"] = n_miss
    if native_df is not None:
        nv = _as_frame(native_df, "native")
        extra = nv.index.difference(q)
        if len(extra):
            raise OutputError(f"native has {len(extra)} cell_id(s) not in the query (e.g. {list(extra[:5])})")
        nv = nv.reindex(q)
        nv.insert(0, "cell_id", q)
        _write_csv(nv, out / "native.csv")
        summary["native_cols"] = nv.shape[1] - 1
    v = {"interpreter": f"python {platform.python_version()}", "executable": sys.executable,
         "platform": platform.platform()}
    v.update(package_versions("anndata", "numpy", "pandas", "scipy"))
    if "torch" in sys.modules:
        t = sys.modules["torch"]
        v["torch"] = t.__version__
        v["torch_cuda"] = getattr(t.version, "cuda", None)
    v.update(versions or {})
    ctx = runner_context()
    if ctx:
        v["runner"] = ctx
        if "setting_overrides_applied" in ctx:   # the runner resolved them; an adapter-side value is stale
            v["setting_overrides_applied"] = ctx["setting_overrides_applied"]
    (out / "versions.json").write_text(json.dumps(v, indent=2, default=str) + "\n")
    _write_csv(pred, out / "pred.csv")   # last, so a valid pred.csv means the outputs are complete
    summary.update(n_cells=len(pred), n_unassigned=int((pred["pred_label"] == UNASSIGNED).sum()))
    log(f"write_outputs: {summary}")
    return summary
