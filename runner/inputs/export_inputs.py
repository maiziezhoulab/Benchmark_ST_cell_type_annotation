#!/usr/bin/env python
"""Build the standard inputs of each setting (one reference + one query) from the source datasets.

Reads runner/settings/<family>.yaml (which cells, sections, count layer and label column to take) and the
source h5ad files named in site.yaml `datasets:`; writes derived/inputs/<setting_id>/ (runner/SPEC.md,
"Standard inputs"), the same for every method, and keeps the true labels in a separate truth tree.

    python runner/inputs/export_inputs.py --list
    python runner/inputs/export_inputs.py --setting merfish_F4C_k17 [--setting ...]
    python runner/inputs/export_inputs.py --all [--family kidney] [--smoke-only] [--force] [--no-mtx]

Per setting it writes (manifest.json last):
    ref.h5ad  query.h5ad  shared_genes.txt  manifest.json
    mtx/{ref,query}_{counts.mtx.gz,genes.tsv,cells.tsv,obs.csv}    (for the R adapters)
    smoke/  (same files for a stratified subset, with its own manifest.json)
    val.h5ad  only for a setting with `validation_ref:` (a labelled validation block: reference-side data from
              another shared reference, same schema as ref.h5ad; for model selection only, never query truth)
and, OUTSIDE the input tree, so no method can read it (evaluation only, located with runner/common/truth.py):
    <truth_root>/<setting_id>/{query_truth.csv, [label_map.json], truth_manifest.json}  (+ smoke/)
    <truth_root>/_shared/refs/<ref_id>/ref_sources.json   the source records of a shared reference
    <truth_root>/_export_cache/source_md5.json            the source-md5 cache
truth_root = site.yaml paths.truth_root (with --out-root X and no --truth-root: X/../truth or X_truth).
References are written once under derived/inputs/_shared/refs/<ref_id>/ and linked into every setting that
uses them (relative symlinks; the manifest records the pointer and the md5).
Layout 3 (current): no adapter-visible manifest locates a labelled source dataset, because the source obs
holds the truth of the query cells. Input and ref manifests list their sources as {name (file name), md5,
size[, role]} without a path; the paths, the source label/section columns (ref.source, query.source),
dataset_roots_from and the settings-file path are in truth_manifest.json `source_records` and in
ref_sources.json.

Dataset roots come from runner/site.yaml `datasets:` (per key), falling back to runner/settings/_datasets.yaml.
Idempotent: a setting (or shared reference) whose build key (resolved config + DATA_EXPORTER_ID + source
size/mtime) matches its manifest, and whose files are all present, is skipped unless --force. An up-to-date
setting written by an older version of this script is migrated without touching its data files: layout 1
(truth inside the input dir): truth written to truth_root first, then the input manifest rewritten, then
(after --grace-s) the old files removed; layout 2 (source paths in the manifests): source records written to
the truth side first, then the input and ref manifests rewritten; the source-md5 cache is moved out of the
inputs root.
--dry-run reports what would happen and writes nothing.
"""
from __future__ import annotations

import argparse
import copy
import datetime as dt
import glob
import gzip
import hashlib
import importlib.metadata
import json
import os
import platform
import re
import shutil
import socket
import sys
import time
from pathlib import Path

import h5py
import numpy as np
import pandas as pd
import scipy.sparse as sp
import yaml

import anndata as ad

RUNNER = Path(__file__).resolve().parents[1]
NB = RUNNER.parent          # the folder that holds runner/; default inputs go to <NB>/derived/inputs
SETTINGS_DIR = RUNNER / "settings"
DEFAULT_OUT = NB / "derived" / "inputs"
sys.path.insert(0, str(RUNNER))
import manifest as mf  # noqa: E402  (runner/manifest.py, stdlib only)


def _load_truth_helper():
    import importlib.util
    spec = importlib.util.spec_from_file_location("runner_truth", RUNNER / "common" / "truth.py")
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


TRUTH = _load_truth_helper()     # runner/common/truth.py: truth_root() from site.yaml paths.truth_root


class DryRunRebuild(Exception):
    """--dry-run: this item would be (re)built from the sources."""

EXPORTER_REL = "runner/inputs/export_inputs.py"
# Build keys hash this id, not the file's sha256: the data files (h5ad, mtx, shared_genes.txt) written by this
# exporter are byte-identical to those of the exporter version with this sha256, so layout-only edits (truth
# location, manifest fields) re-use the existing inputs instead of rebuilding them. Set it to the new sha256 of
# this file whenever an edit can change a data file (then every setting is rebuilt on the next run).
DATA_EXPORTER_ID = "55d8a751bf24140699f557998178a0efe9cca8d9f4922f4f7086ac183c9b976f"
INPUT_LAYOUT = 3            # 1: truth inside the input dir (early exports); 2: truth under truth_root;
                            # 3: + no source path / source label column in any adapter-visible manifest
LAYOUT_NOTE = ("no evaluation data and no source-dataset locator in the input tree (runner/SPEC.md rule 2): the "
               "truth and the source records are under site.yaml paths.truth_root (runner/common/truth.py)")
REF_RECORD = "ref_sources.json"   # <truth_root>/_shared/refs/<ref_id>/: the evaluation-side source record of a ref
EVAL_FILES = ("query_truth.csv", "label_map.json")
VAL_FILE = "val.h5ad"       # labelled validation block of a setting with `validation_ref:` (reference side)
VAL_ROLE = ("labelled validation block (reference side, not query truth): cells of another labelled section, same "
            "schema as ref.h5ad (obs cell_type); for model selection / early stopping only; not training data and "
            "never a query")
TRUTH_SCHEMA = "nbme-truth/1"
SMOKE = dict(ref_max=2000, min_per_type=5, query_max=500, seed=0)
DENSE_BLOCK = 4096          # rows per block when reading dense count matrices
CACHE_MAX_NNZ = 150_000_000  # keep whole sparse matrices of at most this size in memory (MERFISH, atlas)
MTX_CHUNK = 4_000_000       # nonzeros per text chunk in the MTX writer
MTX_ORIENTATION = "genes_x_cells"  # Matrix Market files are genes (rows) x cells (columns), like 10x / Seurat ReadMtx


def log(msg):
    print(f"[{dt.datetime.now().strftime('%H:%M:%S')}] {msg}", flush=True)


def sha256_json(obj) -> str:
    return hashlib.sha256(json.dumps(obj, sort_keys=True, default=str).encode()).hexdigest()


def rel_to_nb(p) -> str:
    """Path relative to the folder that holds runner/ (absolute if outside it), for the manifests."""
    try:
        return Path(p).resolve().relative_to(NB.resolve()).as_posix()
    except ValueError:
        return str(p)


# ----------------------------------------------------------------------------------------- configuration
def load_yaml(p):
    with open(p) as fh:
        return yaml.safe_load(fh) or {}


def dataset_roots():
    """{key: path}; runner/site.yaml `datasets:` wins per key over runner/settings/_datasets.yaml."""
    roots, origin = {}, {}
    fb = SETTINGS_DIR / "_datasets.yaml"
    if fb.exists():
        for k, v in (load_yaml(fb).get("datasets") or {}).items():
            roots[k], origin[k] = str(v), "runner/settings/_datasets.yaml"
    site = RUNNER / "site.yaml"
    if site.exists():
        for k, v in (load_yaml(site).get("datasets") or {}).items():
            if isinstance(v, str):
                roots[k], origin[k] = v, "runner/site.yaml"
    return roots, origin


def load_settings():
    """Parse every family file. Returns ({setting_id: spec}, {ref_id: spec})."""
    settings, refs = {}, {}
    for p in sorted(SETTINGS_DIR.glob("*.yaml")):
        if p.name.startswith("_"):
            continue
        cfg = load_yaml(p)
        fam = cfg.get("family", p.stem)
        sources = cfg.get("sources") or {}
        defaults = cfg.get("defaults") or {}
        fam_refs = dict(cfg.get("refs") or {})
        fam_settings = {}
        for sid, s in (cfg.get("settings") or {}).items():
            merged = copy.deepcopy(defaults)
            merged.update(copy.deepcopy(s))
            fam_settings[sid] = merged
        for blk in cfg.get("series") or []:  # reference-size series: one setting per k
            for k in blk["ks"]:
                sid = blk["setting"].format(k=k)
                rid = f"{sid}__ref"
                r = copy.deepcopy(blk["ref"])
                r["select"] = {**(r.get("select") or {}), "k": int(k)}
                fam_refs[rid] = r
                fam_settings[sid] = {"ref": rid, "query": copy.deepcopy(blk["query"]),
                                     "description": str(blk.get("description", "")).format(k=k),
                                     **{x: copy.deepcopy(blk[x]) for x in ("eval", "reported_outputs") if x in blk}}
        for rid, r in fam_refs.items():
            spec = {"ref_id": rid, "family": fam, "source_name": r["source"], "source": copy.deepcopy(sources[r["source"]]),
                    "select": r.get("select") or {}, "drop_types": list(r.get("drop_types") or []),
                    "description": r.get("description", "")}
            if rid in refs and sha256_json({k: v for k, v in refs[rid].items() if k != "family"}) != \
                    sha256_json({k: v for k, v in spec.items() if k != "family"}):
                raise ValueError(f"reference id '{rid}' defined differently in two family files")
            refs[rid] = spec
        for sid, s in fam_settings.items():
            if sid in settings:
                raise ValueError(f"setting '{sid}' defined twice")
            q = s["query"]
            settings[sid] = {
                "setting_id": sid, "family": fam, "settings_file": p.relative_to(NB).as_posix(),
                "description": s.get("description", ""), "ref_id": s["ref"],
                "query": {"source_name": q["source"], "source": copy.deepcopy(sources[q["source"]]),
                          "select": q.get("select") or {}},
                "eval": copy.deepcopy(s.get("eval") or {}),
                "reported_outputs": copy.deepcopy(s.get("reported_outputs") or []),
            }
            if s["ref"] not in refs:
                raise ValueError(f"{sid}: unknown reference '{s['ref']}'")
            if s.get("validation_ref"):
                if s["validation_ref"] not in refs:
                    raise ValueError(f"{sid}: unknown validation reference '{s['validation_ref']}'")
                if s["validation_ref"] == s["ref"]:
                    raise ValueError(f"{sid}: validation_ref must differ from ref")
                settings[sid]["validation_ref_id"] = s["validation_ref"]
    return settings, refs


# ----------------------------------------------------------------------------------------- source files
_MD5_DISK = None
_CACHE = {"path": None, "legacy": None, "readonly": False}


def configure_md5_cache(truth_root, out_root, readonly=False):
    """The source-md5 cache lists the labelled source files by path, so it lives on the evaluation side:
    <truth_root>/_export_cache/source_md5.json. Exports up to layout 2 kept it in <out_root>/_cache/;
    that file is read as a fallback, and a real (not --dry-run) run moves it (finish_md5_cache)."""
    global _MD5_DISK
    _MD5_DISK = None
    _CACHE.update(path=Path(truth_root) / "_export_cache" / "source_md5.json",
                  legacy=Path(out_root) / "_cache" / "source_md5.json", readonly=bool(readonly))


def _md5_cache_path(out_root=None):
    if _CACHE["path"] is None:
        configure_md5_cache(default_truth_root(out_root or DEFAULT_OUT), out_root or DEFAULT_OUT)
    return _CACHE["path"]


def _write_md5_cache(cp, data):
    cp.parent.mkdir(parents=True, exist_ok=True)
    tmp = cp.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, indent=1, sort_keys=True))
    os.replace(tmp, cp)


def source_md5(path, out_root=None):
    """md5 of a (large, read-only) source file, cached on disk by (realpath, size, mtime_ns). Returns the full
    source record {path, md5, size}: evaluation side only (public_sources() drops the path)."""
    global _MD5_DISK
    cp = _md5_cache_path(out_root)
    if _MD5_DISK is None:
        _MD5_DISK = {}
        for c in (_CACHE["legacy"], cp):   # the new cache wins
            if c is not None and Path(c).exists():
                _MD5_DISK.update(json.loads(Path(c).read_text()))
    p = Path(path).resolve()
    st = p.stat()
    key = f"{p}|{st.st_size}|{st.st_mtime_ns}"
    if key not in _MD5_DISK:
        t0 = time.time()
        _MD5_DISK[key] = mf.md5_file(p)
        log(f"  md5 {p.name} ({st.st_size / 1e9:.2f} GB) in {time.time() - t0:.0f} s")
        if not _CACHE["readonly"]:
            _write_md5_cache(cp, _MD5_DISK)
    return {"path": str(p), "md5": _MD5_DISK[key], "size": st.st_size}


def finish_md5_cache():
    """Real run: the legacy <out_root>/_cache/source_md5.json is merged into the evaluation-side cache and removed
    (with <out_root>/_cache/ if that is then empty). Returns the new cache path if something was moved."""
    leg, cp = _CACHE["legacy"], _CACHE["path"]
    if _CACHE["readonly"] or leg is None or not Path(leg).exists():
        return None
    data = json.loads(Path(leg).read_text())
    if Path(cp).exists():
        data.update(json.loads(Path(cp).read_text()))
    if _MD5_DISK:
        data.update(_MD5_DISK)
    _write_md5_cache(Path(cp), data)
    Path(leg).unlink()
    try:
        Path(leg).parent.rmdir()
    except OSError:
        pass
    return cp


def public_sources(entries):
    """Source records as an adapter may see them (layout 3): the file name instead of the path, and md5,
    size (to check that two machines hold the same copy of a source file) and role."""
    out = []
    for e in entries or []:
        e = dict(e)
        name = Path(e.pop("path")).name if e.get("path") else e.pop("name", None)
        e.pop("name", None)
        out.append({"name": name, **e})
    return out


def ref_source_block(rspec):
    """The evaluation-side description of how a reference is read from its source (label/section columns...)."""
    return {"dataset_key": rspec["source"]["dataset"], "counts": rspec["source"]["counts"],
            "label_col": rspec["source"]["label_col"], "label_map": rspec["source"].get("label_map") or {},
            "section_col": rspec["source"].get("section_col"), "select": rspec["select"],
            "drop_types": rspec["drop_types"]}


def fingerprint(path):
    st = Path(path).stat()
    return [str(Path(path).resolve()), st.st_size, st.st_mtime_ns]


def source_files(src, roots, sections=None):
    """[(section_key_or_None, path)] for a source; per-file sources need the section list."""
    ds = src["dataset"]
    if ds not in roots:
        raise KeyError(f"dataset key '{ds}' not found in runner/site.yaml datasets: or runner/settings/_datasets.yaml")
    root = Path(roots[ds])
    if src.get("file"):
        if not sections:
            raise ValueError(f"per-file source {ds} needs select.sections")
        return [(str(s), root / src["file"].format(section=s)) for s in sections]
    return [(None, root)]


def _dec(a):
    a = np.asarray(a)
    if a.dtype.kind in "SO":
        return np.array([x.decode() if isinstance(x, bytes) else x for x in a], dtype=object)
    return a


def h5_index(g):
    return _dec(g[g.attrs.get("_index", "_index")][:]).astype(str)


def h5_col(g, c):
    x = g[c]
    if isinstance(x, h5py.Group):  # categorical (anndata >= 0.8)
        cats, codes = _dec(x["categories"][:]), x["codes"][:]
        out = np.empty(len(codes), dtype=object)
        ok = codes >= 0
        out[ok] = cats[codes[ok]]
        out[~ok] = None
        return out
    v = x[:]
    old = g.get("__categories")
    if old is not None and c in old:  # anndata < 0.8 categorical
        cats = _dec(old[c][:])
        out = np.empty(len(v), dtype=object)
        ok = v >= 0
        out[ok] = cats[v[ok]]
        out[~ok] = None
        return out
    return _dec(v)


def as_str(v):
    """Values -> strings; integer-valued numbers without '.0' (n_section 6 -> '6')."""
    v = np.asarray(v)
    if v.dtype.kind in "iu":
        return v.astype(str).astype(object)
    if v.dtype.kind == "f":
        return np.array([str(int(x)) if np.isfinite(x) and x == int(x) else str(x) for x in v], dtype=object)
    return np.array([None if x is None else str(x) for x in v], dtype=object)


_OBS_CACHE = {}


def read_obs(path, cols):
    key = (str(path), tuple(sorted(cols)))
    if key not in _OBS_CACHE:
        with h5py.File(path, "r") as f:
            o = f["obs"]
            missing = [c for c in cols if c not in o]
            if missing:
                raise KeyError(f"{path}: obs columns {missing} not found")
            df = pd.DataFrame({c: h5_col(o, c) for c in cols}, index=h5_index(o))
        _OBS_CACHE[key] = df
    return _OBS_CACHE[key]


def counts_node(f, key):
    if key == "X":
        return f["X"]
    if key == "raw/X":
        return f["raw"]["X"]
    if key.startswith("layers/"):
        return f["layers"][key[len("layers/"):]]
    raise ValueError(f"unknown counts key {key}")


def genes_of(f, key, gene_col=None):
    var = f["raw"]["var"] if key == "raw/X" else f["var"]
    g = as_str(h5_col(var, gene_col)) if gene_col else h5_index(var)
    return np.asarray(g, dtype=object)


def validate_counts(M, what):
    """Return CSR int32 with sorted indices and no explicit zeros; raise if not non-negative integers."""
    M = sp.csr_matrix(M)
    d = M.data
    if d.size:
        if not np.all(np.isfinite(d)):
            raise ValueError(f"{what}: non-finite count values")
        if d.min() < 0:
            raise ValueError(f"{what}: negative count values (min {d.min()})")
        if not np.array_equal(d, np.round(d)):
            raise ValueError(f"{what}: non-integer count values (e.g. {d[d != np.round(d)][:5]})")
        if d.max() > np.iinfo(np.int32).max:
            raise ValueError(f"{what}: counts exceed int32")
    M = sp.csr_matrix((d.astype(np.int32), M.indices, M.indptr), shape=M.shape)
    M.eliminate_zeros()
    M.sort_indices()
    return M


_MAT_CACHE = {}


def _sparse_meta(node):
    a = dict(node.attrs)
    enc = a.get("encoding-type") or a.get("h5sparse_format")
    enc = {"csr": "csr_matrix", "csc": "csc_matrix"}.get(enc, enc)
    shape = tuple(int(x) for x in (a.get("shape") if "shape" in a else a.get("h5sparse_shape")))
    return enc, shape


def read_count_rows(path, key, rows):
    """Counts of the given rows (sorted, unique) of a source file as validated CSR int32."""
    rows = np.asarray(rows, dtype=np.int64)
    assert np.all(np.diff(rows) > 0), "rows must be sorted and unique"
    ck = (str(path), key)
    if ck in _MAT_CACHE:
        return _MAT_CACHE[ck][rows]
    with h5py.File(path, "r") as f:
        node = counts_node(f, key)
        if isinstance(node, h5py.Dataset):  # dense
            n_genes = node.shape[1]
            blocks = []
            for i in range(0, len(rows), DENSE_BLOCK):
                r = rows[i:i + DENSE_BLOCK]
                blk = node[r[0]:r[-1] + 1] if r[-1] - r[0] + 1 == len(r) else node[r]
                blocks.append(validate_counts(sp.csr_matrix(blk), f"{path}:{key}"))
            return sp.vstack(blocks, format="csr") if blocks else sp.csr_matrix((0, n_genes), dtype=np.int32)
        enc, shape = _sparse_meta(node)
        nnz = node["data"].shape[0]
        if enc == "csc_matrix" or nnz <= CACHE_MAX_NNZ:
            data, indices, indptr = node["data"][:], node["indices"][:], node["indptr"][:]
            if enc == "csc_matrix":
                full = sp.csc_matrix((data, indices, indptr), shape=shape).tocsr()
            else:
                full = sp.csr_matrix((data, indices, indptr), shape=shape)
            full = validate_counts(full, f"{path}:{key}")
            if full.nnz <= CACHE_MAX_NNZ:
                _MAT_CACHE[ck] = full
            return full[rows]
        # big CSR: read contiguous runs of rows only
        indptr = node["indptr"][:]
        breaks = np.where(np.diff(rows) != 1)[0]
        starts = np.r_[rows[0], rows[breaks + 1]]
        ends = np.r_[rows[breaks], rows[-1]] + 1
        parts = []
        for a, b in zip(starts, ends):
            lo, hi = indptr[a], indptr[b]
            ip = indptr[a:b + 1] - lo
            parts.append(sp.csr_matrix((node["data"][lo:hi], node["indices"][lo:hi], ip), shape=(b - a, shape[1])))
        return validate_counts(sp.vstack(parts, format="csr"), f"{path}:{key}")


def read_spatial(path, spec, rows, obs_df=None):
    if not spec:
        return None
    if isinstance(spec, str) and spec.startswith("obsm/"):
        with h5py.File(path, "r") as f:
            a = f["obsm"][spec[len("obsm/"):]][:]
        return np.asarray(a[rows][:, :2], dtype=np.float64)
    if isinstance(spec, (list, tuple)) and len(spec) == 2:
        return np.column_stack([obs_df[spec[0]].to_numpy(float), obs_df[spec[1]].to_numpy(float)])[rows]
    raise ValueError(f"bad spatial spec {spec}")


# ----------------------------------------------------------------------------------------- selection
def select_rows(o, sel, file_section=None):
    """Row positions (in the requested order) selected by a `select:` spec on the obs table `o`."""
    sec = o["section"]
    m = np.ones(len(o), bool)
    if sel.get("section_prefix"):
        m &= sec.str.startswith(str(sel["section_prefix"])).to_numpy()
    if sel.get("exclude_sections"):
        m &= ~sec.isin([str(s) for s in sel["exclude_sections"]]).to_numpy()
    for col, vals in (sel.get("where") or {}).items():
        m &= pd.Series(as_str(o[col].to_numpy())).isin([str(v) for v in vals]).to_numpy()
    for col, vals in (sel.get("where_not") or {}).items():
        m &= ~pd.Series(as_str(o[col].to_numpy())).isin([str(v) for v in vals]).to_numpy()
    if sel.get("sections") and file_section is None:
        secs = [str(s) for s in sel["sections"]]
        if sel.get("k"):
            secs = secs[:int(sel["k"])]
        present = set(sec.unique())
        miss = [s for s in secs if s not in present]
        if miss:
            raise ValueError(f"sections not found in source: {miss}")
        return np.concatenate([np.where(m & (sec == s).to_numpy())[0] for s in secs])
    return np.where(m)[0]


class Part:
    """One side (ref or query) of a setting: obs table indexed by cell_id, genes, counts, coordinates."""

    def __init__(self):
        self.obs = None       # DataFrame indexed by cell_id
        self.label = None     # Series (cell_type for ref / truth for query), index = cell_id
        self.label_raw = None
        self.genes = None
        self.X = None
        self.spatial = None
        self.extra_obsm = {}
        self.files = []       # [(section_key, path)]
        self.rows = {}        # path -> row positions (source order kept as requested)
        self.sectioned = True  # False for references without sections (snRNA): no obs['section']
        self.var_extra = {}    # extra var columns (e.g. the source var_names when gene_col is used)


def build_part(spec, roots, role, want_counts=True, subset=None):
    """Read one side. `subset`: optional positions (into the full selection) to read instead of everything."""
    src, sel = spec["source"], spec["select"]
    files = source_files(src, roots, sel.get("sections"))
    sec_col, lab_col = src.get("section_col"), src["label_col"]
    extra_cols = list(src.get("ref_obs" if role == "ref" else "query_obs") or [])
    sp_cols = list(src["spatial"]) if isinstance(src.get("spatial"), (list, tuple)) else []
    need = sorted({c for c in [sec_col, lab_col, *extra_cols, *sp_cols, *(sel.get("where") or {}),
                                *(sel.get("where_not") or {})] if c})
    obs_parts, lab_raw, X_parts, sp_parts, extra_parts, genes0 = [], [], [], [], {}, None
    part = Part()
    part.sectioned = bool(sec_col) or bool(src.get("file"))
    offset = 0
    for fsec, path in files:
        o = read_obs(path, need).copy()
        o["section"] = as_str(o[sec_col].to_numpy()) if sec_col else (fsec if fsec is not None else "")
        rows = select_rows(o, sel, file_section=fsec)
        # `subset` indexes the selection over all files in order; keep the part that falls in this file
        if subset is not None:
            keep = subset[(subset >= offset) & (subset < offset + len(rows))] - offset
            offset += len(rows)
            rows = rows[keep]
        if len(rows) == 0:
            continue
        part.files.append((fsec, path))
        oo = o.iloc[rows]
        orig = oo.index.to_numpy().astype(str)
        if src.get("id_prefix"):
            tags = oo["section"].map(src["id_prefix"])
            if tags.isna().any():
                raise ValueError(f"id_prefix has no tag for sections {sorted(oo['section'][tags.isna()].unique())}")
            cid = (tags + "_" + pd.Series(orig, index=oo.index)).to_numpy()
        else:
            cid = orig
        df = pd.DataFrame({"orig_id": orig}, index=pd.Index(cid, name=None))
        if part.sectioned:
            df["section"] = oo["section"].to_numpy()
        for c in extra_cols:
            df[c] = as_str(oo[c].to_numpy())
        obs_parts.append(df)
        lab_raw.append(as_str(oo[lab_col].to_numpy()))
        with h5py.File(path, "r") as f:
            g = genes_of(f, src["counts"], src.get("gene_col"))
            if src.get("gene_col"):
                part.var_extra["source_var_name"] = genes_of(f, src["counts"])
        if src.get("gene_rename"):  # optional symbol harmonisation, e.g. {Ctgf: Ccn2}
            g = np.array([src["gene_rename"].get(x, x) for x in g], dtype=object)
        if genes0 is None:
            genes0 = g
        elif not np.array_equal(g, genes0):
            raise ValueError(f"gene order differs between files of source {src['dataset']}")
        # h5py reads rows in increasing order only: read sorted, then restore the requested order with inv
        order = np.argsort(rows, kind="stable")
        srt = rows[order]
        inv = np.empty_like(order)
        inv[order] = np.arange(len(order))
        if want_counts:
            X_parts.append(read_count_rows(path, src["counts"], srt)[inv])
        spa = read_spatial(path, src.get("spatial"), rows, o)
        if spa is not None:
            sp_parts.append(spa)
        for k in src.get("extra_obsm") or []:
            with h5py.File(path, "r") as f:
                extra_parts.setdefault(k, []).append(np.asarray(f["obsm"][k][:][rows], dtype=np.float64))
        part.rows[str(path)] = rows
    if not obs_parts:
        raise ValueError(f"{role}: selection {sel} selected no cells")
    part.obs = pd.concat(obs_parts)
    raw = pd.Series(np.concatenate(lab_raw), index=part.obs.index)
    part.label_raw = raw
    lm = src.get("label_map") or {}
    part.label = raw.map(lambda v: lm.get(v, v) if v is not None else None) if lm else raw.copy()
    part.genes = genes0
    if pd.Index(genes0).has_duplicates:
        dup = pd.Index(genes0)[pd.Index(genes0).duplicated()].unique()[:10].tolist()
        raise ValueError(f"duplicated gene names in {src['dataset']}: {dup}")
    part.X = sp.vstack(X_parts, format="csr") if want_counts else None
    part.spatial = np.vstack(sp_parts) if sp_parts else None
    part.extra_obsm = {k: np.vstack(v) for k, v in extra_parts.items()}
    return part


# ----------------------------------------------------------------------------------------- writers
def _atomic(path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    return path.with_name(path.name + ".partial")


def write_h5ad(path, X, obs, genes, spatial=None, extra_obsm=None, uns=None, var_extra=None):
    obs = obs.copy()
    for c in obs.columns:
        if obs[c].dtype == object and c not in ("orig_id",):
            obs[c] = pd.Categorical(obs[c])
    var = pd.DataFrame(index=pd.Index(list(genes), dtype=object))
    for k, v in (var_extra or {}).items():
        var[k] = np.asarray(v, dtype=object)
    a = ad.AnnData(X=X, obs=obs, var=var)
    if spatial is not None:
        a.obsm["spatial"] = spatial
    for k, v in (extra_obsm or {}).items():
        a.obsm[k] = v
    if uns:
        a.uns["nbme_inputs"] = uns
    tmp = _atomic(path)
    a.write_h5ad(tmp)
    os.replace(tmp, path)


def write_text(path, text):
    tmp = _atomic(path)
    tmp.write_text(text)
    os.replace(tmp, path)


def write_csv(path, df, **kw):
    tmp = _atomic(path)
    df.to_csv(tmp, **kw)
    os.replace(tmp, path)


def write_mtx_gz(path, X, comment=""):
    """Matrix Market coordinate integer, genes (rows) x cells (columns), entries column-major (cell by cell).
    Deterministic gzip (no name, mtime 0)."""
    X = sp.csr_matrix(X)
    n_cells, n_genes = X.shape
    tmp = _atomic(path)
    ip, ind, dat = X.indptr, X.indices, X.data
    with open(tmp, "wb") as raw, gzip.GzipFile(fileobj=raw, mode="wb", compresslevel=4, mtime=0, filename="") as gz:
        head = "%%MatrixMarket matrix coordinate integer general\n"
        if comment:
            head += "".join(f"% {line}\n" for line in comment.splitlines())
        head += f"{n_genes} {n_cells} {X.nnz}\n"
        gz.write(head.encode())
        # The CSR rows (cells) become MTX columns. Write about MTX_CHUNK nonzeros (at least one cell) per chunk.
        c0 = 0
        while c0 < n_cells:
            c1 = int(np.searchsorted(ip, ip[c0] + MTX_CHUNK, side="right")) - 1
            c1 = min(max(c1, c0 + 1), n_cells)
            lo, hi = ip[c0], ip[c1]
            cols = np.repeat(np.arange(c0 + 1, c1 + 1, dtype=np.int64), np.diff(ip[c0:c1 + 1]))
            df = pd.DataFrame({"g": ind[lo:hi].astype(np.int64) + 1, "c": cols, "v": dat[lo:hi]})
            gz.write(df.to_csv(sep=" ", header=False, index=False, lineterminator="\n").encode())
            c0 = c1
    os.replace(tmp, path)


def obs_table(part, role):
    """The obs.csv of the MTX export: cell_id, (cell_type), orig_id, section, extras, x, y."""
    df = part.obs.copy()
    if role == "ref":
        df.insert(0, "cell_type", part.label.to_numpy())
    if part.spatial is not None:
        df["x"], df["y"] = part.spatial[:, 0], part.spatial[:, 1]
    df.index.name = "cell_id"
    return df


def write_side(d, part, role, genes_comment, mtx=True, uns=None):
    """ref.h5ad / query.h5ad (+ mtx/<role>_*) into directory d."""
    d = Path(d)
    obs = part.obs.copy()
    if role == "ref":
        obs.insert(0, "cell_type", part.label.to_numpy())
    write_h5ad(d / f"{role}.h5ad", part.X, obs, part.genes, part.spatial, part.extra_obsm, uns, part.var_extra)
    if mtx:
        m = d / "mtx"
        write_mtx_gz(m / f"{role}_counts.mtx.gz", part.X, comment=genes_comment)
        write_text(m / f"{role}_genes.tsv", "\n".join(part.genes) + "\n")
        write_text(m / f"{role}_cells.tsv", "\n".join(part.obs.index) + "\n")
        write_csv(m / f"{role}_obs.csv", obs_table(part, role))


def link(dst, target):
    """Relative symlink dst -> target (replacing dst)."""
    dst, target = Path(dst), Path(target)
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.is_symlink() or dst.exists():
        dst.unlink()
    os.symlink(os.path.relpath(target, dst.parent), dst)


# ----------------------------------------------------------------------------------------- smoke subsets
def smoke_ref_positions(labels):
    """<= ref_max cells, stratified by type, >= min_per_type per type where possible (seeded)."""
    labels = np.asarray(labels, dtype=object).astype(str)
    n = len(labels)
    if n <= SMOKE["ref_max"]:
        return np.arange(n)
    rng = np.random.default_rng(SMOKE["seed"])
    types, inv, counts = np.unique(labels, return_inverse=True, return_counts=True)
    per = SMOKE["min_per_type"] if SMOKE["min_per_type"] * len(types) <= SMOKE["ref_max"] else SMOKE["ref_max"] // len(types)
    base = np.minimum(counts, per)
    budget = SMOKE["ref_max"] - int(base.sum())
    cap = counts - base
    alloc = np.floor(budget * cap / cap.sum()).astype(int) if cap.sum() else np.zeros_like(cap)
    take = base + np.minimum(alloc, cap)
    sel = [rng.choice(np.where(inv == t)[0], int(take[t]), replace=False) for t in range(len(types))]
    return np.sort(np.concatenate(sel))


def smoke_query_positions(n):
    if n <= SMOKE["query_max"]:
        return np.arange(n)
    rng = np.random.default_rng(SMOKE["seed"])
    return np.sort(rng.choice(n, SMOKE["query_max"], replace=False))


# ----------------------------------------------------------------------------------------- checks
def count_stats(X):
    d = X.data
    return {"pass": bool(d.size == 0 or (d.min() >= 0 and np.issubdtype(d.dtype, np.integer))),
            "dtype": str(d.dtype), "format": X.format, "min_nonzero": int(d.min()) if d.size else None,
            "max": int(d.max()) if d.size else None, "nnz": int(X.nnz),
            "cells_with_zero_counts": int((np.diff(X.indptr) == 0).sum()),
            "genes_with_zero_counts": int((np.bincount(X.indices, minlength=X.shape[1]) == 0).sum())}


def id_checks(ref_ids, q_ids, q_orig):
    r, q = pd.Index(ref_ids), pd.Index(q_ids)
    return {
        "ref_ids_unique": {"pass": bool(r.is_unique), "n_duplicated": int(r.duplicated().sum())},
        "query_ids_unique": {"pass": bool(q.is_unique), "n_duplicated": int(q.duplicated().sum())},
        "ref_query_ids_disjoint": {"pass": bool(len(r.intersection(q)) == 0), "n_shared": int(len(r.intersection(q)))},
        "query_orig_ids_unique": {"pass": bool(pd.Index(q_orig).is_unique)},
    }


def leak_check(q_obs, truth, label_col):
    """No truth column in the query; flag any other column that determines the truth (purity >= 0.95)."""
    cols = [c for c in q_obs.columns if c not in ("orig_id",)]
    suspect = {}
    for c in cols:
        v = q_obs[c].astype(str)
        if v.nunique() <= 1 or v.nunique() >= 0.5 * len(v):
            continue
        pur = pd.crosstab(v, truth.astype(str)).max(axis=1).sum() / len(v)
        base = truth.astype(str).value_counts(normalize=True).iloc[0]
        if pur >= 0.95 and pur > base + 0.05:
            suspect[c] = round(float(pur), 4)
    has_label = label_col in q_obs.columns or "cell_type" in q_obs.columns
    return {"pass": bool(not has_label and not suspect), "query_obs_columns": list(q_obs.columns),
            "truth_source_column_absent": bool(not has_label), "columns_predicting_truth": suspect}


def reported_output_checks(entries, q_orig, q_section, roots):
    """Compare the query cells with the cells in every published output file of this configuration (globs under
    the optional dataset root nb_working_copy, a copy of the original results; default: the folder that holds
    runner/), to confirm that the rebuilt query holds the cells the published runs scored. A mismatch or a
    missing file ('no file') is a manifest warning, not an error."""
    nb = Path(roots.get("nb_working_copy", NB))
    q_orig = np.asarray(q_orig).astype(str)
    qset = set(q_orig)
    out = []
    for e in entries:
        e = {"glob": e} if isinstance(e, str) else dict(e)
        pat = e["glob"].format(query_section=q_section)
        files = sorted(glob.glob(str(nb / pat)))
        if not files:
            out.append({"glob": pat, "status": "no file"})
            continue
        res = []
        for fp in files:
            try:
                flt = {k: str(v).format(query_section=q_section) for k, v in (e.get("filter") or {}).items()}
                if e.get("id_col") or flt:
                    id_col = e.get("id_col") or pd.read_csv(fp, nrows=0).columns[0]
                    t = pd.read_csv(fp, usecols=[id_col, *flt], dtype=str, keep_default_na=False)
                    for k, v in flt.items():
                        t = t[t[k] == v]
                    ids = t[id_col].astype(str)
                else:
                    ids = pd.read_csv(fp, usecols=[0], dtype=str, keep_default_na=False).iloc[:, 0].astype(str)
                tf = e.get("id_transform")
                if tf and tf.startswith("positional:"):
                    off = int(tf.split(":", 1)[1])
                    pos = ids.astype(int).to_numpy() - off
                    ok = (pos >= 0) & (pos < len(q_orig))
                    ids = pd.Series(np.where(ok, q_orig[np.clip(pos, 0, len(q_orig) - 1)], "<out of range>"))
                elif tf and tf.startswith("regex_strip:"):
                    ids = ids.str.replace(tf.split(":", 1)[1], "", regex=True)
                ids = ids.to_numpy()
                uniq = pd.unique(ids)
                n_match = int(sum(1 for x in uniq if x in qset))
                extra = [x for x in uniq if x not in qset]
                r = {"file": rel_to_nb(fp), "n_rows": int(len(ids)), "n_unique_ids": int(len(uniq)),
                     "n_match_query": n_match, "n_query_missing": int(len(qset) - n_match), "n_extra_ids": len(extra),
                     "extra_id_examples": extra[:5]}
                if extra:  # diagnostic: IDs renamed by make.unique-style suffixing ('CELL.3' -> 'CELL.3.1')?
                    stripped = {re.sub(r"\.\d+$", "", x) for x in extra}
                    r["n_extra_matching_after_suffix_strip"] = int(len((stripped & qset) - set(uniq)))
                if tf:
                    r["id_transform"] = tf
                if n_match == len(qset) and len(ids) == len(qset) and not extra:
                    r["status"] = "match"
                elif not extra and len(uniq) == len(ids) and n_match < len(qset):
                    r["status"] = "subset"
                else:
                    r["status"] = "MISMATCH"
                res.append(r)
            except Exception as err:  # noqa: BLE001
                res.append({"file": rel_to_nb(fp), "status": f"unreadable: {err}"})
        if e.get("pick") == "best":
            res = [max(res, key=lambda r: r.get("n_match_query", -1))]
        out.extend(res)
    return out


def reference_absent(ev, truth_types, ref_types, label_map):
    """Query truth types without a reference counterpart. Their cells are scored separately, not as errors
    of the shared types, as in the paper's Methods."""
    rule = ev.get("reference_absent", "truth_not_in_ref_types")
    rt = set(ref_types)
    if rule == "truth_not_in_label_map_keys":
        absent = []
        for t in truth_types:
            vals = label_map.get(t)
            vals = [vals] if isinstance(vals, str) else (vals or [])
            if t not in label_map or not (set(vals) & rt):
                absent.append(t)
    elif rule == "truth_not_in_ref_types_after_harmonisation":
        ht, hp = ev.get("harmonise_truth") or {}, ev.get("harmonise_pred") or {}
        rth = {hp.get(x, x) for x in rt}
        absent = [t for t in truth_types if ht.get(t, t) not in rth]
    else:
        absent = [t for t in truth_types if t not in rt]
    return rule, sorted(absent)


# ----------------------------------------------------------------------------------------- shared references
def exporter_info():
    me = Path(__file__).resolve()
    return {"script": EXPORTER_REL, "sha256": mf.sha256_file(me), "data_id": DATA_EXPORTER_ID, "git": None,
            "python": platform.python_version(), "env": sys.prefix,
            "versions": {m: importlib.metadata.version(m) for m in ("anndata", "numpy", "scipy", "pandas", "h5py", "PyYAML")}}


def files_ok(d, files):
    for name, e in files.items():
        p = Path(d) / name
        if not p.exists() or p.stat().st_size != e["size"]:
            return False
    return True


class RefInfo(dict):
    pass


def ensure_ref(rid, rspec, roots, out_root, args, exp, cache):
    """Build (or reuse) derived/inputs/_shared/refs/<rid>/ and return its summary."""
    if rid in cache:
        return cache[rid]
    rdir = Path(out_root) / "_shared" / "refs" / rid
    files = source_files(rspec["source"], roots, rspec["select"].get("sections"))
    key = sha256_json({"spec": {k: v for k, v in rspec.items() if k != "description"},
                       "sources": [fingerprint(p) for _, p in files], "exporter": exp["data_id"], "smoke": SMOKE,
                       "mtx": not args.no_mtx})
    mpath = rdir / "ref_manifest.json"
    need_full = not args.smoke_only
    if mpath.exists() and not args.force:
        man = json.loads(mpath.read_text())
        full_ok = man.get("full_built") and files_ok(rdir, man["files"])
        smoke_ok = files_ok(rdir, man.get("smoke_files", {})) and man.get("smoke_files")
        if man.get("build_key") == key and smoke_ok and (full_ok or not need_full):
            info = RefInfo(man)
            info["dir"] = rdir
            info["source"] = ref_source_block(rspec)                    # evaluation side (not in ref_manifest)
            info["sources"] = [source_md5(p, out_root) for _, p in files]
            if ref_needs_scrub(man):
                check_ref_sources(rid, man, info)
                if getattr(args, "dry_run", False):
                    log(f"ref {rid}: up to date; would move its source records out of ref_manifest.json (layout "
                        f"{INPUT_LAYOUT})")
                    args.n_ref_scrub = getattr(args, "n_ref_scrub", 0) + 1
                else:
                    scrub_ref(rid, rdir, man, info, args, exp)
                    log(f"ref {rid}: up to date; source records moved to the truth side (layout {INPUT_LAYOUT})")
            else:
                if not getattr(args, "dry_run", False) and \
                        not (Path(args.truth_root_path) / "_shared" / "refs" / rid / REF_RECORD).is_file():
                    write_ref_record(Path(args.truth_root_path), rid, key, info["source"], info["sources"], exp)
                log(f"ref {rid}: up to date")
            cache[rid] = info
            return info
    if getattr(args, "dry_run", False):
        raise DryRunRebuild(f"ref {rid} is not up to date")
    t0 = time.time()
    log(f"ref {rid}: building ({'smoke only' if args.smoke_only else 'full + smoke'})")
    part = build_part(rspec, roots, "ref", want_counts=need_full)
    if part.label.isna().any():
        raise ValueError(f"ref {rid}: {int(part.label.isna().sum())} cells without label")
    if rspec["drop_types"] and not need_full:
        raise NotImplementedError("smoke-only with drop_types: build the full reference first")
    if rspec["drop_types"]:
        keep = ~part.label.isin(rspec["drop_types"]).to_numpy()
        part = subset_part(part, np.where(keep)[0])
    uns = {"ref_id": rid, "role": "ref", "counts_source": rspec["source"]["counts"],
           "label_source": rspec["source"]["label_col"], "dataset_key": rspec["source"]["dataset"]}
    comment = f"nbme standard input: reference {rid}; genes x cells; cells in {rid}/mtx/ref_cells.tsv order"
    rdir.mkdir(parents=True, exist_ok=True)
    write_text(rdir / "ref_genes.txt", "\n".join(part.genes) + "\n")
    srcs = [source_md5(p, out_root) for _, p in part.files]
    src_block = ref_source_block(rspec)
    man = {"schema": "nbme-runner-shared-ref/1", "ref_id": rid, "family": rspec["family"],
           "description": rspec["description"], "build_key": key,
           "created": dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds"), "exporter": exp,
           "sources": public_sources(srcs),
           "layout": {"version": INPUT_LAYOUT, "note": LAYOUT_NOTE},
           "n_cells": int(len(part.obs)), "n_genes": int(len(part.genes)),
           "sections": list(pd.unique(part.obs["section"])) if part.sectioned else [],
           "type_counts": {k: int(v) for k, v in part.label.value_counts().sort_index().items()},
           "spatial": part.spatial is not None, "genes_sha256": sha256_json(list(part.genes))}
    if need_full:
        write_side(rdir, part, "ref", comment, mtx=not args.no_mtx, uns=uns)
        man["counts_check"] = count_stats(part.X)
        man["ids_unique"] = bool(part.obs.index.is_unique)
        man["full_built"] = True
        man["files"] = {n: mf.file_entry(rdir / n) for n in ["ref.h5ad"] + (
            [] if args.no_mtx else [f"mtx/ref_{x}" for x in ("counts.mtx.gz", "genes.tsv", "cells.tsv", "obs.csv")])}
    else:
        old = json.loads(mpath.read_text()) if mpath.exists() else {}
        man["full_built"] = bool(old.get("full_built") and old.get("build_key") == key)
        man["files"] = old.get("files", {}) if man["full_built"] else {}
    # smoke reference (stratified by type)
    pos = smoke_ref_positions(part.label.to_numpy())
    sm = subset_part(part, pos) if need_full else build_part(rspec, roots, "ref", want_counts=True, subset=pos)
    sdir = rdir / "smoke"
    write_side(sdir, sm, "ref", comment.replace("reference", "SMOKE reference"), mtx=not args.no_mtx,
               uns={**uns, "subset": "smoke"})
    man["smoke"] = {"n_cells": int(len(sm.obs)), "rule": SMOKE,
                    "type_counts": {k: int(v) for k, v in sm.label.value_counts().sort_index().items()},
                    "types_below_min": {k: int(v) for k, v in sm.label.value_counts().items() if v < SMOKE["min_per_type"]}}
    man["smoke_files"] = {n: mf.file_entry(rdir / n) for n in ["smoke/ref.h5ad"] + (
        [] if args.no_mtx else [f"smoke/mtx/ref_{x}" for x in ("counts.mtx.gz", "genes.tsv", "cells.tsv", "obs.csv")])}
    write_ref_record(Path(args.truth_root_path), rid, key, src_block, srcs, exp)   # evaluation side first
    write_text(mpath, json.dumps(man, indent=1, default=str) + "\n")
    log(f"ref {rid}: {man['n_cells']} cells x {man['n_genes']} genes, {len(man['type_counts'])} types "
        f"({time.time() - t0:.0f} s)")
    info = RefInfo(man)
    info["dir"] = rdir
    info["source"] = src_block
    info["sources"] = srcs
    info["_genes"] = part.genes
    cache[rid] = info
    return info


def ref_needs_scrub(man) -> bool:
    """A ref_manifest.json from layout <= 2 (source paths, label/section columns)."""
    body = {k: v for k, v in man.items() if k not in ("files", "smoke_files")}
    return "source" in body or bool(mf.source_locator_problems(body))


def check_ref_sources(rid, man, info):
    """The recomputed source records of an up-to-date reference must equal the ones its old manifest stored."""
    old = [{k: e.get(k) for k in ("path", "md5", "size")} for e in man.get("sources") or [] if e.get("path")]
    new = [{k: e.get(k) for k in ("path", "md5", "size")} for e in info["sources"]]
    if old and old != new:
        raise RuntimeError(f"ref {rid}: source records {new} differ from ref_manifest.json {old}")
    if isinstance(man.get("source"), dict) and man["source"] != info["source"]:
        raise RuntimeError(f"ref {rid}: source block differs from ref_manifest.json")


def write_ref_record(truth_root, rid, build_key, src_block, srcs, exp, migrated=None):
    """<truth_root>/_shared/refs/<rid>/ref_sources.json: where the reference came from (evaluation side only)."""
    rec = {"schema": "nbme-truth-ref-sources/1", "ref_id": rid, "build_key": build_key,
           "created": dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds"), "exporter": exp,
           "note": "evaluation side only: the reference's source files and columns (runner/SPEC.md rule 2)",
           "source": src_block, "sources": srcs}
    if migrated:
        rec["migrated"] = migrated
    write_text(Path(truth_root) / "_shared" / "refs" / rid / REF_RECORD, json.dumps(rec, indent=1, default=str) + "\n")
    return rec


def scrub_ref(rid, rdir, man, info, args, exp):
    """Layout 2 -> 3 for a shared reference: source record to the truth side, then ref_manifest.json without it.
    The data files are not touched."""
    mpath = Path(rdir) / "ref_manifest.json"
    old_md5 = mf.md5_file(mpath, use_cache=False)
    now = dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds")
    write_ref_record(Path(args.truth_root_path), rid, man["build_key"], info["source"], info["sources"], exp,
                     migrated={"from": rel_to_nb(mpath), "old_ref_manifest_md5": old_md5, "at": now})
    new = {k: v for k, v in man.items() if k != "source"}
    new["sources"] = public_sources(info["sources"])
    new["layout"] = {"version": INPUT_LAYOUT, "note": LAYOUT_NOTE,
                     "migrated": {"at": now, "old_ref_manifest_md5": old_md5, "by_exporter_sha256": exp["sha256"],
                                  "data_files_unchanged": True}}
    write_text(mpath, json.dumps(new, indent=1, default=str) + "\n")


def ref_genes(info):
    if "_genes" in info:
        return info["_genes"]
    g = np.array((Path(info["dir"]) / "ref_genes.txt").read_text().splitlines(), dtype=object)
    if sha256_json(list(g)) != info["genes_sha256"]:
        raise RuntimeError(f"ref {info['ref_id']}: gene list does not match its manifest")
    info["_genes"] = g
    return g


def subset_part(part, pos):
    q = Part()
    q.obs = part.obs.iloc[pos].copy()
    q.label = part.label.iloc[pos].copy()
    q.label_raw = part.label_raw.iloc[pos].copy()
    q.genes = part.genes
    q.X = part.X[pos] if part.X is not None else None
    q.spatial = part.spatial[pos] if part.spatial is not None else None
    q.extra_obsm = {k: v[pos] for k, v in part.extra_obsm.items()}
    q.files = part.files
    q.sectioned = part.sectioned
    q.var_extra = part.var_extra
    return q


# ----------------------------------------------------------------------------------------- one setting
REF_FILES = ["ref.h5ad", "mtx/ref_counts.mtx.gz", "mtx/ref_genes.tsv", "mtx/ref_cells.tsv", "mtx/ref_obs.csv"]


def swap_dir(tmp, final):
    final = Path(final)
    old = final.with_name(f".{final.name}.old")
    if old.exists():
        shutil.rmtree(old)
    if final.exists():
        os.replace(final, old)
    os.replace(tmp, final)
    if old.exists():
        shutil.rmtree(old)


def build_setting(st, refs, roots, origin, out_root, args, exp, ref_cache):
    sid = st["setting_id"]
    rspec = refs[st["ref_id"]]
    rinfo = ensure_ref(st["ref_id"], rspec, roots, out_root, args, exp, ref_cache)
    vid = st.get("validation_ref_id")
    vinfo = ensure_ref(vid, refs[vid], roots, out_root, args, exp, ref_cache) if vid else None
    qspec = st["query"]
    qfiles = source_files(qspec["source"], roots, qspec["select"].get("sections"))
    lm_path = SETTINGS_DIR / st["eval"]["label_map"] if st["eval"].get("label_map") else None
    settings_file = NB / st["settings_file"]
    key_obj = {"setting": {k: v for k, v in st.items() if k not in ("description",)},
               "ref_build_key": rinfo["build_key"], "sources": [fingerprint(p) for _, p in qfiles],
               "label_map": mf.md5_file(lm_path) if lm_path else None, "exporter": exp["data_id"],
               "smoke": SMOKE, "mtx": not args.no_mtx}
    if vinfo is not None:   # only then: the build keys of settings without a validation block are unchanged
        key_obj["validation_ref_build_key"] = vinfo["build_key"]
    key = sha256_json(key_obj)
    sdir = Path(out_root) / sid
    tdir = Path(args.truth_root_path) / sid
    top, smk = sdir / "manifest.json", sdir / "smoke" / "manifest.json"
    if not args.force and smk.exists() and (args.smoke_only or top.exists()):
        levels = [(smk, tdir / "smoke", "smoke")] if args.smoke_only else [(top, tdir, None), (smk, tdir / "smoke", "smoke")]
        try:
            mans = [json.loads(p.read_text()) for p, _, _ in levels]
            ok = all(m.get("build_key") == key and files_ok(p.parent, m["files"]) for (p, _, _), m in zip(levels, mans))
        except (KeyError, json.JSONDecodeError):
            ok = False
        if ok:
            states = [truth_state(p.parent, m, td) for (p, td, _), m in zip(levels, mans)]
            if all(s == "ok" for s in states):
                log(f"{sid}: up to date")
                return mans[0]
            if "lost" not in states:
                n_mig, n_scrub = states.count("migrate"), states.count("scrub")
                what = "; ".join(x for x in (
                    f"move the truth out of {n_mig} input dir(s)" if n_mig else "",
                    f"move the source records out of {n_scrub} input manifest(s)" if n_scrub else "") if x)
                if args.dry_run:
                    log(f"{sid}: up to date; would {what} (layout {INPUT_LAYOUT})")
                    args.n_migrate = getattr(args, "n_migrate", 0) + 1
                    return mans[0]
                for (p, td, subset), m, st_ in zip(levels, mans, states):
                    if st_ == "migrate":
                        args.pending_removals += migrate_level(p.parent, m, td, sid, subset, exp)
                    elif st_ == "scrub":
                        scrub_level(p.parent, m, td, sid, subset, exp)
                log(f"{sid}: up to date; did {what} (layout {INPUT_LAYOUT}); input manifests rewritten")
                return json.loads(levels[0][0].read_text())
            log(f"{sid}: data up to date but the truth files are missing ({states}); rebuilding")
    if args.dry_run:
        raise DryRunRebuild(f"{sid} is not up to date")
    t0 = time.time()
    log(f"{sid}: building")
    q = build_part(qspec, roots, "query", want_counts=not args.smoke_only)
    truth = q.label_raw.copy()
    rg = ref_genes(rinfo)
    rset = set(rg)
    shared = [g for g in q.genes if g in rset]
    label_map = json.loads(lm_path.read_text()) if lm_path else {}
    ref_types = sorted(rinfo["type_counts"])
    truth_counts = truth.value_counts()
    rule, absent = reference_absent(st["eval"], sorted(truth_counts.index.astype(str)), ref_types, label_map)
    q_section = str(q.obs["section"].iloc[0]) if q.obs["section"].nunique() == 1 else ""
    evaluation = {
        "truth_source": {"dataset_key": qspec["source"]["dataset"], "column": qspec["source"]["label_col"]},
        "n_truth_types": int(truth_counts.size),
        "truth_type_counts": {k: int(v) for k, v in truth_counts.sort_index().items()},
        "ref_types": ref_types,
        "reference_absent": {"rule": rule, "types": {t: int(truth_counts[t]) for t in absent},
                             "n_cells": int(truth_counts[absent].sum()) if absent else 0},
        "truth_types_not_in_ref_vocabulary": {t: int(truth_counts[t]) for t in truth_counts.index if t not in set(ref_types)},
        **{k: v for k, v in st["eval"].items() if k not in ("reference_absent", "label_map")},
    }
    if lm_path:
        evaluation["label_map"] = {"file": "label_map.json", "source": rel_to_nb(lm_path), "md5": mf.md5_file(lm_path)}
    checks = {}
    if not args.smoke_only:
        checks["query_counts_integer_nonneg"] = count_stats(q.X)
        checks["ref_counts_integer_nonneg"] = rinfo.get("counts_check", {"pass": None, "note": "reference built smoke-only"})
    checks.update(id_checks(rinfo_ids(rinfo), q.obs.index, q.obs["orig_id"]))
    checks["query_no_truth_column"] = leak_check(q.obs, truth, qspec["source"]["label_col"])
    checks["truth_complete"] = {"pass": bool(truth.notna().all() and (truth != "None").all()),
                                "n_missing": int(truth.isna().sum() + (truth == "None").sum())}
    checks["query_spatial_present"] = {"pass": bool(q.spatial is not None and np.isfinite(q.spatial).all()),
                                       "source": qspec["source"].get("spatial")}
    checks["shared_genes"] = {"pass": len(shared) > 0, "n": len(shared), "ref_genes": len(rg), "query_genes": len(q.genes),
                              "query_genes_not_in_ref": [g for g in q.genes if g not in rset][:60]}
    tc = rinfo["type_counts"]
    checks["ref_type_sizes"] = {"n_types": len(tc), "types_below_5_cells": {k: v for k, v in tc.items() if v < 5},
                                "types_below_2_cells": {k: v for k, v in tc.items() if v < 2}}
    ro = reported_output_checks(st["reported_outputs"], q.obs["orig_id"].to_numpy(), q_section, roots)
    checks["reported_outputs"] = ro
    bad = [r.get("file", r.get("glob")) for r in ro if r.get("status") not in ("match",)]
    checks["reported_outputs_summary"] = {
        "n_files": len(ro), "n_match": sum(r.get("status") == "match" for r in ro),
        "not_matching": bad, "query_cells": int(len(q.obs)),
        "row_counts_seen": sorted({r["n_rows"] for r in ro if "n_rows" in r})}
    hard = ["query_ids_unique", "ref_ids_unique", "ref_query_ids_disjoint", "query_no_truth_column", "shared_genes"]
    if vinfo is not None:
        v_ids, r_ids = rinfo_ids(vinfo), rinfo_ids(rinfo)
        n_vr, n_vq = int(len(v_ids.intersection(r_ids))), int(len(v_ids.intersection(q.obs.index)))
        v_secs, q_secs = set(map(str, vinfo["sections"])), set(q.obs["section"].astype(str))
        checks["validation_block"] = {
            "pass": bool(v_ids.is_unique and n_vr == 0 and n_vq == 0 and not (v_secs & q_secs)
                         and set(vinfo["type_counts"]) <= set(ref_types) and list(ref_genes(vinfo)) == list(rg)),
            "ids_unique": bool(v_ids.is_unique), "n_ids_shared_with_ref": n_vr, "n_ids_shared_with_query": n_vq,
            "sections_shared_with_query": sorted(v_secs & q_secs),
            "types_not_in_ref": sorted(set(vinfo["type_counts"]) - set(ref_types)),
            "genes_equal_ref": bool(list(ref_genes(vinfo)) == list(rg))}
        hard.append("validation_block")
    if not args.smoke_only:
        hard += ["query_counts_integer_nonneg", "ref_counts_integer_nonneg"]
    failed = [k for k in hard if checks.get(k, {}).get("pass") is False]
    if failed:
        raise RuntimeError(f"{sid}: hard checks failed: {failed}")

    ref_block = {"ref_id": st["ref_id"], "shared_dir": os.path.relpath(rinfo["dir"], sdir),
                 "description": rspec["description"], "source": rinfo["source"], "sections": rinfo["sections"],
                 "n_sections": len(rinfo["sections"]), "n_cells": rinfo["n_cells"], "n_types": len(tc), "type_counts": tc,
                 "build_key": rinfo["build_key"]}
    query_block = {"source": {"dataset_key": qspec["source"]["dataset"], "counts": qspec["source"]["counts"],
                              "spatial": qspec["source"].get("spatial"), "select": qspec["select"],
                              "id_rule": "cell_id = <tag>_<orig_id> (tags: source id_prefix)" if qspec["source"].get("id_prefix")
                              else "cell_id = orig_id (source obs_names, already globally unique)"},
                   "sections": list(pd.unique(q.obs["section"])), "n_cells": int(len(q.obs)), "obs_columns": list(q.obs.columns)}
    val_block = None
    if vinfo is not None:
        vt = vinfo["type_counts"]
        val_block = {"file": VAL_FILE, "role": VAL_ROLE, "ref_id": vid, "shared_dir": os.path.relpath(vinfo["dir"], sdir),
                     "description": refs[vid]["description"], "source": vinfo["source"], "sections": vinfo["sections"],
                     "n_sections": len(vinfo["sections"]), "n_cells": vinfo["n_cells"], "n_types": len(vt),
                     "type_counts": vt, "build_key": vinfo["build_key"]}
    role_entries = [("ref", rinfo["sources"]), ("query", [source_md5(p, out_root) for _, p in q.files])]
    if vinfo is not None:
        role_entries.append(("validation", vinfo["sources"]))
    sources = {}
    for role, entries in role_entries:
        for e in entries:
            sources.setdefault(e["path"], {**e, "role": []})["role"].append(role)
    if lm_path:
        sources[str(lm_path)] = {"path": str(lm_path), "md5": mf.md5_file(lm_path), "size": lm_path.stat().st_size,
                                 "role": ["label_map"]}
    sources = [{**e, "role": "+".join(e["role"])} for e in sources.values()]
    common_extra = {"schema_note": "files/sources/n as in runner/manifest.py; other keys are provenance",
                    "family": st["family"], "description": st["description"], "build_key": key,
                    "settings_file": {"path": st["settings_file"], "sha256": mf.sha256_file(settings_file)},
                    "dataset_roots_from": {k: origin.get(k) for k in {rspec["source"]["dataset"], qspec["source"]["dataset"]}},
                    "host": socket.gethostname(), "mtx": {"orientation": MTX_ORIENTATION, "field": "integer",
                                                          "written": not args.no_mtx},
                    "ref": ref_block, "query": query_block, "evaluation": evaluation}
    if val_block is not None:
        common_extra["validation"] = val_block

    tmp = Path(out_root) / f".{sid}.tmp"
    if tmp.exists():
        shutil.rmtree(tmp)
    tmp.mkdir(parents=True)
    rdir = Path(rinfo["dir"])
    uns_q = {"setting_id": sid, "role": "query", "counts_source": qspec["source"]["counts"]}
    comment = f"nbme standard input: {sid} query; genes x cells"

    def write_dir(d, qpart, smoke):
        """The adapter-visible input dir: no truth, no label map."""
        write_side(d, qpart, "query", comment, mtx=not args.no_mtx, uns={**uns_q, **({"subset": "smoke"} if smoke else {})})
        write_text(d / "shared_genes.txt", "\n".join(shared) + "\n")
        base = rdir / ("smoke" if smoke else "")
        for n in REF_FILES:
            if args.no_mtx and n.startswith("mtx/"):
                continue
            link(d / n, base / n)
        if vinfo is not None:   # the validation block: the shared reference's ref.h5ad (full or smoke)
            link(d / VAL_FILE, Path(vinfo["dir"]) / ("smoke" if smoke else "") / "ref.h5ad")

    def truth_frame(qpart, qtruth):
        return pd.DataFrame({"cell_id": qpart.obs.index, "truth": qtruth.to_numpy()})

    if not args.smoke_only:
        write_dir(tmp, q, smoke=False)
    pos = smoke_query_positions(len(q.obs))
    qs = subset_part(q, pos) if not args.smoke_only else build_part(qspec, roots, "query", want_counts=True, subset=pos)
    write_dir(tmp / "smoke", qs, smoke=True)
    n_smoke = {"ref_cells": rinfo["smoke"]["n_cells"], "ref_genes": rinfo["n_genes"], "query_cells": int(len(qs.obs)),
               "query_genes": int(len(q.genes)), "shared_genes": len(shared), "ref_types": len(rinfo["smoke"]["type_counts"])}
    if vinfo is not None:
        n_smoke["val_cells"] = vinfo["smoke"]["n_cells"]
    smoke_extra = {**common_extra, "subset": "smoke", "parent_setting": sid,
                   **({"validation": {**val_block, "shared_dir": os.path.relpath(Path(vinfo["dir"]) / "smoke", sdir / "smoke"),
                                      "n_cells": vinfo["smoke"]["n_cells"], "n_types": len(vinfo["smoke"]["type_counts"]),
                                      "type_counts": vinfo["smoke"]["type_counts"]}} if vinfo is not None else {}),
                   "smoke": {"rule": SMOKE, "ref_type_counts": rinfo["smoke"]["type_counts"],
                             "ref_types_below_min": rinfo["smoke"]["types_below_min"],
                             **({"val_type_counts": vinfo["smoke"]["type_counts"]} if vinfo is not None else {}),
                             "query_truth_type_counts": {k: int(v) for k, v in truth.iloc[pos].value_counts().sort_index().items()}},
                   "checks": {k: checks[k] for k in ("query_ids_unique", "ref_query_ids_disjoint", "query_no_truth_column")}}
    smoke_man, smoke_t = split_truth(mf.build_manifest(tmp / "smoke", setting_id=sid, n=n_smoke, sources=sources,
                                                       exporter=exp, extra=smoke_extra))
    # truth first (evaluation side), then the input dir is swapped in (which drops any old-layout truth file)
    write_truth_level(tdir / "smoke", sid, "smoke", truth_frame(qs, truth.iloc[pos]), lm_path, smoke_t, exp,
                      smoke_man["files"]["query.h5ad"]["md5"])
    mf.write_manifest(tmp / "smoke", smoke_man)
    if args.smoke_only:
        sdir.mkdir(parents=True, exist_ok=True)
        swap_dir(tmp / "smoke", sdir / "smoke")
        shutil.rmtree(tmp)
        log(f"{sid}: smoke only ({time.time() - t0:.0f} s)")
        return smoke_man
    n = {"ref_cells": rinfo["n_cells"], "ref_genes": rinfo["n_genes"], "query_cells": int(len(q.obs)),
         "query_genes": int(len(q.genes)), "shared_genes": len(shared), "ref_types": len(tc),
         "query_truth_types": int(truth_counts.size)}
    if vinfo is not None:
        n["val_cells"] = vinfo["n_cells"]
    warn = [k for k, v in checks.items() if isinstance(v, dict) and v.get("pass") is False]
    if bad:
        warn.append("reported_outputs")
    extra = {**common_extra, "checks": checks, "status": "ok" if not warn else "warnings", "warnings": warn,
             "smoke": {"dir": "smoke", "n": n_smoke}}
    man, man_t = split_truth(mf.build_manifest(tmp, setting_id=sid, n=n, sources=sources, exporter=exp, extra=extra))
    write_truth_level(tdir, sid, None, truth_frame(q, truth), lm_path, man_t, exp, man["files"]["query.h5ad"]["md5"])
    mf.write_manifest(tmp, man)  # last file of the setting
    swap_dir(tmp, sdir)
    val_log = f" | validation {vid} {vinfo['n_cells']} cells" if vinfo is not None else ""
    log(f"{sid}: ref {n['ref_cells']} x {n['ref_genes']} ({n['ref_types']} types) | query {n['query_cells']} x "
        f"{n['query_genes']} | shared {n['shared_genes']}{val_log} | reported outputs {checks['reported_outputs_summary']['n_match']}/"
        f"{len(ro)} match | {time.time() - t0:.0f} s")
    return man


# ----------------------------------------------------------------------------------------- truth, evaluation side
def split_truth(man: dict):
    """(input_manifest, truth_fields): move every evaluation-side field out of an input manifest, so nothing an
    adapter can read is derived from the truth. Used for new builds and for migrating layout-1 dirs, so both
    give the same input manifest."""
    m = copy.deepcopy(man)
    t = {}
    if "evaluation" in m:
        t["evaluation"] = m.pop("evaluation")
    n = m.get("n") or {}
    if "query_truth_types" in n:
        t["n"] = {"query_truth_types": n.pop("query_truth_types")}
    sm = m.get("smoke")
    if isinstance(sm, dict) and "query_truth_type_counts" in sm:
        t["smoke"] = {"query_truth_type_counts": sm.pop("query_truth_type_counts")}
    ch = m.get("checks")
    if isinstance(ch, dict):
        tch = {}
        lc = ch.get("query_no_truth_column")
        if isinstance(lc, dict):
            tch["query_no_truth_column"] = lc
            ch["query_no_truth_column"] = {"pass": lc.get("pass"), "query_obs_columns": lc.get("query_obs_columns"),
                                           "detail": "evaluation side (truth_manifest.json)"}
        for k in ("truth_complete", "reported_outputs"):
            if k in ch:
                tch[k] = ch.pop(k)
        rs = ch.get("reported_outputs_summary")
        if isinstance(rs, dict) and "not_matching" in rs:
            tch["reported_outputs_not_matching"] = rs.pop("not_matching")
        if tch:
            t["checks"] = tch
    srcs = m.get("sources") or []
    moved = [s for s in srcs if "label_map" in str(s.get("role", ""))]
    if moved:
        m["sources"] = [s for s in srcs if s not in moved]
        t["sources"] = moved
    files = m.get("files") or {}
    t["files_moved"] = {k: files.pop(k) for k in list(files) if k in EVAL_FILES}
    m, rec = split_sources(m)
    if rec:
        t["source_records"] = rec
    m["layout"] = {"version": INPUT_LAYOUT, "note": LAYOUT_NOTE}
    return m, t


def split_sources(man: dict):
    """(input_manifest, source_records): layout 3, nothing in the input manifest locates a labelled source
    dataset. `sources` keep {name, md5, size, role} (md5/size to compare copies of a source across machines);
    the paths, `ref.source` / `query.source` (label and section columns, selection), `dataset_roots_from` and
    the settings-file path go to the truth side (truth_manifest.json `source_records`)."""
    m = copy.deepcopy(man)
    rec = {}
    srcs = m.get("sources") or []
    if any(isinstance(e, dict) and e.get("path") for e in srcs):
        rec["sources"] = copy.deepcopy(srcs)
        m["sources"] = public_sources(srcs)
    for blk in ("ref", "query", "validation"):
        b = m.get(blk)
        if isinstance(b, dict) and "source" in b:
            rec[f"{blk}_source"] = b.pop("source")
    if "dataset_roots_from" in m:
        rec["dataset_roots_from"] = m.pop("dataset_roots_from")
    sf = m.get("settings_file")
    if isinstance(sf, dict) and sf.get("path"):
        rec["settings_file"] = dict(sf)
        m["settings_file"] = {"sha256": sf.get("sha256")}
    return m, rec


def _copy_atomic(src, dst):
    tmp = _atomic(dst)
    shutil.copyfile(src, tmp)
    os.replace(tmp, dst)


def write_truth_level(tdir, sid, subset, truth, label_map_src, tfields, exp, query_md5, migrated=None):
    """<truth_root>/<sid>[/smoke]/: query_truth.csv (DataFrame or a file to copy), label_map.json,
    truth_manifest.json (written last). Stale files of an older export are removed."""
    tdir = Path(tdir)
    tdir.mkdir(parents=True, exist_ok=True)
    tp = tdir / TRUTH.TRUTH_FILE
    if isinstance(truth, pd.DataFrame):
        write_csv(tp, truth, index=False)
    else:
        _copy_atomic(truth, tp)
    files = {TRUTH.TRUTH_FILE: mf.file_entry(tp)}
    lp = tdir / TRUTH.LABEL_MAP_FILE
    if label_map_src:
        _copy_atomic(label_map_src, lp)
        files[TRUTH.LABEL_MAP_FILE] = mf.file_entry(lp)
    elif lp.exists():
        lp.unlink()
    tf = {k: v for k, v in tfields.items() if k != "files_moved"}
    man = {"schema": TRUTH_SCHEMA, "setting_id": sid, "subset": subset,
           "created": dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds"), "exporter": exp,
           "note": "evaluation side only: never inside an input dir, never passed to an adapter (runner/SPEC.md rule 2)",
           "input": {"dir": f"{sid}/smoke" if subset else sid, "query_h5ad_md5": query_md5},
           "files": files, **tf}
    if migrated:
        man["migrated"] = migrated
    write_text(tdir / TRUTH.TRUTH_MANIFEST, json.dumps(man, indent=1, default=str) + "\n")
    return man


def truth_state(level_dir, man, tdir) -> str:
    """'ok' (current layout and a matching truth dir), 'scrub' (layout 2: truth outside, but the manifest still
    names its source files), 'migrate' (layout 1, truth still in the input dir), or 'lost' (no usable truth
    anywhere: rebuild)."""
    level_dir, tdir = Path(level_dir), Path(tdir)
    version = (man.get("layout") or {}).get("version", 1)
    if version >= 2:
        tm = tdir / TRUTH.TRUTH_MANIFEST
        try:
            t = json.loads(tm.read_text())
        except (OSError, json.JSONDecodeError):
            return "lost"
        if not files_ok(tdir, t.get("files", {})) or t.get("input", {}).get("query_h5ad_md5") != \
                man["files"].get("query.h5ad", {}).get("md5"):
            return "lost"
        if version >= INPUT_LAYOUT and not mf.source_locator_problems(man):
            return "ok"
        return "scrub"   # layout 2: the truth is outside, but the manifest still names its source files
    return "migrate" if (level_dir / TRUTH.TRUTH_FILE).is_file() else "lost"


def scrub_level(level_dir, man, tdir, sid, subset, exp):
    """Layout 2 -> 3 for one input dir, without touching any data or truth file: the source records go into
    truth_manifest.json first, then manifest.json is rewritten without them (split_sources)."""
    level_dir, tdir = Path(level_dir), Path(tdir)
    old_md5 = mf.md5_file(level_dir / mf.MANIFEST_NAME, use_cache=False)
    now = dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds")
    new_man, rec = split_sources(man)
    tm_path = tdir / TRUTH.TRUTH_MANIFEST
    t = json.loads(tm_path.read_text())
    if rec:
        t["source_records"] = {**(t.get("source_records") or {}), **rec}
    t.setdefault("migrations", []).append({"to_layout": INPUT_LAYOUT, "at": now, "from": rel_to_nb(level_dir),
                                           "old_input_manifest_md5": old_md5})
    write_text(tm_path, json.dumps(t, indent=1, default=str) + "\n")
    lay = dict(man.get("layout") or {})
    new_man["layout"] = {"version": INPUT_LAYOUT, "note": LAYOUT_NOTE,
                         **({"migrated": lay["migrated"]} if "migrated" in lay else {}),
                         "migrated_to_3": {"at": now, "old_manifest_md5": old_md5, "by_exporter_sha256": exp["sha256"],
                                           "data_files_unchanged": True}}
    mf.write_manifest(level_dir, new_man)


def migrate_level(level_dir, man, tdir, sid, subset, exp) -> list:
    """Layout 1 -> 2 for one input dir, without touching its data files: copy the truth to tdir (md5 checked
    against the old manifest), then rewrite manifest.json without evaluation fields. Returns the old files,
    which main() removes after the grace period (a runner that read the old manifest may still stat them)."""
    level_dir = Path(level_dir)
    old_md5 = mf.md5_file(level_dir / mf.MANIFEST_NAME, use_cache=False)
    new_man, t = split_truth(man)
    moved = t["files_moved"]
    lm = level_dir / TRUTH.LABEL_MAP_FILE
    write_truth_level(tdir, sid, subset, level_dir / TRUTH.TRUTH_FILE, lm if lm.is_file() else None, t, exp,
                      man["files"]["query.h5ad"]["md5"],
                      migrated={"from": rel_to_nb(level_dir), "old_input_manifest_md5": old_md5,
                                "at": dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds")})
    for name, e in moved.items():
        got = mf.md5_file(Path(tdir) / name, use_cache=False)
        if got != e["md5"]:
            raise RuntimeError(f"{sid}: {name} copied to {tdir} has md5 {got} != {e['md5']} in the old manifest")
    new_man["layout"]["migrated"] = {"at": dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds"),
                                     "old_manifest_md5": old_md5, "by_exporter_sha256": exp["sha256"],
                                     "data_files_unchanged": True}
    mf.write_manifest(level_dir, new_man)
    return [level_dir / name for name in EVAL_FILES if (level_dir / name).exists()]


def rinfo_ids(rinfo):
    """Reference cell IDs (from the MTX cell list or the h5ad obs_names)."""
    if "_ids" not in rinfo:
        p = Path(rinfo["dir"]) / "mtx/ref_cells.tsv"
        if p.exists():
            rinfo["_ids"] = pd.Index(p.read_text().splitlines())
        else:
            h = Path(rinfo["dir"]) / ("ref.h5ad" if (Path(rinfo["dir"]) / "ref.h5ad").exists() else "smoke/ref.h5ad")
            with h5py.File(h, "r") as f:
                rinfo["_ids"] = pd.Index(h5_index(f["obs"]))
    return rinfo["_ids"]


# ----------------------------------------------------------------------------------------- CLI
def write_summary(out_root, settings, truth_root):
    """<out_root>/_summary.tsv (inputs only, no truth-derived column) and <truth_root>/_summary.tsv
    (truth type counts, reference-absent types, reported outputs not matching)."""
    rows, trows = [], []
    for sid in sorted(settings):
        p = Path(out_root) / sid / "manifest.json"
        if not p.exists():
            continue
        m = json.loads(p.read_text())
        n, ch = m["n"], m["checks"]
        rs = ch["reported_outputs_summary"]
        rows.append({"setting_id": sid, "family": m["family"], "ref_id": m["ref"]["ref_id"], "n_ref": n["ref_cells"],
                     "n_query": n["query_cells"], "n_shared_genes": n["shared_genes"], "n_ref_types": n["ref_types"],
                     "reported_outputs_match": f"{rs['n_match']}/{rs['n_files']}" if rs["n_files"] else "-",
                     "status": m["status"], "warnings": "; ".join(m["warnings"])})
        tp = Path(truth_root) / sid / TRUTH.TRUTH_MANIFEST
        if tp.exists():
            t = json.loads(tp.read_text())
            ev = t.get("evaluation", {})
            trows.append({"setting_id": sid, "n_query": n["query_cells"], "n_ref_types": n["ref_types"],
                          "n_truth_types": (t.get("n") or {}).get("query_truth_types", ev.get("n_truth_types")),
                          "ref_absent_types": "; ".join(f"{k} ({v})" for k, v in
                                                        ev.get("reference_absent", {}).get("types", {}).items()),
                          "reported_outputs_not_matching": "; ".join(
                              (t.get("checks") or {}).get("reported_outputs_not_matching", []))})
    if rows:
        write_csv(Path(out_root) / "_summary.tsv", pd.DataFrame(rows), sep="\t", index=False)
    if trows:
        write_csv(Path(truth_root) / "_summary.tsv", pd.DataFrame(trows), sep="\t", index=False)
    return rows


def default_truth_root(out_root, explicit=None) -> Path:
    """--truth-root, else site.yaml paths.truth_root for the standard inputs root, else next to --out-root (so a
    scratch export never overwrites the real truth)."""
    if explicit:
        return Path(os.path.abspath(explicit))
    out_root = Path(os.path.abspath(out_root))
    if out_root == Path(os.path.abspath(DEFAULT_OUT)):
        return TRUTH.truth_root()
    return out_root.parent / "truth" if out_root.name == "inputs" else out_root.with_name(out_root.name + "_truth")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--setting", action="append", default=[], help="setting id (repeatable)")
    ap.add_argument("--all", action="store_true", help="every setting in runner/settings/*.yaml")
    ap.add_argument("--family", action="append", default=[], help="restrict --all to these families")
    ap.add_argument("--smoke-only", action="store_true", help="write only the smoke/ subsets (and shared smoke refs)")
    ap.add_argument("--force", action="store_true", help="rebuild even if up to date")
    ap.add_argument("--no-mtx", action="store_true", help="skip the Matrix Market export (not for production)")
    ap.add_argument("--out-root", default=str(DEFAULT_OUT))
    ap.add_argument("--truth-root", help="evaluation-side truth root (default: site.yaml paths.truth_root; with a "
                    "non-default --out-root X: X/../truth if X is named 'inputs', else X_truth)")
    ap.add_argument("--dry-run", action="store_true", help="report up to date / truth move / rebuild; write nothing")
    ap.add_argument("--grace-s", type=float, default=30.0, help="wait this long after rewriting the manifests before "
                    "removing old-layout truth files from input dirs (a runner may have read the old manifest)")
    ap.add_argument("--list", action="store_true")
    args = ap.parse_args(argv)
    settings, refs = load_settings()
    if args.list:
        for sid, s in settings.items():
            print(f"{sid:28s} {s['family']:8s} ref={s['ref_id']:20s} {s['description']}")
        return 0
    todo = list(settings) if args.all else args.setting
    if args.family:
        todo = [s for s in todo if settings[s]["family"] in args.family]
    unknown = [s for s in todo if s not in settings]
    if unknown:
        ap.error(f"unknown setting(s): {unknown}")
    if not todo:
        ap.error("nothing to do: give --setting ID or --all")
    roots, origin = dataset_roots()
    exp = exporter_info()
    out_root = Path(args.out_root)
    args.truth_root_path = default_truth_root(out_root, args.truth_root)
    args.pending_removals = []
    configure_md5_cache(args.truth_root_path, out_root, readonly=args.dry_run)
    log(f"inputs -> {out_root}; truth (evaluation side) -> {args.truth_root_path}")
    if args.dry_run:
        n_rebuild = 0
        ref_cache = {}
        for sid in sorted(todo, key=lambda s: (settings[s]["ref_id"], s)):
            try:
                build_setting(settings[sid], refs, roots, origin, out_root, args, exp, ref_cache)
            except DryRunRebuild as e:
                n_rebuild += 1
                log(f"{sid}: WOULD REBUILD from the sources ({e})")
        legacy = _CACHE["legacy"] if Path(_CACHE["legacy"]).exists() else None
        log(f"dry run: {len(todo)} setting(s), {n_rebuild} would be rebuilt, {getattr(args, 'n_migrate', 0)} would be "
            f"migrated to layout {INPUT_LAYOUT}, {getattr(args, 'n_ref_scrub', 0)} shared reference manifest(s) "
            f"would lose their source records"
            + (f"; the source-md5 cache would move from {legacy} to {_CACHE['path']}" if legacy else "")
            + "; nothing written")
        return 0
    out_root.mkdir(parents=True, exist_ok=True)
    ref_cache, failures = {}, {}
    # build settings grouped by reference, so each shared reference is loaded once
    for sid in sorted(todo, key=lambda s: (settings[s]["ref_id"], s)):
        try:
            build_setting(settings[sid], refs, roots, origin, out_root, args, exp, ref_cache)
        except Exception as err:  # noqa: BLE001
            import traceback
            traceback.print_exc()
            failures[sid] = f"{type(err).__name__}: {err}"
    if args.pending_removals:
        log(f"truth moved for {len(args.pending_removals)} old-layout file(s); removing them from the input dirs "
            f"in {args.grace_s:.0f} s")
        time.sleep(max(0.0, args.grace_s))
        for f in args.pending_removals:
            Path(f).unlink(missing_ok=True)
        log("old-layout truth files removed")
    moved = finish_md5_cache()
    if moved:
        log(f"source-md5 cache moved out of the inputs root to {moved}")
    rows = write_summary(out_root, settings, args.truth_root_path)
    if rows:
        print(pd.DataFrame(rows)[["setting_id", "n_ref", "n_query", "n_shared_genes", "n_ref_types", "reported_outputs_match",
                                  "status"]].to_string(index=False))
    if failures:
        print("FAILED:", json.dumps(failures, indent=1))
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
