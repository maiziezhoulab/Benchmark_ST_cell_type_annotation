#!/usr/bin/env python
"""Independent check of the standard inputs against the source datasets.

For every setting (or those given), draws random reference and query cells and re-derives them from the source
file (settings file + dataset roots, as export_inputs.py), by a different code path from export_inputs.py (anndata's read_elem for
obs, direct h5py row reads for counts): counts per gene, reference label (after the source label_map), query
truth, coordinates, and the per-section cell counts of the selection. Also re-verifies the manifest md5s
(runner/manifest.py) and that query.h5ad carries no label column.

The MTX export (what the R adapters read, through common/io.R) is checked against the h5ad files: gene and cell
order (mtx/*_genes.tsv, *_cells.tsv = var_names / obs_names; the coord_perm check in io.R needs query_cells.tsv
in query.h5ad order), obs.csv IDs, ref cell_type and x,y = obsm['spatial'], the Matrix Market header (genes x
cells, nnz) and the counts of random cells (the whole file is streamed; a shared reference is checked once).

Truth isolation: the input dirs (full and smoke) must hold no evaluation file or truth-derived manifest field,
and no manifest (incl. the linked shared ref_manifest.json) may locate a labelled source dataset (layout 3: no
source path, no source label column, no configured dataset path). The truth is read from
<truth_root>/<setting_id>[/smoke]/query_truth.csv; its md5 and the query.h5ad md5 it was exported for must match
truth_manifest.json / the input manifest, and the truth-side source records (truth_manifest.json
source_records.sources, with paths) must match the input manifest's sources (name, md5, size, role).

    python runner/inputs/verify_inputs.py [--setting ID ...] [--n 300] [--md5] [--no-mtx]
Writes <inputs root>/_verify.tsv (default derived/inputs/; rows merged by setting_id, so a --setting run keeps
the other settings' rows) and exits 1 if anything disagrees.

A setting with a labelled validation block (`validation_ref:`, file val.h5ad) also gets: val.h5ad checked against
the source like a reference (counts, label, coordinates, per-section counts after drop_types); IDs disjoint from the
reference and the query; its sections not the query's; its types within the reference types; its genes = the
reference genes; the manifest's `validation` block; and smoke/val.h5ad present with the same checks on IDs and types.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import h5py
import numpy as np
import pandas as pd
import scipy.sparse as sp

import anndata as ad

try:
    from anndata.io import read_elem
except ImportError:  # anndata < 0.11
    from anndata.experimental import read_elem

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import manifest as mf  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
from export_inputs import DEFAULT_OUT, TRUTH, VAL_FILE, dataset_roots, default_truth_root, load_settings  # noqa: E402  (config only)

_OBS = {}


def src_obs(path):
    if path not in _OBS:
        with h5py.File(path, "r") as f:
            _OBS[path] = read_elem(f["obs"])
    return _OBS[path]


def src_rows(path, key, rows):
    """Dense (n_rows x n_genes) counts of source rows, read row by row."""
    with h5py.File(path, "r") as f:
        node = f["X"] if key == "X" else (f["raw"]["X"] if key == "raw/X" else f["layers"][key.split("/", 1)[1]])
        if isinstance(node, h5py.Dataset):
            return np.stack([node[r] for r in rows]).astype(float)
        enc = node.attrs["encoding-type"]
        shape = tuple(node.attrs["shape"])
        if enc == "csc_matrix":
            M = read_elem(node).tocsr()
            return M[rows].toarray().astype(float)
        ip = node["indptr"]
        out = np.zeros((len(rows), shape[1]))
        for i, r in enumerate(rows):
            a, b = ip[r], ip[r + 1]
            out[i, node["indices"][a:b]] = node["data"][a:b]
        return out


def src_genes(path, key, gene_col=None):
    with h5py.File(path, "r") as f:
        v = read_elem(f["raw"]["var"] if key == "raw/X" else f["var"])
    return np.asarray((v[gene_col] if gene_col else v.index).astype(str))


def src_spatial(path, spec, rows):
    with h5py.File(path, "r") as f:
        return np.asarray(f["obsm"][spec.split("/", 1)[1]][:])[rows, :2]


def _mtx_stream(path, want_cols0):
    """Stream a gzip Matrix Market file; return (header dims + nnz + lines seen, DataFrame g,c,v of the wanted
    columns, 1-based as in the file)."""
    import gzip
    with gzip.open(path, "rt") as fh:
        head = fh.readline()
        if not head.startswith("%%MatrixMarket matrix coordinate"):
            raise ValueError(f"{path}: not a MatrixMarket coordinate file")
        ln = fh.readline()
        while ln.startswith("%"):
            ln = fh.readline()
        n_rows, n_cols, nnz = (int(x) for x in ln.split())
        want = np.zeros(n_cols + 2, bool)
        want[np.asarray(want_cols0, dtype=np.int64) + 1] = True
        parts, seen = [], 0
        for ch in pd.read_csv(fh, sep=" ", header=None, names=["g", "c", "v"], dtype=np.int64, chunksize=4_000_000):
            seen += len(ch)
            keep = want[np.clip(ch["c"].to_numpy(), 0, n_cols + 1)]
            if keep.any():
                parts.append(ch[keep])
    df = pd.concat(parts) if parts else pd.DataFrame({"g": [], "c": [], "v": []}, dtype=np.int64)
    return {"n_rows": n_rows, "n_cols": n_cols, "nnz": nnz, "lines": seen, "header": head.split()}, df


_MTX_DONE: dict = {}


def check_mtx(d, role, a, X, rng, n):
    """The MTX export of one side against its h5ad (see the module docstring). A shared file is checked once."""
    probs = []
    m = lambda f: mf.resolve(d, f"mtx/{role}_{f}")  # noqa: E731
    try:
        paths = {f: m(f) for f in ("counts.mtx.gz", "genes.tsv", "cells.tsv", "obs.csv")}
    except FileNotFoundError as e:
        return [f"{role} mtx: {e}"], 0
    key = (str(paths["counts.mtx.gz"].resolve()), str(Path(d, f"{role}.h5ad").resolve()))
    if key in _MTX_DONE:
        return list(_MTX_DONE[key][0]), 0
    genes = [x.split("\t")[0] for x in paths["genes.tsv"].read_text().splitlines() if x]
    cells = [x.split("\t")[0] for x in paths["cells.tsv"].read_text().splitlines() if x]
    if genes != list(map(str, a.var_names)):
        probs.append(f"mtx/{role}_genes.tsv != {role}.h5ad var_names (order)")
    if cells != list(map(str, a.obs_names)):
        probs.append(f"mtx/{role}_cells.tsv != {role}.h5ad obs_names (order)")
    obs = pd.read_csv(paths["obs.csv"], dtype={"cell_id": str}, keep_default_na=False)
    if list(obs["cell_id"].astype(str)) != list(map(str, a.obs_names)):
        probs.append(f"mtx/{role}_obs.csv cell_id != {role}.h5ad obs_names (order)")
    if role == "ref" and ("cell_type" not in obs or
                          not np.array_equal(obs["cell_type"].astype(str).to_numpy(),
                                             a.obs["cell_type"].astype(str).to_numpy())):
        probs.append("mtx/ref_obs.csv cell_type != ref.h5ad obs cell_type")
    if "spatial" in a.obsm:
        xy = np.asarray(a.obsm["spatial"])[:, :2].astype(float)
        if not {"x", "y"} <= set(obs.columns) or not np.allclose(obs[["x", "y"]].astype(float).to_numpy(), xy,
                                                                 rtol=1e-6, atol=1e-6):
            probs.append(f"mtx/{role}_obs.csv x,y != {role}.h5ad obsm['spatial']")
    pick = np.sort(rng.choice(a.n_obs, min(n, a.n_obs), replace=False))
    hdr, df = _mtx_stream(paths["counts.mtx.gz"], pick)
    if hdr["header"][3:5] != ["integer", "general"]:
        probs.append(f"mtx/{role}_counts: header {' '.join(hdr['header'])} (expected coordinate integer general)")
    if (hdr["n_rows"], hdr["n_cols"]) != (a.n_vars, a.n_obs):
        probs.append(f"mtx/{role}_counts: {hdr['n_rows']} x {hdr['n_cols']} != genes x cells {a.n_vars} x {a.n_obs}")
    if hdr["nnz"] != X.nnz or hdr["lines"] != hdr["nnz"]:
        probs.append(f"mtx/{role}_counts: nnz header {hdr['nnz']} / lines {hdr['lines']} != X.nnz {X.nnz}")
    if not probs:
        col = pd.Series(np.arange(len(pick)), index=pick + 1)
        M = sp.csc_matrix((df["v"].to_numpy(), (df["g"].to_numpy() - 1, col.loc[df["c"].to_numpy()].to_numpy())),
                          shape=(a.n_vars, len(pick)))
        if (M != X[pick].T.tocsc()).nnz:
            probs.append(f"mtx/{role}_counts differ from {role}.h5ad X for sampled cells")
    _MTX_DONE[key] = (probs, len(pick))
    return probs, len(pick)


def check_side(d, role, src, roots, rng, n, sel_sections, truth_csv=None, mtx=True):
    a = ad.read_h5ad(d / f"{role}.h5ad")
    probs = []
    X = a.X.tocsr() if sp.issparse(a.X) else sp.csr_matrix(a.X)
    if not np.issubdtype(X.dtype, np.integer) or (X.data < 0).any():
        probs.append(f"{role}: X not non-negative integer")
    if role == "query":
        for c in (src["label_col"], "cell_type", "truth"):
            if c in a.obs.columns:
                probs.append(f"query obs has label column {c}")
    n_mtx = 0
    if mtx:
        p_mtx, n_mtx = check_mtx(d, role, a, X, rng, n)
        probs += p_mtx
    root = Path(roots[src["dataset"]])
    pick = np.sort(rng.choice(a.n_obs, min(n, a.n_obs), replace=False))
    sub = a.obs.iloc[pick]
    files = {}
    if src.get("file"):
        for sec in sub["section"].unique():
            files[sec] = root / src["file"].format(section=sec)
    # one source file per section (per-file sources) or one file for all; map cells back to source rows by
    # orig_id (and section, when IDs repeat across sections)
    for sec_key, grp in (sub.groupby("section", observed=True) if src.get("file") else [(None, sub)]):
        path = str(files[sec_key]) if sec_key is not None else str(root)
        so = src_obs(path)
        if src.get("section_col"):
            key = pd.Series(np.arange(len(so)), index=pd.MultiIndex.from_arrays(
                [so.index.astype(str), so[src["section_col"]].astype(str)]))
            rows = key.loc[list(zip(grp["orig_id"], grp["section"].astype(str)))].to_numpy()
        else:
            pos = pd.Series(np.arange(len(so)), index=so.index.astype(str))
            rows = pos.loc[grp["orig_id"]].to_numpy()
        order = np.argsort(rows)
        rows, grp = rows[order], grp.iloc[order]
        sg = src_genes(path, src["counts"], src.get("gene_col"))
        if src.get("gene_rename"):
            sg = np.array([src["gene_rename"].get(x, x) for x in sg])
        gi = pd.Index(sg).get_indexer(a.var_names)
        if (gi < 0).any():
            probs.append(f"{role}: genes not in source")
            continue
        S = src_rows(path, src["counts"], rows)[:, gi]
        mine = X[a.obs_names.get_indexer(grp.index)].toarray()
        if not np.array_equal(S, mine):
            probs.append(f"{role}: counts differ for {(~(S == mine).all(1)).sum()} of {len(rows)} cells")
        lab = so[src["label_col"]].astype(str).to_numpy()[rows]
        if role in ("ref", "val"):
            lm = src.get("label_map") or {}
            exp = np.array([lm.get(v, v) for v in lab])
            if not np.array_equal(exp, grp["cell_type"].astype(str).to_numpy()):
                probs.append(f"{role}: cell_type differs from source label")
        else:
            # (index_col would parse numeric IDs as int64 and ignore dtype=str)
            t = pd.read_csv(truth_csv, dtype=str, keep_default_na=False).set_index("cell_id")["truth"]
            if not np.array_equal(lab, t.loc[grp.index].astype(str).to_numpy()):
                probs.append("query: truth differs from source label")
        if src.get("spatial"):
            xy = src_spatial(path, src["spatial"], rows)
            mxy = a.obsm["spatial"][a.obs_names.get_indexer(grp.index)]
            if not np.allclose(xy, mxy):
                probs.append(f"{role}: coordinates differ")
    if sel_sections is not None and "section" in a.obs:
        got = a.obs["section"].astype(str).value_counts().to_dict()
        if got != sel_sections:
            probs.append(f"{role}: per-section counts {got} != source {sel_sections}")
    return probs, int(len(pick)), n_mtx


def expected_sections(src, select, roots, drop_types=()):
    """Per-section cell counts of a selection, recomputed with pandas on the source obs."""
    if src.get("file"):
        return None
    so = src_obs(str(Path(roots[src["dataset"]])))
    if not src.get("section_col"):
        return None
    sec = so[src["section_col"]].astype(str)
    m = np.ones(len(so), bool)
    if select.get("section_prefix"):
        m &= sec.str.startswith(select["section_prefix"]).to_numpy()
    if select.get("exclude_sections"):
        m &= ~sec.isin(select["exclude_sections"]).to_numpy()
    for c, v in (select.get("where") or {}).items():
        m &= so[c].astype(str).isin([str(x) for x in v]).to_numpy()
    for c, v in (select.get("where_not") or {}).items():
        m &= ~so[c].astype(str).isin([str(x) for x in v]).to_numpy()
    if select.get("sections"):
        secs = [str(s) for s in select["sections"]][: select.get("k") or None]
        m &= sec.isin(secs).to_numpy()
    if drop_types:
        m &= ~so[src["label_col"]].astype(str).isin(drop_types).to_numpy()
    return sec[m].value_counts().to_dict()


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--setting", action="append", default=[])
    ap.add_argument("--n", type=int, default=300, help="random cells per side")
    ap.add_argument("--md5", action="store_true", help="also verify every md5 in the manifests (slow for kidney)")
    ap.add_argument("--out-root", default=str(DEFAULT_OUT))
    ap.add_argument("--truth-root", help="default: as export_inputs.py (site.yaml paths.truth_root)")
    ap.add_argument("--no-mtx", action="store_true", help="skip the MTX-vs-h5ad checks")
    args = ap.parse_args(argv)
    settings, refs = load_settings()
    roots, _ = dataset_roots()
    out = Path(args.out_root)
    troot = default_truth_root(out, args.truth_root)
    runner_root = str(Path(__file__).resolve().parents[1])
    forbidden = sorted({v.rstrip("/") for v in roots.values() if isinstance(v, str) and len(v) > 5
                        and not (runner_root == v.rstrip("/") or runner_root.startswith(v.rstrip("/") + "/"))})
    todo = args.setting or [s for s in settings if (out / s / "manifest.json").exists()]
    rows, bad = [], 0
    for sid in todo:
        st = settings[sid]
        d = out / sid
        rng = np.random.default_rng(12345)
        probs = []
        tpaths = {}
        for lvl_dir, smoke in ((d, False), (d / "smoke", True)):
            try:
                mf.verify_manifest(lvl_dir, level="full" if args.md5 else "size")
            except mf.ManifestError as e:
                probs.append(f"manifest {lvl_dir.name}: {e}".splitlines()[0])
            probs += [f"truth isolation ({lvl_dir.name}): {x}"
                      for x in mf.truth_free_problems(lvl_dir, troot, forbidden=forbidden)]
            tdir = troot / sid / ("smoke" if smoke else "")
            try:
                tm = json.loads((tdir / TRUTH.TRUTH_MANIFEST).read_text())
                for name, e in tm["files"].items():
                    if mf.md5_file(tdir / name) != e["md5"]:
                        probs.append(f"truth {tdir.name}/{name}: md5 != truth_manifest.json")
                im = json.loads((lvl_dir / "manifest.json").read_text())
                if tm["input"]["query_h5ad_md5"] != im["files"]["query.h5ad"]["md5"]:
                    probs.append(f"truth {tdir}: exported for another query.h5ad (md5)")
                full = (tm.get("source_records") or {}).get("sources")
                if not full:
                    probs.append(f"truth {tdir}: no source_records.sources (layout < 3?)")
                else:
                    pub = [{"name": Path(e["path"]).name, **{k: e.get(k) for k in ("md5", "size", "role")}} for e in full]
                    got = [{k: e.get(k) for k in ("name", "md5", "size", "role")} for e in im.get("sources") or []]
                    if pub != got:
                        probs.append(f"input manifest sources != truth-side source_records ({lvl_dir.name})")
                tpaths[smoke] = tdir / TRUTH.TRUTH_FILE
            except (OSError, KeyError, json.JSONDecodeError) as e:
                probs.append(f"truth for {lvl_dir.name} missing or unreadable in {tdir}: {e}")
        if probs:   # without truth / clean inputs the source comparison below is meaningless
            bad += 1
            rows.append({"setting_id": sid, "ref_cells_checked": 0, "query_cells_checked": 0, "mtx_cells_checked": 0,
                         "manifest_level": "md5" if args.md5 else "size", "n_query": None, "result": " | ".join(probs)})
            print(f"{sid:24s} {probs}", flush=True)
            continue
        r = refs[st["ref_id"]]
        p1, n1, m1 = check_side(d, "ref", r["source"], roots, rng, args.n,
                                expected_sections(r["source"], r["select"], roots, r["drop_types"]), mtx=not args.no_mtx)
        p2, n2, m2 = check_side(d, "query", st["query"]["source"], roots, rng, args.n,
                                expected_sections(st["query"]["source"], st["query"]["select"], roots),
                                truth_csv=tpaths[False], mtx=not args.no_mtx)
        man = json.loads((d / "manifest.json").read_text())
        q = ad.read_h5ad(d / "query.h5ad", backed="r")
        for smoke, qq in ((False, q), (True, ad.read_h5ad(d / "smoke" / "query.h5ad", backed="r"))):
            t = pd.read_csv(tpaths[smoke], dtype=str, keep_default_na=False)
            if list(t["cell_id"]) != list(qq.obs_names):
                probs.append(f"{'smoke ' if smoke else ''}truth order/IDs differ from query.h5ad")
            if not args.no_mtx and smoke:
                cells = [x for x in (d / "smoke" / "mtx" / "query_cells.tsv").read_text().splitlines() if x]
                if cells != list(qq.obs_names):
                    probs.append("smoke mtx/query_cells.tsv != smoke query.h5ad obs_names (order)")
        shared = (d / "shared_genes.txt").read_text().splitlines()
        rg = ad.read_h5ad(d / "ref.h5ad", backed="r").var_names
        if set(shared) != set(rg) & set(q.var_names):
            probs.append("shared_genes.txt != ref genes & query genes")
        n3 = 0
        vid = st.get("validation_ref_id")
        if vid:   # labelled validation block (reference side)
            vr = refs[vid]
            p3, n3, _ = check_side(d, "val", vr["source"], roots, rng, args.n,
                                   expected_sections(vr["source"], vr["select"], roots, vr["drop_types"]), mtx=False)
            probs += p3
            vb = man.get("validation") or {}
            for smoke, lvl in ((False, d), (True, d / "smoke")):
                tag = "smoke " if smoke else ""
                if not (lvl / VAL_FILE).exists():
                    probs.append(f"{tag}{VAL_FILE} missing")
                    continue
                va = ad.read_h5ad(lvl / VAL_FILE, backed="r")
                ra = ad.read_h5ad(lvl / "ref.h5ad", backed="r")
                qa = q if not smoke else ad.read_h5ad(lvl / "query.h5ad", backed="r")
                vids = pd.Index(va.obs_names)
                if not vids.is_unique or len(vids.intersection(ra.obs_names)) or len(vids.intersection(qa.obs_names)):
                    probs.append(f"{tag}{VAL_FILE}: IDs not unique or shared with the reference / query")
                if set(va.obs["section"].astype(str)) & set(qa.obs["section"].astype(str)):
                    probs.append(f"{tag}{VAL_FILE}: shares a section with the query")
                if not set(va.obs["cell_type"].astype(str)) <= set(ra.obs["cell_type"].astype(str)):
                    probs.append(f"{tag}{VAL_FILE}: types outside the reference types")
                if list(va.var_names) != list(ra.var_names):
                    probs.append(f"{tag}{VAL_FILE}: genes != ref genes")
                mv = vb if not smoke else (json.loads((lvl / "manifest.json").read_text()).get("validation") or {})
                if mv.get("file") != VAL_FILE or mv.get("n_cells") != va.n_obs or mv.get("ref_id") != vid:
                    probs.append(f"{tag}manifest validation block != {VAL_FILE} ({mv.get('ref_id')}, {mv.get('n_cells')})")
        elif (d / VAL_FILE).exists() or (d / "smoke" / VAL_FILE).exists():
            probs.append(f"{VAL_FILE} present but the setting has no validation_ref")
        probs += p1 + p2
        bad += bool(probs)
        rows.append({"setting_id": sid, "ref_cells_checked": n1, "query_cells_checked": n2, "mtx_cells_checked": m1 + m2,
                     **({"val_cells_checked": n3} if vid else {}),
                     "manifest_level": "md5" if args.md5 else "size", "n_query": man["n"]["query_cells"],
                     "result": "OK" if not probs else " | ".join(probs)})
        print(f"{sid:24s} {'OK' if not probs else probs}", flush=True)
    vt = out / "_verify.tsv"
    new = pd.DataFrame(rows)
    if vt.exists() and args.setting:   # keep the rows of the settings not checked now
        old = pd.read_csv(vt, sep="\t", dtype=str, keep_default_na=False)
        if "setting_id" in old:
            new = pd.concat([old[~old["setting_id"].isin(new["setting_id"])], new.astype(str)], ignore_index=True)
            new = new.sort_values("setting_id", kind="stable")
    new.to_csv(vt, sep="\t", index=False)
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
