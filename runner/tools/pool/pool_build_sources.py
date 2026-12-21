#!/usr/bin/env python
"""pool_build_sources.py -- builds the two source h5ad files of the cross-platform (MERFISH / Pool Xenium)
settings, which the runner's exporter (runner/inputs/export_inputs.py, settings file runner/settings/pool.yaml)
reads like any other dataset.

Runs after pool_split_draw.py (split and draw) and pool_xenium_export_drawn.R (counts and metadata of the drawn
Xenium sections). The truth labels are stored in the source files, as in every source; the exporter keeps them on
the evaluation side.

  pool_xenium_pair.h5ad   Pool Xenium cells of the drawn sections after duplicate removal (as recorded in
                          pool_xenium_dup_recount.tsv) and the >= 1 count filter on the 143 shared genes; sides
                          A/B from the split.
  merfish_pool_pair.h5ad  MERFISH neurons of batches 0415 (A) / 0503 (B) after removing the non-neuronal types
                          and the >= 1 count filter on the 143 shared genes.

Both: X = int32 CSR counts on the 143 shared genes (one gene order: the shared-genes file); obs index = cell_id;
obs columns section, side, segment, L2_class (K-ID or "(unmatched)"; the exporter's label for both the reference
and the query truth), L1_class, the original label (MERFISH `type` / Pool `neuron_type` + `group`), q4_listed
(Pool), animal or Mouse ID, ...; obsm['spatial'] = the per-section offset coordinates, obsm['spatial_raw'] = the
source coordinates. A query cell gets the same coordinates in every setting that uses it, because all settings
read the same source rows.

Coordinate offsets (--layout grid|strip, --gap-um, default grid / 1000 um): the sections of several slides share
one coordinate frame, so each section is moved to its own place. Per platform and side, sections in ASCII order;
each section is translated so that its minimum corner sits at (col * (W + gap), row * (H + gap)), W/H = the
largest section width/height of that platform and side, grid with ncol = ceil(sqrt(n_sections)) (strip: one
row). Translation only (no rotation or scaling).

Cell IDs: MERFISH = the source obs_names (unique numeric strings); Pool = <source slide>_<barcode> (e.g.
R1S1_aaacppmj-1), unique after the duplicate removal. The two never collide (letters vs digits).

If POOL_DATA_ROOT is set and the map lies under it, the run needs --freeze and the guard files described in
pool_split_draw.py.

Usage:
  python -I pool_build_sources.py --out-dir <dir> --map <label_map_pool_xenium.csv> --genes <shared genes file>
         --pool-exports <dir with {glut,gaba,chol}_*> --split <pool_xenium_split.csv>
         --recount <pool_xenium_dup_recount.tsv> --merfish-h5ad <MERFISH h5ad> [--freeze]
"""
from __future__ import annotations

import argparse
import gzip
import json
import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import scipy.io
import scipy.sparse as sp

sys.path.insert(0, str(Path(__file__).resolve().parent))
import pool_split_draw as PSD  # noqa: E402

POOL_H5AD = "pool_xenium_pair.h5ad"
MERFISH_H5AD_OUT = "merfish_pool_pair.h5ad"
SIDE_OF_BATCH = {"0415": "A", "0503": "B"}


def sha256_file(p):
    return PSD.sha256_file(p)


def read_genes(p):
    return [g.strip() for g in Path(p).read_text().split() if g.strip()]


# ------------------------------------------------------------------------------------------------ layout
def layout_offsets(sections, coords, layout="grid", gap=1000.0):
    """Per-section translation. sections: array of section IDs per cell; coords: (n, 2). Returns (new, table)."""
    secs = sorted(pd.unique(sections))
    lo = {s: coords[sections == s].min(0) for s in secs}
    hi = {s: coords[sections == s].max(0) for s in secs}
    W = max(hi[s][0] - lo[s][0] for s in secs)
    H = max(hi[s][1] - lo[s][1] for s in secs)
    ncol = len(secs) if layout == "strip" else int(math.ceil(math.sqrt(len(secs))))
    rows, new = [], coords.astype(np.float64).copy()
    for i, s in enumerate(secs):
        col, row = i % ncol, i // ncol
        dx, dy = col * (W + gap) - lo[s][0], row * (H + gap) - lo[s][1]
        m = sections == s
        new[m] = coords[m] + np.array([dx, dy])
        rows.append({"section": s, "index": i, "col": col, "row": row, "dx": float(dx), "dy": float(dy),
                     "width": float(hi[s][0] - lo[s][0]), "height": float(hi[s][1] - lo[s][1])})
    return new, pd.DataFrame(rows)


def min_cross_section_distance(sections, coords):
    """Smallest bounding-box gap between two sections after the layout (a check that sections never overlap)."""
    secs = sorted(pd.unique(sections))
    box = {s: (coords[sections == s].min(0), coords[sections == s].max(0)) for s in secs}
    best = np.inf
    for i, a in enumerate(secs):
        for b in secs[i + 1:]:
            (la, ha), (lb, hb) = box[a], box[b]
            dx = max(lb[0] - ha[0], la[0] - hb[0], 0.0)
            dy = max(lb[1] - ha[1], la[1] - hb[1], 0.0)
            best = min(best, math.hypot(dx, dy))
    return float(best)


# ------------------------------------------------------------------------------------------------ writer
def write_source(path, X, obs, genes, spatial, spatial_raw, uns):
    import anndata as ad
    obs = obs.copy()
    for c in obs.columns:
        if obs[c].dtype == object:
            obs[c] = obs[c].astype(str)
    a = ad.AnnData(X=sp.csr_matrix(X, dtype=np.int32), obs=obs, var=pd.DataFrame(index=pd.Index(genes, name=None)))
    a.obsm["spatial"] = np.asarray(spatial, dtype=np.float64)
    a.obsm["spatial_raw"] = np.asarray(spatial_raw, dtype=np.float64)
    a.uns["pool_build"] = json.loads(json.dumps(uns, default=str))
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    tmp = Path(str(path) + ".partial")
    a.write_h5ad(tmp)
    tmp.replace(path)


def map_tables(map_csv):
    m = pd.read_csv(map_csv, dtype=str, keep_default_na=False)
    return m


# ------------------------------------------------------------------------------------------------ Pool
def read_pool_export(prefix):
    genes = Path(f"{prefix}_genes.tsv").read_text().split("\n")
    genes = [g for g in genes if g]
    cells = [c for c in Path(f"{prefix}_cells.tsv").read_text().split("\n") if c]
    with gzip.open(f"{prefix}_counts.mtx.gz", "rb") as fh:
        M = scipy.io.mmread(fh)
    X = sp.csr_matrix(M.T)            # cells x genes
    obs = pd.read_csv(f"{prefix}_obs.csv.gz", dtype={"cell": str, "full_identity": str, "source": str,
                                                      "neuron_type": str, "groups": str, "animal": str})
    if list(obs.cell) != cells or X.shape != (len(cells), len(genes)):
        raise ValueError(f"{prefix}: cells/obs/matrix do not line up")
    return genes, X, obs


def build_pool(export_dir, split_csv, recount_tsv, map_csv, genes, layout, gap, keep_order=PSD.OBJECTS, min_counts=1):
    split = pd.read_csv(split_csv, dtype={"full_identity": str, "side": str, "segment": str, "animal": str})
    drawn = split[split.drawn == 1].set_index("full_identity")
    m = map_tables(map_csv)
    nt = m[m.level == "neuron_type"].set_index("label")
    Xs, obs = [], []
    for o in keep_order:
        g, X, ob = read_pool_export(Path(export_dir) / o)
        if g != genes:
            raise ValueError(f"{o}: gene order differs from the shared-genes file")
        Xs.append(X)
        obs.append(ob.assign(obj=o, _row=np.arange(len(ob))))
    X = sp.vstack(Xs, format="csr")
    O = pd.concat(obs, ignore_index=True)
    if not set(O.full_identity) <= set(drawn.index):
        raise ValueError("exported cells outside the drawn sections")
    if set(drawn.index) - set(O.full_identity):
        raise ValueError(f"drawn sections without exported cells: {sorted(set(drawn.index) - set(O.full_identity))[:5]}")
    sc = np.asarray(X.sum(1)).ravel().astype(int)
    if not np.array_equal(sc, O.shared_counts.to_numpy()):
        raise ValueError("shared_counts column != matrix row sums")
    O["key"] = O["source"] + ":" + O["cell"].str.replace(r"(-1)(_\d+)+$", r"\1", regex=True)
    O["_pos"] = np.arange(len(O))
    _, nt_map, _ = PSD.load_map(map_csv)
    cells, rec, summ = PSD.dedup_and_filter(O, nt_map, keep_order, min_counts)
    # the recount written at the draw decides: every conflicting key of the drawn sections must be 'dropped' there
    R = pd.read_csv(recount_tsv, sep="\t", dtype=str)
    frozen_drop = set(R.loc[R.action.str.startswith("dropped"), "key"])
    here_drop = set(rec.loc[rec.action.str.startswith("dropped"), "key"])
    if not here_drop <= frozen_drop or (frozen_drop & set(O.key)) != here_drop:
        raise ValueError("dedup of the exported cells disagrees with the frozen recount")
    # scored cells per section must equal n_count of the split (cells of the 27 classes) -> same cells as at the draw
    got = cells[cells.L2 != PSD.UNMATCHED].groupby("full_identity").size().reindex(drawn.index, fill_value=0)
    if not np.array_equal(got.to_numpy(), drawn.n_count.astype(int).to_numpy()):
        bad = got[got != drawn.n_count.astype(int)]
        raise ValueError(f"scored cells per drawn section differ from the frozen split: {bad.head().to_dict()}")
    cells = cells.merge(drawn[["side", "segment", "run", "unit"]].reset_index(), on="full_identity", how="left")
    cells["cell_id"] = cells["key"].str.replace(":", "_", regex=False)
    if cells.cell_id.duplicated().any():
        raise ValueError("duplicate Pool cell_id after the dedup")
    cells["q4_listed"] = cells.neuron_type.map(nt["q4_listed"])
    cells["L1_class"] = cells.neuron_type.map(nt["L1_class"])
    cells = cells.sort_values(["side", "full_identity", "_pos"], kind="stable").reset_index(drop=True)
    Xc = X[cells._pos.to_numpy()]
    raw = cells[["x", "y"]].to_numpy(float)
    new = raw.copy()
    tabs = []
    for side in PSD.SIDES:
        msk = (cells.side == side).to_numpy()
        n, t = layout_offsets(cells.full_identity.to_numpy()[msk], raw[msk], layout, gap)
        new[msk] = n
        tabs.append(t.assign(platform="Pool_Xenium", side=side,
                             min_gap_um=min_cross_section_distance(cells.full_identity.to_numpy()[msk], n)))
    obs = pd.DataFrame({"section": cells.full_identity.to_numpy(), "side": cells.side.to_numpy(),
                        "segment": cells.segment.to_numpy(), "animal": cells.animal.astype(str).to_numpy(),
                        "sex": cells.Sex.astype(str).to_numpy(), "run": cells.run.to_numpy(), "unit": cells.unit.to_numpy(),
                        "source": cells.source.to_numpy(), "object": cells.obj.to_numpy(), "orig_cell": cells.cell.to_numpy(),
                        "neuron_type": cells.neuron_type.to_numpy(), "group": cells.groups.to_numpy(),
                        "L2_class": cells.L2.to_numpy(), "L1_class": cells.L1_class.to_numpy(),
                        "q4_listed": cells.q4_listed.fillna("").to_numpy(), "shared_counts": cells.shared_counts.to_numpy()},
                       index=pd.Index(cells.cell_id.to_numpy(), name=None))
    return Xc, obs, new, raw, pd.concat(tabs, ignore_index=True), summ


# ------------------------------------------------------------------------------------------------ MERFISH
def build_merfish(h5ad, map_csv, genes, layout, gap, min_counts=1, sections=None):
    """`sections` (validation only): restrict to these section IDs."""
    import h5py
    m = map_tables(map_csv)
    mt = m[m.level == "type"].set_index("label")
    with h5py.File(h5ad, "r") as f:
        o = f["obs"]

        def col(c):
            x = o[c]
            if isinstance(x, h5py.Group):
                cats = np.array([v.decode() if isinstance(v, bytes) else v for v in x["categories"][:]], dtype=object)
                return cats[x["codes"][:]]
            return np.array([a.decode() if isinstance(a, bytes) else a for a in x[:]], dtype=object)
        idx = col(o.attrs.get("_index", "_index"))
        df = pd.DataFrame({"cell": idx, "section": col("Section ID"), "Mouse ID": col("Mouse ID"),
                           "Axial level": col("Axial level"), "type": col("MERFISH cell type annotation")})
        xy = np.column_stack([o["center_x"][:], o["center_y"][:]]).astype(np.float64)
        var = f["var"]
        vnames = np.array([a.decode() if isinstance(a, bytes) else a for a in var[var.attrs.get("_index", "_index")][:]])
        gi = np.array([int(np.where(vnames == g)[0][0]) for g in genes])
        Xn = f["X"]
        M = sp.csr_matrix(Xn[:]) if isinstance(Xn, h5py.Dataset) else \
            sp.csr_matrix((Xn["data"][:], Xn["indices"][:], Xn["indptr"][:]), shape=tuple(Xn.attrs["shape"]))
    df["batch"] = df.section.str.slice(0, 4)
    miss = sorted(set(df.type) - set(mt.index))
    if miss:
        raise ValueError(f"MERFISH types not in the map: {miss}")
    df["L2"] = df.type.map(mt["L2_class"])
    df["L1"] = df.type.map(mt["L1_class"])
    keep = df.batch.isin(SIDE_OF_BATCH) & (df.L2 != PSD.NONNEURONAL)
    if sections is not None:
        keep &= df.section.isin(sections)
    rows = np.where(keep.to_numpy())[0]
    Xs = M[rows][:, gi]
    if Xs.nnz and (Xs.data.min() < 0 or not np.array_equal(Xs.data, np.round(Xs.data))):
        raise ValueError("MERFISH counts not non-negative integers")
    sc = np.asarray(Xs.sum(1)).ravel()
    ok = sc >= min_counts
    rows, Xs, sc = rows[ok], Xs[ok], sc[ok]
    d = df.iloc[rows].reset_index(drop=True)
    d["side"] = d.batch.map(SIDE_OF_BATCH)
    d["_pos"] = np.arange(len(d))
    d = d.sort_values(["side", "section", "_pos"], kind="stable").reset_index(drop=True)
    Xs = Xs[d._pos.to_numpy()]
    raw = xy[rows][d._pos.to_numpy()]
    new = raw.copy()
    tabs = []
    for side in PSD.SIDES:
        msk = (d.side == side).to_numpy()
        if not msk.any():
            continue
        n, t = layout_offsets(d.section.to_numpy()[msk], raw[msk], layout, gap)
        new[msk] = n
        tabs.append(t.assign(platform="MERFISH", side=side,
                             min_gap_um=min_cross_section_distance(d.section.to_numpy()[msk], n)))
    obs = pd.DataFrame({"section": d.section.to_numpy(), "side": d.side.to_numpy(),
                        "segment": d["Axial level"].str.lower().to_numpy(), "Mouse ID": d["Mouse ID"].to_numpy(),
                        "Axial level": d["Axial level"].to_numpy(), "batch": d.batch.to_numpy(), "type": d.type.to_numpy(),
                        "L2_class": d.L2.to_numpy(), "L1_class": d.L1.to_numpy(),
                        "shared_counts": sc[d._pos.to_numpy()].astype(int)},
                       index=pd.Index(d.cell.astype(str).to_numpy(), name=None))
    summ = {"cells": int(len(d)), "by_side": d.side.value_counts().to_dict(),
            "scored_by_side": d[d.L2 != PSD.UNMATCHED].side.value_counts().to_dict()}
    return Xs, obs, new, raw, pd.concat(tabs, ignore_index=True), summ


# ------------------------------------------------------------------------------------------------ main
def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--freeze", action="store_true")
    ap.add_argument("--map", required=True)
    ap.add_argument("--split")                        # needed for the Pool file (--only both|pool)
    ap.add_argument("--recount")                      # needed for the Pool file
    ap.add_argument("--pool-exports", required=False)  # needed for the Pool file: output folder of the R export
    ap.add_argument("--merfish-h5ad")                 # needed for the MERFISH file (--only both|merfish)
    ap.add_argument("--genes", required=True)
    ap.add_argument("--layout", choices=["grid", "strip"], default="grid")
    ap.add_argument("--gap-um", type=float, default=1000.0)
    ap.add_argument("--min-shared-counts", type=int, default=1)
    ap.add_argument("--only", choices=["both", "pool", "merfish"], default="both")
    ap.add_argument("--merfish-sections", default=None, help="VALIDATION ONLY: comma list of MERFISH sections")
    a = ap.parse_args(argv)
    # optional guard of pool_split_draw.py; never applies when POOL_DATA_ROOT is unset or --merfish-sections is used
    real = PSD.is_real([a.map]) and a.merfish_sections is None
    if real and not a.freeze:
        raise PermissionError("real inputs: --freeze required (the sources are built only at the freeze)")
    if real:
        if Path(a.map).resolve() != PSD.FROZEN_MAP.resolve():
            raise PermissionError(f"real inputs: the map must be {PSD.FROZEN_MAP}")
        if PSD.sha256_file(PSD.SIGNED_V3) not in PSD.FROZEN_MD.read_text():
            raise PermissionError("the plan registry ($POOL_PLAN_REGISTRY) does not list the sha256 of the plan file ($POOL_PLAN_FILE)")
    out = Path(a.out_dir)
    genes = read_genes(a.genes)
    params = {"layout": a.layout, "gap_um": a.gap_um, "min_shared_counts": a.min_shared_counts,
              "code_sha256": {"pool_build_sources.py": sha256_file(__file__), "pool_split_draw.py": sha256_file(PSD.__file__)},
              "map_sha256": sha256_file(a.map), "genes_sha256": sha256_file(a.genes)}
    report = {"params": params}
    if a.only in ("both", "pool"):
        if (out / POOL_H5AD).exists():
            raise FileExistsError(out / POOL_H5AD)
        X, obs, new, raw, tab, summ = build_pool(a.pool_exports, a.split, a.recount, a.map, genes, a.layout, a.gap_um,
                                                 min_counts=a.min_shared_counts)
        uns = {**params, "split_sha256": sha256_file(a.split), "recount_sha256": sha256_file(a.recount), "dedup": summ}
        write_source(out / POOL_H5AD, X, obs, genes, new, raw, uns)
        tab.to_csv(out / "pool_xenium_pair_offsets.csv", index=False)
        report["pool"] = {"file": str(out / POOL_H5AD), "sha256": sha256_file(out / POOL_H5AD), "cells": int(X.shape[0]),
                          "by_side": obs.side.value_counts().to_dict(),
                          "scored_by_side": obs[obs.L2_class != PSD.UNMATCHED].side.value_counts().to_dict(),
                          "min_gap_um": tab.groupby("side").min_gap_um.min().to_dict(), "dedup": summ}
    if a.only in ("both", "merfish"):
        if (out / MERFISH_H5AD_OUT).exists():
            raise FileExistsError(out / MERFISH_H5AD_OUT)
        secs = a.merfish_sections.split(",") if a.merfish_sections else None
        X, obs, new, raw, tab, summ = build_merfish(a.merfish_h5ad, a.map, genes, a.layout, a.gap_um,
                                                    a.min_shared_counts, secs)
        write_source(out / MERFISH_H5AD_OUT, X, obs, genes, new, raw, {**params, **summ})
        tab.to_csv(out / "merfish_pool_pair_offsets.csv", index=False)
        report["merfish"] = {"file": str(out / MERFISH_H5AD_OUT), "sha256": sha256_file(out / MERFISH_H5AD_OUT), **summ,
                             "min_gap_um": tab.groupby("side").min_gap_um.min().to_dict()}
    (out / "build_report.json").write_text(json.dumps(report, indent=1, default=str) + "\n")
    print(json.dumps(report, indent=1, default=str))
    return 0


if __name__ == "__main__":
    sys.exit(main())
