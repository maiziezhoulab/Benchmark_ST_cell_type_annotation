#!/usr/bin/env python
"""pool_split_draw.py -- the Pool Xenium half of the cross-platform pair: duplicate removal, count filter, the
split of the Xenium runs into two sides and the section draw that matches the MERFISH sizes.

Reads truth labels, metadata and counts only; no method output. On the real data this step chooses the cells of
the benchmark, so it was run once and its outputs are the fixed design files that the later steps read.

Subcommands
  merfish-table  per-cell MERFISH table of batches 0415 and 0503 (cell, section, mouse, segment, MERFISH type,
                 coordinates, batch, counts and detected genes on the 143 shared genes). Extraction only;
                 nothing is chosen.
  freeze         duplicate removal + >= 1 count filter + split (63 partitions) + draw (seed 20260927)
                 -> <out>/pool_xenium_split.csv, pool_xenium_dup_recount.tsv, pool_xenium_split.meta.json.
                 Optional guard: if POOL_DATA_ROOT is set, inputs under that folder count as the real data and the
                 run needs --freeze, the map POOL_FROZEN_DIR/label_map_pool_xenium.csv written by
                 pool_map_builder.py with --freeze, and a registry file POOL_PLAN_REGISTRY that contains the sha256
                 of the analysis plan POOL_PLAN_FILE. Set all four variables or none.

Rules (each rule is a parameter; the defaults are the values of the paper)
  filter  a cell is kept if it has >= --min-shared-counts (1) counts on the 143 shared genes.
  dedup   duplicates (same source slide + barcode in 2 or 3 of the Seurat objects): compare the L2 classes of the
          copies ("(unmatched)" counts as a class); identical -> kept once (the copy of the first object in
          --dup-keep-order, default glut,gaba,chol; the copies' counts are checked to be identical); different ->
          dropped from every input.
  split   split units = Xenium runs, with the runs in --merge-runs joined (default R2+R3, which share animals)
          -> 7 units; side A = the side that holds R1; all 2^(u-1) - 1 = 63 partitions; a partition is
          admissible if A holds [--share-lo, --share-hi] = [0.40, 0.60] of the scored cells (class composition of
          each unit over all its sections, after the map and the filters, before the draw); keep the admissible
          partition with the smallest total variation distance (TVD) between the A and B class compositions;
          ties (|dTVD| <= 1e-12) -> the lexicographically first assignment string (units in run order; 'A' < 'B').
  draw    seed --seed 20260927, ONE generator numpy.random.default_rng(seed), used in this fixed order:
          for side in (A, B): for segment in (cervical, thoracic, lumbar, sacral):
              animals = sorted(animals of the side with sections at the segment); perm = rng.permutation(animals);
              for animal in perm: secs = sorted(its sections at the segment); order[animal] = rng.permutation(secs);
              round-robin over perm (1st section of each animal, then the 2nd, ...); stop at the first section at
              which the cumulative count reaches the MERFISH target for (side, segment).
          Count (--count matched): cells of the 27 classes after the map and the filters. --count all counts every
          cell (not used for the paper).
          MERFISH targets: neurons of batch 0415 (A) / 0503 (B) after removing non-neuronal types and the count
          filter, counted the same way, by axial level.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import itertools
import json
import os
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

# Optional guard (module docstring, "freeze"); all unset means no guard.
NB = Path(os.environ["POOL_DATA_ROOT"]) if os.environ.get("POOL_DATA_ROOT") else None
EVIDENCE = Path(os.environ["POOL_FROZEN_DIR"]) if os.environ.get("POOL_FROZEN_DIR") else None
FROZEN_MD = Path(os.environ["POOL_PLAN_REGISTRY"]) if os.environ.get("POOL_PLAN_REGISTRY") else None
SIGNED_V3 = Path(os.environ["POOL_PLAN_FILE"]) if os.environ.get("POOL_PLAN_FILE") else None
FROZEN_MAP = EVIDENCE / "label_map_pool_xenium.csv" if EVIDENCE else None
SEGMENTS = ("cervical", "thoracic", "lumbar", "sacral")
SIDES = ("A", "B")
UNMATCHED = "(unmatched)"
NONNEURONAL = "(non-neuronal)"
OBJECTS = ("glut", "gaba", "chol")
SEED = 20260927
TIE_TOL = 1e-12


def sha256_file(p) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as fh:
        for b in iter(lambda: fh.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


# ------------------------------------------------------------------------------------------------ inputs
def load_map(path):
    """-> (merfish {type: L2}, pool_nt {neuron_type: L2}, pool_group {group: L2}); L2 = K-ID, (unmatched), (non-neuronal)."""
    m = pd.read_csv(path, dtype=str, keep_default_na=False)
    mer = dict(zip(m.loc[m.level == "type", "label"], m.loc[m.level == "type", "L2_class"]))
    nt = m[m.level == "neuron_type"]
    grp = m[m.level == "group"]
    pool_nt = dict(zip(nt.label, nt.L2_class))
    pool_group = dict(zip(grp.label, grp.L2_class))
    bad = [r.label for r in nt.itertuples() if pool_group.get(r.group) != r.L2_class]
    if bad:  # with the default rule each neuron_type carries its group's class; a map built otherwise is flagged
        print(f"note: {len(bad)} neuron_types differ from their group's class (map built with a non-default subtype rule)")
    return mer, pool_nt, pool_group


def load_pool_cells(tables_dir, objects=OBJECTS):
    """The per-cell tables of pool_xenium_shared_counts.R (one row per object copy), with the duplicate key.

    The key is <source slide>:<barcode>; trailing "_<n>" suffixes after the "-1" of the barcode are removed, so
    that the copies of one cell in different objects share a key."""
    parts = []
    for o in objects:
        d = pd.read_csv(Path(tables_dir) / f"{o}_cell_shared_counts.csv.gz", dtype={"cell": str, "neuron_type": str,
                        "groups": str, "full_identity": str, "source": str})
        parts.append(d.assign(obj=o))
    P = pd.concat(parts, ignore_index=True)
    P["key"] = P["source"] + ":" + P["cell"].str.replace(r"(-1)(_\d+)+$", r"\1", regex=True)
    return P


def load_sections(path, merge_runs=("R2+R3",)):
    s = pd.read_csv(path, dtype=str)
    s["segment"] = s["anatomy"].str.lower()
    if not set(s.segment) <= set(SEGMENTS):
        raise ValueError(f"unknown anatomy values {sorted(set(s.segment) - set(SEGMENTS))}")
    unit_of = {}
    for m in merge_runs:
        for r in m.split("+"):
            unit_of[r] = m
    s["unit"] = s["run"].map(lambda r: unit_of.get(r, r))
    s.index = pd.Index(s["full_identity"].to_numpy(), name=None)    # one row per section (full_identity)
    return s


def run_key(u):
    """Units in run order: R1 < R2+R3 < R4 ... (numeric on the first run)."""
    return int(re.match(r"R(\d+)", u).group(1))


# ------------------------------------------------------------------------------------------------ dedup + filter
def dedup_and_filter(P, pool_nt, keep_order=OBJECTS, min_counts=1):
    """Duplicate removal, then the count filter (module docstring). Returns (cells: one row per kept unique cell,
    recount: one row per duplicated key, summary)."""
    P = P.copy()
    miss = sorted(set(P.neuron_type) - set(pool_nt))
    if miss:
        raise ValueError(f"neuron_types missing from the map: {miss[:10]}")
    P["L2"] = P.neuron_type.map(pool_nt)
    rank = {o: i for i, o in enumerate(keep_order)}
    P["_r"] = P.obj.map(rank)
    g = P.groupby("key")
    n_copies = g.size()
    n_l2 = g["L2"].nunique()
    dup_keys = n_copies[n_copies > 1].index
    D = P[P.key.isin(dup_keys)]
    chk = D.groupby("key").agg(ns=("full_identity", "nunique"), nc=("shared_counts", "nunique"))
    if (chk.ns > 1).any() or (chk.nc > 1).any():
        raise ValueError("duplicate copies differ in section or shared counts: not the same cell")
    conflict = set(n_l2[(n_copies > 1) & (n_l2 > 1)].index)
    rec = (D.sort_values(["key", "_r"]).groupby("key")
           .agg(n_copies=("obj", "size"), objects=("obj", ",".join), neuron_types=("neuron_type", ",".join),
                L2_values=("L2", ",".join), section=("full_identity", "first")).reset_index())
    rec["action"] = np.where(rec.key.isin(conflict), "dropped (L2 differ)", "kept once (L2 identical)")
    keep = P[~P.key.isin(conflict)].sort_values(["_r"], kind="stable").drop_duplicates("key", keep="first")
    keep = keep.drop(columns="_r")
    n_unique = int(P.key.nunique())
    low = keep.shared_counts < min_counts
    cells = keep[~low].copy()
    summary = {"rows": int(len(P)), "unique_cells": n_unique, "duplicated_cells": int(len(dup_keys)),
               "duplicates_in_3_objects": int((n_copies == 3).sum()),
               "duplicates_kept_once": int(len(dup_keys) - len(conflict)), "duplicates_dropped": int(len(conflict)),
               "cells_after_dedup": int(len(keep)), "cells_below_min_counts": int(low.sum()),
               "cells_after_p3": int(len(cells)), "scored_cells_after_p3": int((cells.L2 != UNMATCHED).sum()),
               "keep_order": list(keep_order), "min_shared_counts": int(min_counts)}
    return cells.reset_index(drop=True), rec, summary


# ------------------------------------------------------------------------------------------------ split
def unit_compositions(cells, sections, classes):
    """Scored cells per (run unit, class), units in run order: the input of the split."""
    c = cells.merge(sections[["full_identity", "unit"]].reset_index(drop=True), on="full_identity", how="left")
    if c.unit.isna().any():
        raise ValueError("cells in sections without a run unit")
    sc = c[c.L2 != UNMATCHED]
    comp = pd.crosstab(sc.unit, sc.L2).reindex(columns=classes, fill_value=0)
    units = sorted(set(sections.unit), key=run_key)
    return comp.reindex(index=units, fill_value=0)


def enumerate_partitions(units, first="R1"):
    """All assignments with `first` in A and B non-empty, as strings over `units` (2^(u-1) - 1)."""
    if units[0] != first:
        raise ValueError(f"the first unit must be {first}")
    out = []
    for bits in itertools.product("AB", repeat=len(units) - 1):
        a = "A" + "".join(bits)
        if "B" in a:
            out.append(a)
    return out


def choose_split(comp, share_lo=0.40, share_hi=0.60):
    """Score every partition (share of scored cells on side A, TVD) and pick one by the rule in the module docstring."""
    units = list(comp.index)
    tot = comp.to_numpy().sum()
    rows = []
    for a in enumerate_partitions(units):
        ia = [i for i, x in enumerate(a) if x == "A"]
        ib = [i for i, x in enumerate(a) if x == "B"]
        ca, cb = comp.iloc[ia].to_numpy().sum(0), comp.iloc[ib].to_numpy().sum(0)
        share = ca.sum() / tot
        tvd = 0.5 * np.abs(ca / ca.sum() - cb / cb.sum()).sum()
        rows.append({"assignment": a, "A_units": "+".join(units[i] for i in ia), "B_units": "+".join(units[i] for i in ib),
                     "A_scored": int(ca.sum()), "B_scored": int(cb.sum()), "A_share": float(share),
                     "admissible": bool(share_lo <= share <= share_hi), "tvd": float(tvd)})
    T = pd.DataFrame(rows)
    adm = T[T.admissible]
    if adm.empty:
        raise RuntimeError("no admissible partition")
    best = adm.tvd.min()
    tied = adm[adm.tvd <= best + TIE_TOL].sort_values("assignment")
    chosen = tied.iloc[0].assignment
    T["chosen"] = T.assignment == chosen
    return T, chosen, int(len(tied))


# ------------------------------------------------------------------------------------------------ draw
def section_counts(cells, sections, count="matched"):
    """Cells per section that count towards the MERFISH targets (--count)."""
    c = cells if count == "all" else cells[cells.L2 != UNMATCHED]
    n = c.groupby("full_identity").size()
    return n.reindex(sections.index, fill_value=0)


def draw(sections, side_of_unit, counts, targets, seed=SEED):
    """Section draw in the fixed RNG order of the module docstring. Returns a DataFrame indexed like `sections`
    with side, draw rank, cumulative count and drawn (0/1), and a log per (side, segment)."""
    rng = np.random.default_rng(seed)
    s = sections.copy()
    s["side"] = s.unit.map(side_of_unit)
    s["n_count"] = counts.reindex(s.index).fillna(0).astype(int)
    s["draw_rank"] = pd.array([pd.NA] * len(s), dtype="Int64")
    s["cum_count"] = pd.array([pd.NA] * len(s), dtype="Int64")
    s["drawn"] = 0
    log = []
    for side in SIDES:
        for seg in SEGMENTS:
            sub = s[(s.side == side) & (s.segment == seg)]
            animals = sorted(sub.animal.unique())
            perm = list(rng.permutation(np.array(animals, dtype=object))) if animals else []
            order = {a: list(rng.permutation(np.array(sorted(sub[sub.animal == a].index), dtype=object))) for a in perm}
            # round-robin: the 1st section of each animal in perm order, then the 2nd, ...
            seq = [order[a][i] for i in range(max((len(v) for v in order.values()), default=0))
                   for a in perm if i < len(order[a])]
            tgt = int(targets[(side, seg)])
            cum, reached = 0, tgt <= 0          # a zero target draws nothing (the RNG was used all the same)
            for rank, sec in enumerate(seq if tgt > 0 else [], 1):
                cum += int(s.at[sec, "n_count"])
                s.at[sec, "draw_rank"], s.at[sec, "cum_count"], s.at[sec, "drawn"] = rank, cum, 1
                if cum >= tgt:
                    reached = True
                    break
            if not reached:
                raise RuntimeError(f"side {side} {seg}: all {len(seq)} sections give {cum} < target {tgt}")
            log.append({"side": side, "segment": seg, "target": tgt, "drawn_sections": int(s[(s.side == side) &
                        (s.segment == seg)].drawn.sum()), "drawn_count": cum, "overshoot": cum - tgt,
                        "animal_order": [str(a) for a in perm], "n_sections_available": len(seq)})
    return s, log


# ------------------------------------------------------------------------------------------------ MERFISH
def merfish_table(h5ad, genes_file, batches=("0415", "0503")):
    """Per-cell MERFISH table (no selection beyond the two benchmark batches)."""
    import h5py
    import scipy.sparse as sp
    genes = [g.strip() for g in Path(genes_file).read_text().split() if g.strip()]
    with h5py.File(h5ad, "r") as f:
        o = f["obs"]

        def col(c):
            x = o[c]
            if isinstance(x, h5py.Group):
                cats = np.array([v.decode() if isinstance(v, bytes) else v for v in x["categories"][:]], dtype=object)
                return cats[x["codes"][:]]
            v = x[:]
            return np.array([a.decode() if isinstance(a, bytes) else a for a in v], dtype=object)
        idx = o[o.attrs.get("_index", "_index")][:]
        idx = np.array([a.decode() if isinstance(a, bytes) else a for a in idx], dtype=object)
        df = pd.DataFrame({"cell": idx, "section": col("Section ID"), "mouse": col("Mouse ID"),
                           "segment": col("Axial level"), "type": col("MERFISH cell type annotation"),
                           "x": o["center_x"][:], "y": o["center_y"][:]})
        var = f["var"]
        vn = np.array([a.decode() if isinstance(a, bytes) else a for a in var[var.attrs.get("_index", "_index")][:]])
        gi = [int(np.where(vn == g)[0][0]) for g in genes]
        X = f["X"]
        if isinstance(X, h5py.Dataset):
            M = sp.csr_matrix(X[:])
        else:
            M = sp.csr_matrix((X["data"][:], X["indices"][:], X["indptr"][:]), shape=tuple(X.attrs["shape"]))
    df["batch"] = df.section.str.slice(0, 4)
    keep = df.batch.isin(batches).to_numpy()
    sub = M[keep][:, gi]
    out = df[keep].reset_index(drop=True)
    out["shared_counts"] = np.asarray(sub.sum(1)).ravel().astype(int)
    out["shared_genes"] = np.asarray((sub > 0).sum(1)).ravel().astype(int)
    return out


def merfish_targets(mt, mer_map, min_counts=1, count="matched", side_batch=(("A", "0415"), ("B", "0503"))):
    """Target count per (side, segment): MERFISH neurons of the side's batch after the same filters."""
    t = mt.copy()
    miss = sorted(set(t.type) - set(mer_map))
    if miss:
        raise ValueError(f"MERFISH types missing from the map: {miss}")
    t["L2"] = t.type.map(mer_map)
    t["batch"] = t.section.astype(str).str.slice(0, 4)      # from the section ID (a CSV round trip may drop the 0)
    t = t[(t.L2 != NONNEURONAL) & (t.shared_counts >= min_counts)]
    if count == "matched":
        t = t[t.L2 != UNMATCHED]
    out = {}
    for side, b in side_batch:
        for seg in SEGMENTS:
            out[(side, seg)] = int(((t.batch == b) & (t.segment.str.lower() == seg)).sum())
    return out


# ------------------------------------------------------------------------------------------------ guard + main
def is_real(paths):
    """True if any input lies under POOL_DATA_ROOT (always False when it is unset)."""
    return NB is not None and any(NB.resolve() in Path(p).resolve().parents for p in paths)


def gate_real(args):
    """Refuse a run on the real data unless --freeze is given, the map is the protected one with a meta.json
    written with --freeze, and the plan registry lists the sha256 of the analysis plan."""
    errs = []
    if not args.freeze:
        errs.append("--freeze not given")
    if Path(args.map).resolve() != FROZEN_MAP.resolve():
        errs.append(f"map must be {FROZEN_MAP}")
    meta = Path(str(args.map)[:-len(".csv")] + ".meta.json")   # written by pool_map_builder.py next to the map
    try:
        m = json.loads(meta.read_text())
        if not m.get("freeze"):
            errs.append("map meta.json does not say freeze: true")
        if m.get("outputs_sha256", {}).get(Path(args.map).name) != sha256_file(args.map):
            errs.append("map sha256 differs from its meta.json")
    except FileNotFoundError:
        errs.append(f"{meta} missing")
    if not SIGNED_V3.exists() or sha256_file(SIGNED_V3) not in FROZEN_MD.read_text():
        errs.append("the plan registry ($POOL_PLAN_REGISTRY) does not list the sha256 of the plan file ($POOL_PLAN_FILE)")
    if errs:
        raise PermissionError("freeze gate refused: " + "; ".join(errs))


def write_freeze(out_dir, split_df, rec, meta, freeze):
    out_dir = Path(out_dir).resolve()
    if EVIDENCE is not None and (out_dir == EVIDENCE.resolve() or EVIDENCE.resolve() in out_dir.parents) and not freeze:
        raise PermissionError("refusing to write into $POOL_FROZEN_DIR without --freeze")
    out_dir.mkdir(parents=True, exist_ok=True)
    names = ["pool_xenium_split.csv", "pool_xenium_dup_recount.tsv", "pool_xenium_split.meta.json"]
    for n in names:
        if (out_dir / n).exists():
            raise FileExistsError(f"{out_dir / n} exists; never overwritten")
    cols = ["full_identity", "slide", "run", "unit", "side", "animal", "sex", "segment", "n_count", "draw_rank",
            "cum_count", "drawn"]
    split_df[cols].reset_index(drop=True).sort_values(["side", "segment", "draw_rank", "full_identity"], na_position="last") \
        .to_csv(out_dir / names[0], index=False, lineterminator="\n")
    rec.to_csv(out_dir / names[1], sep="\t", index=False, lineterminator="\n")
    meta = dict(meta)
    meta["outputs_sha256"] = {n: sha256_file(out_dir / n) for n in names[:2]}
    (out_dir / names[2]).write_text(json.dumps(meta, indent=1, default=str) + "\n")
    return [out_dir / n for n in names]


def run_freeze(args):
    inputs = [args.map, args.tables, args.sections, args.merfish_table]
    if is_real(inputs):
        gate_real(args)
    mer_map, pool_nt, _ = load_map(args.map)
    classes = sorted({v for v in pool_nt.values() if v not in (UNMATCHED, NONNEURONAL)})
    P = load_pool_cells(args.tables, tuple(args.dup_keep_order.split(",")))
    sections = load_sections(args.sections, tuple(args.merge_runs.split(",")) if args.merge_runs else ())
    cells, rec, dsum = dedup_and_filter(P, pool_nt, tuple(args.dup_keep_order.split(",")), args.min_shared_counts)
    comp = unit_compositions(cells, sections, classes)
    T, chosen, n_tied = choose_split(comp, args.share_lo, args.share_hi)
    units = list(comp.index)
    side_of_unit = dict(zip(units, chosen))
    mt = pd.read_csv(args.merfish_table, dtype={"cell": str, "section": str, "batch": str})
    targets = merfish_targets(mt, mer_map, args.min_shared_counts, args.count)
    counts = section_counts(cells, sections, args.count)
    S, log = draw(sections, side_of_unit, counts, targets, args.seed)
    drawn = S[S.drawn == 1]
    realised = {}
    for side in SIDES:
        secs = set(drawn[drawn.side == side].index)
        c = cells[cells.full_identity.isin(secs)]
        realised[side] = {"sections": len(secs), "cells_after_p3": int(len(c)), "scored_cells": int((c.L2 != UNMATCHED).sum()),
                          "merfish_target_total": int(sum(v for (sd, _), v in targets.items() if sd == side))}
    meta = {"code": {"path": str(Path(__file__).resolve()), "sha256": sha256_file(__file__)},
            "inputs": {k: {"path": str(Path(v).resolve()), "sha256": (sha256_file(v) if Path(v).is_file() else None)}
                       for k, v in {"map": args.map, "sections": args.sections, "merfish_table": args.merfish_table}.items()},
            "tables": {o: sha256_file(Path(args.tables) / f"{o}_cell_shared_counts.csv.gz") for o in OBJECTS},
            "params": {"seed": args.seed, "rng": f"numpy.random.default_rng({args.seed}), order in the module docstring",
                       "count": args.count, "min_shared_counts": args.min_shared_counts, "dup_keep_order": args.dup_keep_order,
                       "merge_runs": args.merge_runs, "share_bounds": [args.share_lo, args.share_hi], "tie_tol": TIE_TOL},
            "dedup": dsum, "units": units, "unit_compositions": comp.to_dict(orient="index"),
            "partitions": T.to_dict(orient="records"), "chosen": {"assignment": chosen, "side_of_unit": side_of_unit,
                                                                   "n_tied_at_min": n_tied},
            "targets": {f"{a}:{b}": v for (a, b), v in targets.items()}, "draw": log, "realised": realised,
            "freeze": bool(args.freeze), "numpy": np.__version__, "pandas": pd.__version__}
    paths = write_freeze(args.out_dir, S, rec, meta, args.freeze)
    for p in paths:
        print(p, sha256_file(p))
    print(json.dumps({"dedup": dsum, "chosen": meta["chosen"], "realised": realised}, indent=1, default=str))
    return 0


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    a1 = sub.add_parser("merfish-table")
    a1.add_argument("--out", required=True)
    a1.add_argument("--h5ad", required=True)          # MERFISH_spinal_cord_resolved_0718.h5ad (docs/datasets.md)
    a1.add_argument("--genes", required=True)         # shared_genes_merfish_pool_xenium.txt
    a2 = sub.add_parser("freeze")
    a2.add_argument("--out-dir", required=True)
    a2.add_argument("--freeze", action="store_true")
    a2.add_argument("--map", required=True)           # label_map_pool_xenium.csv (pool_map_builder.py)
    a2.add_argument("--tables", required=True)        # folder with the {glut,gaba,chol}_cell_shared_counts.csv.gz tables
    a2.add_argument("--sections", required=True)      # pool_xenium_sections.csv (pool_xenium_evidence.py)
    a2.add_argument("--merfish-table", required=True)  # output of the merfish-table subcommand
    a2.add_argument("--seed", type=int, default=SEED)
    a2.add_argument("--count", choices=["matched", "all"], default="matched")
    a2.add_argument("--min-shared-counts", type=int, default=1)
    a2.add_argument("--dup-keep-order", default=",".join(OBJECTS))
    a2.add_argument("--merge-runs", default="R2+R3")
    a2.add_argument("--share-lo", type=float, default=0.40)
    a2.add_argument("--share-hi", type=float, default=0.60)
    a = ap.parse_args(argv)
    if a.cmd == "merfish-table":
        out = Path(a.out)
        if out.exists():
            raise FileExistsError(out)
        t = merfish_table(a.h5ad, a.genes)
        t.to_csv(out, index=False, compression={"method": "gzip", "mtime": 0}, lineterminator="\n")
        print(out, sha256_file(out), len(t))
        return 0
    return run_freeze(a)


if __name__ == "__main__":
    sys.exit(main())
