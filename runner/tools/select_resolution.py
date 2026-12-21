#!/usr/bin/env python
"""Choose the clustering resolution of a reference-free method (BANKSY, SpaGCN) without using true labels.

Rule: for one query x condition, take the selection runs of seeds 2024, 1, 2; at each grid resolution r, compute the
ARI between the seeds' partitions for the 3 seed pairs and their mean; r* = the LOWEST r whose mean pairwise ARI is
within `tol` (0.02) of the maximal mean pairwise ARI over the grid. Selection runs: variant kgrid* (both methods), or
BANKSY fixedK*: in the spatial ablation, when K is re-chosen by this rule for the no-spatial (N) and permuted (P)
conditions, the selection reads the grid columns that the fixedK+spatial_<m> runs already hold (versions.json
fixed_k.grid_native_columns). Where each output row comes from: the selection seeds' rows are the grid_res<r*>
column of their selection run (BANKSY; SpaGCN outside the kidney); the other seeds run once at r* (kstab*,
--param resolution=<r*>); SpaGCN kidney (short trials): kstab at r* for every seed, 2024, 1, 2 included; BANKSY
fixedK* conditions: every seed's grid_res<r*> column of its own fixedK run (no kstab). On kidney_* settings only the
real condition is selected (the kidney "K re-chosen" arm was not run, for its compute cost); the other
conditions are skipped unless named with --condition.
K = 1 exclusion (default on): grid values at which ANY selection seed has K = 1 are excluded before the rule is
applied, because two one-cluster partitions have ARI 1.0 by convention. --keep-k1 switches it off (diagnostics
only, not the selection rule). r* at the grid floor (0.2) is kept and flagged.
Flags: r* at the grid minimum, K = 1 at r* (possible only with --keep-k1), the number of grid values excluded,
within tol and at the maximum, one WARNING line per flagged group on stderr, and the selector's own sha256 (it is
not part of any run snapshot).

What it reads, per run dir <root>/<setting>/<method>/<condition>/seed_<s>/ (nothing else):
  - native.csv: cell_id and the grid_res<r> columns written by adapters/banksy.R and adapters/spagcn.py
    (BANKSY: the pred_lambda Leiden columns; SpaGCN: the selection labels, refined for full trials, unrefined
    for the kidney short trials). The partitions are compared with each other only;
  - runtime.json "status" (the run must be ok) and versions.json "kgrid" or "fixed_k" (the role, grid and per-point
    cluster counts of the run), to refuse unfinished or foreign runs.
Only these three files of each run dir are opened (a fixed whitelist, READ_FILES); nothing on the evaluation side
is opened or named, and the runner's code scan (run.py scan_truth_access + dataset_literals) passes on this file.

Outputs (--out DIR): rstar.tsv (one row per method x setting x condition: r*, the flags, the row sources, the
fixedK target K, the selector sha256), ari_table.tsv (one row per resolution x seed pair), ari_summary.tsv (one row
per resolution: K per seed, the mean ARI, excluded / within tol / selected); optionally --emit-joblist: a runner
job list of the kstab runs at r* (kgrid* conditions only; for SpaGCN short-trial groups the selection seeds are
added to --final-seeds).

Usage:
  python runner/tools/select_resolution.py --root derived/reruns --method BANKSY \
      --setting merfish_F4C_k17 [--setting ...] [--condition kgrid ...] [--seeds 2024,1,2] [--tol 0.02] --out DIR \
      [--keep-k1] [--emit-joblist DIR/kstab_jobs.tsv --final-seeds 3,4,10,11,12,13,14 --threads 4]
"""
import argparse
import csv
import datetime
import hashlib
import itertools
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

GRID_PREFIX = "grid_res"
FINAL_VARIANT = {"kgrid": "kstab", "kgrid_expression_graph": "kstab_expression_graph"}
SELECTION_PREFIXES = ("kgrid", "fixedK")     # run-dir names the selector discovers by default
SELECTOR_SHA256 = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()


def fmt_res(r):
    """Column label of a resolution: 0.2 -> '0.2', 1.0 -> '1' (the same rule as banksy.R and spagcn.py)."""
    return f"{float(r):.4f}".rstrip("0").rstrip(".")


def ari(a, b):
    """Adjusted Rand index of two partitions (labels compared as strings), as sklearn.metrics.adjusted_rand_score
    1.3: pair confusion matrix, exact Python-int arithmetic, 1.0 when both partitions agree on every pair."""
    a = pd.factorize(pd.Series(a, dtype=str))[0].astype(np.int64)
    b = pd.factorize(pd.Series(b, dtype=str))[0].astype(np.int64)
    n = int(len(a))
    if n != len(b):
        raise ValueError("partitions of different length")
    kb = int(b.max()) + 1
    _, cell = np.unique(a * kb + b, return_counts=True)        # the non-zero contingency cells (sparse)
    sum_sq = int((cell.astype(np.int64) ** 2).sum())           # every sum <= n^2 (< 2.3e10 for 150k cells): int64
    c11 = sum_sq - n
    c01 = int((np.bincount(b).astype(np.int64) ** 2).sum()) - sum_sq
    c10 = int((np.bincount(a).astype(np.int64) ** 2).sum()) - sum_sq
    c00 = n * n - c01 - c10 - sum_sq                          # Python ints from here on (the products exceed int64)
    tn, fp, fn, tp = c00, c01, c10, c11
    if fn == 0 and fp == 0:
        return 1.0
    return 2.0 * (tp * tn - fn * fp) / ((tp + fn) * (fn + tn) + (tp + fp) * (fp + tn))


READ_FILES = ("runtime.json", "versions.json", "native.csv")    # the only files the selector opens


def read_run(run_dir: Path):
    """(grid DataFrame, {res: column}, native sha256, record): record = {source, grid, trial, k_target_by_col}."""
    rt = run_dir / READ_FILES[0]
    if not rt.is_file():
        raise SystemExit(f"{run_dir}: no runtime.json (not finished)")
    status = json.loads(rt.read_text()).get("status")
    if status != "ok":
        raise SystemExit(f"{run_dir}: status {status!r}, not ok")
    v = json.loads((run_dir / READ_FILES[1]).read_text()) or {}
    kg, fk = v.get("kgrid"), v.get("fixed_k")
    if kg and "selection run" in str(kg.get("role", "")):
        rec = {"source": "kgrid", "grid": [float(x) for x in kg.get("grid", [])], "trial": kg.get("trial"),
               "k_target_by_col": {}}
        if isinstance(kg.get("n_clusters"), dict):                     # BANKSY: K of each grid column
            rec["k_target_by_col"] = {c: int(k) for c, k in kg["n_clusters"].items()}
        for pt in kg.get("points") or []:                              # SpaGCN: K of the unrefined partition
            rec["k_target_by_col"][pt["column"]] = int(pt["n_clusters_unrefined"])
    elif fk and fk.get("grid_native_columns"):                         # BANKSY fixedK: grid columns in native.csv
        cols = fk["grid_native_columns"]
        cols = [cols] if isinstance(cols, str) else list(cols)
        rec = {"source": "fixedK", "grid": [float(c[len(GRID_PREFIX):]) for c in cols], "trial": None,
               "k_target_by_col": {}}
    else:
        raise SystemExit(f"{run_dir}: versions.json has no kgrid selection-run record and no fixed_k grid record "
                         "(not a kgrid* / BANKSY fixedK* run)")
    nat = run_dir / READ_FILES[2]
    with open(nat, newline="") as fh:
        header = next(csv.reader(fh))
    gcols = [c for c in header if c.startswith(GRID_PREFIX)]
    if len(gcols) < 2:
        raise SystemExit(f"{run_dir}: native.csv has < 2 {GRID_PREFIX}* columns")
    df = pd.read_csv(nat, usecols=["cell_id"] + gcols, dtype=str, keep_default_na=False)
    if (df[gcols] == "").any().any():
        raise SystemExit(f"{run_dir}: empty labels in the grid columns")
    res = {float(c[len(GRID_PREFIX):]): c for c in gcols}
    if sorted(fmt_res(r) for r in rec["grid"]) != sorted(fmt_res(r) for r in res):
        raise SystemExit(f"{run_dir}: native.csv grid columns {sorted(res)} != the versions.json grid {rec['grid']}")
    sha = hashlib.sha256(nat.read_bytes()).hexdigest()
    return df, res, sha, rec


def cond_label(cond):
    """run-dir name -> (base variant, condition): kgrid -> real, kgrid+spatial_none -> none,
    kgrid_expression_graph -> expression, fixedK+spatial_permuted -> permuted."""
    base, _, mode = cond.partition("+spatial_")
    if mode:
        return base, mode
    return base, ("expression" if base.endswith("expression_graph") else "real")


def row_sources(method, source, trial, base, cond, seeds):
    if source == "fixedK":
        return (f"every seed: native.csv grid_res<r*> of that seed's {cond} run (Q2; no kstab); the selection uses "
                f"seeds {','.join(map(str, seeds))}")
    if trial == "short":
        return "every seed incl. the selection seeds: kstab at r* (the grid holds 20-epoch search_res trials)"
    return (f"selection seeds {','.join(map(str, seeds))}: native.csv grid_res<r*> of these {cond} runs (Q1); "
            f"other seeds: {FINAL_VARIANT.get(base, '?')} --param resolution=<r*>")


def select_group(method, setting, cond, runs, seeds, tol, exclude_k1=True):
    """runs: {seed: run_dir}. Returns (rstar_row, ari_rows, summary_rows, warnings)."""
    data = {s: read_run(runs[s]) for s in seeds}
    ids0 = data[seeds[0]][0]["cell_id"].tolist()
    for s in seeds[1:]:
        if data[s][0]["cell_id"].tolist() != ids0:
            raise SystemExit(f"{method}/{setting}/{cond}: seed {s} has other cells or another order than seed {seeds[0]}")
    grids = [sorted(data[s][1]) for s in seeds]
    if any(g != grids[0] for g in grids):
        raise SystemExit(f"{method}/{setting}/{cond}: the seeds have different grids {grids}")
    srcs = {data[s][3]["source"] for s in seeds}
    trials = {data[s][3]["trial"] for s in seeds}
    if len(srcs) != 1 or len(trials) != 1:
        raise SystemExit(f"{method}/{setting}/{cond}: the seeds mix run kinds {srcs} / trials {trials}")
    source, trial = srcs.pop(), trials.pop()
    grid = grids[0]
    pairs = list(itertools.combinations(seeds, 2))
    # per grid value: ARI of every seed pair, K per seed, mean ARI; then the K = 1 exclusion and the tol rule
    ari_rows, summ = [], []
    for r in grid:
        labs = {s: data[s][0][data[s][1][r]].to_numpy() for s in seeds}
        vals = []
        for sa, sb in pairs:
            v = ari(labs[sa], labs[sb])
            vals.append(v)
            ari_rows.append({"method": method, "setting": setting, "condition": cond, "res": fmt_res(r),
                             "seed_a": sa, "seed_b": sb, "ari": f"{v:.6f}"})
        ks = {s: int(len(set(labs[s]))) for s in seeds}
        summ.append({"method": method, "setting": setting, "condition": cond, "res": r,
                     **{f"k_seed{s}": ks[s] for s in seeds},
                     "mean_ari": float(np.mean(vals)), "excluded_k1": bool(exclude_k1 and min(ks.values()) == 1)})
    cand = [x for x in summ if not x["excluded_k1"]]
    if not cand:
        raise SystemExit(f"{method}/{setting}/{cond}: the K = 1 exclusion leaves no grid value")
    mx = max(x["mean_ari"] for x in cand)
    thr = mx - tol - 1e-12          # 1e-12: float round-off only
    r_star = min(x["res"] for x in cand if x["mean_ari"] >= thr)
    r_max = min(x["res"] for x in cand if x["mean_ari"] == mx)
    n_within = sum(1 for x in cand if x["mean_ari"] >= thr)
    n_atmax = sum(1 for x in cand if x["mean_ari"] == mx)
    for x in summ:
        x["within_tol"] = (not x["excluded_k1"]) and x["mean_ari"] >= thr
        x["selected"] = x["res"] == r_star
    at = next(x for x in summ if x["selected"])
    k_at = {s: at[f"k_seed{s}"] for s in seeds}
    is_min = r_star == min(grid)
    k1 = min(k_at.values()) == 1
    base, label = cond_label(cond)
    col = f"{GRID_PREFIX}{fmt_res(r_star)}"
    if label == "real" and source == "kgrid" and trial != "short":
        tk = ";".join(f"{s}:{data[s][3]['k_target_by_col'].get(col, 'n/a')}" for s in seeds)
        tk_src = ("BANKSY: versions.json kgrid.n_clusters[grid_res<r*>]" if method == "BANKSY" else
                  "SpaGCN: versions.json kgrid.points[r*].n_clusters_unrefined") + \
                 "; other seeds: their kstab run's n_clusters_found (BANKSY) / n_clusters_pred (SpaGCN)"
    elif label == "real" and trial == "short":
        tk, tk_src = "n/a", "SpaGCN kidney: n_clusters_pred of each seed's kstab run at r*"
    else:
        tk, tk_src = "n/a", "not a real-condition selection"
    for x in summ:
        x["res"] = fmt_res(x["res"])
        x["mean_ari"] = f"{x['mean_ari']:.6f}"
    warnings = []
    if is_min:
        warnings.append(f"r* = {fmt_res(r_star)} is the grid minimum")
    if k1:
        warnings.append("K = 1 at r* for seed(s) " + ",".join(str(s) for s in seeds if k_at[s] == 1))
    n_exc = sum(1 for x in summ if x["excluded_k1"])
    if n_exc:
        warnings.append(f"{n_exc} grid value(s) excluded because a selection seed has K = 1 there")
    row = {"method": method, "setting": setting, "condition": cond, "condition_label": label, "source": source,
           "trial": trial or "", "selection_seeds": ",".join(map(str, seeds)),
           "n_cells": len(ids0), "grid": ",".join(fmt_res(r) for r in grid), "tol": tol,
           "exclude_k1": bool(exclude_k1), "n_res_excluded_k1": n_exc,
           "max_mean_ari": f"{mx:.6f}", "res_at_max": fmt_res(r_max), "r_star": fmt_res(r_star),
           "mean_ari_at_r_star": at["mean_ari"],
           "k_at_r_star": ";".join(f"{s}:{k_at[s]}" for s in seeds),
           "r_star_is_grid_min": is_min, "min_k_at_r_star": min(k_at.values()), "k1_at_r_star": k1,
           "n_res_within_tol": n_within, "n_res_at_max": n_atmax,
           "row_sources": row_sources(method, source, trial, base, cond, seeds),
           "fixedk_target_k": tk, "fixedk_target_k_source": tk_src,
           "native_sha256": ";".join(f"{s}:{data[s][2][:16]}" for s in seeds),
           "runs": ";".join(str(runs[s]) for s in seeds),
           "rule": (f"lowest resolution with mean pairwise ARI >= max - {tol} (seeds {','.join(map(str, seeds))})"
                    + ("; grid values where any selection seed has K = 1 excluded (Yunfei Q3 (a), 2026-10-01)"
                       if exclude_k1 else "; K = 1 grid values NOT excluded (--keep-k1: not the decided rule)")),
           "selector_sha256": SELECTOR_SHA256}
    return row, ari_rows, summ, warnings


def write_tsv(path, rows):
    if not rows:
        return
    cols = list(rows[0].keys())
    for r in rows[1:]:
        cols += [c for c in r if c not in cols]
    pd.DataFrame(rows, columns=cols).to_csv(path, sep="\t", index=False)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--root", required=True, help="reruns root (e.g. derived/reruns, or <out-root>/_smoke)")
    ap.add_argument("--method", required=True)
    ap.add_argument("--setting", action="append", required=True)
    ap.add_argument("--condition", action="append", default=None,
                    help="run-dir name under <method>/ (default: every kgrid* dir, and for BANKSY every fixedK+spatial_* "
                         "dir, that has all selection seeds; a named fixedK* dir without grid columns is refused)")
    ap.add_argument("--seeds", default="2024,1,2")
    ap.add_argument("--tol", type=float, default=0.02)
    ap.add_argument("--out", required=True)
    ap.add_argument("--keep-k1", action="store_true",
                    help="do NOT exclude grid values at which a selection seed has K = 1 (diagnostics only; the decided "
                         "rule, Yunfei Q3 (a), excludes them)")
    ap.add_argument("--emit-joblist", default=None, help="write a runner job list of the final (kstab*) runs at r*")
    ap.add_argument("--final-seeds", default="3,4,10,11,12,13,14",
                    help="seeds of the emitted job list (default: the R1-M1 seeds other than the selection seeds)")
    ap.add_argument("--threads", type=int, default=None, help="threads column of the emitted job list")
    ap.add_argument("--smoke", action="store_true", help="smoke column = 1 in the emitted job list")
    a = ap.parse_args(argv)
    root = Path(a.root)
    seeds = [int(s) for s in a.seeds.split(",")]
    if len(seeds) < 2:
        raise SystemExit("need >= 2 selection seeds")
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    rstar, aris, summs = [], [], []
    for setting in a.setting:
        mdir = root / setting / a.method
        if not mdir.is_dir():
            raise SystemExit(f"{mdir}: not found")
        if a.condition:
            conds = a.condition
        else:   # default discovery: kgrid* for both methods; fixedK+spatial_* only for BANKSY
            found = sorted(d.name for d in mdir.iterdir() if d.is_dir() and d.name.startswith(SELECTION_PREFIXES))
            conds = [c for c in found if c.startswith("kgrid")
                     or (a.method == "BANKSY" and c.startswith("fixedK+spatial_"))]
            for c in found:
                if c not in conds:
                    print(f"skip {setting}/{a.method}/{c}: not a selection input by default (default: kgrid*, and "
                          "fixedK+spatial_* for BANKSY); name it with --condition to use it", file=sys.stderr)
        if setting.startswith("kidney_"):          # kidney: only the real condition (no "K re-chosen" N/P/E arm)
            dropped = [c for c in conds if cond_label(c)[1] != "real"]
            if dropped and not a.condition:
                print(f"skip {setting}/{a.method}/{','.join(dropped)}: kidney K re-chosen arm dropped (A2 follow-up)",
                      file=sys.stderr)
                conds = [c for c in conds if c not in dropped]
            elif dropped:
                print(f"WARNING: {a.method} {setting}: {','.join(dropped)} requested explicitly, although the kidney "
                      "K re-chosen arm is dropped (A2 follow-up)", file=sys.stderr)
        for cond in conds:
            runs = {s: mdir / cond / f"seed_{s}" for s in seeds}
            missing = [s for s, d in runs.items() if not d.is_dir()]
            if missing:
                if a.condition:
                    raise SystemExit(f"{mdir / cond}: no run dir for seed(s) {missing}")
                print(f"skip {setting}/{a.method}/{cond}: no run dir for seed(s) {missing}", file=sys.stderr)
                continue
            row, ar, sm, warn = select_group(a.method, setting, cond, runs, seeds, a.tol, not a.keep_k1)
            rstar.append(row); aris += ar; summs += sm
            print(f"{a.method} {setting} {cond}: r* = {row['r_star']} (mean ARI {row['mean_ari_at_r_star']}; "
                  f"max {row['max_mean_ari']} at {row['res_at_max']}; K {row['k_at_r_star']}; "
                  f"{row['n_res_within_tol']} within tol, {row['n_res_at_max']} at the max)")
            for w in warn:
                print(f"WARNING: {a.method} {setting} {cond}: {w}", file=sys.stderr)
    stamp = datetime.datetime.now().astimezone().strftime("%Y-%m-%d %H:%M:%S %Z")
    for r in rstar:
        r["selected_at"] = stamp
    write_tsv(out / "rstar.tsv", rstar)
    write_tsv(out / "ari_table.tsv", aris)
    write_tsv(out / "ari_summary.tsv", summs)
    if a.emit_joblist:
        rows = []
        for r in rstar:
            cond = r["condition"]
            base, _, mode = cond.partition("+spatial_")
            if r["source"] == "fixedK":
                print(f"job list: no kstab rows for {r['setting']} {cond}: {r['row_sources']}")
                continue
            if base not in FINAL_VARIANT:
                raise SystemExit(f"no final variant for condition {cond}")
            params = f"resolution={r['r_star']}" + (f";spatial_mode={mode}" if mode else "")
            fseeds = [int(x) for x in a.final_seeds.split(",") if x.strip()]
            if r["trial"] == "short":                  # SpaGCN kidney: kstab for the selection seeds too
                fseeds = seeds + [x for x in fseeds if x not in seeds]
            for s in fseeds:
                rows.append({"method": r["method"], "setting": r["setting"], "seed": s, "variant": FINAL_VARIANT[base],
                             "smoke": int(a.smoke), "threads": a.threads if a.threads else "", "params": params})
        pd.DataFrame(rows, columns=["method", "setting", "seed", "variant", "smoke", "threads", "params"]).to_csv(
            a.emit_joblist, sep="\t", index=False)
        print(f"job list: {a.emit_joblist} ({len(rows)} rows)")
    print(f"wrote {out / 'rstar.tsv'} ({len(rstar)} groups)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
