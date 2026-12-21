#!/usr/bin/env python
"""SpaGCN adapter (SpaGCN 1.2.7, runs on the CPU). Reference-free: SpaGCN clusters the query section, and
pred.csv holds cluster IDs "cluster_<k>". Matching clusters to cell types happens later, in the evaluation.

The method code follows the original benchmark scripts in SpaGCN/: SpaGCN_Mouse.py L58-L173 (MERFISH, one
section at a time), kidney_SpaGCN.py L49-L112, regeneration_SpaGCN.py and SpaGCN_develop.py (development), and
the lymph node script of the published runs. All of them make the same calls:

    adj = spg.calculate_adj_matrix(x=x_pixel, y=y_pixel, histology=False)
    ad.var_names_make_unique(); spg.prefilter_genes(ad, min_cells=1); spg.prefilter_specialgenes(ad)
    sc.pp.normalize_total(ad, target_sum=1e4); sc.pp.log1p(ad)
    l = spg.search_l(0.5, adj, start=0.01, end=1000, tol=0.01, max_run=100)
    res = spg.search_res(ad, adj, l, n_clusters, start=0.7, step=0.1, tol=5e-3, lr=0.05, max_epochs=20,
                         r_seed=seed, t_seed=seed, n_seed=seed)
    clf = spg.SpaGCN(); clf.set_l(l)
    clf.train(ad, adj, init_spa=True, init="louvain", res=res, tol=5e-3, lr=0.05, max_epochs=200)
    y_pred, prob = clf.predict()
    refined_pred = spg.refine(sample_id, pred, dis=adj_2d, shape="square")     # the published label

Changes (details in docs/methods/SpaGCN.md): X holds raw counts (the lymph node, development and regeneration
scripts normalised an X that was already log-normalised); seed = --seed. The original scripts searched the
resolution towards the true number of query cell types. Here the cluster rule belongs to the variant: the
truth-free default uses a fixed Louvain resolution, and the variants that need a cluster number (`oracle`,
`fixedK*`) get it from the job.
Spatial conditions (used to test whether coordinates help): none = identity adjacency and no refinement;
permuted = coordinates permuted by the runner; variant expression_graph = the same kernel on distances in a
30-PC expression embedding, with l chosen by search_l.

pred.csv = refined_pred as "cluster_<k>"; probs.csv = SpaGCN's soft assignment q (before refinement), columns
"cluster_<k>"; native.csv = pred (unrefined), refined_pred, q_max.

Resolution grid (cluster_rule "grid", variants kgrid and kgrid_expression_graph), used to choose a resolution
without the truth. One process computes adj, l and the normalised data once, then for every value of
resolution_grid runs seed_all(seed) -> clf.train -> predict [-> refine], so each grid point equals a separate
run of the same seed at that Louvain-initialisation resolution. grid_trial "full" = the train_kwargs run plus
refinement, as in a normal run; "short" = the trial recipe inside spg.search_res (search_res_kwargs: 20 epochs,
no refinement), used for the kidney to save time. native.csv adds grid_res<r> (the labels the selection reads,
see runner/tools/select_resolution.py) and gridraw_res<r> (unrefined, when refined). Variants kstab and
kstab_expression_graph = cluster_rule resolution with the selected resolution r* passed by the job
(--param resolution=<r*>).
Variants oracle_pm2_{m2,m1,0,p1,p2} run the oracle search_res towards the true K + k_offset (-2..+2), a
"true K +- 2" row that uses prior knowledge of K (non-kidney settings only).
"""
import hashlib
import importlib.util
import os
import pathlib
import random
import sys
import time

_here = pathlib.Path(__file__).resolve().parent
sys.path[:] = [q for q in sys.path if pathlib.Path(q or ".").resolve() != _here]
_s = importlib.util.spec_from_file_location("yf_py_helpers", _here / "_lib" / "yf_py_helpers.py")
H = importlib.util.module_from_spec(_s)
_s.loader.exec_module(H)
rio = H.load_rio()

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import scipy.sparse as sp  # noqa: E402


def seed_all(seed):
    """Seed random, numpy and torch, as the original scripts do (SpaGCN_Mouse.py L106-L108)."""
    import torch
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def expression_coords(X, n_hvg, n_pcs):
    """Expression embedding for the expression_graph variant, identical to adapters/graphst.py
    expression_graph_coords (lognorm 1e4, log1p, top-variance genes, z-score clip +-10, exact PCA: svd_solver='full',
    float64, one BLAS thread). Exact PCA makes the embedding of a query the same for every seed."""
    from sklearn.decomposition import PCA
    from threadpoolctl import threadpool_limits
    X = sp.csr_matrix(X, dtype=np.float32)
    tot = np.asarray(X.sum(1)).ravel()
    scale = np.divide(1e4, tot, out=np.zeros_like(tot, dtype=np.float64), where=tot > 0).astype(np.float32)
    X = (sp.diags(scale) @ X).tocsr()
    X.data = np.log1p(X.data)
    if X.shape[1] > n_hvg:
        mu = np.asarray(X.mean(0)).ravel()
        var = np.asarray(X.multiply(X).mean(0)).ravel() - mu ** 2
        X = X[:, np.sort(np.argsort(-var)[:n_hvg])]
    X = X.toarray()
    sd = X.std(0)
    X = (X - X.mean(0)) / np.where(sd > 0, sd, 1)
    np.clip(X, -10, 10, out=X)
    ncomp = int(min(n_pcs, X.shape[1] - 1, X.shape[0] - 1))
    with threadpool_limits(limits=1):
        Z = PCA(ncomp, svd_solver="full").fit_transform(X.astype(np.float64))
    return Z.astype(np.float32), ncomp


def fmt_res(r):
    """Grid column label: 0.2 -> '0.2', 1.0 -> '1' (the same rule as banksy.R and runner/tools/select_resolution.py)."""
    return f"{float(r):.4f}".rstrip("0").rstrip(".")


def run_grid(args, p, info, applied, adata, adj, l, ids, mode, graph, sp_rec, expr_rec, n, n_genes, seed, tr,
             grid, trial, t0, t_load):
    """Resolution grid: adj, l and the normalised data are reused; every point re-seeds (seed_all) right before
    clf.train, as a separate run seeds last before train (the resolution rule has no search_res). clf.train does
    not modify adata, so each point equals a separate run of the same seed at that resolution (checked on test
    inputs and at full size).
    trial full: clf.train(res=r, **train_kwargs) -> predict -> refine (as a normal run; no refinement with
    spatial_mode none);
    trial short: the trial inside SpaGCN's util.py search_res (re-seed, SpaGCN(), set_l,
    train(init_spa=True, init="louvain", res, tol, lr, max_epochs) -> predict; no refinement)."""
    import gc
    import torch
    import SpaGCN as spg
    sr = dict(p["search_res_kwargs"])
    do_refine = bool(p.get("grid_refine")) and trial == "full" and mode != "none" and bool(p["refine"])
    pred_res = float(p["pred_resolution"]) if p.get("pred_resolution") is not None else grid[0]
    if not any(abs(pred_res - r) < 1e-9 for r in grid):
        raise SystemExit(f"pred_resolution {pred_res} is not a grid value")
    cols, raw_cols, points = {}, {}, []
    keep = None
    for r in grid:
        tp = time.time()
        seed_all(seed)                    # the state a separate run has right before clf.train
        clf = spg.SpaGCN()
        clf.set_l(l)
        if trial == "short":
            clf.train(adata, adj, init_spa=True, init="louvain", res=r, tol=sr["tol"], lr=sr["lr"],
                      max_epochs=sr["max_epochs"])
        else:
            clf.train(adata, adj, res=r, **tr)
        y_pred, prob = clf.predict()
        del clf
        tt = time.time()
        lab0 = [f"cluster_{int(k)}" for k in y_pred]
        lab = spg.refine(sample_id=ids, pred=lab0, dis=adj, shape=p["refine_shape"]) if do_refine else list(lab0)
        tr_ = time.time()
        key = fmt_res(r)
        cols[f"grid_res{key}"] = [str(x) for x in lab]
        if do_refine:
            raw_cols[f"gridraw_res{key}"] = lab0
        points.append({"res": r, "column": f"grid_res{key}", "n_clusters": int(len(set(lab))),
                       "n_clusters_unrefined": int(len(set(lab0))),
                       "n_changed_by_refine": int(sum(a != b for a, b in zip(lab0, lab))),
                       "train_s": round(tt - tp, 1), "refine_s": round(tr_ - tt, 1)})
        rio.log(f"grid point res {r}: {points[-1]['n_clusters']} clusters ({points[-1]['n_clusters_unrefined']} "
                f"unrefined); train {tt - tp:.1f} s, refine {tr_ - tt:.1f} s")
        if abs(r - pred_res) < 1e-9:
            keep = (lab0, lab, prob)
        else:
            del prob
        gc.collect()
    t_fit = time.time()
    pred0, refined, prob = keep
    import numba
    from threadpoolctl import threadpool_info
    thread_rec = {"args_threads": int(args.threads), "torch": torch.get_num_threads(), "numba": numba.get_num_threads(),
                  "blas": [{k: d.get(k) for k in ("internal_api", "num_threads")} for d in threadpool_info()]}
    probs = pd.DataFrame(prob, index=ids, columns=[f"cluster_{k}" for k in range(prob.shape[1])])
    native = pd.DataFrame({"pred": pred0, "refined_pred": refined, "q_max": prob.max(axis=1)}, index=ids)
    for c, v in cols.items():
        native[c] = v
    for c, v in raw_cols.items():
        native[c] = v
    pred = pd.DataFrame({"cell_id": ids, "pred_label": [str(x) for x in refined]})
    refine_rec = (f"spg.refine(shape={p['refine_shape']!r}) at every grid point on the "
                  f"{'expression' if graph == 'expression' else 'spatial'} distances" if do_refine else
                  ("skipped (R1-M1 N: no spatial refinement)" if mode == "none" else
                   "skipped (grid_trial short: the search_res trial does not refine)" if trial == "short" else
                   "skipped (grid_refine: false; pre-specified option, refine only in the kstab run at r*)"))
    versions = rio.package_versions("SpaGCN", "scanpy", "anndata", "torch", "scikit-learn", "louvain", "numba")
    versions.update(H.provenance(__file__, {
        "setting_id": info["setting_id"], "setting_overrides_applied": applied, "resolved_params": p, "seed": seed,
        "spatial": sp_rec, "expression_graph": expr_rec, "n_cells": n, "n_genes_after_prefilter": n_genes,
        "l": l, "res": pred_res, "refine": refine_rec,
        "cluster_rule": (f"A2 grid of {len(grid)} Louvain-initialisation resolutions ({trial} trials); "
                         "selection run, not a benchmark row"),
        "k": {"rule": "grid", "source": p.get("k_source"), "target": None, "reached": None},
        "kgrid": {"role": ("selection run: pred.csv = the pred_resolution point (default the first grid value), NOT a "
                           "benchmark row; r* comes from runner/tools/select_resolution.py over the selection seeds"),
                  "grid": grid, "trial": trial, "pred_resolution": pred_res,
                  "selection_label": ("refined" if do_refine else "unrefined"),
                  "trial_kwargs": ({"init_spa": True, "init": "louvain", "tol": sr["tol"], "lr": sr["lr"],
                                    "max_epochs": sr["max_epochs"]} if trial == "short" else tr),
                  "resolution_meaning": "SpaGCN's Louvain initialisation resolution (models.py fit; no Leiden step)",
                  "reseed": "seed_all(seed) before every clf.train; adj, l and the normalised data reused",
                  "points": points},
        "threads": thread_rec,
        "n_clusters_pred": int(len(set(pred0))), "n_clusters_refined": int(len(set(refined))),
        "n_changed_by_refine": int(sum(a != b for a, b in zip(pred0, refined))),
        "timings_s": {"load_adj": round(t_load - t0, 1), "train": round(t_fit - t_load, 1),
                      "per_point": [{"res": q["res"], "train": q["train_s"], "refine": q["refine_s"]} for q in points]}}))
    rio.write_outputs(args.out, pred, probs_df=probs, native_df=native, versions=versions,
                      query_cells=ids, ref_types=None)


def main():
    t0 = time.time()
    args = rio.parse_args()
    info = H.input_info(args.input)
    p, applied = H.resolve_setting_params(args.params, info["setting_id"], rio.log)
    mode = str(p.get("spatial_mode") or "real").lower()
    graph = str(p.get("graph") or "spatial").lower()
    if mode not in ("real", "none", "permuted") or graph not in ("spatial", "expression"):
        raise ValueError(f"spatial_mode {mode!r} / graph {graph!r} not supported")
    if graph == "expression" and mode != "real":
        raise ValueError("graph=expression is condition E: spatial_mode must be real")
    if mode == "permuted" and not os.environ.get("RUNNER_COORD_PERM"):
        raise RuntimeError("spatial_mode=permuted but RUNNER_COORD_PERM is not set (run through run.py)")
    # SpaGCN's partition changes with the CPU thread count (probably through pynndescent in the Louvain
    # initialisation, which depends on the numba thread count above 4,096 cells), so the thread count is pinned
    if int(args.threads) != int(p["required_threads"]):
        raise SystemExit(f"SpaGCN results depend on the thread count; run with --threads {p['required_threads']} "
                         f"(got --threads {args.threads})")
    # the cluster rule is a property of the variant: a truth-free run never takes a K
    rule = str(p["cluster_rule"])
    k_target = p.get("n_clusters")
    if rule not in ("resolution", "search_res", "grid"):
        raise ValueError(f"cluster_rule must be resolution|search_res|grid, not {rule!r}")
    if rule == "grid":                    # resolution-selection run (variants kgrid, kgrid_expression_graph): truth-free
        if k_target not in (None, ""):
            raise SystemExit("cluster_rule grid is truth-free: it takes no n_clusters")
        grid = [float(r) for r in (p.get("resolution_grid") or [])]
        trial = str(p.get("grid_trial") or "")
        if len(grid) < 2 or len(set(round(r, 6) for r in grid)) != len(grid) or min(grid) <= 0:
            raise SystemExit(f"cluster_rule grid needs a resolution_grid of >= 2 distinct positive values (got {grid})")
        if trial not in ("full", "short"):
            raise SystemExit(f"grid_trial must be full|short (got {trial!r})")
        if trial == "short" and p.get("grid_refine"):
            raise SystemExit("grid_trial short is the search_res trial recipe, which does not refine: grid_refine must be false")
    if rule == "resolution" and p.get("resolution") is None:
        raise SystemExit("variant kstab needs the selected resolution from the job: --param resolution=<r*> "
                         "(runner/tools/select_resolution.py over the selection seeds)")
    if rule == "resolution" and k_target not in (None, ""):
        raise SystemExit("n_clusters is only accepted by a search_res variant (oracle, fixedK, fixedK_expression_graph); "
                         "the truth-free variants (default, expression_graph) take no K")
    if rule == "search_res" and k_target in (None, ""):
        raise SystemExit("this variant needs the cluster number from the job: --param n_clusters=<K> "
                         f"({p.get('k_source')})")
    if graph == "expression" and not p.get("expression_variant"):
        raise SystemExit("graph=expression only through the expression_graph / fixedK_expression_graph variants")
    pm2 = None
    if p.get("k_offset") is not None:     # variants oracle_pm2_* only: the job passes the true K, k_offset shifts it
        if rule != "search_res":
            raise SystemExit("k_offset is only used by the oracle_pm2_* variants (cluster_rule search_res)")
        pm2 = {"k_true": int(k_target), "k_offset": int(p["k_offset"]),
               "role": "prior-knowledge row (true K +- 2): report all five variants (mean and range), never the best"}
        k_target = pm2["k_true"] + pm2["k_offset"]
        if k_target < 2:
            raise SystemExit(f"oracle_pm2: true K {pm2['k_true']} {pm2['k_offset']:+d} = {k_target} < 2")
    import torch
    torch.set_num_threads(max(1, int(args.threads)))
    import anndata as ad
    import scanpy as sc
    import SpaGCN as spg

    _, query, _ = rio.load_inputs(args.input, query_only=True)       # io.py permutes coordinates (permuted)
    ids = [str(x) for x in query.obs_names]
    sp_rec = {"spatial_mode": mode, "graph": graph,
              "method_uses_coordinates": mode != "none" and graph == "spatial"}
    adata = ad.AnnData(X=query.X, obs=pd.DataFrame(index=query.obs_names), var=pd.DataFrame(index=query.var_names))
    n = adata.n_obs
    expr_rec = None
    if mode == "none":                   # spatial_mode none: identity adjacency (exp(-inf) = 0 off the diagonal)
        adj = np.full((n, n), np.inf, dtype=np.float32)
        np.fill_diagonal(adj, 0.0)
    elif graph == "expression":          # variant expression_graph: the same kernel on expression-space distances
        e = p["expression_graph"]
        Z, ncomp = expression_coords(query.X, int(e["n_hvg"]), int(e["n_pcs"]))
        from SpaGCN.calculate_adj import pairwise_distance
        adj = pairwise_distance(np.ascontiguousarray(Z, dtype=np.float32))
        expr_rec = {"n_hvg": int(e["n_hvg"]), "n_pcs": ncomp, "genes_available": int(query.n_vars),
                    "pca": "exact (svd_solver=full, float64, 1 BLAS thread); independent of the seed",
                    "embedding_sha256": hashlib.sha256(np.ascontiguousarray(Z).tobytes()).hexdigest()}
    else:
        xy = np.asarray(query.obsm["spatial"])
        adj = spg.calculate_adj_matrix(x=xy[:, 0].tolist(), y=xy[:, 1].tolist(), histology=False)
    del query
    t_load = time.time()

    adata.var_names_make_unique()
    spg.prefilter_genes(adata, min_cells=int(p["prefilter_min_cells"]))
    spg.prefilter_specialgenes(adata)
    sc.pp.normalize_total(adata, target_sum=float(p["target_sum"]))
    sc.pp.log1p(adata)
    n_genes = int(adata.n_vars)

    if mode == "none":
        l = float(p["l_none"])  # irrelevant: the kernel is the identity for every l
    else:
        sl = p["search_l"]
        l = spg.search_l(float(p["p"]), adj, start=sl["start"], end=sl["end"], tol=sl["tol"], max_run=sl["max_run"])
        if l is None:
            raise RuntimeError("spg.search_l found no l (see run.log)")
    rio.log(f"l = {l}; genes after prefilter {n_genes}; cells {n}")

    seed = int(args.seed)
    seed_all(seed)                        # seeded before search_res, as the lymph node, regeneration and kidney scripts
    tr = dict(p["train_kwargs"])
    if rule == "grid":
        return run_grid(args, p, info, applied, adata, adj, l, ids, mode, graph, sp_rec, expr_rec, n, n_genes,
                        seed, tr, grid, trial, t0, t_load)
    if rule == "search_res":
        sr = dict(p["search_res_kwargs"])
        res = spg.search_res(adata, adj, l, int(k_target), r_seed=seed, t_seed=seed, n_seed=seed, **sr)
        cluster_rule = f"search_res to n_clusters={int(k_target)} (from the job: {p.get('k_source')})"
    else:
        res = float(p["resolution"])
        cluster_rule = f"fixed Louvain resolution {res} (truth-free placeholder, D13)"
    if p.get("reseed_before_train"):
        seed_all(seed)                    # SpaGCN_Mouse.py L106-L108 (MERFISH)
    rio.log(f"cluster rule: {cluster_rule}; res = {res}; train {tr}")
    clf = spg.SpaGCN()
    clf.set_l(l)
    clf.train(adata, adj, res=res, **tr)
    y_pred, prob = clf.predict()
    t_fit = time.time()

    pred0 = [f"cluster_{int(k)}" for k in y_pred]
    import numba
    from threadpoolctl import threadpool_info
    thread_rec = {"args_threads": int(args.threads), "torch": torch.get_num_threads(), "numba": numba.get_num_threads(),
                  "blas": [{k: d.get(k) for k in ("internal_api", "num_threads")} for d in threadpool_info()]}
    if mode == "none" or not p["refine"]:
        refined = list(pred0)
        refine_rec = "skipped (R1-M1 N: no spatial refinement)" if mode == "none" else "skipped (refine: false)"
    else:
        # the original scripts recomputed the same matrix as adj_2d (calculate_adj_matrix is deterministic);
        # reusing adj saves one n x n float32 matrix (about 43 GB for a kidney section)
        refined = spg.refine(sample_id=ids, pred=pred0, dis=adj, shape=p["refine_shape"])
        refine_rec = f"spg.refine(shape={p['refine_shape']!r}) on the {'expression' if graph == 'expression' else 'spatial'} distances"
    t_ref = time.time()

    probs = pd.DataFrame(prob, index=ids, columns=[f"cluster_{k}" for k in range(prob.shape[1])])
    native = pd.DataFrame({"pred": pred0, "refined_pred": refined, "q_max": prob.max(axis=1)}, index=ids)
    pred = pd.DataFrame({"cell_id": ids, "pred_label": [str(x) for x in refined]})

    versions = rio.package_versions("SpaGCN", "scanpy", "anndata", "torch", "scikit-learn", "louvain", "numba")
    versions.update(H.provenance(__file__, {
        "setting_id": info["setting_id"], "setting_overrides_applied": applied, "resolved_params": p, "seed": seed,
        "spatial": sp_rec, "expression_graph": expr_rec, "n_cells": n, "n_genes_after_prefilter": n_genes,
        "l": l, "res": res, "cluster_rule": cluster_rule, "refine": refine_rec,
        "k": {"rule": rule, "source": p.get("k_source"), "target": (int(k_target) if rule == "search_res" else None),
              "reached": (int(len(set(pred0))) == int(k_target)) if rule == "search_res" else None},
        **({"pm2": pm2} if pm2 else {}),
        "threads": thread_rec,
        "n_clusters_pred": int(len(set(pred0))), "n_clusters_refined": int(len(set(refined))),
        "n_changed_by_refine": int(sum(a != b for a, b in zip(pred0, refined))),
        "timings_s": {"load_adj": round(t_load - t0, 1), "train": round(t_fit - t_load, 1),
                      "refine": round(t_ref - t_fit, 1)}}))
    rio.write_outputs(args.out, pred, probs_df=probs, native_df=native, versions=versions,
                      query_cells=ids, ref_types=None)


if __name__ == "__main__":
    main()
