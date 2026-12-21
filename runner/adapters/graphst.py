#!/usr/bin/env python
"""GraphST adapter: the official GraphST 1.1.1 code, with raw counts in X.

Reads the standard inputs and writes pred.csv = top_col, probs.csv = the projected per-type scores (rows sum
to 1, official utils.py L186) and native.csv = top_col, top_value, n_tied_max, all_zero.

The GraphST code is not part of the runner (its repository is AGPL-3.0). It is imported in place from
params `graphst_code` (a directory that contains the `GraphST/` package), and every *.py file of that package
must match `graphst_code_pins` (sha256), as for scCello's code tree (methods/scCello.yaml). The default tree is
byte-identical to PyPI GraphST 1.1.1.

The method code is the label-transfer pipeline of the original scripts, the same in every setting
(GraphST/GraphST_regeneration.py L59-L109 and GraphST/development_GraphST.py L45-L97; the MERFISH, snRNA and
lymph-node runs made the same calls):

    GraphST.preprocess(st); GraphST.construct_interaction(st); GraphST.add_contrastive_label(st)
    sc.var_names_make_unique(); GraphST.preprocess(sc)
    st, sc = filter_with_overlap_gene(st, sc); GraphST.get_feature(st)
    model = GraphST.GraphST(st, sc, epochs=1200, random_seed=<seed>, device=<device>, deconvolution=True)
    st, sc = model.train_map(); sc.obs['cell_type'] = sc.obs[<label>]
    project_cell_to_spot(st, sc, retain_percent=0.15)
    top_col = st.obs[<type columns>].idxmax(axis=1)

Changes (docs/methods/GraphST.md): raw counts in X in every setting (the original lymph-node, development and
regeneration runs passed log-normalised X to GraphST.preprocess, which expects counts); top_col over all type
columns (the original MERFISH script's iloc[:, 18:] skipped the first type column, DH-ex-Cpne4); seed = --seed;
the standard reference and query of each setting. With ref_to_query_genes (set for snrna* only) the reference
is restricted to the query (panel) genes before GraphST.preprocess; the query keeps all its genes. Small
objects: with the official tree, GraphST.preprocess's seurat_v3 HVG call is skipped on an object with at most
3,000 genes (it would flag every gene, and its loess fit is singular on small queries); the rest of preprocess
runs.

Spatial ablation: spatial_mode none = empty graph (self-loops only); permuted = the runner's coordinate
permutation, graph rebuilt (both as in the original GraphST ablation runs); variant expression_graph = a kNN
graph of the same degree in an exact 30-PC space of the query's own expression (condition E).
"""
import fnmatch
import importlib
import importlib.util
import inspect
import os
import pathlib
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


def import_graphst(code_dir, pins, log, pycache_dir):
    """Import the GraphST package found in code_dir/GraphST, after checking every *.py file against the pins.
    Bytecode is neither written into the tree nor read from it (sys.pycache_prefix = a private dir of the run), so
    a stale __pycache__/*.pyc in the tree can never run instead of the pinned source.
    Returns (package, GraphST.GraphST module, preprocess module, utils module, {relpath: sha256})."""
    code = pathlib.Path(code_dir).resolve()
    pkg_dir = code / "GraphST"
    if not (pkg_dir / "__init__.py").is_file():
        raise RuntimeError(f"graphst_code={code}: no GraphST package there")
    got = {f"GraphST/{f.name}": H.sha256_file(f) for f in sorted(pkg_dir.glob("*.py"))}
    if pins is None:
        raise RuntimeError("graphst_code_pins is required (sha256 of every GraphST/*.py file of the tree)")
    want = {str(k): str(v) for k, v in pins.items()}
    bad = {k: {"pinned": want.get(k), "found": got.get(k)} for k in sorted(set(want) | set(got))
           if want.get(k) != got.get(k)}
    if bad:
        raise RuntimeError(f"GraphST code at {pkg_dir} differs from graphst_code_pins: {bad}")
    if any(k == "GraphST" or k.startswith("GraphST.") for k in sys.modules):
        raise RuntimeError("a GraphST module was imported before the pinned tree")
    # The package's third-party imports, loaded BEFORE the bytecode guard so they use their own compiled caches
    # (with the prefix set, scanpy/POT/sklearn would be recompiled from source on every run: ~2.5 s).
    for dep in ("ot", "scanpy", "scipy.sparse.csc", "scipy.sparse.csr", "sklearn.decomposition", "sklearn.metrics",
                "sklearn.neighbors", "torch", "torch.nn", "torch.nn.functional", "torch.backends.cudnn",
                "torch.nn.modules.module", "torch.nn.parameter", "tqdm"):
        importlib.import_module(dep)
    sys.dont_write_bytecode = True       # the code tree is read-only: never write __pycache__ into it
    sys.pycache_prefix = str(pycache_dir)  # ... and never read one from it
    sys.path.insert(0, str(code))
    try:
        pkg = importlib.import_module("GraphST")
        G = importlib.import_module("GraphST.GraphST")
    finally:
        sys.path.remove(str(code))
    P, U = sys.modules["GraphST.preprocess"], sys.modules["GraphST.utils"]
    for m in (pkg, G, P, U):
        if pathlib.Path(m.__file__).resolve().parent != pkg_dir:
            raise RuntimeError(f"{m.__name__} was imported from {m.__file__}, not from {pkg_dir}")
    log(f"GraphST code: {pkg_dir} ({len(got)} files match the pins)")
    return pkg, G, P, U, got


OFFICIAL_PREPROCESS_SHA256 = "5959887f0045fd545011b15c4ba3ddccab7b95fbd0a62ccc2d63ffb06ce4b321"   # = the pin
OFFICIAL_PREPROCESS_SRC = (                      # official GraphST/preprocess.py L98-L102 (GraphST 1.1.1)
    'def preprocess(adata):\n'
    '    sc.pp.highly_variable_genes(adata, flavor="seurat_v3", n_top_genes=3000)\n'
    '    sc.pp.normalize_total(adata, target_sum=1e4)\n'
    '    sc.pp.log1p(adata)\n'
    '    sc.pp.scale(adata, zero_center=False, max_value=10)\n')
HVG_N_TOP = 3000                                 # its n_top_genes


def graphst_preprocess(G, P, code_sha, adata, which, log):
    """GraphST.preprocess(adata), with one exception: with the official tree and n_top_genes 3000 >=
    the object's genes, the seurat_v3 HVG call would flag every gene (all ranks < n_top), so it is replaced by that
    result: var['highly_variable'] = True for every gene, without the loess fit (singular on small queries, e.g.
    snrna_ls_F4_S's 257 cells). normalize_total, log1p and scale then run as in preprocess, same order and arguments.
    The other columns the call adds (highly_variable_rank, means, variances, variances_norm; uns['hvg']) are read by
    nothing downstream. Any other case (more genes, another tree such as modified_code_check) calls G.preprocess."""
    if code_sha.get("GraphST/preprocess.py") == OFFICIAL_PREPROCESS_SHA256 and HVG_N_TOP >= adata.n_vars:
        if G.preprocess is not P.preprocess or inspect.getsource(P.preprocess) != OFFICIAL_PREPROCESS_SRC:
            raise RuntimeError(f"GraphST.preprocess is not the official code ({P.__file__}): HVG skip refused")
        adata.var["highly_variable"] = np.ones(adata.n_vars, dtype=bool)
        log(f"HVG skipped ({which}): n_top {HVG_N_TOP} >= {adata.n_vars} genes (seurat_v3 would flag every gene; "
            f"loess not fitted; normalize_total, log1p, scale as GraphST.preprocess)")
        P.sc.pp.normalize_total(adata, target_sum=1e4)
        P.sc.pp.log1p(adata)
        P.sc.pp.scale(adata, zero_center=False, max_value=10)
    else:
        G.preprocess(adata)


def expression_graph_coords(X, n_hvg, n_pcs):
    """Embedding for the expression graph (spatial-ablation condition E), from the query only: library size to
    1e4, log1p, the n_hvg genes with the highest variance if more are available, z-score per gene (clip +-10),
    then EXACT PCA to n_pcs components (svd_solver='full' in float64 on one BLAS thread): one graph per query,
    independent of the job seed and of the thread count. A randomized solver does not resolve a 30-PC space on
    these queries (their z-scored spectra are flat beyond about PC 10) and changed the graph from seed to seed."""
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
    return Z, ncomp


def graph_stats(adj, graph_neigh):
    """Edge counts of the (dense, 0/1) graphs without copying them (the lymph matrices are 12 GB each), and a
    fingerprint: sha256 over the sorted directed edge list (row, col as int64) of graph_neigh."""
    import hashlib
    a = np.asarray(adj)
    tot, diag = float(a.sum()), float(np.trace(a))
    r, c = np.nonzero(np.asarray(graph_neigh))           # row-major order = sorted by (row, col)
    h = hashlib.sha256(r.astype(np.int64).tobytes() + c.astype(np.int64).tobytes()).hexdigest()
    return {"n_cells": int(a.shape[0]), "n_directed_edges": int(len(r)),
            "n_undirected_edges": int(round((tot - diag) / 2)), "n_self_loops": int(diag),
            "mean_degree_sym": round(tot / max(1, a.shape[0]), 4), "directed_edges_sha256": h}


def main():
    t0 = time.time()
    args = rio.parse_args()
    info = H.input_info(args.input)
    p, applied = H.resolve_setting_params(args.params, info["setting_id"], rio.log)
    for pat, why in (p.get("excluded_settings") or {}).items():       # kidney: left out (memory; methods/GraphST.yaml)
        if fnmatch.fnmatchcase(info["setting_id"], pat):
            raise SystemExit(f"GraphST is not run on {info['setting_id']} ({pat}): {why}")
    mode = str(p.get("spatial_mode") or "real").lower()
    graph = str(p.get("graph") or "spatial").lower()
    if mode not in ("real", "none", "permuted"):
        raise ValueError(f"spatial_mode must be real|none|permuted, not {mode!r}")
    if graph not in ("spatial", "expression"):
        raise ValueError(f"graph must be spatial|expression, not {graph!r}")
    if graph == "expression" and mode != "real":
        raise ValueError("graph=expression is condition E: it replaces the spatial graph, so spatial_mode must be real")
    if mode == "permuted" and not os.environ.get("RUNNER_COORD_PERM"):
        raise RuntimeError("spatial_mode=permuted but RUNNER_COORD_PERM is not set (run through run.py)")
    want_gpu = str(p.get("device", "cuda")).lower() != "cpu"
    device, dev_name = H.torch_setup(args.threads, want_gpu=want_gpu, log=rio.log)
    import anndata as ad
    import torch
    pkg, G, P, U, code_sha = import_graphst(p["graphst_code"], p.get("graphst_code_pins"), rio.log,
                                            pathlib.Path(args.out) / "_work" / "pycache")
    kw = dict(p.get("graphst_kwargs") or {})

    ref, query, types = rio.load_inputs(args.input, shared_only=p["shared_only"])   # io.py permutes coords
    ref_genes_rec = None
    if p.get("ref_to_query_genes"):      # snrna* only: restrict the reference (not the query) to the query genes
        n_ref_genes = int(ref.n_vars)
        keep = query.var_names.intersection(ref.var_names)
        ref = ref[:, keep].copy()
        ref_genes_rec = {"rule": "reference restricted to the query genes before GraphST.preprocess (keeps every "
                                 "shared panel gene through the HVG step); the query keeps all its genes",
                         "ref_genes_before": n_ref_genes, "ref_genes_after": int(ref.n_vars),
                         "query_genes": int(query.n_vars)}
        rio.log(f"reference restricted to the query genes: {n_ref_genes} -> {ref.n_vars} "
                f"(query keeps {query.n_vars})")
    label = rio.LABEL_KEY
    query_ids = query.obs_names.copy()
    # working objects as in the original scripts: X = counts (CSR), obsm['spatial']; no extra obs columns, so
    # project_cell_to_spot's per-type columns cannot collide with an input column
    st = ad.AnnData(X=query.X, obs=pd.DataFrame(index=query.obs_names), var=pd.DataFrame(index=query.var_names))
    sp_rec = {"spatial_mode": mode, "graph": graph, "method_uses_coordinates": mode != "none" and graph == "spatial"}
    if mode == "permuted":
        sp_rec["coord_perm_file"] = os.environ["RUNNER_COORD_PERM"]
    if mode != "none" and graph == "spatial":
        st.obsm["spatial"] = np.asarray(query.obsm["spatial"], dtype=np.float64)
    sp_rec["query_spatial_dims"] = int(np.asarray(query.obsm["spatial"]).shape[1]) if "spatial" in query.obsm else None
    sc_ref = ad.AnnData(X=ref.X, obs=pd.DataFrame({label: ref.obs[label].astype(str).values}, index=ref.obs_names),
                        var=pd.DataFrame(index=ref.var_names))
    # the dtype the original runs' counts had (the inputs store int32): scanpy normalises integer X in float32
    # and float64 X in float64, so this only sets the precision of GraphST.preprocess (param x_dtype)
    xd = dict(p.get("x_dtype") or {})
    for obj, side in ((st, "query"), (sc_ref, "ref")):
        if xd.get(side):
            obj.X = obj.X.astype(xd[side])
    expr_rec = None
    if graph == "expression":            # computed from the query's raw counts, before GraphST.preprocess
        e = p["expression_graph"]
        Z, ncomp = expression_graph_coords(query.X, int(e["n_hvg"]), int(e["n_pcs"]))
        expr_rec = {"n_hvg": int(e["n_hvg"]), "n_pcs": ncomp, "genes_available": int(query.n_vars),
                    "pca": "exact (svd_solver=full, float64, 1 BLAS thread); independent of the seed"}
    del query, ref
    t_load = time.time()

    seeded = rio.set_seeds(args.seed, torch=True)       # GraphST.__init__ also calls fix_seed(random_seed)
    torch.backends.cudnn.deterministic = True           # as the seeding helper of the original ablation scripts
    torch.backends.cudnn.benchmark = False
    rio.log(f"seed {args.seed} -> {seeded}; params {p}")

    n_nb = int(p["n_neighbors"])
    graphst_preprocess(G, P, code_sha, st, "query", rio.log)
    if mode == "none":                  # empty graph, as in the original no-spatial runs; GraphST adds the self-loops
        st.obsm["graph_neigh"] = np.zeros((st.n_obs, st.n_obs))
        st.obsm["adj"] = np.zeros((st.n_obs, st.n_obs))
    elif graph == "expression":         # same degree and the same kNN code, in expression space
        tmp = ad.AnnData(obs=pd.DataFrame(index=st.obs_names))
        tmp.obsm["spatial"] = Z
        G.construct_interaction(tmp, n_neighbors=n_nb)
        for k in ("distance_matrix", "graph_neigh", "adj"):
            st.obsm[k] = tmp.obsm[k]
        del tmp, Z
    else:
        G.construct_interaction(st, n_neighbors=n_nb)
    G.add_contrastive_label(st)
    n_hvg_query = int(st.var["highly_variable"].sum())
    sc_ref.var_names_make_unique()
    graphst_preprocess(G, P, code_sha, sc_ref, "ref", rio.log)
    n_hvg_ref = int(sc_ref.var["highly_variable"].sum())
    adata, adata_sc = P.filter_with_overlap_gene(st, sc_ref)
    G.get_feature(adata)
    g_rec = graph_stats(adata.obsm["adj"], adata.obsm["graph_neigh"])
    n_overlap = len(adata.uns["overlap_genes"])
    t_pre = time.time()
    rio.log(f"HVG query {n_hvg_query}, ref {n_hvg_ref}, overlap {n_overlap}; graph {g_rec}")

    dev = torch.device(device)
    rio.log(f"GraphST.GraphST(epochs={kw.get('epochs')}, random_seed={args.seed}, device={dev}, "
            f"deconvolution=True, {kw})")
    model = G.GraphST(adata, adata_sc, random_seed=args.seed, device=dev, deconvolution=True, **kw)
    adata, adata_sc = model.train_map()
    t_fit = time.time()
    adata_sc.obs["cell_type"] = adata_sc.obs[label].astype(str)
    U.project_cell_to_spot(adata, adata_sc, retain_percent=p["retain_percent"])
    t_proj = time.time()

    missing = [t for t in types if t not in adata.obs.columns]
    if missing:
        raise RuntimeError(f"project_cell_to_spot returned no column for {missing[:5]}")
    scores = adata.obs[types].apply(pd.to_numeric, errors="coerce").reindex(query_ids)
    top_col, diag = H.argmax_labels(scores)             # idxmax over all type columns (first maximum wins)
    native = pd.DataFrame({"top_col": top_col, "top_value": scores.max(axis=1)}, index=scores.index)
    native = native.join(diag[["n_tied_max", "all_zero"]])
    pred = pd.DataFrame({"cell_id": scores.index, "pred_label": top_col.values})
    row_sum = scores.sum(axis=1)

    versions = rio.package_versions("scanpy", "anndata", "torch", "POT", "scikit-learn", "scikit-misc")
    versions.update(H.provenance(__file__, {
        "setting_id": info["setting_id"], "setting_overrides_applied": applied, "resolved_params": p,
        "seeded": seeded, "seed": args.seed, "device": device, "device_name": dev_name, "spatial": sp_rec,
        "graphst_code_dir": str(pathlib.Path(p["graphst_code"]).resolve()), "graphst_code_sha256": code_sha,
        "graphst_version": getattr(pkg, "__version__", None) or "1.1.1 (setup.py; no __version__ in the package)",
        "n_hvg_query": n_hvg_query, "n_hvg_ref": n_hvg_ref, "n_overlap_genes": n_overlap, "graph": g_rec,
        **({"ref_gene_restriction": ref_genes_rec} if ref_genes_rec else {}),
        "expression_graph": expr_rec, "n_ref_cells": int(adata_sc.n_obs), "n_query_cells": int(adata.n_obs),
        "retain_percent_passed": p["retain_percent"],
        "retain_percent_effective": 0.1,   # official project_cell_to_spot calls extract_top_value(map_matrix)
        "probs_row_sum": {"min": float(row_sum.min()), "max": float(row_sum.max())},
        "n_cells_argmax_first_type": int((top_col == types[0]).sum()),
        "adapter_peak_gpu_alloc_mib": H.peak_gpu_mib(),
        "timings_s": {"load": round(t_load - t0, 1), "preprocess_graph": round(t_pre - t_load, 1),
                      "train_map": round(t_fit - t_pre, 1), "project": round(t_proj - t_fit, 1)}}))
    rio.write_outputs(args.out, pred, probs_df=scores, native_df=native, versions=versions)


if __name__ == "__main__":
    main()
