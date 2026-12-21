#!/usr/bin/env python
"""Tangram adapter (tangram_sc 1.0.4, in the environment of the original runs).

Method code copied from the original benchmark scripts: tangram_pain.py (MERFISH series;
Tangram/MouseSpinal_Tangram.py in this repository is a later version of it),
Tangram/tangram_scNucleus.ipynb cells 0/3/4 (snRNA), Tangram/kidney_Tangram.py (kidney, pooled
reference), Tangram/tangram_humanLymph.py, Tangram/development_Tangram.py, regeneration_Tangram.py:

    sc.pp.normalize_total(query); sc.pp.log1p(query)
    sc.pp.normalize_total(ref);   sc.pp.log1p(ref)
    [sc.pp.highly_variable_genes(ref, n_top_genes=3000, flavor='seurat_v3')     # not in tangram_pain.py
     genes = list(set(hvg) & set(query.var_names)); ref = ref[:, genes]; query = query[:, genes]]
    tg.pp_adatas(ref, query, genes=None)
    [make_float32(ref); make_float32(query)]                                    # kidney_Tangram.py only
    tg_map = tg.map_cells_to_space(ref, query, density_prior='uniform', device=...)   # mode 'cells'
    tg.project_cell_annotations(adata_sp=query, adata_map=tg_map, annotation=<label>)
    pred = argmax of query.obsm['tangram_ct_pred']      (as in the published evaluation)

Changes (docs/methods/Tangram.md): standard inputs (raw counts; the lymph, development and
regeneration scripts normalised data that were already log-normalised), the query is normalised
exactly once (tangram_pain.py re-normalised the same query object on every loop pass), seeds
(np.random.seed + torch.manual_seed; tangram ignores random_state=0), device from the method file.
pred.csv = argmax of tangram_ct_pred (rule of the published runs), probs.csv = tangram_ct_pred,
native.csv = score_max, n_tied_max, all_zero, top_cell_label (label of the most probable reference
cell per spot, an alternative labelling rule).
"""
import importlib.util
import pathlib
import sys
import time

_here = pathlib.Path(__file__).resolve().parent
# this file is called tangram.py: drop its directory from sys.path so `import tangram` finds the package
sys.path[:] = [q for q in sys.path if pathlib.Path(q or ".").resolve() != _here]
_s = importlib.util.spec_from_file_location("yf_py_helpers", _here / "_lib" / "yf_py_helpers.py")
H = importlib.util.module_from_spec(_s)
_s.loader.exec_module(H)
rio = H.load_rio()

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import scipy.sparse as sp  # noqa: E402


def make_float32(adata):
    """make_float32 from Tangram/kidney_Tangram.py (applied after pp_adatas there)."""
    if sp.issparse(adata.X):
        adata.X = adata.X.astype(np.float32)
    else:
        adata.X = np.asarray(adata.X, dtype=np.float32)
    return adata


def _mem_available_bytes():
    try:
        with open("/proc/meminfo") as fh:
            for ln in fh:
                if ln.startswith("MemAvailable:"):
                    return int(ln.split()[1]) * 1024
    except OSError:
        pass
    return None


def mem_guard(n_ref, n_query, p, device, log=print):
    """Fail fast before allocating a mapping matrix that cannot fit. Mode 'cells' holds an
    n_ref x n_query matrix several times (float64 init, float32 parameter, softmax, gradient, 2 Adam
    moments): measured ~28 bytes per element (MERFISH k17 and lymph on the GPU, kidney 2-10% subsets
    on the CPU). Kidney pooled: 126,578 x 103,460 -> ~370 GB (CPU only)."""
    if p["mode"] != "cells" or not p.get("mem_guard", True):
        return
    need = float(n_ref) * float(n_query) * float(p.get("mem_guard_bytes_per_element", 28))
    if device.startswith("cuda"):
        import torch
        free, _total = torch.cuda.mem_get_info()
        have, where = free, "free GPU memory"
    else:
        have, where = _mem_available_bytes(), "MemAvailable"
    log(f"mem_guard: mode cells, {n_ref} x {n_query} -> ~{need / 2**30:.0f} GiB needed; "
        f"{where} {have / 2**30 if have else float('nan'):.0f} GiB")
    if have is not None and need > 0.9 * have:
        raise SystemExit(f"Tangram mode 'cells' needs ~{need / 2**30:.0f} GiB ({n_ref} x {n_query} mapping "
                         f"matrix) but only {have / 2**30:.0f} GiB {where}: refusing to start "
                         "(set mem_guard: false to force; see validation/Tangram/VALIDATION.md section 4)")


def run_tangram(reference_data, query_data, p, device, label=None, log=print):
    """The Tangram block of the original scripts. Inputs are raw-count AnnData objects, modified in place
    (callers pass copies). Returns (tangram_ct_pred DataFrame, top_cell_label Series, n_training_genes)."""
    import scanpy as sc
    import tangram as tg
    label = label or rio.LABEL_KEY
    # Preprocessing. The query is normalised query_norm_passes times (1 = correct; the published
    # MERFISH series applied it k times at series size k because it sat inside the loop).
    for _ in range(int(p.get("query_norm_passes", 1))):
        sc.pp.normalize_total(query_data)
        sc.pp.log1p(query_data)
    hvg_layer = p.get("hvg_layer") if p.get("hvg_n_top") else None
    if hvg_layer == "counts":
        # variant hvg_on_counts: the original scripts ran seurat_v3, which models raw counts, on the
        # log-normalised reference (kept as the default); here the counts go to it from a layer.
        reference_data.layers["counts"] = reference_data.X.copy()
    sc.pp.normalize_total(reference_data)
    sc.pp.log1p(reference_data)
    if p.get("hvg_n_top"):
        sc.pp.highly_variable_genes(reference_data, n_top_genes=int(p["hvg_n_top"]), flavor=p["hvg_flavor"],
                                    layer=hvg_layer)
        hvg = reference_data.var_names[reference_data.var["highly_variable"]].to_list()
        # set order depends on PYTHONHASHSEED (= the seed under the runner); the loss is a sum over
        # genes, so only float summation order changes
        genes = list(set(hvg).intersection(set(query_data.var_names)))
        log(f"HVG {p['hvg_n_top']} ({p['hvg_flavor']}) on the reference "
            f"{'raw counts (layer counts)' if hvg_layer else 'log-normalised X (producer behaviour)'} "
            f"-> {len(hvg)}; shared with the query: {len(genes)}")
        reference_data = reference_data[:, genes].copy()
        query_data = query_data[:, genes].copy()
    # Harmonize genes
    tg.pp_adatas(reference_data, query_data, genes=None)
    if p.get("make_float32"):
        reference_data = make_float32(reference_data)
        query_data = make_float32(query_data)
    n_train = len(reference_data.uns["training_genes"])
    log(f"pp_adatas: {n_train} training genes; ref {reference_data.shape}, query {query_data.shape}")
    mem_guard(reference_data.n_obs, query_data.n_obs, p, device, log)
    kw = dict(mode=p["mode"], density_prior=p["density_prior"], num_epochs=int(p["num_epochs"]),
              learning_rate=float(p["learning_rate"]), device=device)
    if p["mode"] == "clusters":
        kw["cluster_label"] = label
    kw.update(p.get("map_kwargs") or {})
    log(f"tg.map_cells_to_space(ref, query, **{kw})")
    tg_map = tg.map_cells_to_space(reference_data, query_data, **kw)
    tg.project_cell_annotations(adata_sp=query_data, adata_map=tg_map, annotation=label)
    df = pd.DataFrame(query_data.obsm["tangram_ct_pred"], index=query_data.obs_names)
    M = tg_map.X
    top = np.asarray(M.argmax(axis=0)).ravel()
    top_lab = pd.Series(tg_map.obs[label].astype(str).values[top], index=query_data.obs_names)
    return df, top_lab, n_train


def main():
    t0 = time.time()
    args = rio.parse_args()
    info = H.input_info(args.input)
    p, applied = H.resolve_setting_params(args.params, info["setting_id"], rio.log)
    device, dev_name = H.torch_setup(args.threads, want_gpu=(p["device"] != "cpu"), log=rio.log)
    if p["device"] != "cpu" and not device.startswith("cuda"):
        raise SystemExit("device cuda requested but CUDA is not available (run with --gpu k)")
    import torch  # noqa: F401  (so set_seeds seeds torch too)
    seeded = rio.set_seeds(args.seed, torch=True)
    rio.log(f"seed {args.seed} -> {seeded}; params {p}")

    ref, query, types = rio.load_inputs(args.input, shared_only=p["shared_only"])
    sp_rec = H.apply_spatial_mode(query, p.get("spatial_mode", "real"), rio.log)
    ref.obs[rio.LABEL_KEY] = pd.Categorical(ref.obs[rio.LABEL_KEY].astype(str), categories=types)
    query_ids = query.obs_names.copy()
    t_load = time.time()

    df, top_lab, n_train = run_tangram(ref, query.copy(), p, device, log=rio.log)
    t_fit = time.time()

    df = df.reindex(query_ids)
    df.columns = df.columns.astype(str)
    lab, diag = H.argmax_labels(df)
    native = diag.join(top_lab.rename("top_cell_label"))
    pred = pd.DataFrame({"cell_id": df.index, "pred_label": lab.values})

    versions = rio.package_versions("tangram-sc", "scanpy", "torch")
    versions.update(H.provenance(__file__, {
        "setting_id": info["setting_id"], "setting_overrides_applied": applied, "resolved_params": p,
        "seeded": seeded, "seed": args.seed, "device": device, "device_name": dev_name, "spatial": sp_rec,
        "n_training_genes": n_train, "adapter_peak_gpu_alloc_mib": H.peak_gpu_mib(),
        "timings_s": {"load": round(t_load - t0, 1), "tangram": round(t_fit - t_load, 1)}}))
    rio.write_outputs(args.out, pred, probs_df=df, native_df=native, versions=versions)


if __name__ == "__main__":
    main()
