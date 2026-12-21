#!/usr/bin/env python
"""scANVI adapter (scvi-tools 1.1.6.post2; environment runner/envs/DestVI.*, the environment the original scANVI
scripts ran in: they say `conda activate DestVI`).

Reads the standard inputs and writes pred.csv, probs.csv, native.csv and versions.json. The method code follows
the original scripts in scVI/ (scANVI_Mouse.py, scANVI_scNucleus.py, scANVI_Kidney.py, scANVI_lymph.py,
scANVI_regeneration.py; for the development data the notebook that wrote the published labels):

    scvi.settings.seed = 0; torch.set_float32_matmul_precision("high")
    st.layers['counts'] = st.X; st.obs['tech'] = 'st'; sc.layers['counts'] = sc.X; sc.obs['tech'] = 'sc'
    adata = anndata.concat([st, sc]); adata.layers["counts"] = adata.X.copy()
    sc.pp.normalize_total(adata, target_sum=float(p["normalize_target_sum"])); sc.pp.log1p(adata); adata.raw = adata
    sc.pp.highly_variable_genes(adata, flavor="seurat_v3", n_top_genes=N, layer="counts", batch_key="tech", subset=True)
    SCVI.setup_anndata(adata, layer="counts", batch_key="tech")
    scvi_model = SCVI(adata, n_layers=2, n_latent=30[, gene_likelihood="nb", use_batch_norm="none", use_layer_norm="both"])
    scvi_model.train()
    adata.obs["celltype_scanvi"] = "Unknown"; reference cells -> their label
    scanvi_model = SCANVI.from_scvi_model(scvi_model, adata=adata, unlabeled_category="Unknown", labels_key="celltype_scanvi")
    scanvi_model.train(max_epochs=20, n_samples_per_label=100[, batch_size=256])
    C_scANVI = scanvi_model.predict(adata)      -> query cells ('Unknown')

Changes (docs/methods/scANVI.md): standard inputs with raw counts in X (the original lymph-node, development and
regeneration runs passed log-normalised X); the counts layer is NOT overwritten with the log-normalised X after
the HVG step (the kidney, snRNA, development and regeneration scripts did that); the UMAP/neighbour plotting
steps are skipped (they do not touch the labels); seed from --seed; the seurat_v3 HVG call is skipped when
n_top >= the number of shared genes (it would keep every gene; its loess is singular on small query batches);
batch-size fallback: only when a train() call with batch size 128 raises BatchNorm's size-1-minibatch error
(scvi-tools 1.1.6 keeps a last minibatch of one cell), the seeds are reset, the model is rebuilt and that
train() is retried with 127, 129, 126, 130, as in the helper of the original reruns; the batch size used is in
versions.json train_batch_size.
pred.csv = C_scANVI (predict()), probs.csv = predict(soft=True), native.csv = score_max, n_tied_max.
"""
import importlib.util
import inspect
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

UNLABELED = "Unknown"
KEY = "celltype_scanvi"
# batch-size fallback: the batch sizes and the error text of the original rerun helper
BS_FALLBACK = (128, 127, 129, 126, 130)
BN_ONE_CELL = "Expected more than 1 value per channel"


def train_bs_fallback(step, model, kw, rebuild, reseed):
    """model.train(**kw). Only if it raises BatchNorm's size-1-minibatch ValueError and the batch size is 128
    (kw or the train() default): seeds reset, model rebuilt, train() retried with the next batch size of
    BS_FALLBACK (as the original rerun helper: reseed + rebuild + train per attempt). Any other error is raised
    unchanged. Returns (model, record for versions.json)."""
    bs = kw.get("batch_size")
    bs = int(bs if bs is not None else inspect.signature(type(model).train).parameters["batch_size"].default)
    rec = {"configured": bs, "used": bs, "fallback_fired": False, "failed_batch_sizes": [], "failed_attempts_s": 0.0}
    t = time.time()
    try:
        model.train(**kw)
        return model, rec
    except ValueError as e:
        if BN_ONE_CELL not in str(e) or bs != BS_FALLBACK[0]:
            raise
        err = str(e)
    for nxt in BS_FALLBACK[1:]:
        rec["failed_batch_sizes"].append(rec["used"])
        rec["failed_attempts_s"] = round(rec["failed_attempts_s"] + time.time() - t, 1)
        rio.log(f"{step}.train: batch_size={rec['used']} hit a size-1 minibatch ({err}); seeds reset, model rebuilt, "
                f"retrying with batch_size={nxt}")
        model = None
        reseed()
        model = rebuild()
        rec.update(used=nxt, fallback_fired=True)
        t = time.time()
        try:
            model.train(**dict(kw, batch_size=nxt))
            rio.log(f"{step}.train: trained with batch_size={nxt} (batch-size fallback)")
            return model, rec
        except ValueError as e:
            if BN_ONE_CELL not in str(e):
                raise
            err = str(e)
    raise RuntimeError(f"{step}: all batch sizes {list(BS_FALLBACK)} produced a size-1 minibatch")


def main():
    t0 = time.time()
    args = rio.parse_args()
    info = H.input_info(args.input)
    p, applied = H.resolve_setting_params(args.params, info["setting_id"], rio.log)
    device, dev_name = H.torch_setup(args.threads, want_gpu=True, log=rio.log)   # fails fast without CUDA
    import torch
    import anndata
    import scanpy as sc
    import scvi
    if p.get("float32_matmul_precision"):
        torch.set_float32_matmul_precision(p["float32_matmul_precision"])

    ref, query, types = rio.load_inputs(args.input, shared_only=p["shared_only"])
    sp_rec = H.apply_spatial_mode(query, p.get("spatial_mode", "real"), rio.log)
    label = rio.LABEL_KEY
    st_data, sc_adata = query, ref
    query_ids = st_data.obs_names.copy()
    # training labels: the original kidney runs labelled the reference with the 26 snRNA labels (`name`)
    # and recoded C_scANVI to the 20 reference types afterwards (Analysis/Figure6C.ipynb); elsewhere the
    # reference label is used directly. Variant labels20 trains on the 20 types instead.
    src_key = p.get("source_label_key") if p.get("train_on_source_labels", True) else None
    recode = dict(p.get("label_recode") or {})
    if src_key:
        train_types = H.check_recode(sc_adata.obs, src_key, recode, label)
        ref_labels = sc_adata.obs[src_key].astype(str).values
    else:
        train_types = list(types)
        ref_labels = sc_adata.obs[label].astype(str).values
    if UNLABELED in train_types:
        raise SystemExit(f"training label {UNLABELED!r} collides with scANVI's unlabeled category")
    rio.log(f"training labels: {src_key or label!r} ({len(train_types)} classes)"
            + (f", recoded to {len(types)} types after prediction" if src_key else ""))
    st_data.layers["counts"] = st_data.X
    st_data.obs["tech"] = "st"
    sc_adata.layers["counts"] = sc_adata.X
    sc_adata.obs["tech"] = "sc"
    adata = anndata.concat([st_data, sc_adata])          # inner join on genes, [query, reference] order
    adata.layers["counts"] = adata.X.copy()
    sc.pp.normalize_total(adata, target_sum=float(p["normalize_target_sum"]))
    sc.pp.log1p(adata)
    adata.raw = adata
    n_genes_in = adata.n_vars
    if p["hvg_flavor"] in ("seurat_v3", "seurat_v3_paper") and int(p["hvg_n_top"]) >= n_genes_in:
        # gene panels (432 shared snRNA genes, 500 MERFISH genes): with n_top_genes >= n_vars, seurat_v3 flags
        # every gene and subset=True keeps all of them in their order (scanpy 1.10.3), so the call changes nothing
        # the code below uses and is skipped. Its per-batch loess is singular on small query batches
        # (snrna_ls_F4_S, 257 cells)
        rio.log(f"HVG skipped: n_top {p['hvg_n_top']} >= {n_genes_in} genes (the call would keep every gene; "
                f"{p['hvg_flavor']} loess not fitted)")
    else:
        sc.pp.highly_variable_genes(adata, flavor=p["hvg_flavor"], n_top_genes=int(p["hvg_n_top"]),
                                    layer="counts", batch_key="tech", subset=True, **(p.get("hvg_kwargs") or {}))
        rio.log(f"HVG {p['hvg_n_top']} ({p['hvg_flavor']}, layer counts, batch tech): {n_genes_in} -> {adata.n_vars} genes")
    # fix: the original kidney/snRNA/development/regeneration scripts did adata.layers["counts"] = adata.X.copy()
    # here, i.e. replaced the counts by the log-normalised X; the counts layer is kept as raw counts.
    is_st = (adata.obs["tech"] == "st").values
    n_zero_ref, zero_ids = 0, []
    if p.get("drop_zero_count_ref_cells"):
        # as the original kidney scripts (mask_nonzero = lib_size > 0), on the genes the model uses
        lib = np.asarray(adata.layers["counts"].sum(axis=1)).ravel()
        drop = (lib == 0) & ~is_st
        n_zero_ref = int(drop.sum())
        if n_zero_ref:
            zero_ids = [str(x) for x in adata.obs_names[drop]]
            ref_labels = ref_labels[~drop[~is_st]]
            adata = adata[~drop].copy()
            is_st = (adata.obs["tech"] == "st").values
        rio.log(f"dropped {n_zero_ref} zero-count reference cells")
    n_zero_q = int((np.asarray(adata.layers["counts"][is_st].sum(axis=1)).ravel() == 0).sum())
    if n_zero_q:
        rio.log(f"WARNING: {n_zero_q} zero-count query cells")
    t_load = time.time()

    scvi.settings.seed = args.seed
    seeded = rio.set_seeds(args.seed, torch=True)
    rio.log(f"seed {args.seed} -> {seeded}; params {p}")

    def reseed():   # the seeding above, repeated before a batch-size retry only
        scvi.settings.seed = args.seed
        rio.set_seeds(args.seed, torch=True)

    scvi.model.SCVI.setup_anndata(adata, layer="counts", batch_key="tech")
    mkw = dict(n_layers=int(p["n_layers"]), n_latent=int(p["n_latent"]))
    mkw.update(p.get("scvi_model_kwargs") or {})
    scvi_model = scvi.model.SCVI(adata, **mkw)
    tkw = dict(p.get("scvi_train_kwargs") or {})
    rio.log(f"SCVI({mkw}).train({tkw})")
    scvi_model, bs_scvi = train_bs_fallback("SCVI", scvi_model, tkw, lambda: scvi.model.SCVI(adata, **mkw), reseed)
    t_scvi = time.time()

    adata.obs[KEY] = UNLABELED
    # concat keeps [query, reference] order; the label column exists only in the reference (the
    # original scripts added a placeholder label column to the query), so assign it positionally
    assert (~is_st).sum() == ref_labels.size and not is_st[st_data.n_obs:].any()
    adata.obs.loc[~is_st, KEY] = ref_labels
    scanvi_model = scvi.model.SCANVI.from_scvi_model(scvi_model, adata=adata, unlabeled_category=UNLABELED,
                                                     labels_key=KEY)
    skw = dict(p.get("scanvi_train_kwargs") or {})
    rio.log(f"SCANVI.train({skw})")
    scanvi_model, bs_scanvi = train_bs_fallback(
        "SCANVI", scanvi_model, skw, lambda: scvi.model.SCANVI.from_scvi_model(
            scvi_model, adata=adata, unlabeled_category=UNLABELED, labels_key=KEY), reseed)
    t_scanvi = time.time()

    hard = np.asarray(scanvi_model.predict(adata)).astype(str)
    soft = scanvi_model.predict(adata, soft=True)
    soft = pd.DataFrame(np.asarray(soft), index=adata.obs_names, columns=[str(c) for c in soft.columns])
    soft = soft.iloc[is_st]
    soft.index = query_ids
    # the classifier's classes are the labelled categories only: 'Unknown' is never predicted
    # (the mapping to 'unassigned' is a guard, not an expected case)
    soft = soft[[c for c in soft.columns if c != UNLABELED]]
    c_scanvi = pd.Series(hard[is_st], index=query_ids)
    c_scanvi[c_scanvi == UNLABELED] = "unassigned"
    _, diag = H.argmax_labels(soft)
    native = diag[["score_max", "n_tied_max"]].copy()
    native["C_scANVI"] = c_scanvi.values
    if src_key:
        pred_lab = H.recode_labels(c_scanvi, recode)      # recode C_scANVI, as in Analysis/Figure6C.ipynb
        pred_lab[c_scanvi == "unassigned"] = "unassigned"
        probs = H.recode_scores(soft, recode, types)      # class probabilities summed into the 20 types
        summed_lab, _ = H.argmax_labels(probs)
        native["pred_summed_argmax"] = summed_lab.values
        native = native.join(soft.add_prefix("source_prob::"))
    else:
        pred_lab, probs = c_scanvi, soft
    pred = pd.DataFrame({"cell_id": query_ids, "pred_label": pred_lab.values})

    versions = rio.package_versions("scvi-tools", "torch", "lightning", "scanpy", "anndata")
    versions.update(H.provenance(__file__, {
        "setting_id": info["setting_id"], "setting_overrides_applied": applied, "resolved_params": p,
        "seeded": seeded, "seed": args.seed, "device": device, "device_name": dev_name, "spatial": sp_rec,
        "n_genes": {"shared": int(n_genes_in), "after_hvg": int(adata.n_vars)},
        "n_zero_count_ref_cells_dropped": n_zero_ref, "n_zero_count_query_cells": n_zero_q,
        "zero_count_ref_cells_dropped": zero_ids,
        "training_labels": {"key": src_key or label, "n_classes": len(train_types),
                            "recoded_to_reference_types": bool(src_key)},
        "scvi_epochs_run": len(scvi_model.history.get("elbo_train", [])),
        "scanvi_epochs_run": len(scanvi_model.history.get("elbo_train", [])),
        "train_batch_size": {"scvi": bs_scvi, "scanvi": bs_scanvi},   # batch size configured / used / fallback_fired
        "adapter_peak_gpu_alloc_mib": H.peak_gpu_mib(),
        "timings_s": {"load_preprocess": round(t_load - t0, 1), "scvi": round(t_scvi - t_load, 1),
                      "scanvi": round(t_scanvi - t_scvi, 1)}}))
    rio.write_outputs(args.out, pred, probs_df=probs, native_df=native, versions=versions)


if __name__ == "__main__":
    main()
