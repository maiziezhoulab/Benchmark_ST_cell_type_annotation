#!/usr/bin/env python
"""DestVI adapter (scvi-tools 1.1.6.post2; environment runner/envs/DestVI.*, shared with scANVI).

Reads the standard inputs and writes pred.csv, probs.csv, native.csv and versions.json. The method
code follows the original scripts in DestVI/ (DestVI_Mouse.py, DestVI_scNucleus.py, kidney_DestVI.py,
DestVI_HumanLymph.py, DestVI_Regeneration.py, DestVI_Development.ipynb):

    scvi.settings.seed = 0; torch.set_float32_matmul_precision("high")
    st_data.layers['counts'] = st_data.X; sc_adata.layers['counts'] = sc_adata.X
    CondSCVI.setup_anndata(sc_adata, layer="counts", labels_key=<label>)
    sc_model = CondSCVI(sc_adata, weight_obs=False); sc_model.train()   # kidney: max_epochs=300, lr=1e-4
    DestVI.setup_anndata(st_data, layer="counts")
    st_model = DestVI.from_rna_model(st_data, sc_model); st_model.train(max_epochs=2500)
    proportions = st_model.get_proportions();  pred = proportions.idxmax(axis=1)

Changes (docs/methods/DestVI.md): standard inputs with raw counts in X (some original scripts passed
log-normalised X as 'counts'), the pooled kidney reference restricted to the shared genes as in
kidney_DestVI.py, the seed from --seed, and CondSCVI always trained before DestVI.from_rna_model
(DestVI_HumanLymph.py calls from_rna_model on an untrained CondSCVI). pred.csv = argmax of the
proportions, probs.csv = proportions, native.csv = score_max, n_tied_max, all_zero (kidney: also the
26-label argmax and proportions, see below).
"""
import importlib.util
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


def main():
    t0 = time.time()
    args = rio.parse_args()
    info = H.input_info(args.input)
    p, applied = H.resolve_setting_params(args.params, info["setting_id"], rio.log)
    device, dev_name = H.torch_setup(args.threads, want_gpu=True, log=rio.log)   # fails fast without CUDA
    import torch
    import scvi
    from scvi.model import CondSCVI, DestVI
    if p.get("float32_matmul_precision"):
        torch.set_float32_matmul_precision(p["float32_matmul_precision"])

    ref, query, types = rio.load_inputs(args.input, shared_only=p["shared_only"])
    sp_rec = H.apply_spatial_mode(query, p.get("spatial_mode", "real"), rio.log)
    label = rio.LABEL_KEY
    sc_adata = ref
    st_data = query
    n_zero_ref, zero_ids = 0, []
    if p.get("drop_zero_count_ref_cells"):
        # reference cells without a single count on the shared genes make CondSCVI return NaN at the
        # first step (29 nuclei of the pooled kidney reference; DestVI/kidney_DestVI.py drops them too)
        lib = np.asarray(sc_adata.X.sum(axis=1)).ravel()
        n_zero_ref = int((lib == 0).sum())
        if n_zero_ref:
            zero_ids = [str(x) for x in sc_adata.obs_names[lib == 0]]
            sc_adata = sc_adata[lib > 0].copy()
        rio.log(f"dropped {n_zero_ref} zero-count reference cells")
    n_zero_q = int((np.asarray(st_data.X.sum(axis=1)).ravel() == 0).sum())
    if n_zero_q:
        rio.log(f"WARNING: {n_zero_q} zero-count query cells")
    # training labels: the original kidney runs trained CondSCVI on the 26 snRNA labels (`name`) and
    # recoded the argmax to the 20 reference types afterwards (Analysis/Figure6C.ipynb); elsewhere the
    # reference label is used directly. Variant labels20 trains on the 20 types instead.
    src_key = p.get("source_label_key") if p.get("train_on_source_labels", True) else None
    recode = dict(p.get("label_recode") or {})
    if src_key:
        train_types = H.check_recode(sc_adata.obs, src_key, recode, label)
        train_key = "_train_label"
        sc_adata.obs[train_key] = pd.Categorical(sc_adata.obs[src_key].astype(str), categories=train_types)
    else:
        train_types, train_key = list(types), label
        sc_adata.obs[label] = pd.Categorical(sc_adata.obs[label].astype(str), categories=types)
    rio.log(f"training labels: {train_key!r} ({len(train_types)} classes)"
            + (f" from {src_key!r}, recoded to {len(types)} types after argmax" if src_key else ""))
    st_data.layers["counts"] = st_data.X
    sc_adata.layers["counts"] = sc_adata.X
    query_ids = st_data.obs_names.copy()
    t_load = time.time()

    scvi.settings.seed = args.seed            # the original scripts set scvi.settings.seed = 0 here
    seeded = rio.set_seeds(args.seed, torch=True)
    rio.log(f"seed {args.seed} -> {seeded}; params {p}")
    CondSCVI.setup_anndata(sc_adata, layer="counts", labels_key=train_key)
    sc_model = CondSCVI(sc_adata, weight_obs=False, **(p.get("condscvi_model_kwargs") or {}))
    sc_model.view_anndata_setup()
    ckw = dict(p.get("condscvi_train_kwargs") or {})
    rio.log(f"CondSCVI.train({ckw})")
    sc_model.train(**ckw)
    t_sc = time.time()
    DestVI.setup_anndata(st_data, layer="counts")
    st_model = DestVI.from_rna_model(st_data, sc_model, **(p.get("destvi_model_kwargs") or {}))
    st_model.view_anndata_setup()
    dkw = dict(p.get("destvi_train_kwargs") or {})
    rio.log(f"DestVI.train({dkw})")
    st_model.train(**dkw)
    t_st = time.time()

    prop = st_model.get_proportions()
    prop = pd.DataFrame(prop).reindex(query_ids)
    prop.columns = prop.columns.astype(str)
    lab, diag = H.argmax_labels(prop)                 # argmax over the training classes (rule of the published labels)
    if src_key:
        raw_lab = lab.copy()
        lab = H.recode_labels(lab, recode)            # then recode, as in Analysis/Figure6C.ipynb
        lab[raw_lab == "unassigned"] = "unassigned"
        probs = H.recode_scores(prop, recode, types)  # proportions summed into the reference types
        summed_lab, _ = H.argmax_labels(probs)
        native = diag.assign(pred_source_label=raw_lab, pred_summed_argmax=summed_lab)
        native = native.join(prop.add_prefix("source_prop::"))
    else:
        probs, native = prop, diag
    pred = pd.DataFrame({"cell_id": prop.index, "pred_label": lab.values})

    def _last(model, key):
        try:
            return float(model.history[key].iloc[-1, 0])
        except Exception:  # noqa: BLE001
            return None

    versions = rio.package_versions("scvi-tools", "torch", "lightning", "scanpy", "anndata")
    versions.update(H.provenance(__file__, {
        "setting_id": info["setting_id"], "setting_overrides_applied": applied, "resolved_params": p,
        "seeded": seeded, "seed": args.seed, "device": device, "device_name": dev_name, "spatial": sp_rec,
        "n_genes": int(st_data.n_vars), "n_zero_count_ref_cells_dropped": n_zero_ref,
        "n_zero_count_query_cells": n_zero_q, "zero_count_ref_cells_dropped": zero_ids,
        "training_labels": {"key": src_key or label, "n_classes": len(train_types),
                            "recoded_to_reference_types": bool(src_key)},
        "condscvi_epochs_run": len(sc_model.history.get("elbo_train", [])),
        "destvi_epochs_run": len(st_model.history.get("elbo_train", [])),
        "elbo_train_last": {"condscvi": _last(sc_model, "elbo_train"), "destvi": _last(st_model, "elbo_train")},
        "adapter_peak_gpu_alloc_mib": H.peak_gpu_mib(),
        "timings_s": {"load": round(t_load - t0, 1), "condscvi": round(t_sc - t_load, 1),
                      "destvi": round(t_st - t_sc, 1)}}))
    rio.write_outputs(args.out, pred, probs_df=probs, native_df=native, versions=versions)


if __name__ == "__main__":
    main()
