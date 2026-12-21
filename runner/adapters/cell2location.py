#!/usr/bin/env python
"""cell2location adapter (cell2location 0.1.5, scvi-tools 1.3.3; environment runner/envs/c2l.*).

Reads the standard inputs (raw counts) and writes pred.csv, probs.csv, native.csv and versions.json.
It follows the documented cell2location workflow (tutorial "Mapping human lymph node cell types to
10X Visium with Cell2location", cell2location.readthedocs.io), not the original benchmark pipeline
described in cell2location/README.md:

  1. reference: filter_genes(cell_count_cutoff=5, cell_percentage_cutoff2=0.03, nonz_mean_cutoff=1.12)
     RegressionModel.setup_anndata(ref, batch_key=<sample>, labels_key=<type>[, categorical_covariate_keys])
     RegressionModel(ref).train(max_epochs=250)                 # batch_size 2500, lr 0.002 (defaults)
     export_posterior(ref, sample_kwargs={'num_samples': 1000, 'batch_size': 2500})
     inf_aver = varm['means_per_cluster_mu_fg'][...]; intersect genes with the query
  2. spatial: Cell2location.setup_anndata(query)
     Cell2location(query, cell_state_df=inf_aver, N_cells_per_location=N, detection_alpha=20)
     .train(max_epochs=30000, batch_size=None, train_size=1)
     export_posterior(query, sample_kwargs={'num_samples': 1000, 'batch_size': n_obs})
  3. pred.csv = argmax of obsm['q05_cell_abundance_w_sf'] (the standard output-to-label rule);
     probs.csv = q05 abundances; native.csv = argmax of the posterior means + diagnostics.

All values are in methods/cell2location.yaml; N_cells_per_location = 1 because every setting is at
single-cell resolution (the tutorial's 30 is for Visium spots). The seed is applied to
scvi.settings.seed, pyro.set_rng_seed and torch/numpy/random (the original pipeline's --seed had
no effect).
"""
import importlib.util
import pathlib
import sys
import time

_here = pathlib.Path(__file__).resolve().parent
# this file is called cell2location.py: drop its directory from sys.path so the package is imported
sys.path[:] = [q for q in sys.path if pathlib.Path(q or ".").resolve() != _here]
_s = importlib.util.spec_from_file_location("yf_py_helpers", _here / "_lib" / "yf_py_helpers.py")
H = importlib.util.module_from_spec(_s)
_s.loader.exec_module(H)
rio = H.load_rio()

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402


def _batch_key(adata, key, log):
    if not key:
        return None
    if key not in adata.obs.columns or adata.obs[key].nunique() < 2:
        log(f"batch key {key!r} absent or single-valued in the reference -> None")
        return None
    return key


def _obsm_frame(adata, key, factor_names):
    v = adata.obsm[key]
    arr = v.values if isinstance(v, pd.DataFrame) else np.asarray(v)
    return pd.DataFrame(arr, index=adata.obs_names, columns=[str(f) for f in factor_names])


def main():
    t0 = time.time()
    args = rio.parse_args()
    info = H.input_info(args.input)
    p, applied = H.resolve_setting_params(args.params, info["setting_id"], rio.log)
    device, dev_name = H.torch_setup(args.threads, want_gpu=True, log=rio.log)   # fails fast without CUDA
    import torch
    import pyro
    import scvi
    import cell2location
    from cell2location.models import RegressionModel, Cell2location
    from cell2location.utils.filtering import filter_genes
    scvi.settings.seed = args.seed           # the original pipeline's --seed had no effect; here it seeds every RNG
    pyro.set_rng_seed(args.seed)
    seeded = rio.set_seeds(args.seed, torch=True) + ["pyro"]
    acc = "gpu" if device.startswith("cuda") else "cpu"
    rio.log(f"seed {args.seed} -> {seeded}; accelerator {acc}; params {p}")

    ref, query, types = rio.load_inputs(args.input, shared_only=p["shared_only"])
    sp_rec = H.apply_spatial_mode(query, p.get("spatial_mode", "real"), rio.log)
    label = rio.LABEL_KEY
    ref.obs[label] = pd.Categorical(ref.obs[label].astype(str), categories=types)
    query_ids = query.obs_names.copy()
    t_load = time.time()

    # ---- 1. reference signatures -----------------------------------------------------------
    fg = p.get("filter_genes")
    n_genes_in = ref.n_vars
    if fg:
        selected = filter_genes(ref, **fg)
        ref = ref[:, selected].copy()
    rio.log(f"filter_genes {fg}: {n_genes_in} -> {ref.n_vars} genes")
    bkey = _batch_key(ref, p.get("ref_batch_key"), rio.log)
    cov = [c for c in (p.get("ref_categorical_covariate_keys") or []) if c in ref.obs.columns
           and ref.obs[c].nunique() > 1] or None
    RegressionModel.setup_anndata(adata=ref, batch_key=bkey, labels_key=label, categorical_covariate_keys=cov)
    mod = RegressionModel(ref)
    tr = dict(max_epochs=int(p["ref_max_epochs"]), batch_size=int(p["ref_batch_size"]),
              train_size=float(p["ref_train_size"]), lr=float(p["ref_lr"]), accelerator=acc)
    rio.log(f"RegressionModel(batch_key={bkey}, categorical_covariate_keys={cov}).train({tr})")
    mod.train(**tr)
    ref = mod.export_posterior(ref, sample_kwargs=dict(p["ref_sample_kwargs"]))
    fnames = list(ref.uns["mod"]["factor_names"])
    if "means_per_cluster_mu_fg" in ref.varm.keys():
        inf_aver = ref.varm["means_per_cluster_mu_fg"][[f"means_per_cluster_mu_fg_{i}" for i in fnames]].copy()
    else:
        inf_aver = ref.var[[f"means_per_cluster_mu_fg_{i}" for i in fnames]].copy()
    inf_aver.columns = fnames
    t_ref = time.time()

    # ---- 2. spatial mapping --------------------------------------------------------------------
    # tutorial: remove mitochondria-encoded genes from the spatial data before mapping (kept in obsm)
    n_mt, mt_genes = 0, []
    mt = p.get("drop_mt_genes") or {}
    if mt.get("regex"):
        is_mt = query.var_names.str.match(mt["regex"])
        n_mt = int(is_mt.sum())
        mt_genes = [str(g) for g in query.var_names[is_mt]]
        if n_mt:
            query.obsm["MT"] = query[:, is_mt].X.toarray() if hasattr(query.X, "toarray") else query[:, is_mt].X
            query = query[:, ~is_mt].copy()
    rio.log(f"drop_mt_genes {mt}: {n_mt} MT genes removed from the spatial data")
    intersect = np.intersect1d(query.var_names, inf_aver.index)
    query = query[:, intersect].copy()
    inf_aver = inf_aver.loc[intersect, :].copy()
    rio.log(f"spatial model on {len(intersect)} genes, {query.n_obs} locations, {inf_aver.shape[1]} types")
    Cell2location.setup_anndata(adata=query)
    mkw = dict(N_cells_per_location=float(p["N_cells_per_location"]), detection_alpha=float(p["detection_alpha"]))
    mkw.update(p.get("model_kwargs") or {})
    st = Cell2location(query, cell_state_df=inf_aver, **mkw)
    tr2 = dict(max_epochs=int(p["max_epochs"]), batch_size=p.get("batch_size"),
               train_size=float(p["train_size"]), lr=float(p["lr"]), accelerator=acc)
    rio.log(f"Cell2location({mkw}).train({tr2})")
    st.train(**tr2)
    skw = dict(p["sample_kwargs"])
    if skw.get("batch_size") in (None, "n_obs"):
        skw["batch_size"] = st.adata.n_obs
    query = st.export_posterior(query, sample_kwargs=skw)
    t_map = time.time()
    try:
        elbo = st.history_["elbo_train"]
        elbo_last = float(elbo.iloc[-1, 0])
    except Exception:  # noqa: BLE001
        elbo_last = None

    q05 = _obsm_frame(query, "q05_cell_abundance_w_sf", st.factor_names_).reindex(query_ids)
    means = _obsm_frame(query, "means_cell_abundance_w_sf", st.factor_names_).reindex(query_ids)
    lab, diag = H.argmax_labels(q05)
    lab_mean, _ = H.argmax_labels(means)
    native = diag.join(lab_mean.rename("pred_means_cell_abundance_w_sf"))
    native["q05_total_abundance"] = q05.sum(axis=1)
    n_q05_vs_means = int((lab.values != lab_mean.values).sum())
    pred = pd.DataFrame({"cell_id": q05.index, "pred_label": lab.values})

    versions = rio.package_versions("cell2location", "scvi-tools", "pyro-ppl", "torch", "scanpy", "lightning")
    versions.update(H.provenance(__file__, {
        "setting_id": info["setting_id"], "setting_overrides_applied": applied, "resolved_params": p,
        "seeded": seeded, "seed": args.seed, "device": device, "device_name": dev_name, "spatial": sp_rec,
        "ref_batch_key_used": bkey, "ref_categorical_covariates_used": cov,
        "n_mt_genes_dropped_spatial": n_mt, "mt_genes_dropped_spatial": mt_genes,
        "n_cells_q05_argmax_ne_means_argmax": n_q05_vs_means,
        "n_genes": {"shared": int(n_genes_in), "after_filter_genes": int(ref.n_vars),
                    "spatial_model": int(len(intersect))},
        "elbo_train_last": elbo_last, "adapter_peak_gpu_alloc_mib": H.peak_gpu_mib(),
        "timings_s": {"load": round(t_load - t0, 1), "reference_model": round(t_ref - t_load, 1),
                      "spatial_model": round(t_map - t_ref, 1)}}))
    rio.write_outputs(args.out, pred, probs_df=q05, native_df=native, versions=versions)


if __name__ == "__main__":
    main()
