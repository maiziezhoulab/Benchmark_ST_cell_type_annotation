# cell2l_pipeline.py
import os, json, warnings, argparse
import numpy as np
import pandas as pd
import scanpy as sc
import scipy.sparse as sp
import torch
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
import re
from sklearn.metrics import adjusted_rand_score, v_measure_score

import cell2location as c2l
from cell2location.models import RegressionModel, Cell2location
from cell2location.models.simplified._cell2location_v3_no_mg_module import (
    LocationModelLinearDependentWMultiExperimentLocationBackgroundNormLevelNoMGPyroModel
)

def parse_args():
    p = argparse.ArgumentParser(description="Cell2Location pipeline (train on reference sections, map a held-out section).")
    p.add_argument("--h5ad", required=True)
    p.add_argument("--section_col", default="Section ID")
    p.add_argument("--label_col",   default="MERFISH cell type annotation")
    p.add_argument("--spatial_key", default="spatial")
    p.add_argument("--train_sections", required=True, help="Comma-separated list")
    p.add_argument("--test_section",   required=True)
    p.add_argument("--outdir",         required=True)
    p.add_argument("--max_epochs_ref", type=int, default=50)
    p.add_argument("--max_epochs_map", type=int, default=300)
    p.add_argument("--n_cells_per_location", type=float, default=1.0)
    p.add_argument("--detection_alpha", type=float, default=50.0)
    p.add_argument("--eps_sig", type=float, default=1e-8)
    p.add_argument("--min_sig_colsum", type=float, default=1e-5)
    p.add_argument("--seed", type=int, default=1)
    return p.parse_args()

def _libsize_stats(ad):
    if sp.issparse(ad.X):
        libs = np.asarray(ad.X.sum(axis=1)).ravel()
    else:
        libs = ad.X.sum(axis=1)
    return {
        "min": float(np.min(libs)),
        "p1":  float(np.percentile(libs, 1)),
        "median": float(np.median(libs)),
        "mean": float(np.mean(libs)),
        "p99": float(np.percentile(libs, 99)),
        "max": float(np.max(libs)),
        "zeros": int(np.sum(libs == 0)),
        "n": int(libs.shape[0]),
    }

def main():
    args = parse_args()

    H5AD_PATH = args.h5ad
    SECTION_COL = args.section_col
    LABEL_COL   = args.label_col
    OUTDIR      = args.outdir

    MAX_EPOCHS_REF = args.max_epochs_ref
    MAX_EPOCHS_MAP = args.max_epochs_map

    N_CELLS_PER_LOCATION = args.n_cells_per_location
    DETECTION_ALPHA = args.detection_alpha
    EPS_SIG = args.eps_sig
    MIN_SIG_COLSUM = args.min_sig_colsum
    SEED = args.seed

    TRAIN_SECTIONS = [s.strip() for s in args.train_sections.split(",") if s.strip()]
    TEST_SECTION = args.test_section

    os.makedirs(OUTDIR, exist_ok=True)
    sc.settings.verbosity = 2
    warnings.filterwarnings("ignore")
    torch.set_float32_matmul_precision("high")

    print("Loading MERFISH .h5ad …")
    adata_all = sc.read_h5ad(H5AD_PATH)
    for col in [SECTION_COL, LABEL_COL]:
        if col not in adata_all.obs.columns:
            raise KeyError(f"Expected obs['{col}'] not found in H5AD.")
    adata_all.obs[LABEL_COL] = adata_all.obs[LABEL_COL].astype("category")

    adata_sc = adata_all[adata_all.obs[SECTION_COL].isin(TRAIN_SECTIONS)].copy()
    adata_sp = adata_all[adata_all.obs[SECTION_COL] == TEST_SECTION].copy()
    if adata_sc.n_obs == 0 or adata_sp.n_obs == 0:
        raise ValueError("Train or test subset is empty. Check section names.")

    print(f"Training (reference) cells: {adata_sc.n_obs:,} | genes: {adata_sc.n_vars:,}")
    print(f"Test (target) cells:       {adata_sp.n_obs:,} | genes: {adata_sp.n_vars:,}")

    shared = adata_sc.var_names.intersection(adata_sp.var_names)
    adata_sc = adata_sc[:, shared].copy()
    adata_sp = adata_sp[:, shared].copy()
    print(f"Shared genes: {len(shared):,}")

    print("\n[Phase 1] Learning cell-type signatures (RegressionModel)…")
    RegressionModel.setup_anndata(
        adata_sc,
        batch_key=None,
        labels_key=LABEL_COL
    )
    ref_model = RegressionModel(adata_sc)
    ref_model.train(max_epochs=MAX_EPOCHS_REF)

    adata_sc = ref_model.export_posterior(
        adata_sc,
        sample_kwargs={"num_samples": 1000, "batch_size": 2048}
    )

    if "mod" in adata_sc.uns and "factor_names" in adata_sc.uns["mod"]:
        factor_names = list(adata_sc.uns["mod"]["factor_names"])
    else:
        factor_names = list(adata_sc.obs[LABEL_COL].cat.categories)
    prefixed = [f"means_per_cluster_mu_fg_{fn}" for fn in factor_names]

    sig_df = None
    if "means_per_cluster_mu_fg" in adata_sc.varm:
        mu = adata_sc.varm["means_per_cluster_mu_fg"]
        if isinstance(mu, pd.DataFrame):
            avail = [c for c in prefixed if c in mu.columns]
            if len(avail) > 0:
                sig_df = mu[avail].copy()
                sig_df.columns = [c.replace("means_per_cluster_mu_fg_", "") for c in sig_df.columns]
            else:
                mu_arr = np.asarray(mu)
                sig_df = pd.DataFrame(mu_arr, index=adata_sc.var_names, columns=factor_names[:mu_arr.shape[1]])
        else:
            mu_arr = np.asarray(mu)
            sig_df = pd.DataFrame(mu_arr, index=adata_sc.var_names, columns=factor_names[:mu_arr.shape[1]])

    if sig_df is None:
        avail = [c for c in prefixed if c in adata_sc.var.columns]
        if len(avail) > 0:
            sig_df = adata_sc.var[avail].copy()
            sig_df.index = adata_sc.var_names
            sig_df.columns = [c.replace("means_per_cluster_mu_fg_", "") for c in sig_df.columns]

    if sig_df is None:
        raise RuntimeError("Could not extract signatures from export_posterior output.")

    present_types = [ct for ct in sig_df.columns if (adata_sc.obs[LABEL_COL] == ct).sum() > 0]
    sig_df = sig_df[present_types]

    sig_df = sig_df.loc[adata_sp.var_names].astype(float)
    col_sums = sig_df.sum(axis=0)
    drop_zero = col_sums[col_sums == 0].index.tolist()
    if drop_zero:
        print(f"[DEBUG] Dropping {len(drop_zero)} signature columns with EXACTLY zero total sum:", drop_zero[:10], "...")
        sig_df = sig_df.drop(columns=drop_zero)

    cell_state_df = sig_df.copy()
    cell_state_df.T.to_csv(os.path.join(OUTDIR, "reference_signatures_celltype_by_gene.csv"))

    print("\n[Phase 2] Mapping held-out slice with Cell2location…")
    lib_stats = _libsize_stats(adata_sp)
    print("[DEBUG] Target libsize stats:", json.dumps(lib_stats, indent=2))
    print("[DEBUG] Signatures (genes × cell_types): shape", cell_state_df.shape)
    print("[DEBUG] Signatures per-type column sums (first 10):",
          {k: float(cell_state_df[k].sum()) for k in cell_state_df.columns[:10]})
    print("[DEBUG] Any entries <= EPS_SIG?", bool((cell_state_df.values <= EPS_SIG).any()))
    print("[DEBUG] detection_alpha =", DETECTION_ALPHA, "| N_cells_per_location =", N_CELLS_PER_LOCATION)

    if cell_state_df.shape[1] == 0:
        raise ValueError("No valid cell types left after filtering. Check TRAIN_SECTIONS and labels.")

    adata_sp = adata_sp[:, cell_state_df.index].copy()
    Cell2location.setup_anndata(adata_sp, batch_key=None)

    n_cells_scalar = float(N_CELLS_PER_LOCATION)
    print("[DEBUG] Using scalar N_cells_per_location:", n_cells_scalar)

    c2l_model = Cell2location(
        adata_sp,
        cell_state_df=cell_state_df,
        model_class=LocationModelLinearDependentWMultiExperimentLocationBackgroundNormLevelNoMGPyroModel,
        N_cells_per_location=n_cells_scalar,
        detection_alpha=float(DETECTION_ALPHA),
        w_sf_mean_var_ratio=5.0,
    )

    c2l_model.train(max_epochs=MAX_EPOCHS_MAP)

    adata_sp = c2l_model.export_posterior(
        adata_sp,
        sample_kwargs={"num_samples": 1000, "batch_size": 1024}
    )

    def _safe_cols(cols):
        used = set()
        new_cols = []
        mapping = {}
        for c in cols:
            s = re.sub(r"[^A-Za-z0-9_.:\-]", "_", str(c))
            base = s
            i = 2
            while s in used:
                s = f"{base}_{i}"
                i += 1
            used.add(s)
            new_cols.append(s)
            if s != c:
                mapping[str(c)] = s
        return new_cols, mapping

    safe_map = {}

    for k, val in list(adata_sp.obsm.items()):
        if isinstance(val, pd.DataFrame):
            new_cols, mapping = _safe_cols(val.columns)
            if mapping:
                df = val.copy()
                df.columns = new_cols
                adata_sp.obsm[k] = df
                safe_map[f"obsm::{k}"] = mapping
                print(f"[SANITIZE] Renamed {len(mapping)} columns in obsm['{k}'] (e.g., {list(mapping.items())[:3]})")

    if any("/" in str(c) or "\\" in str(c) for c in adata_sp.var.columns):
        new_cols, mapping = _safe_cols(adata_sp.var.columns)
        if mapping:
            adata_sp.var = adata_sp.var.copy()
            adata_sp.var.columns = new_cols
            safe_map["var"] = mapping
            print(f"[SANITIZE] Renamed {len(mapping)} columns in .var")

    adata_sp.uns["h5ad_safe_name_map"] = safe_map

    mapped_path = os.path.join(OUTDIR, f"mapped_{TEST_SECTION}.h5ad")
    adata_sp.write_h5ad(mapped_path)
    print(f"Saved mapped AnnData → {mapped_path}")

    print("\n[Phase 3] Scoring predictions …")
    def _sanitize_name(s: str) -> str:
        return re.sub(r"[^A-Za-z0-9_.:\-]", "_", str(s))

    def _align_abundance_df_to_celltypes(W_df: pd.DataFrame, ct_names_raw: list):
        cols = list(map(str, W_df.columns))
        ct_set = set(ct_names_raw)
        if ct_set.issubset(cols):
            return W_df.loc[:, ct_names_raw].values, ct_names_raw

        suffix_by_col = {}
        for c in cols:
            m = re.search(r"w_sf_(.+)$", c)
            suffix_by_col[c] = m.group(1) if m else c

        san_to_raw = {_sanitize_name(ct): ct for ct in ct_names_raw}
        selected_cols, aligned_ct = [], []

        for ct in ct_names_raw:
            san = _sanitize_name(ct)
            match = next((col for col, suf in suffix_by_col.items() if suf == san), None)
            if match is not None:
                selected_cols.append(match)
                aligned_ct.append(ct)

        if not selected_cols:
            for ct in ct_names_raw:
                match = next((col for col, suf in suffix_by_col.items() if suf == ct), None)
                if match is not None:
                    selected_cols.append(match)
                    aligned_ct.append(ct)

        if not selected_cols:
            raise ValueError(
                "Could not align abundance columns to cell types.\n"
                f"Example columns: {cols[:5]}\nExample cell types: {ct_names_raw[:5]}"
            )

        return W_df.loc[:, selected_cols].values, aligned_ct

    if "q05_cell_abundance_w_sf" in adata_sp.obsm:
        W_obj = adata_sp.obsm["q05_cell_abundance_w_sf"]; source_key = "q05_cell_abundance_w_sf"
    else:
        W_obj = adata_sp.obsm["means_cell_abundance_w_sf"]; source_key = "means_cell_abundance_w_sf"

    raw_ct_names = list(cell_state_df.columns)

    if isinstance(W_obj, pd.DataFrame):
        W, aligned_ct = _align_abundance_df_to_celltypes(W_obj, raw_ct_names)
    else:
        W = W_obj
        aligned_ct = raw_ct_names

    print(f"[ALIGN] abundance matrix shape: {W.shape} | matched cell types: {len(aligned_ct)} of {len(raw_ct_names)}")

    if W.size == 0:
        raise ValueError("Aligned abundance matrix is empty after column matching.")
    pred_idx = W.argmax(axis=1)
    pred_labels = pd.Categorical([aligned_ct[i] for i in pred_idx],
                                categories=adata_all.obs[LABEL_COL].cat.categories)

    adata_sp.obs["c2l_pred"] = pred_labels
    abund_df = pd.DataFrame(W, index=adata_sp.obs_names, columns=aligned_ct)
    abund_csv = os.path.join(OUTDIR, f"abundances_{TEST_SECTION}_{source_key}.csv")
    abund_df.to_csv(abund_csv)
    print(f"Saved abundances → {abund_csv}")

    print("\n[Phase 4] Accuracy and reports …")
    if LABEL_COL in adata_sp.obs.columns:
        y_true = adata_sp.obs[LABEL_COL].astype("category")
        y_pred = adata_sp.obs["c2l_pred"]

        acc = accuracy_score(y_true, y_pred)

        y_true_str = y_true.astype(str).values
        y_pred_str = y_pred.astype(str).values
        ari = adjusted_rand_score(y_true_str, y_pred_str)
        vms = v_measure_score(y_true_str, y_pred_str)

        print(f"\nAccuracy on {TEST_SECTION}: {acc:.4f}")
        print(f"ARI      on {TEST_SECTION}: {ari:.4f}")
        print(f"VMeasure on {TEST_SECTION}: {vms:.4f}")

        report = classification_report(y_true, y_pred, digits=3, zero_division=0)
        print("\nClassification report:\n", report)

        with open(os.path.join(OUTDIR, f"metrics_{TEST_SECTION}.json"), "w") as f:
            json.dump({"accuracy": float(acc), "ari": float(ari), "v_measure": float(vms)}, f, indent=2)

        labels_in_order = list(y_true.cat.categories)
        cm = confusion_matrix(y_true, y_pred, labels=labels_in_order)
        cm_df = pd.DataFrame(cm, index=labels_in_order, columns=labels_in_order)
        cm_path = os.path.join(OUTDIR, f"confusion_matrix_{TEST_SECTION}.csv")
        cm_df.to_csv(cm_path)
        print(f"Saved confusion matrix → {cm_path}")

        pred_table = pd.DataFrame({
            "cell_id": adata_sp.obs_names,
            "true": y_true_str,
            "pred": y_pred_str
        }).set_index("cell_id")
        pred_table.to_csv(os.path.join(OUTDIR, f"predictions_{TEST_SECTION}.csv"))
    else:
        print(f"Ground-truth '{LABEL_COL}' not found in test slice — skipping accuracy.")
    print("\nDONE.")

if __name__ == "__main__":
    main()
