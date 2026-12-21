#!/usr/bin/env python
"""TACCO adapter (tacco 0.4.0.post1, in the environment of the original runs).

Method code copied from the original benchmark scripts in TACCO/: Mouse_TACCO.ipynb cell 2 (MERFISH),
MouseSpinal_scNucleus.ipynb cell 4 (snRNA), Kidney_TACCO.py, lymph_tacco.py, development_TACCO.py,
regeneration_TACCO.py:

    puck = make_float32(puck); ref = make_float32(ref)
    tc.tl.annotate(puck, ref, <label>, result_key='ClusterName', counts_location='X'
                   [, assume_valid_counts=True])        # method default 'OT'
    max_col = puck.obsm['ClusterName'].idxmax(axis=1)

Only input loading (common/io.py standard inputs, raw counts), output writing, seeding and the kidney
reference differ: the kidney reference pools the snRNA-seq nuclei of all six time points instead of the
query's time point. The lymph node script annotated log-normalised values; the standard inputs are raw
counts. Details in docs/methods/TACCO.md.
pred.csv = max_col (the rule of the published runs), probs.csv = obsm['ClusterName'] (TACCO's per-type
annotation weights), native.csv = max_val + tie/zero diagnostics. Deterministic.
"""
import importlib.util
import pathlib
import sys
import time

_here = pathlib.Path(__file__).resolve().parent
# this file is called tacco.py: drop its directory from sys.path so `import tacco` finds the package
sys.path[:] = [q for q in sys.path if pathlib.Path(q or ".").resolve() != _here]
_s = importlib.util.spec_from_file_location("yf_py_helpers", _here / "_lib" / "yf_py_helpers.py")
H = importlib.util.module_from_spec(_s)
_s.loader.exec_module(H)
rio = H.load_rio()

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import scipy.sparse as sp  # noqa: E402


def make_float32(adata):
    """As in the original notebooks/scripts (counts are already in X in the standard inputs)."""
    if adata.is_view:
        adata = adata.copy()
    if sp.issparse(adata.X):
        adata.X = adata.X.astype(np.float32)
    else:
        adata.X = np.asarray(adata.X, dtype=np.float32)
    return adata


def main():
    t0 = time.time()
    args = rio.parse_args()
    info = H.input_info(args.input)
    p, applied = H.resolve_setting_params(args.params, info["setting_id"], rio.log)
    seeded = rio.set_seeds(args.seed)          # TACCO is deterministic; the seed is recorded
    rio.log(f"seed {args.seed} -> {seeded}; params {p}")

    ref, query, types = rio.load_inputs(args.input, shared_only=p["shared_only"])
    sp_rec = H.apply_spatial_mode(query, p.get("spatial_mode", "real"), rio.log)
    label = rio.LABEL_KEY
    ref.obs[label] = pd.Categorical(ref.obs[label].astype(str), categories=types)
    puck = make_float32(query)
    ref = make_float32(ref)
    t_load = time.time()

    import tacco as tc
    kw = dict(p.get("annotate_kwargs") or {})
    rio.log(f"tc.tl.annotate(puck, ref, {label!r}, result_key='ClusterName', counts_location='X', **{kw})")
    tc.tl.annotate(puck, ref, label, result_key="ClusterName", counts_location="X", **kw)
    t_fit = time.time()

    tmp = puck.obsm["ClusterName"]
    if not isinstance(tmp, pd.DataFrame):
        tmp = pd.DataFrame(np.asarray(tmp), index=puck.obs_names, columns=types)
    tmp = tmp.reindex(puck.obs_names)
    tmp.columns = tmp.columns.astype(str)
    max_col, diag = H.argmax_labels(tmp)
    native = pd.DataFrame({"max_col": max_col, "max_val": tmp.max(axis=1)}, index=tmp.index)
    native = native.join(diag[["n_tied_max", "all_zero"]])
    pred = pd.DataFrame({"cell_id": tmp.index, "pred_label": max_col.values})

    versions = rio.package_versions("tacco", "scanpy")
    versions.update(H.provenance(__file__, {
        "setting_id": info["setting_id"], "setting_overrides_applied": applied, "resolved_params": p,
        "seeded": seeded, "seed": args.seed, "deterministic": True, "spatial": sp_rec,
        "n_genes_used": int(ref.n_vars),
        "timings_s": {"load": round(t_load - t0, 1), "annotate": round(t_fit - t_load, 1)}}))
    rio.write_outputs(args.out, pred, probs_df=tmp, native_df=native, versions=versions)


if __name__ == "__main__":
    main()
