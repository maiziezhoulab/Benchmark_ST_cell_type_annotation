#!/usr/bin/env python3
import argparse, numpy as np, pandas as pd, scanpy as sc

parser = argparse.ArgumentParser()
parser.add_argument("--h5ad", required=True)
parser.add_argument("--section", nargs="+", required=True, help="One or more training sections")
parser.add_argument("--annotation-col", default="MERFISH cell type annotation")
parser.add_argument("--normalize-ref", action="store_true",
                    help="Apply library-size normalize (1e4) + log1p")
parser.add_argument("--outdir", default="ref_train")
args = parser.parse_args()

ad = sc.read_h5ad(args.h5ad)
if "Section ID" not in ad.obs.columns:
    raise KeyError("obs['Section ID'] not found in h5ad.")
ad = ad[ad.obs["Section ID"].isin(args.section)].copy()

if args.annotation_col not in ad.obs.columns:
    raise KeyError(f"obs['{args.annotation_col}'] not found.")
labels = ad.obs[args.annotation_col].astype(str).copy()
labels.index = labels.index.astype(str)

# expression genes x cells (no binning: one cell == one 'spot')
X = ad.X.toarray() if hasattr(ad.X, "toarray") else ad.X
expr = pd.DataFrame(X, index=ad.obs_names, columns=ad.var_names).T  # genes x cells
expr.columns = expr.columns.astype(str)

if args.normalize_ref:
    ad_tmp = ad.copy()
    sc.pp.normalize_total(ad_tmp, target_sum=1e4)
    sc.pp.log1p(ad_tmp)
    Xn = ad_tmp.X.toarray() if hasattr(ad_tmp.X, "toarray") else ad_tmp.X
    expr = pd.DataFrame(Xn, index=ad_tmp.obs_names, columns=ad_tmp.var_names).T
    expr.columns = expr.columns.astype(str)

out = args.outdir.rstrip("/")
expr.to_csv(f"{out}/ref_sc_matrix.txt", sep="\t")
# 2-col labels: cell_id \t cell_type  (prevents any integer64 issues)
pd.DataFrame({"cell_id": labels.index, "cell_type": labels.values}) \
  .to_csv(f"{out}/ref_celltypes.txt", sep="\t", index=False, header=False)

print("Wrote:")
print(f"  {out}/ref_sc_matrix.txt   [genes x cells = {expr.shape[0]} x {expr.shape[1]}]")
print(f"  {out}/ref_celltypes.txt   [2 columns: cell_id, cell_type]")
