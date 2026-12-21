#!/usr/bin/env python3
import argparse, numpy as np, pandas as pd, scanpy as sc

def get_xy_from_anndata(adata, xcol=None, ycol=None, spatial_key=None):
    # Prefer obsm[spatial_key] if given
    if spatial_key:
        if spatial_key not in adata.obsm_keys():
            raise KeyError(f"obsm['{spatial_key}'] not found. obsm keys: {list(adata.obsm_keys())}")
        arr = adata.obsm[spatial_key]
        arr = np.asarray(arr)
        if arr.ndim != 2 or arr.shape[1] < 2:
            raise ValueError(f"obsm['{spatial_key}'] must be (N,2+) array; got {arr.shape}")
        return pd.DataFrame({"spot": adata.obs_names.astype(str),
                             "sdimx": arr[:,0], "sdimy": arr[:,1]})
    # Else fallbacks in obs
    if xcol and ycol:
        for c in (xcol, ycol):
            if c not in adata.obs.columns: raise KeyError(f"obs['{c}'] not found.")
        return pd.DataFrame({"spot": adata.obs_names.astype(str),
                             "sdimx": adata.obs[xcol].values,
                             "sdimy": adata.obs[ycol].values})
    for xc,yc in [("x","y"),("X","Y"),("sdimx","sdimy"),
                  ("X_centroid","Y_centroid"),("xcoord","ycoord"),
                  ("pxl_col_in_fullres","pxl_row_in_fullres")]:
        if xc in adata.obs.columns and yc in adata.obs.columns:
            return pd.DataFrame({"spot": adata.obs_names.astype(str),
                                 "sdimx": adata.obs[xc].values,
                                 "sdimy": adata.obs[yc].values})
    raise KeyError("Could not find coordinates. Provide --spatial-key or --xcol/--ycol.")

parser = argparse.ArgumentParser()
parser.add_argument("--h5ad", required=True)
parser.add_argument("--section", nargs="+", required=True)
parser.add_argument("--annotation-col", default="MERFISH cell type annotation")
parser.add_argument("--spatial-key", default="spatial")
parser.add_argument("--xcol", default=None); parser.add_argument("--ycol", default=None)
parser.add_argument("--outdir", default="work_cells")
args = parser.parse_args()

ad = sc.read_h5ad(args.h5ad)
if "Section ID" not in ad.obs.columns:
    raise KeyError("obs['Section ID'] not found in h5ad.")
ad = ad[ad.obs["Section ID"].isin(args.section)].copy()
ad.obs_names = ad.obs_names.astype(str)

# counts (genes x spots) with spot==cell_id
X = ad.X.toarray() if hasattr(ad.X, "toarray") else ad.X
counts = pd.DataFrame(X, index=ad.obs_names, columns=ad.var_names).T
counts.columns = counts.columns.astype(str)
counts.index.name = "gene"

# coordinates per spot (no binning; one row per cell)
coords = get_xy_from_anndata(ad, xcol=args.xcol, ycol=args.ycol, spatial_key=args.spatial_key)

# optional GT proportions: here it’s one-hot per cell (dominant type = its label)
if args.annotation_col not in ad.obs.columns:
    raise KeyError(f"obs['{args.annotation_col}'] not found.")
labels = ad.obs[args.annotation_col].astype(str).copy()
true_props = pd.get_dummies(labels)
true_props.index = ad.obs_names.astype(str)

out = args.outdir.rstrip("/")
counts.to_csv(f"{out}/giotto_counts.txt", sep="\t")                    # genes x spots
coords.to_csv(f"{out}/giotto_coords.txt", sep="\t", index=False)       # spot, sdimx, sdimy
true_props.to_csv(f"{out}/true_props.csv")                             # spot x CT one-hot

print("Wrote:")
print(f"  {out}/giotto_counts.txt   [genes x spots = {counts.shape[0]} x {counts.shape[1]}]")
print(f"  {out}/giotto_coords.txt   [rows = {coords.shape[0]}]")
print(f"  {out}/true_props.csv      [rows = {true_props.shape[0]}]")
