#!/usr/bin/env python
"""Build tiny synthetic standard-input dirs (SPEC layout) for the runner tests.

  derived/inputs/_synthetic/            ref 300 cells x 50 genes (5 types), query 100 cells x 50 genes
                                        (45 shared), mtx/, smoke/, manifest.json
  derived/inputs/_synthetic_corrupt/    same, then query.h5ad changed and a wrong md5 put in the manifest
  derived/inputs/_synthetic_truthleak/  same, but query.obs (and mtx/query_obs.csv) carries 'cell_type'
                                        (valid manifest), so it must be rejected
The truth of each goes to <truth_root>/<name>[/smoke]/query_truth.csv + truth_manifest.json (truth_root =
site.yaml paths.truth_root), never into the input dir. Called by run_tests.sh.

Usage: python runner/tests/make_synthetic.py [--root <repo>/derived/inputs] [--truth-root DIR]
"""
import argparse
import gzip
import importlib.util
import json
import shutil
import sys
from pathlib import Path

import anndata as ad
import numpy as np
import pandas as pd
import scipy.io
import scipy.sparse as sp

RUNNER = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(RUNNER))
import manifest as mf  # noqa: E402

_ts = importlib.util.spec_from_file_location("runner_truth", RUNNER / "common" / "truth.py")
T = importlib.util.module_from_spec(_ts)   # runner/common/truth.py (evaluation-side helper)
_ts.loader.exec_module(T)

TYPES = ["Astro", "Endo", "Micro", "Neuron_Exc", "Oligo"]
PROPS = [0.10, 0.15, 0.20, 0.25, 0.30]          # Oligo is the unique most frequent type


def simulate(rng, n_ref=300, n_query=100, n_genes_ref=50):
    genes_ref = [f"Gene{i:02d}" for i in range(1, n_genes_ref + 1)]
    genes_query = genes_ref[5:] + [f"QGene{i}" for i in range(1, 6)]   # 45 shared + 5 query-only
    all_genes = genes_ref + genes_query[-5:]
    base = rng.gamma(2.0, 1.0, size=len(all_genes))
    mu = {t: base * rng.lognormal(0, 1.0, size=len(all_genes)) for t in TYPES}

    def cells(n, prefix, sections):
        lab = rng.choice(TYPES, size=n, p=PROPS)
        if prefix == "ref":   # exact proportions so the majority type is certain
            lab = np.repeat(TYPES, [int(round(p * n)) for p in PROPS])[:n]
            rng.shuffle(lab)
        X = np.vstack([rng.poisson(mu[t]) for t in lab]).astype(np.int32)
        ids = [f"{prefix}_{sections[i % len(sections)]}:cell-{i:04d}" for i in range(n)]
        obs = pd.DataFrame({"section": [sections[i % len(sections)] for i in range(n)]}, index=ids)
        xy = rng.uniform(0, 1000, size=(n, 2))
        return X, lab, obs, xy

    Xr, lr, obr, xyr = cells(n_ref, "ref", ["S1", "S2", "S3"])
    Xq, lq, obq, xyq = cells(n_query, "q", ["Q1"])
    gi = {g: i for i, g in enumerate(all_genes)}
    ref = ad.AnnData(sp.csr_matrix(Xr[:, [gi[g] for g in genes_ref]]), obs=obr.assign(cell_type=lr),
                     var=pd.DataFrame(index=genes_ref))
    ref.obs["cell_type"] = ref.obs["cell_type"].astype("category")
    ref.obsm["spatial"] = xyr
    query = ad.AnnData(sp.csr_matrix(Xq[:, [gi[g] for g in genes_query]]), obs=obq,
                       var=pd.DataFrame(index=genes_query))
    query.obsm["spatial"] = xyq
    truth = pd.DataFrame({"cell_id": query.obs_names, "truth": lq})
    return ref, query, truth


def _obs_csv(a: ad.AnnData, path: Path):
    df = a.obs.copy()
    df.insert(0, "cell_id", a.obs_names)
    if "spatial" in a.obsm:
        xy = np.asarray(a.obsm["spatial"])
        df["spatial_x"], df["spatial_y"] = xy[:, 0], xy[:, 1]
    df.to_csv(path, index=False)


def write_truth(tdir: Path, truth, setting_id, query_md5):
    """Evaluation side: <truth_root>/<setting>[/smoke]/query_truth.csv + truth_manifest.json."""
    tdir.mkdir(parents=True, exist_ok=True)
    truth.to_csv(tdir / T.TRUTH_FILE, index=False)
    man = {"schema": "nbme-truth/1", "setting_id": setting_id, "note": "synthetic test data",
           "input": {"query_h5ad_md5": query_md5}, "files": {T.TRUTH_FILE: mf.file_entry(tdir / T.TRUTH_FILE)}}
    (tdir / T.TRUTH_MANIFEST).write_text(json.dumps(man, indent=1) + "\n")


def write_setting(d: Path, ref, query, truth, setting_id, with_smoke=True, rng=None, tdir=None):
    """Write the SPEC files for one input dir (and smoke/), then manifest.json; the truth goes to tdir."""
    if d.exists():
        shutil.rmtree(d)
    (d / "mtx").mkdir(parents=True)
    ref.write_h5ad(d / "ref.h5ad")
    query.write_h5ad(d / "query.h5ad")
    shared = [g for g in ref.var_names if g in set(query.var_names)]
    (d / "shared_genes.txt").write_text("\n".join(shared) + "\n")
    for who, a in (("ref", ref), ("query", query)):
        with gzip.open(d / "mtx" / f"{who}_counts.mtx.gz", "wb") as fh:   # genes x cells (10x orientation)
            scipy.io.mmwrite(fh, sp.csr_matrix(a.X).T.tocoo(), field="integer")
        (d / "mtx" / f"{who}_genes.tsv").write_text("\n".join(a.var_names) + "\n")
        (d / "mtx" / f"{who}_cells.tsv").write_text("\n".join(a.obs_names) + "\n")
        _obs_csv(a, d / "mtx" / f"{who}_obs.csv")
    if with_smoke:
        # stratified: 10 ref cells per type, first 30 query cells
        idx = np.concatenate([np.where(ref.obs["cell_type"] == t)[0][:10] for t in TYPES])
        q = query[:30].copy()
        write_setting(d / "smoke", ref[np.sort(idx)].copy(), q, truth.iloc[:30], setting_id + "/smoke",
                      with_smoke=False, tdir=tdir / "smoke")
    n = {"ref_cells": ref.n_obs, "ref_genes": ref.n_vars, "query_cells": query.n_obs,
         "query_genes": query.n_vars, "shared_genes": len(shared), "ref_types": int(ref.obs["cell_type"].nunique())}
    exporter = {"script": "runner/tests/make_synthetic.py",
                "sha256": mf.sha256_file(Path(__file__)), "git": None}
    man = mf.build_manifest(d, setting_id=setting_id, n=n, exporter=exporter, sources=[],
                            extra={"label_key": "cell_type", "note": "synthetic test data",
                                   "layout": {"version": 3, "note": "no evaluation data and no source locator "
                                                                    "in the input tree"}})
    write_truth(tdir, truth, setting_id, man["files"]["query.h5ad"]["md5"])
    mf.write_manifest(d, man)
    return man


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=str(RUNNER.parent / "derived" / "inputs"))
    ap.add_argument("--truth-root", help="default: site.yaml paths.truth_root")
    a = ap.parse_args()
    root = Path(a.root)
    troot = Path(a.truth_root) if a.truth_root else T.truth_root()
    rng = np.random.default_rng(20260926)
    ref, query, truth = simulate(rng)

    good = root / "_synthetic"
    write_setting(good, ref, query, truth, "_synthetic", tdir=troot / "_synthetic")
    print(f"wrote {good}  (ref {ref.shape}, query {query.shape}, types {TYPES})")

    # corrupted: data changed after export + a wrong md5 in the manifest
    bad = root / "_synthetic_corrupt"
    if bad.exists():
        shutil.rmtree(bad)
    shutil.copytree(good, bad)
    if (troot / "_synthetic_corrupt").exists():
        shutil.rmtree(troot / "_synthetic_corrupt")
    shutil.copytree(troot / "_synthetic", troot / "_synthetic_corrupt")
    q2 = ad.read_h5ad(bad / "query.h5ad")
    q2.X = q2.X.copy()
    q2.X.data[0] += 1
    q2.write_h5ad(bad / "query.h5ad")
    man = json.loads((bad / "manifest.json").read_text())
    man["setting_id"] = "_synthetic_corrupt"
    man["files"]["ref.h5ad"]["md5"] = "0" * 32
    (bad / "manifest.json").write_text(json.dumps(man, indent=2) + "\n")
    print(f"wrote {bad}  (query.h5ad modified after export, wrong md5 for ref.h5ad)")

    # truth leak: query carries cell_type (manifest is valid, so the rejection is about the truth)
    leak_q = query.copy()
    leak_q.obs["cell_type"] = pd.Categorical(truth["truth"].values)
    write_setting(root / "_synthetic_truthleak", ref, leak_q, truth, "_synthetic_truthleak",
                  tdir=troot / "_synthetic_truthleak")
    print(f"wrote {root / '_synthetic_truthleak'}  (query.obs has 'cell_type')")


if __name__ == "__main__":
    main()
