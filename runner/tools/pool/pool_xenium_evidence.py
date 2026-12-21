"""Evidence tables for pairing the Pool Xenium spinal cord data with the MERFISH data (truth labels only; no
method is run and no accuracy is computed).

Inputs (read-only):
  --merfish-h5ad       the MERFISH object (MERFISH_spinal_cord_resolved_0718.h5ad, docs/datasets.md);
  --pool-metadata-dir  the exported metadata of the Pool Xenium objects (metadata_{chol,GABA,glut}_xenium.csv);
  --rdir               the per-type and per-cell tables that pool_xenium_inspect_seurat.R (with
                       pool_xenium_summarise_types.R) and pool_xenium_shared_counts.R write from the three
                       Xenium Seurat objects (prefixes glut_xenium, gaba_xenium, chol_xenium and glut, gaba, chol).
Outputs in --out-dir (pool_xenium_* and label_map_pool_xenium_PROPOSAL.csv). The later steps read four of them:
shared_genes_merfish_pool_xenium.txt (the 143 genes on both panels), pool_xenium_neuron_types.csv (each Pool
neuron_type with its group and cell count), pool_xenium_sections.csv (slide, run, segment, animal and sex of each
Xenium section) and label_map_pool_xenium_PROPOSAL.csv (of which pool_map_builder.py uses only the MERFISH type
list and the non-neuronal flag).

The L2 classes in the PROPOSAL file come from a first, automatic rule: within a neurotransmitter class, link each
MERFISH neuronal type to its best-correlated Pool group and each Pool group to its best-correlated MERFISH type
when the correlation is >= 0.5; the classes are the connected components. The correlation is between type-level
detection profiles on the shared genes (z-scored per gene within each platform; genes with SD >= 0.02 across
types on both platforms). The classes used in the paper come instead from the expert dictionary
(pool_map_builder.py).
"""
import argparse, json, os, re
import numpy as np, pandas as pd, scipy.sparse as sp, anndata as ad

NONNEU = ["Schwann cell", "astrocyte-1", "astrocyte-2", "endothelial", "ependymal", "meninges-1", "meninges-2", "meninges-3",
          "microglia", "oligodendrocyte precursor cell", "oligodendrocyte progenitor-1", "oligodendrocyte progenitor-2",
          "oligodendrocyte-1", "oligodendrocyte-2", "pericyte", "peripheral glia"]
BATCHES = ["20240503", "20240415"]   # the two MERFISH batches used in the benchmark
THR = 0.5


def m_class(t):          # MERFISH neurotransmitter class, from the type name (L1)
    if t in NONNEU: return None
    if "-ex-" in t: return "EXC"
    if t == "VH-in-Chat": return "CHIN"
    if "-in-" in t: return "INH"
    return {"alpha motoneuron": "SKMN", "beta motoneuron": "SKMN", "gamma motoneuron": "SKMN",
            "visceral motoneuron": "VMN", "cholinergic interneuron": "CHIN"}[t]


def p_class(g):          # Pool group -> L1
    if g.startswith("CHOL-GABA"): return "CHIN"
    if g.startswith("GLUT"): return "EXC"
    if g.startswith("GABA"): return "INH"
    return {"CHOL_aMN_Vipr2": "SKMN", "CHOL_gMN_Col27a1": "SKMN", "CHOL_gsMN_Prkcd": "SKMN",
            "CHOL_vMN_Vwa5b1": "VMN", "CHOL_IN": "CHIN"}[g]


def compat(a, b):        # L2 links only within a class; the three cholinergic classes are linked as one set
    ch = {"SKMN", "VMN", "CHIN"}
    return a == b or (a in ch and b in ch)


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--rdir", required=True)
    ap.add_argument("--merfish-h5ad", required=True); ap.add_argument("--pool-metadata-dir", required=True)
    ap.add_argument("--out-dir", required=True); a = ap.parse_args()
    R, MER, POOL, EV = a.rdir, a.merfish_h5ad, a.pool_metadata_dir, a.out_dir
    facts = {}
    # ---------------- genes
    xen = [l.strip() for l in open(f"{R}/chol_xenium_features_RNA.txt")]
    for n in ["gaba", "glut"]:
        assert [l.strip() for l in open(f"{R}/{n}_xenium_features_RNA.txt")] == xen
    ad_ = ad.read_h5ad(MER)
    mgenes = list(ad_.var_names)
    shared = sorted(set(mgenes) & set(xen))
    facts["genes"] = {"merfish_panel": len(mgenes), "xenium_analytical": len(xen), "xenium_panel_paper": 480,
                      "shared": len(shared), "shared_case_insensitive": len({g.lower() for g in mgenes} & {g.lower() for g in xen})}
    open(f"{EV}/shared_genes_merfish_pool_xenium.txt", "w").write("\n".join(shared) + "\n")
    # ---------------- MERFISH cells
    o = ad_.obs; t = o["MERFISH cell type annotation"].astype(str)
    X = ad_.X.tocsr() if sp.issparse(ad_.X) else sp.csr_matrix(ad_.X)
    gi = [mgenes.index(g) for g in shared]
    m = pd.DataFrame({"type": t.values, "section": o["Section ID"].astype(str).values, "batch": o["Datasets"].astype(str).values,
                      "mouse": o["Mouse ID"].astype(str).values, "level": o["Axial level"].astype(str).values,
                      "sc": np.asarray(X[:, gi].sum(1)).ravel()})
    m["neuron"] = ~m.type.isin(NONNEU)
    neu = sorted(set(t) - set(NONNEU))
    Mdet = pd.DataFrame({ty: np.asarray((X[(t == ty).values][:, gi] > 0).mean(0)).ravel() for ty in neu}, index=shared).T
    # ---------------- Pool groups
    G = pd.concat([pd.read_csv(f"{R}/{n}_xenium_group_detfrac.csv", index_col=0) for n in ["glut", "gaba", "chol"]])[shared]
    types = pd.concat([pd.read_csv(f"{R}/{n}_xenium_types.csv").assign(object=n) for n in ["glut", "gaba", "chol"]])
    types.to_csv(f"{EV}/pool_xenium_neuron_types.csv", index=False)
    (Mdet * 100).round(1).to_csv(f"{EV}/pool_xenium_marker_detection_merfish_types.csv")
    (G * 100).round(1).to_csv(f"{EV}/pool_xenium_marker_detection_pool_groups.csv")
    # ---------------- correlation evidence and the L2 rule
    inf = [g for g in shared if Mdet[g].std() >= 0.02 and G[g].std() >= 0.02]
    z = lambda D: (D - D.mean()) / D.std()
    zM, zG = z(Mdet[inf]), z(G[inf])
    Cm = np.corrcoef(np.vstack([zM.values, zG.values]))[:len(zM), len(zM):]
    C = pd.DataFrame(Cm, index=zM.index, columns=zG.index)
    C.round(4).to_csv(f"{EV}/pool_xenium_labelmap_evidence_corr.csv")
    facts["labelmap_evidence"] = {"informative_genes": len(inf), "threshold": THR}
    edges = []
    for ty in C.index:
        s = C.loc[ty][[g for g in C.columns if compat(m_class(ty), p_class(g))]]
        if s.max() >= THR: edges.append((ty, s.idxmax(), round(float(s.max()), 3), "merfish_best"))
    for g in C.columns:
        s = C[g][[ty for ty in C.index if compat(m_class(ty), p_class(g))]]
        if s.max() >= THR: edges.append((s.idxmax(), g, round(float(s.max()), 3), "pool_best"))
    # connected components (union-find)
    par = {}
    def f(x):
        par.setdefault(x, x)
        while par[x] != x: par[x] = par[par[x]]; x = par[x]
        return x
    for ty, g, _, _ in edges: par[f(("M", ty))] = f(("P", g))
    comps = {}
    for ty, g, _, _ in edges:
        for node in [("M", ty), ("P", g)]: comps.setdefault(f(node), set()).add(node)
    comp_list = sorted(comps.values(), key=lambda c: (min(p_class(x[1]) if x[0] == "P" else m_class(x[1]) for x in c),
                                                      sorted(x[1] for x in c if x[0] == "P")[0]))
    l2 = {}
    for i, c in enumerate(comp_list, 1):
        pg = sorted(x[1] for x in c if x[0] == "P"); mt = sorted(x[1] for x in c if x[0] == "M")
        name = f"L2_{i:02d}_" + "+".join(re.sub(r"^(GLUT|GABA|CHOL-GABA|CHOL)_", "", g) for g in pg)
        for x in c: l2[x] = name
    rows = []
    for ty in sorted(set(t)):
        if ty in NONNEU:
            rows.append(dict(platform="MERFISH", label=ty, L1="(excluded: non-neuronal)", L2="(excluded: non-neuronal)", best_match="", r=np.nan, rule="neurons-only shared cell filter"))
            continue
        cand = C.loc[ty][[g for g in C.columns if compat(m_class(ty), p_class(g))]]
        rows.append(dict(platform="MERFISH", label=ty, L1=m_class(ty), L2=l2.get(("M", ty), "(unmatched)"), best_match=cand.idxmax(), r=round(float(cand.max()), 3),
                         rule="L1 from the type name; L2 by the correlation rule"))
    for g in C.columns:
        cand = C[g][[ty for ty in C.index if compat(m_class(ty), p_class(g))]]
        rows.append(dict(platform="Pool_Xenium", label=g, L1=p_class(g), L2=l2.get(("P", g), "(unmatched)"), best_match=cand.idxmax(), r=round(float(cand.max()), 3),
                         rule="level = groups (all neuron_type of the group inherit its class)"))
    LM = pd.DataFrame(rows)
    # name-marker evidence: marker genes in the label names that are among the shared genes, with their detection (%)
    # in the label and in the matched labels of the same L2 class on the other platform
    def name_genes(lbl, platform):
        if platform == "MERFISH":
            core = re.sub(r"^(DH|DM|M|MV|VH)-(ex|in)-", "", lbl)
            parts = core.split("/")
        else:
            parts = re.sub(r"^(GLUT|GABA|CHOL-GABA|CHOL)_", "", lbl).replace("-", "_").split("_")
        return [p for p in parts if p in shared]
    ev = []
    for _, r in LM.iterrows():
        if r.L2.startswith("("):
            other = []
        else:
            other = LM[(LM.L2 == r.L2) & (LM.platform != r.platform)].label.tolist()
        gs = name_genes(r.label, r.platform)
        own = Mdet if r.platform == "MERFISH" else G
        oth = G if r.platform == "MERFISH" else Mdet
        txt = []
        for g in gs:
            s = f"{g}: {100 * own.loc[r.label, g]:.0f}%" if r.label in own.index else f"{g}: n/a"
            if other:
                s += " vs " + ", ".join(f"{o} {100 * oth.loc[o, g]:.0f}%" for o in other if o in oth.index)
            txt.append(s)
        ev.append("; ".join(txt) if txt else "(no name marker among the shared genes)")
    LM["name_marker_detection"] = ev
    LM.to_csv(f"{EV}/label_map_pool_xenium_PROPOSAL.csv", index=False)
    pd.DataFrame(edges, columns=["merfish_type", "pool_group", "r", "edge_from"]).to_csv(f"{EV}/pool_xenium_labelmap_edges.csv", index=False)
    mapM = LM[LM.platform == "MERFISH"].set_index("label"); mapP = LM[LM.platform == "Pool_Xenium"].set_index("label")
    facts["label_map"] = {"L1_classes": sorted(LM.L1[~LM.L1.str.startswith("(")].unique().tolist()),
                          "L2_n_classes": len(comp_list),
                          "L2_unmatched_merfish": mapM.index[mapM.L2 == "(unmatched)"].tolist(),
                          "L2_unmatched_pool_groups": mapP.index[mapP.L2 == "(unmatched)"].tolist(),
                          "merfish_neuronal_types": len(neu), "merfish_nonneuronal_types": len(NONNEU), "pool_groups": int(len(G)),
                          "pool_neuron_types": int(len(types))}
    # ---------------- MERFISH counts and losses
    mb = m[m.batch.isin(BATCHES)]
    fm = {}
    for b in BATCHES:
        d = mb[mb.batch == b]; dn = d[d.neuron]
        fm[b] = {"sections": int(d.section.nunique()), "cells": int(len(d)), "neurons": int(len(dn)),
                 "neurons_L2_unmatched": int(dn.type.map(mapM.L2).eq("(unmatched)").sum()),
                 "shared_counts_median_neurons": float(dn.sc.median()),
                 **{f"neurons_shared_ge{k}": int((dn.sc >= k).sum()) for k in [1, 3, 5, 10]}}
    alln = m[m.neuron]
    fm["all_batches"] = {"sections": int(m.section.nunique()), "cells": int(len(m)), "neurons": int(len(alln)),
                         "shared_counts_median_neurons": float(alln.sc.median())}
    facts["merfish"] = fm
    # ---------------- Pool cells
    P = pd.concat([pd.read_csv(f"{R}/{n}_cell_shared_counts.csv.gz").assign(obj=n) for n in ["glut", "gaba", "chol"]])
    P["key"] = P.source + ":" + P.cell.str.replace(r"(-1)(_\d+)+$", r"\1", regex=True)
    P["L1"] = P.groups.map(mapP.L1); P["L2"] = P.groups.map(mapP.L2)
    assert P.L1.notna().all()
    k = P.groupby("key").agg(nobj=("obj", "size"), L1s=("L1", lambda v: len(set(v))), L2s=("L2", lambda v: len(set(v))))
    dup = k[k.nobj > 1]
    P["run"] = P.source.str[:2]
    fp = {"rows": int(len(P)), "unique_cells": int(P.key.nunique()), "cells_in_2_objects": int((k.nobj == 2).sum()),
          "cells_in_3_objects": int((k.nobj == 3).sum()),
          "dup_consistent_L1": int((dup.L1s == 1).sum()), "dup_consistent_L2": int((dup.L2s == 1).sum()),
          "shared_counts_median_by_object": P.groupby("obj").shared_counts.median().to_dict(),
          **{f"rows_shared_ge{kk}": int((P.shared_counts >= kk).sum()) for kk in [1, 3, 5, 10]},
          "rows_L2_unmatched": int((P.L2 == "(unmatched)").sum())}
    u = P.drop_duplicates("key")
    fp["unique_by_run"] = u.groupby("run").size().to_dict()
    facts["pool"] = fp
    # ---------------- per-class composition (whole data, for the record; no split is drawn here)
    comp = pd.DataFrame({
        "MERFISH_0415": mb[(mb.batch == "20240415") & mb.neuron].type.map(mapM.L2).value_counts(),
        "MERFISH_0503": mb[(mb.batch == "20240503") & mb.neuron].type.map(mapM.L2).value_counts(),
        "Pool_rows": P.L2.value_counts()}).fillna(0).astype(int)
    comp.to_csv(f"{EV}/pool_xenium_L2_composition.csv")
    compL1 = pd.DataFrame({
        "MERFISH_0415": mb[(mb.batch == "20240415") & mb.neuron].type.map(mapM.L1).value_counts(),
        "MERFISH_0503": mb[(mb.batch == "20240503") & mb.neuron].type.map(mapM.L1).value_counts(),
        "Pool_rows": P.L1.value_counts()}).fillna(0).astype(int)
    compL1.to_csv(f"{EV}/pool_xenium_L1_composition.csv")
    # ---------------- sections table (from the exported metadata)
    secs = []
    for n in ["chol", "GABA", "glut"]:
        d = pd.read_csv(f"{POOL}/metadata_{n}_xenium.csv", index_col=0, usecols=lambda c: c in ["Unnamed: 0", "", "full_identity", "source", "anatomy", "animal", "Sex"])
        secs.append(d.assign(obj=n))
    D = pd.concat(secs)
    st = D.groupby("full_identity").agg(slide=("source", "first"), anatomy=("anatomy", "first"), animal=("animal", "first"), sex=("Sex", "first"),
                                        n_rows=("obj", "size"), n_glut=("obj", lambda v: int((v == "glut").sum())),
                                        n_gaba=("obj", lambda v: int((v == "GABA").sum())), n_chol=("obj", lambda v: int((v == "chol").sum())))
    st["run"] = st.slide.str[:2]
    st.to_csv(f"{EV}/pool_xenium_sections.csv")
    facts["pool_sections"] = {"n": int(len(st)), "by_anatomy": st.anatomy.value_counts().to_dict(), "animals": int(st.animal.nunique()),
                              "slides": int(st.slide.nunique()), "runs": int(st.run.nunique()),
                              "neurons_per_section_median": float(st.n_rows.median()), "min": int(st.n_rows.min()), "max": int(st.n_rows.max())}
    json.dump(facts, open(f"{EV}/pool_xenium_labelmap_facts.json", "w"), indent=1, default=str)
    print(json.dumps(facts, indent=1, default=str)[:6000])
    print(comp.to_string()); print(compL1.to_string())


if __name__ == "__main__":
    main()
