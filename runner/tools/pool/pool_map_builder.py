#!/usr/bin/env python
"""pool_map_builder.py -- the cell type map between the Pool Xenium and the MERFISH spinal cord annotations.

Reads the expert dictionary (JSON: for each MERFISH neuronal type, the Pool groups it was compared with and
whether the experts agreed on the link), the 60 MERFISH types with their non-neuronal flag, and the 589 Pool
neuron_types with their group. Uses truth labels only: no method output and no accuracy.

Rules:
  * a link is a dictionary entry (MERFISH type -> Pool group) with group_agreed == true (32 links, 30 types and
    29 groups in the dictionary of the paper);
  * the L2 scoring classes are the connected components of the bipartite graph of the links (27 classes);
  * class name = "<types joined ' + '> <-> <groups joined ' + '>", both sides sorted case-sensitively (ASCII);
    the IDs K01..Knn follow the case-sensitive (ASCII) sort of the class names;
  * L1 (5 classes) comes from the names of the MERFISH types of the class (EXC/INH/SKMN/VMN/CHIN) and is checked
    against the prefixes of the Pool groups;
  * every Pool neuron_type inherits its group's class (--subtype-rule inherit, the rule of the paper). The
    alternative --subtype-rule unmatch_reassigned sets to "(unmatched)" the subtypes that the dictionary lists
    only under a non-agreed link of an unmatched type; the paper does not use it;
  * MERFISH non-neuronal types (16) -> "(non-neuronal)" (removed from every input); unmatched neuronal types and
    unmatched groups (and their neuron_types) -> "(unmatched)";
  * q4_listed (Pool neuron_type rows): the neuron_type is listed under an agreed link of its own K-class. These
    cells form the subtype-restricted sensitivity check. The four subtypes that the dictionary lists only under
    non-agreed links are FALSE.

Outputs in --out-dir: label_map_pool_xenium.csv (one row per label), label_map_pool_xenium_classes.csv (one row
per class) and label_map_pool_xenium.meta.json (input sha256 and counts). Map columns:
  platform,level,label,group,L2_class,L2_class_name,L1_class,status,dict_links,q4_listed,note

The script never overwrites an existing file. If the environment variable POOL_FROZEN_DIR is set, it writes into
that folder only when --freeze is given (a guard for the copy that the later steps read).

Usage:
  python -I pool_map_builder.py --out-dir <dir> --json <dictionary.json> --merfish-types <proposal.csv>
         --pool-neuron-types <neuron_types.csv> [--freeze] [--expect-sha256 ...]
         [--subtype-rule inherit|unmatch_reassigned]
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import sys
from collections import defaultdict
from pathlib import Path

# Optional protected output folder (see the module docstring); unset means no guard.
EVIDENCE = Path(os.environ["POOL_FROZEN_DIR"]) if os.environ.get("POOL_FROZEN_DIR") else None
# sha256 of the expert dictionary used for the paper (version 1.2, agreed links); --expect-sha256 overrides it
DEFAULT_JSON_SHA256 = "44dd554d109738dc84501038e6de8c56c689aca8f6a52b6b7ebc0dddf9a80dab"
OUT_CSV = "label_map_pool_xenium.csv"
OUT_CLASSES = "label_map_pool_xenium_classes.csv"
OUT_META = "label_map_pool_xenium.meta.json"
UNMATCHED = "(unmatched)"
NONNEURONAL = "(non-neuronal)"
L1_ORDER = ["EXC", "INH", "SKMN", "VMN", "CHIN"]
COLUMNS = ["platform", "level", "label", "group", "L2_class", "L2_class_name", "L1_class", "status", "dict_links",
           "q4_listed", "note"]


def sha256_file(p) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as fh:
        for b in iter(lambda: fh.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def l1_of_merfish_type(t: str) -> str:
    """L1 class of a neuronal MERFISH type from its name (same rule as m_class in pool_xenium_evidence.py)."""
    if "-ex-" in t:
        return "EXC"
    if t == "VH-in-Chat":
        return "CHIN"
    if "-in-" in t:
        return "INH"
    fixed = {"alpha motoneuron": "SKMN", "beta motoneuron": "SKMN", "gamma motoneuron": "SKMN",
             "visceral motoneuron": "VMN", "cholinergic interneuron": "CHIN"}
    if t not in fixed:
        raise ValueError(f"no L1 name rule for MERFISH type {t!r}")
    return fixed[t]


def l1_of_pool_group(g: str) -> str:
    """L1 class of a Pool group from its prefix (same rule as p_class in pool_xenium_evidence.py)."""
    if g.startswith("CHOL-GABA"):
        return "CHIN"
    if g.startswith("GLUT"):
        return "EXC"
    if g.startswith("GABA"):
        return "INH"
    fixed = {"CHOL_aMN_Vipr2": "SKMN", "CHOL_gMN_Col27a1": "SKMN", "CHOL_gsMN_Prkcd": "SKMN",
             "CHOL_vMN_Vwa5b1": "VMN", "CHOL_IN": "CHIN"}
    if g not in fixed:
        raise ValueError(f"no L1 rule for Pool group {g!r}")
    return fixed[g]


def read_merfish_types(path):
    """[(type, neuronal: bool)] from the MERFISH rows of label_map_pool_xenium_PROPOSAL.csv (written by
    pool_xenium_evidence.py); non-neuronal types have L1 '(excluded: non-neuronal)'. Only the type list and this
    flag are used, not the proposed classes."""
    out = []
    with open(path, newline="") as fh:
        for r in csv.DictReader(fh):
            if r["platform"] == "MERFISH":
                out.append((r["label"], not r["L1"].startswith("(excluded")))
    return out


def read_pool_types(path):
    """{neuron_type: (group, n_rows)} from pool_xenium_neuron_types.csv (columns neuron_type,n,group,object)."""
    out = {}
    with open(path, newline="") as fh:
        for r in csv.DictReader(fh):
            if r["neuron_type"] in out:
                raise ValueError(f"duplicate neuron_type {r['neuron_type']}")
            out[r["neuron_type"]] = (r["group"], int(r["n"]))
    return out


def build(dictionary: dict, merfish_types, pool_types, subtype_rule="inherit"):
    """Return (rows, classes, facts). Pure function of its inputs (no file access)."""
    if subtype_rule not in ("inherit", "unmatch_reassigned"):
        raise ValueError(f"subtype_rule must be inherit|unmatch_reassigned, not {subtype_rule!r}")
    neuronal = [t for t, ok in merfish_types if ok]
    nonneu = [t for t, ok in merfish_types if not ok]
    if len(set(t for t, _ in merfish_types)) != len(merfish_types):
        raise ValueError("duplicate MERFISH type")
    groups_all = sorted({g for g, _ in pool_types.values()})
    for t in dictionary:
        if t not in neuronal:
            raise ValueError(f"dictionary type {t!r} is not a neuronal MERFISH type of the type list")
    # ---- links and their connected components (union-find over the nodes 'M:<type>' and 'P:<group>')
    links, entries = [], []
    for t, v in dictionary.items():
        for g, e in v["groups"].items():
            if g not in groups_all:
                raise ValueError(f"dictionary group {g!r} not among the Pool groups")
            for s in e.get("subtypes") or []:
                if pool_types.get(s, (None,))[0] != g:
                    raise ValueError(f"listed subtype {s!r} is not a neuron_type of group {g!r}")
            if e["group_agreed"] is True and e.get("expert_group_decision") != "agree":
                raise ValueError(f"{t} -> {g}: group_agreed true but decision {e.get('expert_group_decision')!r}")
            entries.append((t, g, e))
            if e["group_agreed"] is True:
                links.append((t, g, e))
    parent = {}

    def find(x):
        parent.setdefault(x, x)
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    for t, g, _ in links:
        a, b = find("M:" + t), find("P:" + g)
        if a != b:
            parent[a] = b
    comps = defaultdict(set)
    for t, g, _ in links:
        comps[find("M:" + t)].update({"M:" + t, "P:" + g})
    named = []
    for members in comps.values():
        ms = sorted(m[2:] for m in members if m.startswith("M:"))
        ps = sorted(m[2:] for m in members if m.startswith("P:"))
        named.append((" + ".join(ms) + " <-> " + " + ".join(ps), ms, ps))
    named.sort(key=lambda x: x[0])      # Python str sort = case-sensitive code-point (ASCII) order
    width = max(2, len(str(len(named))))
    cls_of_m, cls_of_g, classes = {}, {}, []
    for i, (name, ms, ps) in enumerate(named, 1):
        kid = f"K{i:0{width}d}"
        l1s = {l1_of_merfish_type(t) for t in ms}
        l1p = {l1_of_pool_group(g) for g in ps}
        if len(l1s) != 1 or l1s != l1p:
            raise ValueError(f"{kid} {name}: L1 not consistent (types {l1s}, groups {l1p})")
        l1 = l1s.pop()
        ln = [(t, g, e) for t, g, e in links if t in ms]
        listed = sorted({s for _, _, e in ln for s in (e.get("subtypes") or [])})
        classes.append({"L2_class": kid, "L2_class_name": name, "L1_class": l1, "merfish_types": ms, "pool_groups": ps,
                        "links": [{"merfish_type": t, "pool_group": g, "role": e.get("role"),
                                   "confidence": e.get("confidence"), "overlap": e.get("overlap"),
                                   "r_group": e.get("r_group"), "pct_of_group": e.get("pct_of_group"),
                                   "pct_of_type": e.get("pct_of_type"),
                                   "subtypes_listed": len(e.get("subtypes") or []),
                                   "group_subtypes_total": e.get("group_subtypes_total")} for t, g, e in ln],
                        "listed_subtypes": listed})
        for t in ms:
            cls_of_m[t] = (kid, name, l1)
        for g in ps:
            cls_of_g[g] = (kid, name, l1)
    # ---- notes on the non-agreed entries (written to the dict_links and note columns)
    by_type = defaultdict(list)
    for t, g, e in entries:
        by_type[t].append(f"{g} [{e.get('role')}, {e.get('confidence')}, {e.get('expert_group_decision')}, "
                          f"agreed={e['group_agreed']}, subtypes {len(e.get('subtypes') or [])}/{e.get('group_subtypes_total')}]")
    nonagreed_listed = defaultdict(list)       # subtype -> [type (decision)] for subtypes listed under non-agreed links
    for t, g, e in entries:
        if e["group_agreed"] is not True:
            for s in e.get("subtypes") or []:
                nonagreed_listed[s].append(f"{t} (group {e.get('expert_group_decision')})")
    rows = []
    for t, ok in merfish_types:
        if not ok:
            rows.append({"platform": "MERFISH", "level": "type", "label": t, "group": "", "L2_class": NONNEURONAL,
                         "L2_class_name": "", "L1_class": NONNEURONAL, "status": "non-neuronal",
                         "dict_links": "", "q4_listed": "", "note": "removed from every input"})
            continue
        if t in cls_of_m:
            kid, name, l1 = cls_of_m[t]
            rows.append({"platform": "MERFISH", "level": "type", "label": t, "group": "", "L2_class": kid,
                         "L2_class_name": name, "L1_class": l1, "status": "matched", "dict_links": "; ".join(by_type[t]),
                         "q4_listed": "", "note": ""})
        else:
            note = ("in the dictionary, no agreed group link" if t in dictionary else "not in the dictionary")
            rows.append({"platform": "MERFISH", "level": "type", "label": t, "group": "", "L2_class": UNMATCHED,
                         "L2_class_name": "", "L1_class": UNMATCHED, "status": "unmatched",
                         "dict_links": "; ".join(by_type.get(t, [])), "q4_listed": "",
                         "note": note + " (reference cells removed; query cells unscored, counted as losses)"})
    links_of_group = defaultdict(list)
    for t, g, e in entries:
        links_of_group[g].append(f"{t} [{e.get('expert_group_decision')}, agreed={e['group_agreed']}]")
    for g in groups_all:
        kid, name, l1 = cls_of_g.get(g, (UNMATCHED, "", UNMATCHED))
        rows.append({"platform": "Pool_Xenium", "level": "group", "label": g, "group": g, "L2_class": kid,
                     "L2_class_name": name, "L1_class": l1, "status": "matched" if g in cls_of_g else "unmatched",
                     "dict_links": "; ".join(links_of_group.get(g, [])), "q4_listed": "", "note": ""})
    listed_by_class = {c["L2_class"]: set(c["listed_subtypes"]) for c in classes}
    reassigned = []
    for s in sorted(pool_types):
        g, n = pool_types[s]
        kid, name, l1 = cls_of_g.get(g, (UNMATCHED, "", UNMATCHED))
        status = "matched" if g in cls_of_g else "unmatched"
        note = "inherits its group's class" if g in cls_of_g else "group unmatched"
        if s in nonagreed_listed:
            where = ", ".join(nonagreed_listed[s])
            if g in cls_of_g:
                # one of the four subtypes listed only under a non-agreed link while its group is matched
                reassigned.append(s)
                if subtype_rule == "unmatch_reassigned":
                    kid, name, l1, status = UNMATCHED, "", UNMATCHED, "unmatched"
                    note = f"listed by the dictionary only under a non-agreed link of {where}: unmatched (alternative rule, not used)"
                else:
                    note = (f"listed by the dictionary under a non-agreed link of {where}; "
                            f"keeps its group's class")
            else:
                note = f"listed under a non-agreed link of {where}; its group has no agreed link, so unmatched under both options"
        q4 = kid in listed_by_class and s in listed_by_class[kid]
        rows.append({"platform": "Pool_Xenium", "level": "neuron_type", "label": s, "group": g, "L2_class": kid,
                     "L2_class_name": name, "L1_class": l1, "status": status, "dict_links": "",
                     "q4_listed": "TRUE" if q4 else ("FALSE" if status == "matched" else ""), "note": note})
    # ---- summary counts for the meta.json (label structure only)
    rows_by = defaultdict(int)
    listed_rows = 0
    for s, (g, n) in pool_types.items():
        k = next(r["L2_class"] for r in rows if r["level"] == "neuron_type" and r["label"] == s)
        rows_by[k] += n
        if k != UNMATCHED and s in listed_by_class.get(k, set()):
            listed_rows += n
    facts = {
        "n_links": len(links), "n_link_types": len({t for t, _, _ in links}), "n_link_groups": len({g for _, g, _ in links}),
        "n_classes": len(classes),
        "merfish_types": len(merfish_types), "merfish_neuronal": len(neuronal), "merfish_nonneuronal": len(nonneu),
        "merfish_matched": len(cls_of_m), "merfish_unmatched": len(neuronal) - len(cls_of_m),
        "pool_groups": len(groups_all), "pool_groups_matched": len(cls_of_g),
        "pool_groups_unmatched": len(groups_all) - len(cls_of_g), "pool_neuron_types": len(pool_types),
        "pool_neuron_types_matched": sum(1 for r in rows if r["level"] == "neuron_type" and r["status"] == "matched"),
        "pool_rows_total": sum(n for _, n in pool_types.values()),
        "pool_rows_matched": sum(v for k, v in rows_by.items() if k != UNMATCHED),
        "pool_rows_q4_listed": listed_rows,
        "pool_rows_by_class": {k: rows_by[k] for k in sorted(rows_by)},
        "subtypes_listed_under_nonagreed_links_of_matched_groups": sorted(reassigned),
        "subtype_rule": subtype_rule,
        "L1_of_class": {c["L2_class"]: c["L1_class"] for c in classes},
        "classes": {c["L2_class"]: c["L2_class_name"] for c in classes},
    }
    return rows, classes, facts


def write_outputs(out_dir: Path, rows, classes, meta, freeze=False):
    out_dir = Path(out_dir).resolve()
    if EVIDENCE is not None and (out_dir == EVIDENCE.resolve() or EVIDENCE.resolve() in out_dir.parents) and not freeze:
        raise PermissionError(f"refusing to write into {EVIDENCE} without --freeze (the map is written there only with --freeze)")
    out_dir.mkdir(parents=True, exist_ok=True)
    paths = [out_dir / OUT_CSV, out_dir / OUT_CLASSES, out_dir / OUT_META]
    for p in paths:
        if p.exists():
            raise FileExistsError(f"{p} exists; never overwritten")
    with open(paths[0], "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=COLUMNS, lineterminator="\n")
        w.writeheader()
        w.writerows(rows)
    ccols = ["L2_class", "L2_class_name", "L1_class", "merfish_types", "pool_groups", "n_links", "links",
             "listed_subtypes"]
    with open(paths[1], "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=ccols, lineterminator="\n")
        w.writeheader()
        for c in classes:
            w.writerow({"L2_class": c["L2_class"], "L2_class_name": c["L2_class_name"], "L1_class": c["L1_class"],
                        "merfish_types": " + ".join(c["merfish_types"]), "pool_groups": " + ".join(c["pool_groups"]),
                        "n_links": len(c["links"]),
                        "links": " | ".join(f"{l['merfish_type']} -> {l['pool_group']} ({l['role']}, {l['confidence']}, "
                                            f"overlap {l['overlap']}, r {l['r_group']}, pct_of_group {l['pct_of_group']}, "
                                            f"pct_of_type {l['pct_of_type']}, subtypes {l['subtypes_listed']}/"
                                            f"{l['group_subtypes_total']})" for l in c["links"]),
                        "listed_subtypes": ";".join(c["listed_subtypes"])})
    meta = dict(meta)
    meta["outputs_sha256"] = {p.name: sha256_file(p) for p in paths[:2]}
    paths[2].write_text(json.dumps(meta, indent=1, sort_keys=False) + "\n")
    return paths


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--freeze", action="store_true", help="allow writing into $POOL_FROZEN_DIR")
    ap.add_argument("--json", required=True)
    ap.add_argument("--expect-sha256", default=DEFAULT_JSON_SHA256)
    ap.add_argument("--merfish-types", required=True)
    ap.add_argument("--pool-neuron-types", required=True)
    ap.add_argument("--subtype-rule", default="inherit", choices=["inherit", "unmatch_reassigned"])
    ap.add_argument("--expect-classes", type=int, default=27, help="stop unless this many classes result (0 = no check)")
    a = ap.parse_args(argv)
    sha = sha256_file(a.json)
    if sha != a.expect_sha256:
        print(f"STOP: dictionary sha256 {sha} != expected {a.expect_sha256}", file=sys.stderr)
        return 3
    dictionary = json.loads(Path(a.json).read_text())
    mt, pt = read_merfish_types(a.merfish_types), read_pool_types(a.pool_neuron_types)
    rows, classes, facts = build(dictionary, mt, pt, a.subtype_rule)
    if a.expect_classes and facts["n_classes"] != a.expect_classes:
        print(f"STOP: {facts['n_classes']} classes, expected {a.expect_classes}", file=sys.stderr)
        return 3
    meta = {"builder": {"path": str(Path(__file__).resolve()), "sha256": sha256_file(__file__)},
            "inputs": {"dictionary_json": {"path": str(Path(a.json).resolve()), "sha256": sha},
                       "merfish_types": {"path": str(Path(a.merfish_types).resolve()), "sha256": sha256_file(a.merfish_types)},
                       "pool_neuron_types": {"path": str(Path(a.pool_neuron_types).resolve()),
                                             "sha256": sha256_file(a.pool_neuron_types)}},
            "rule": "group_agreed links; connected components; ASCII-sorted class names -> K-IDs; "
                    "L1 by the type-name rule; neuron_types inherit the group's class unless --subtype-rule says otherwise",
            "freeze": bool(a.freeze), "facts": facts}
    paths = write_outputs(Path(a.out_dir), rows, classes, meta, freeze=a.freeze)
    for p in paths:
        print(p, sha256_file(p))
    print(json.dumps({k: v for k, v in facts.items() if not isinstance(v, (dict, list))}, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
