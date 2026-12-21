#!/usr/bin/env python
"""Pooled-perplexity K* of STdeconvolve: one number of topics per setting, chosen from the perplexities of 10 seeds.

STdeconvolve picks K per run by the lowest perplexity, so different seeds of one setting can end at different K.
This tool pools the recorded perplexities of seeds 0-9 and picks one K* per setting, then writes a runner job list
that reruns every seed whose own K differs from K* at K = K*. Only run records are read; no true label is used.

Rule:
  Settings: the 21 settings with seeds 0-9 (merfish_F4C_k17 + the 9 other merfish_lomo queries, dev_s54_s44,
  lymph_s6_s19_nounk (scored as lymph_s4_s19), the three regeneration folds, the six left kidneys). The right kidneys are
  NOT read (they keep seed 0's own K).
  Inputs: the `default` runs of seeds 0-9 of each setting: seeds 0-2 under derived/reruns/<setting>/STdeconvolve/default/,
  seeds 3-9 under derived/reruns_seeds10/<setting>/STdeconvolve/default/. From each run dir it opens ONLY runtime.json
  (`status` must be ok), job.json (method, setting, seed, variant default, params.k_select = perplexity, params.ks = 2..9)
  and versions.json (`perplexities`, the 8 values with keys "2"-"9"; `K_chosen`; `n_corpus_genes`; `n_corpus_pixels`).
  Nothing else is opened (READ_FILES). STOP (nothing written, exit 3) if a seed is missing or not ok, a job.json field
  differs, a perplexity is missing or not finite, or the corpus size differs between the seeds of a setting.
  Own K of a seed = the key of the lowest of its 8 recorded perplexities (= fitLDA's minOptK, optimalModel(opt = "min");
  a tie keeps the lower K, as which.min). K_chosen is NOT used for any rule (it is ncol(theta) after topic filtering and can
  be below the model's K); it is only counted (own K = K_chosen) for the record.
  K* = the K in 2-9 with the lowest arithmetic mean perplexity over the 10 seeds; ties: two means within 1e-12 x the larger
  are equal and the lower K wins.
  Rows: a seed whose own K = K* keeps its `default` run as its row; every seed whose own K != K* gets one `kpool` row:
  `STdeconvolve <setting> <seed> kpool 4 n_topics=<K*>`.
Outputs (written once; an existing output must regenerate byte-identically, else STOP):
  <out>/kstar.tsv          one row per setting: the 8 mean perplexities, K*, the seeds' own K, the seeds to rerun, corpus size
  <out>/kstar_runs.tsv     one row per run: own K, K_chosen, the 8 recorded perplexities, versions.json sha256 (audit)
  <list>                   the kpool job list (runner job-list format, after '#' header lines; see --list below)
  <lists-md5>              one APPENDED dated line: "<md5>  r10sel_stdeconvolve_kpool.tsv  (<n> rows)  appended <date> by ..."
  <selections-md5>         md5sum-format lines of kstar.tsv and kstar_runs.tsv (paths relative to --nb) after a dated '#' line
--nb is the folder that holds runner/ (default: two levels above this file); the run dirs are read below it.

Usage (from the folder that holds runner/):
  python runner/tools/select_k_pooled.py [--check]
    defaults: --out derived/reruns_r10sel/selection/STdeconvolve_kpool
              --list derived/reruns/_tier1/wave7_r10sel/r10sel_stdeconvolve_kpool.tsv (+ LISTS.md5, SELECTIONS.md5 beside it)
  --check: recompute and compare with the files on disk (exit 1 on a difference); writes nothing.
  --dry:   compute and print the summary (counts only); writes nothing.
"""
import argparse
import datetime
import hashlib
import json
import math
import sys
from pathlib import Path

TOOL_SHA256 = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
NB_DEFAULT = Path(__file__).resolve().parents[2]
KS = [2, 3, 4, 5, 6, 7, 8, 9]
SEEDS = list(range(10))
MERF = [f"{m}_{l}" for m in ("F3", "F4", "F5", "M4", "M5") for l in ("C", "T")]
# list order (fixed in advance; the largest settings first): lymph, the six left kidneys, the three folds, dev, MERFISH
SETTINGS = (["lymph_s6_s19_nounk", "kidney_ShamL", "kidney_Hour4L", "kidney_Hour12L", "kidney_Day2L", "kidney_Day14L",
             "kidney_Week6L", "regen_rep12_rep3", "regen_rep13_rep2", "regen_rep23_rep1", "dev_s54_s44", "merfish_F4C_k17"]
            + [f"merfish_lomo_{q}" for q in MERF if q != "F4_C"])
READ_FILES = ("runtime.json", "job.json", "versions.json")   # the only files opened in a run dir
TIE_REL = 1e-12
LIST_NAME = "r10sel_stdeconvolve_kpool"
LIST_OPTS = "--gpus none --max-parallel 3 --max-mem-gb 40"   # run.py options of the job list (+ --out-root <nb>/derived/reruns_r10sel)
# PY and AMD appear only in the '#' header lines of the generated job list (the launch command and the rule's source)
PY = "/maiziezhou_lab2/yunfei/conda_envs/runner/bin/python"
AMD = "revision_points/_prereg/R10SEL_amendment_signed_20261016.md"


class Stop(Exception):
    pass


def run_dir(nb, setting, seed):
    root = nb / ("derived/reruns" if seed <= 2 else "derived/reruns_seeds10")
    return root / setting / "STdeconvolve" / "default" / f"seed_{seed}"


def read_run(d, setting, seed):
    for f in READ_FILES:
        if not (d / f).is_file():
            raise Stop(f"{d}: no {f}")
    rt = json.loads((d / READ_FILES[0]).read_text())
    if rt.get("status") != "ok":
        raise Stop(f"{d}: runtime.json status {rt.get('status')!r}, not ok")
    jb = json.loads((d / READ_FILES[1]).read_text())
    want = {"method": "STdeconvolve", "setting": setting, "seed": seed, "variant": "default"}
    for k, v in want.items():
        if jb.get(k) != v:
            raise Stop(f"{d}: job.json {k} = {jb.get(k)!r}, expected {v!r}")
    p = jb.get("params") or {}
    if p.get("k_select") != "perplexity" or [int(x) for x in (p.get("ks") or [])] != KS:
        raise Stop(f"{d}: job.json params k_select/ks = {p.get('k_select')!r}/{p.get('ks')!r}, expected perplexity/{KS}")
    vb = (d / READ_FILES[2]).read_bytes()
    v = json.loads(vb)
    perp = v.get("perplexities")
    if not isinstance(perp, dict) or sorted(perp, key=lambda x: int(x) if str(x).isdigit() else -1) != [str(k) for k in KS]:
        raise Stop(f"{d}: versions.json perplexities keys {sorted(perp) if isinstance(perp, dict) else perp!r}, expected 2-9")
    vals = {}
    for k in KS:
        x = perp[str(k)]
        if isinstance(x, list) and len(x) == 1:   # jsonlite may box a scalar
            x = x[0]
        if not isinstance(x, (int, float)) or isinstance(x, bool) or not math.isfinite(float(x)):
            raise Stop(f"{d}: perplexity at K = {k} missing or not finite")
        vals[k] = float(x)
    def scalar(key):
        x = v.get(key)
        if isinstance(x, list) and len(x) == 1:
            x = x[0]
        if not isinstance(x, (int, float)) or isinstance(x, bool):
            raise Stop(f"{d}: versions.json {key} missing or not a number")
        return int(x)
    own_k = min(KS, key=lambda k: (vals[k], k))   # lowest perplexity; a tie keeps the lower K (which.min)
    return {"seed": seed, "dir": d, "perp": vals, "own_k": own_k, "k_chosen": scalar("K_chosen"),
            "genes": scalar("n_corpus_genes"), "pixels": scalar("n_corpus_pixels"),
            "versions_sha256": hashlib.sha256(vb).hexdigest()}


def k_star(means):
    """(K*, number of K tied with it): the K with the lowest mean perplexity; means within TIE_REL x the larger
    count as equal and the lower K wins."""
    m = min(means.values())
    cand = [k for k in KS if means[k] - m <= TIE_REL * max(abs(means[k]), abs(m))]
    return min(cand), len(cand)


def compute(nb):
    out = []
    for s in SETTINGS:
        runs = [read_run(run_dir(nb, s, sd), s, sd) for sd in SEEDS]
        corp = {(r["genes"], r["pixels"]) for r in runs}
        if len(corp) != 1:
            raise Stop(f"{s}: corpus size differs between the seeds: {sorted(corp)}")
        means = {k: math.fsum(r["perp"][k] for r in runs) / len(runs) for k in KS}
        ks, n_tied = k_star(means)
        rer = [r["seed"] for r in runs if r["own_k"] != ks]
        out.append({"setting": s, "runs": runs, "means": means, "k_star": ks, "n_tied": n_tied, "rerun": rer,
                    "corpus": corp.pop()})
    return out


def fmt(x):
    return repr(float(x))    # full precision (shortest round-trip repr)


def kstar_text(res, nb):
    cols = (["setting", "n_seeds", "seeds"] + [f"mean_perplexity_K{k}" for k in KS]
            + ["k_star", "n_k_within_tie_tol", "own_k", "seeds_own_k_eq_k_star", "seeds_to_rerun_kpool", "n_rerun",
               "n_corpus_genes", "n_corpus_pixels", "n_k_chosen_eq_own_k", "runs", "rule", "tool_sha256"])
    rule = ("K* = argmin over K in 2-9 of the arithmetic mean of the 10 seeds' recorded perplexities (versions.json "
            "perplexities); ties within 1e-12 x the larger mean -> lower K; own K = argmin of a run's own 8 perplexities "
            "(K_chosen not used); Amendment R10SEL §3")
    lines = ["\t".join(cols)]
    for r in res:
        runs = r["runs"]
        lines.append("\t".join([
            r["setting"], str(len(runs)), ",".join(str(x["seed"]) for x in runs)]
            + [fmt(r["means"][k]) for k in KS]
            + [str(r["k_star"]), str(r["n_tied"]), ";".join(f"{x['seed']}:{x['own_k']}" for x in runs),
               ",".join(str(x["seed"]) for x in runs if x["own_k"] == r["k_star"]),
               ",".join(map(str, r["rerun"])), str(len(r["rerun"])), str(r["corpus"][0]), str(r["corpus"][1]),
               str(sum(x["own_k"] == x["k_chosen"] for x in runs)),
               ";".join(str(x["dir"].relative_to(nb)) for x in runs), rule, TOOL_SHA256]))
    return "\n".join(lines) + "\n"


def runs_text(res, nb):
    cols = ["setting", "seed", "run_dir", "own_k", "k_chosen"] + [f"perplexity_K{k}" for k in KS] + ["versions_json_sha256"]
    lines = ["\t".join(cols)]
    for r in res:
        for x in r["runs"]:
            lines.append("\t".join([r["setting"], str(x["seed"]), str(x["dir"].relative_to(nb)), str(x["own_k"]),
                                    str(x["k_chosen"])] + [fmt(x["perp"][k]) for k in KS] + [x["versions_sha256"]]))
    return "\n".join(lines) + "\n"


def list_text(res, nb, kstar_md5, stamp):
    body = [f"STdeconvolve\t{r['setting']}\t{sd}\tkpool\t4\tn_topics={r['k_star']}" for r in res for sd in r["rerun"]]
    out_root = nb / "derived/reruns_r10sel"
    head = [f"# Wave 7 (Amendment R10SEL, signed and frozen 2026-10-16T16:51:47-04:00, {AMD}), list {LIST_NAME}: {len(body)} jobs. "
            "STdeconvolve kpool (fixed K = the setting's pooled-perplexity K*, §3 item 4) for every seed of the 21 settings whose "
            "own perplexity K differs from K* (§3 items 4-5).",
            f"# Generated {stamp} by runner/tools/select_k_pooled.py (sha256 {TOOL_SHA256}) from "
            f"derived/reruns_r10sel/selection/STdeconvolve_kpool/kstar.tsv (md5 {kstar_md5}). Each row: same seed, threads 4, "
            "every other parameter as the default run (variant kpool of the method file); runs go to derived/reruns_r10sel only (§4).",
            f"# Launch (from NB; every gate and refusal of §4/§6 checked: wave7_r10sel/launch_r10sel.sh {LIST_NAME}): {PY} runner/run.py "
            f"--joblist derived/reruns/_tier1/wave7_r10sel/{LIST_NAME}.tsv {LIST_OPTS} --out-root {out_root}",
            "# When: at the start gate, after the kpool method-file deploy and the I1 and I2 PASS lines (§4, §6 Sequence item 2); "
            "tmux nbme-r10sel-banksy, before r10sel_banksy_kgrid.",
            "method\tsetting\tseed\tvariant\tthreads\tparams"]
    return "\n".join(head + body) + "\n", len(body)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--nb", default=str(NB_DEFAULT))
    ap.add_argument("--out", default=None)
    ap.add_argument("--list", default=None)
    ap.add_argument("--check", action="store_true")
    ap.add_argument("--dry", action="store_true")
    a = ap.parse_args(argv)
    nb = Path(a.nb).resolve()
    out = Path(a.out) if a.out else nb / "derived/reruns_r10sel/selection/STdeconvolve_kpool"
    lst = Path(a.list) if a.list else nb / f"derived/reruns/_tier1/wave7_r10sel/{LIST_NAME}.tsv"
    lists_md5, sel_md5 = lst.parent / "LISTS.md5", lst.parent / "SELECTIONS.md5"
    try:
        res = compute(nb)
    except Stop as e:
        print(f"STOP (nothing written; Amendment R10SEL §3 item 2): {e}", file=sys.stderr)
        return 3
    kt, rt = kstar_text(res, nb), runs_text(res, nb)
    kmd5 = hashlib.md5(kt.encode()).hexdigest()
    n_rer = sum(len(r["rerun"]) for r in res)
    print(f"select_k_pooled.py: {len(res)} settings x {len(SEEDS)} seeds read (sha256 {TOOL_SHA256[:16]}); "
          f"K* ties (more than one K within 1e-12): {sum(r['n_tied'] > 1 for r in res)}; settings with >= 1 kpool row: "
          f"{sum(bool(r['rerun']) for r in res)}; kpool rows: {n_rer}; runs with own K = K_chosen: "
          f"{sum(x['own_k'] == x['k_chosen'] for r in res for x in r['runs'])}/{sum(len(r['runs']) for r in res)}")
    if a.dry:
        return 0
    kp, rp = out / "kstar.tsv", out / "kstar_runs.tsv"
    if a.check or kp.exists() or lst.exists():
        import re
        stamp = None
        if lst.exists():
            m = re.search(r"^# Generated (.+?) by runner/tools/select_k_pooled\.py", lst.read_text(), re.M)
            stamp = m.group(1) if m else None
        lt = list_text(res, nb, kmd5, stamp)[0] if stamp else None
        diffs = []
        for p, want in ((kp, kt), (rp, rt), (lst, lt)):
            if not p.exists():
                diffs.append(f"{p}: ABSENT")
            elif want is None or p.read_text() != want:
                diffs.append(f"{p}: DIFFERS from its regeneration")
        if lst.exists():
            lm = hashlib.md5(lst.read_bytes()).hexdigest()
            if not lists_md5.is_file() or not any(ln.startswith(f"{lm}  {LIST_NAME}.tsv ") for ln in lists_md5.read_text().splitlines()):
                diffs.append(f"{lists_md5}: no line for {LIST_NAME}.tsv with md5 {lm}")
        if a.check:
            print("\n".join(diffs) if diffs else "CHECK PASSED: kstar.tsv, kstar_runs.tsv and the kpool list regenerate "
                                                   "byte-identically; LISTS.md5 holds the list's md5")
            return 1 if diffs else 0
        print("STOP: outputs exist (written once; use --check):\n" + "\n".join(diffs or ["identical"]), file=sys.stderr)
        return 1 if diffs else 0
    stamp = datetime.datetime.now().astimezone().strftime("%Y-%m-%d %H:%M:%S %Z")
    lt, n = list_text(res, nb, kmd5, stamp)
    out.mkdir(parents=True, exist_ok=True)
    kp.write_text(kt)
    rp.write_text(rt)
    lst.write_text(lt)
    lm = hashlib.md5(lt.encode()).hexdigest()
    with open(lists_md5, "a") as fh:    # appended with a date, never rewritten
        fh.write(f"{lm}  {LIST_NAME}.tsv  ({n} rows)  appended {stamp} by runner/tools/select_k_pooled.py "
                 f"(kstar.tsv md5 {kmd5})\n")
    with open(sel_md5, "a") as fh:
        fh.write(f"# {stamp} runner/tools/select_k_pooled.py (sha256 {TOOL_SHA256}): STdeconvolve pooled-perplexity K* "
                 f"(Amendment R10SEL §3 item 5)\n")
        for p, t in ((kp, kt), (rp, rt)):
            fh.write(f"{hashlib.md5(t.encode()).hexdigest()}  {p.resolve().relative_to(nb)}\n")
    print(f"wrote {kp} (md5 {kmd5}), {rp}, {lst} ({n} rows, md5 {lm}); appended to {lists_md5} and {sel_md5}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
