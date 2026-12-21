#!/usr/bin/env python
"""Test adapter (_dummy): the most frequent reference label for every query cell.

probs.csv = the reference type frequencies (same row for every cell). To test the process-tree
RSS measurement it holds `alloc_mib` in this process and `child_alloc_mib` in a child process
for `hold_s` seconds and logs the RSS both processes report for themselves.
Parameters come from methods/_dummy.yaml via params.json.
"""
import importlib.util
import os
import pathlib
import subprocess
import sys
import time

_root = os.environ.get("RUNNER_ROOT") or str(pathlib.Path(__file__).resolve().parents[1])
_spec = importlib.util.spec_from_file_location("runner_io", os.path.join(_root, "common", "io.py"))
rio = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(rio)

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

CHILD = ("import numpy as np, time, sys\n"
         "a = np.ones({mib} * 2**20, dtype=np.uint8)\n"
         "rss = [l for l in open('/proc/self/status') if l.startswith('VmRSS')][0].split()[1]\n"
         "print(f'SELF_RSS child_mib={{int(rss) / 1024:.1f}}', flush=True)\n"
         "time.sleep({hold})\n")


def self_rss_mib():
    with open("/proc/self/status") as fh:
        for ln in fh:
            if ln.startswith("VmRSS"):
                return int(ln.split()[1]) / 1024
    return float("nan")


def main():
    args = rio.parse_args()
    p = args.params
    seeded = rio.set_seeds(args.seed)
    rio.log(f"seed {args.seed} -> {seeded}; threads {args.threads}; params {p}")
    if p.get("fail"):
        rio.log("failing on purpose (variant 'fail')")
        sys.exit(1)
    ref, query, types = rio.load_inputs(args.input, shared_only=p.get("shared_only", True))

    hold = float(p.get("hold_s", 0))
    child = None
    if p.get("child_alloc_mib"):
        child = subprocess.Popen([sys.executable, "-c", CHILD.format(mib=int(p["child_alloc_mib"]), hold=hold + 1)])
    buf = np.ones(int(p.get("alloc_mib", 0)) * 2 ** 20, dtype=np.uint8) if p.get("alloc_mib") else None
    print(f"SELF_RSS adapter_mib={self_rss_mib():.1f}", flush=True)
    time.sleep(hold)
    if child is not None:
        child.wait()
    del buf

    freq = ref.obs[rio.LABEL_KEY].astype(str).value_counts(normalize=True).reindex(types).fillna(0.0)
    top = sorted(freq.index[freq == freq.max()])[0]          # deterministic tie-break
    pred = pd.DataFrame({"cell_id": query.obs_names, "pred_label": top})
    probs = pd.DataFrame(np.tile(freq.values, (query.n_obs, 1)), index=query.obs_names, columns=types)
    rio.write_outputs(args.out, pred, probs_df=probs, versions={"_dummy": "1.0"})
    if p.get("drop_cell"):   # corrupt the output after io.py validated it, to test the runner's check
        pc = pathlib.Path(args.out) / "pred.csv"
        lines = pc.read_text().splitlines()
        pc.write_text("\n".join(lines[:-1]) + "\n")
        rio.log("dropped the last query cell from pred.csv on purpose (variant 'drop_cell')")


if __name__ == "__main__":
    main()
