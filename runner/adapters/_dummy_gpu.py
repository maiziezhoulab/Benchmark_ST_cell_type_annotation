#!/usr/bin/env python
"""Test adapter (_dummy_gpu): hold `gpu_alloc_mib` of CUDA memory for `hold_s` s, then write the
_dummy outputs (most frequent reference label). Tests peak_gpu_mib and GPU scheduling."""
import importlib.util
import os
import pathlib
import time

_root = os.environ.get("RUNNER_ROOT") or str(pathlib.Path(__file__).resolve().parents[1])
_spec = importlib.util.spec_from_file_location("runner_io", os.path.join(_root, "common", "io.py"))
rio = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(rio)

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import torch  # noqa: E402


def main():
    args = rio.parse_args()
    p = args.params
    seeded = rio.set_seeds(args.seed, torch=True)
    rio.log(f"seed {args.seed} -> {seeded}; CUDA_VISIBLE_DEVICES={os.environ.get('CUDA_VISIBLE_DEVICES')!r}")
    if not torch.cuda.is_available():
        raise SystemExit("CUDA not available")
    ref, query, types = rio.load_inputs(args.input, shared_only=p.get("shared_only", True))
    mib = int(p.get("gpu_alloc_mib", 2048))
    x = torch.empty(mib * 2 ** 20, dtype=torch.uint8, device="cuda")
    x.fill_(1)
    torch.cuda.synchronize()
    free, total = torch.cuda.mem_get_info()
    print(f"SELF_GPU allocated_mib={torch.cuda.memory_allocated() / 2**20:.1f} "
          f"reserved_mib={torch.cuda.memory_reserved() / 2**20:.1f} device={torch.cuda.get_device_name(0)!r} "
          f"device_used_mib={(total - free) / 2**20:.1f}", flush=True)
    time.sleep(float(p.get("hold_s", 10)))
    del x
    torch.cuda.empty_cache()

    freq = ref.obs[rio.LABEL_KEY].astype(str).value_counts(normalize=True).reindex(types).fillna(0.0)
    top = sorted(freq.index[freq == freq.max()])[0]
    pred = pd.DataFrame({"cell_id": query.obs_names, "pred_label": top})
    probs = pd.DataFrame(np.tile(freq.values, (query.n_obs, 1)), index=query.obs_names, columns=types)
    rio.write_outputs(args.out, pred, probs_df=probs,
                      versions={"_dummy_gpu": "1.0", "cuda_device": torch.cuda.get_device_name(0)})


if __name__ == "__main__":
    main()
