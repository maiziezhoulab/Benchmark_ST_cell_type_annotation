"""Shared helpers for the foundation-model adapters (scGPT, Nicheformer, scCello).

Import by file path from an adapter (never by package name)::

    _here = pathlib.Path(__file__).resolve().parent
    _s = importlib.util.spec_from_file_location("fm_common", _here / "_lib" / "fm_common.py")
    F = importlib.util.module_from_spec(_s); _s.loader.exec_module(F)
    rio, H = F.rio, F.H

Only generic plumbing lives here; the code that calls each model stays in its adapter:
- seeds (random / numpy / torch / CUDA), checkpoint md5 pins;
- verified loading of pretrained weights (missing / unexpected keys are asserted, and every loaded
  tensor is compared with the checkpoint after loading, so a silent partial load cannot pass);
- reports of which parameters are trainable and which actually received a gradient (freezing
  must match the mode name, e.g. a frozen encoder really stays frozen);
- a stratified validation split drawn from the REFERENCE only (never the query), or, for the sensitivity
  variants, the input dir's labelled validation block val.h5ad (another labelled section, reference side);
- softmax / argmax / output writing in the runner format (pred.csv, probs.csv, native.csv).
Every parameter value stays in methods/<Method>.yaml.
"""
from __future__ import annotations

import hashlib
import importlib.util
import json
import os
import pathlib
import random
import re
import sys
import time

import numpy as np
import pandas as pd

HERE = pathlib.Path(__file__).resolve()
_s = importlib.util.spec_from_file_location("yf_py_helpers", HERE.parent / "yf_py_helpers.py")
H = importlib.util.module_from_spec(_s)
_s.loader.exec_module(H)
rio = H.load_rio()
log = rio.log


# ----------------------------------------------------------------------------- files / pins
def md5_file(path) -> str:
    h = hashlib.md5()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 22), b""):
            h.update(chunk)
    return h.hexdigest()


def check_pin(path, expected_md5, what: str) -> str:
    """md5 of a checkpoint / vocabulary file; raises if it differs from the pin in the method file."""
    if not os.path.exists(path):
        raise FileNotFoundError(f"{what}: {path} not found (set the path in methods/<Method>.yaml or site.yaml "
                                "method_overrides)")
    got = md5_file(path)
    if expected_md5 and got != expected_md5:
        raise RuntimeError(f"{what}: md5 {got} != pinned {expected_md5} ({path})")
    log(f"{what}: {path} md5 {got}" + (" (matches pin)" if expected_md5 else " (no pin)"))
    return got


def add_sys_path(path, what: str):
    p = str(pathlib.Path(path).resolve())
    if not os.path.isdir(p):
        raise FileNotFoundError(f"{what}: {p} is not a directory")
    if p not in sys.path:
        sys.path.insert(0, p)
    return p


# ----------------------------------------------------------------------------- seeds
def seed_everything(seed: int, deterministic: bool = False) -> list:
    """python random, numpy, torch (+CUDA). deterministic=True also sets cudnn.deterministic."""
    import torch
    random.seed(seed)
    np.random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    torch.manual_seed(seed)
    seeded = ["random", "numpy", "torch"]
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
        seeded.append("torch.cuda")
    if deterministic:
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
        seeded.append("cudnn.deterministic")
    return seeded


# ----------------------------------------------------------------------------- pretrained weights
def load_state_dict_verified(model, state_dict: dict, *, allowed_missing=(), allowed_unexpected=(),
                             rename=None, what="pretrained weights") -> dict:
    """Load `state_dict` into `model` and prove it.

    rename: optional callable key -> key applied to the checkpoint keys first (e.g. scGPT Wqkv. -> in_proj_).
    allowed_missing / allowed_unexpected: regexes. Model keys absent from the checkpoint must match
    allowed_missing (new task heads); checkpoint keys absent from the model must match allowed_unexpected
    (unused pretraining heads). Shape mismatches are never allowed. After loading, every loaded tensor is
    compared with the checkpoint value (max |diff| must be 0). Returns a JSON-safe report.
    """
    import torch
    sd = {(rename(k) if rename else k): v for k, v in state_dict.items()}
    md = model.state_dict()
    missing = sorted(k for k in md if k not in sd)
    unexpected = sorted(k for k in sd if k not in md)
    shape_bad = sorted(k for k in sd if k in md and tuple(sd[k].shape) != tuple(md[k].shape))
    bad_missing = [k for k in missing if not any(re.search(p, k) for p in allowed_missing)]
    bad_unexp = [k for k in unexpected if not any(re.search(p, k) for p in allowed_unexpected)]
    if shape_bad or bad_missing or bad_unexp:
        raise RuntimeError(f"{what}: refusing to continue. shape mismatch {shape_bad[:10]}; "
                           f"missing (not allowed) {bad_missing[:10]}; unexpected (not allowed) {bad_unexp[:10]}")
    load = {k: v for k, v in sd.items() if k in md}
    res = model.load_state_dict(load, strict=False)
    md2 = model.state_dict()
    maxdiff = 0.0
    for k, v in load.items():
        d = (md2[k].detach().float().cpu() - v.detach().float().cpu()).abs().max().item() if v.numel() else 0.0
        maxdiff = max(maxdiff, d)
    if maxdiff != 0.0:
        raise RuntimeError(f"{what}: loaded tensors differ from the checkpoint (max |diff| {maxdiff})")
    rep = {"n_checkpoint_tensors": len(state_dict), "n_model_tensors": len(md), "n_loaded": len(load),
           "missing_in_checkpoint (new, randomly initialised)": missing,
           "unexpected_in_checkpoint (unused)": unexpected, "max_abs_diff_after_load": maxdiff,
           "torch_missing_keys": list(res.missing_keys), "torch_unexpected_keys": list(res.unexpected_keys)}
    log(f"{what}: loaded {len(load)}/{len(state_dict)} checkpoint tensors into {len(md)} model tensors; "
        f"missing (new) {len(missing)}: {missing[:6]}{'...' if len(missing) > 6 else ''}; "
        f"unexpected (unused) {len(unexpected)}: {unexpected[:6]}; max |diff| after load {maxdiff}")
    return rep


def compare_loaded(model, state_dict: dict, keys=None, rename=None, what="weights") -> float:
    """max |model - checkpoint| over `keys` (default: all shared keys); for weights loaded by a library call."""
    md = model.state_dict()
    sd = {(rename(k) if rename else k): v for k, v in state_dict.items()}
    keys = [k for k in (keys or sd.keys()) if k in md and k in sd]
    d = max((md[k].detach().float().cpu() - sd[k].detach().float().cpu()).abs().max().item() for k in keys)
    log(f"{what}: {len(keys)} tensors compared with the checkpoint, max |diff| {d}")
    return d


# ----------------------------------------------------------------------------- freezing
def trainable_report(model, expect=None, what="model") -> dict:
    """Names / counts of trainable parameters. expect: callable name -> bool (True = must be trainable);
    raises if the trainable set differs from it."""
    names = [n for n, p in model.named_parameters() if p.requires_grad]
    frozen = [n for n, p in model.named_parameters() if not p.requires_grad]
    n_tr = sum(p.numel() for p in model.parameters() if p.requires_grad)
    n_all = sum(p.numel() for p in model.parameters())
    if expect is not None:
        wrong_on = [n for n in names if not expect(n)]
        wrong_off = [n for n in frozen if expect(n)]
        if wrong_on or wrong_off:
            raise RuntimeError(f"{what}: freezing does not match the mode. trainable but should be frozen: "
                               f"{wrong_on[:10]}; frozen but should be trainable: {wrong_off[:10]}")
    rep = {"n_trainable_tensors": len(names), "n_frozen_tensors": len(frozen), "n_trainable_params": int(n_tr),
           "n_params": int(n_all), "trainable_fraction": round(n_tr / max(n_all, 1), 6),
           "trainable_modules": summarise_names(names)}
    log(f"{what}: {len(names)} trainable tensors, {n_tr:,}/{n_all:,} parameters ({100 * n_tr / max(n_all, 1):.2f}%): "
        f"{rep['trainable_modules']}")
    return rep


def grad_report(model) -> dict:
    """After a backward pass: trainable tensors that did / did not receive a gradient."""
    got = [n for n, p in model.named_parameters() if p.requires_grad and p.grad is not None]
    none = [n for n, p in model.named_parameters() if p.requires_grad and p.grad is None]
    frozen_with_grad = [n for n, p in model.named_parameters() if not p.requires_grad and p.grad is not None]
    if frozen_with_grad:
        raise RuntimeError(f"frozen parameters received gradients: {frozen_with_grad[:10]}")
    return {"trainable_with_grad": summarise_names(got), "n_trainable_with_grad": len(got),
            "trainable_without_grad (unused by the loss)": summarise_names(none)}


def summarise_names(names) -> list:
    """Collapse parameter names to module prefixes (layer indices kept) for readable logs."""
    out = []
    for n in names:
        parts = n.split(".")
        keep = []
        for i, p in enumerate(parts[:-1]):
            keep.append(p)
            if p.isdigit() or i >= 3:
                break
        pre = ".".join(keep) or n
        if pre not in out:
            out.append(pre)
    return out


# ----------------------------------------------------------------------------- reference-only split
def reference_split(labels, frac: float, seed: int, stratify: bool = True):
    """Indices (train, val) of a validation split drawn from the REFERENCE cells only (never the query).
    Stratified by label; classes with fewer than 2 cells stay in train."""
    from sklearn.model_selection import train_test_split
    labels = np.asarray(labels).astype(str)
    idx = np.arange(labels.size)
    if not frac or frac <= 0:
        return idx, idx[:0]
    if stratify:
        vc = pd.Series(labels).value_counts()
        rare = np.isin(labels, vc.index[vc < 2])
        tr, va = train_test_split(idx[~rare], test_size=frac, random_state=seed, shuffle=True,
                                  stratify=labels[~rare])
        tr = np.sort(np.concatenate([tr, idx[rare]]))
        return tr, np.sort(va)
    tr, va = train_test_split(idx, test_size=frac, random_state=seed, shuffle=True)
    return np.sort(tr), np.sort(va)


# ----------------------------------------------------------------------------- labelled validation block
VAL_H5AD = "val.h5ad"
VALIDATION_SOURCES = ("reference_split", "input_block")


def validation_source(p) -> str:
    """params['validation_source']: 'reference_split' (default: a split of ref.h5ad) or 'input_block' (sensitivity
    variant: train on all of ref.h5ad, validate on the input dir's labelled validation block val.h5ad)."""
    v = p.get("validation_source") or "reference_split"
    if v not in VALIDATION_SOURCES:
        raise ValueError(f"validation_source must be one of {VALIDATION_SOURCES}, not {v!r}")
    return v


def load_validation_block(input_dir, ref, types, query_ids=(), label_key=None):
    """The labelled validation block of a setting with `validation_ref:` (SPEC.md, 'val.h5ad'): cells
    of another labelled section with the schema of ref.h5ad (raw counts, obs cell_type). Reference-side data for model
    selection / early stopping only: never training data, never a query. Checked again here (the exporter checks it
    too): unique IDs, disjoint from the reference and the query, labels in the reference vocabulary, every reference
    gene present, raw counts. Returned subset to ref's genes in ref's order (i.e. after load_inputs' shared_only)."""
    import anndata as ad
    import scipy.sparse as sp
    label_key = label_key or rio.LABEL_KEY
    path = rio.resolve_input(input_dir, VAL_H5AD)
    val = ad.read_h5ad(path)
    if not val.obs_names.is_unique:
        raise RuntimeError("validation block: obs_names are not unique")
    n_ref = int(val.obs_names.isin(ref.obs_names).sum())
    n_q = int(val.obs_names.isin(pd.Index(list(map(str, query_ids)))).sum())
    if n_ref or n_q:
        raise RuntimeError(f"validation block shares cell IDs with the reference ({n_ref}) / the query ({n_q})")
    if label_key not in val.obs.columns:
        raise RuntimeError(f"validation block has no obs['{label_key}']")
    lab = val.obs[label_key].astype(str)
    bad = sorted(set(lab) - set(map(str, types)))
    if bad:
        raise RuntimeError(f"validation block has types outside the reference vocabulary: {bad}")
    miss = pd.Index(ref.var_names).difference(val.var_names)
    if len(miss):
        raise RuntimeError(f"validation block lacks {len(miss)} reference genes (e.g. {list(miss[:5])})")
    val = val[:, list(ref.var_names)].copy()
    if sp.issparse(val.X) and val.X.format != "csr":
        val.X = sp.csr_matrix(val.X)
    rio.check_counts(val.X, "validation block")
    rep = {"file": VAL_H5AD, "n_cells": int(val.n_obs), "n_genes": int(val.n_vars),
           "sections": sorted(set(map(str, val.obs["section"]))) if "section" in val.obs.columns else None,
           "type_counts": {k: int(v) for k, v in lab.value_counts().sort_index().items()},
           "n_ids_shared_with_ref": n_ref, "n_ids_shared_with_query": n_q}
    log(f"validation block {path}: {rep['n_cells']} cells, sections {rep['sections']}, {len(rep['type_counts'])} types")
    return val, rep


# ----------------------------------------------------------------------------- outputs
def softmax(logits: np.ndarray) -> np.ndarray:
    z = logits - logits.max(axis=1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=1, keepdims=True)


def write_outputs(out, query_ids, types, scores: np.ndarray, *, pred_idx=None, native_extra=None,
                  versions=None, score_name="prob"):
    """pred.csv = argmax of `scores` over `types` (first maximum, = torch/numpy argmax of the logits) unless
    pred_idx (integer class per cell) is given; probs.csv = scores (one column per reference type);
    native.csv = pred_label, score_max, score_second, n_tied_max + native_extra columns."""
    scores = np.asarray(scores, dtype=np.float64)
    if scores.shape != (len(query_ids), len(types)):
        raise ValueError(f"scores shape {scores.shape} != ({len(query_ids)}, {len(types)})")
    if pred_idx is None:
        pred_idx = scores.argmax(axis=1)
    pred_lab = np.asarray(types, dtype=object)[np.asarray(pred_idx, dtype=int)]
    srt = np.sort(scores, axis=1)
    mx = srt[:, -1]
    native = pd.DataFrame({"pred_label": pred_lab, f"{score_name}_max": mx,
                           f"{score_name}_second": srt[:, -2] if scores.shape[1] > 1 else np.nan,
                           "n_tied_max": (scores == mx[:, None]).sum(axis=1)},
                          index=pd.Index(list(map(str, query_ids)), name="cell_id"))
    for k, v in (native_extra or {}).items():
        native[k] = np.asarray(v)
    probs = pd.DataFrame(scores, index=native.index, columns=list(types))
    pred = pd.DataFrame({"cell_id": native.index, "pred_label": pred_lab})
    return rio.write_outputs(out, pred, probs_df=probs, native_df=native, versions=versions)


def jsonable(o):
    """Recursively convert numpy / torch scalars for versions.json."""
    if isinstance(o, dict):
        return {str(k): jsonable(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [jsonable(v) for v in o]
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating,)):
        return float(o)
    if isinstance(o, np.ndarray):
        return o.tolist()
    return o


class Timer:
    def __init__(self):
        self.t0 = time.time()
        self.marks = {}
        self._last = self.t0

    def mark(self, name):
        now = time.time()
        self.marks[name] = round(now - self._last, 1)
        self._last = now
        return self.marks[name]

    def total(self):
        return round(time.time() - self.t0, 1)


def work_dir() -> pathlib.Path:
    """The run's _work dir (the runner's cwd for the adapter): temporary checkpoints go here and are
    deleted by the runner on success, so no checkpoint is kept with the outputs."""
    rd = os.environ.get("RUNNER_RUN_DIR")
    p = pathlib.Path(rd) / "_work" if rd else pathlib.Path.cwd()
    p.mkdir(parents=True, exist_ok=True)
    return p
