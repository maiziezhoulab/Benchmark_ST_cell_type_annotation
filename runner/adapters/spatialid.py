#!/usr/bin/env python
"""Spatial-ID adapter (env spatialid: python 3.8, torch 1.8.0+cu111, torch-geometric 1.7.2). Runs the two stages
of the original benchmark scripts. Their code tree (the spatialid package with small plumbing edits, the custom
stage-2 trainer spatial_train.py and the per-dataset scripts) is imported in place from site.yaml
repos.spatialid_code, and every imported file is sha256-pinned in methods/SpatialID.yaml.

  stage 1  <dataset>_DNN.py: spatialid.Transfer(spatial_data, single_data, output_path, device).learn_sc(filter_mt,
           min_cell, min_gene, max_cell, ann_key, batch_size, epoch, lr) -> the DNN checkpoint learn_sc_dnn.bgi
           (in this repository e.g. Spatial-ID/DNN_HumanLymph.py, Spatial-ID/DNN_Kidney_memory.py). Shared by every
           trainer below.
  stage 2  one of three trainers (param `trainer`):
    spatial_train  the custom spatial_train.py of the original scripts (hard-label CE, AdamW, keeps the state with
                   the best training loss), run through <dataset>_annotation.py spatial_classification_tool(): DNN
                   pseudo-labels on the query, normalise + log1p + z-score, KNNGraph(k=30, loop=True) + Distance edge
                   weights. Lymph node, development, regeneration, snRNA and kidney, as in the published runs
    compiled       the compiled trainer imported by the MERFISH script mouse.py (cell_type_annotation_model.pyc; its
                   source was not kept): KD loss on the soft pseudo-labels, w_cls/w_dae/w_gae, constant LR, AMP; the
                   same spatial_classification_tool() around it. MERFISH, and the sensitivity variant compiled_trainer
    official       the trainer of the official SpatialID 1.0.4 package (PyPI wheel = STOmics/SpatialID 8cda5b2, shipped
                   in runner/data/SpatialID/spatialid_1.0.4/): Transfer.sc2st() + Transfer.annotation() as released
                   (normalize_per_cell, log1p, z-score, PCA to 200, KNNGraph + Distance weights, SpatialTrainer: KD loss,
                   Adam + StepLR 0.95, w_cls 20). Variant official_trainer: real and permuted coordinates in lymph,
                   development and regeneration (spatial ablation); not a benchmark row

Changes (details in docs/methods/SpatialID.md): raw counts in X (the lymph, development and regeneration scripts
passed log-normalised X); inputs are passed in memory instead of via h5ad round trips; stage 1 stops after learn_sc
(the sc2st()/annotation() outputs of the original stage-1 scripts were not used by stage 2); stages 1 and 2 are
seeded from --seed (the original scripts: stage 1 unseeded except regeneration (torch 2024); stage 2 seed 0 in lymph,
snRNA, kidney, MERFISH and 2024 in development, regeneration); the spatial_train label remap (a class that is never a
pseudo-label shifted the class names) is mapped back; the evaluation lines against truth columns are removed; the
kidney trains on the 26 raw labels and recodes to the 20 types (DNN_Kidney.py ann_key "name", as DestVI). Official
trainer, plumbing only: device=0 (the runner's GPU), show_results=False, its files go to the run's _work.

pred.csv = celltype_pred; probs.csv = softmax of the stage-2 classifier logits over the pseudo classes for
spatial_train and compiled (compiled: one eval pass that replicates the .pyc's valid(), which gives both the label
and the scores); none for official (annotation() returns labels only); native.csv = pseudo_class (stage-1 DNN
label), stage-2 source label (kidney), q_max. versions.json stage2.stage2_vs_stage1_agreement = the share of cells
whose stage-2 label equals the stage-1 pseudo-label (truth-free).

Refusals before any work (clear message, non-zero exit): stage1_checkpoint outside the validation variant
stage2_repro; a --threads other than required_threads when stage 1 runs on the CPU (MERFISH, snRNA, kidney) or the
trainer is official (its PCA runs on the CPU); an unknown trainer; the compiled trainer on a setting whose
stage2.train lacks a key the .pyc reads (lymph: kd_T); the official trainer with spatial_mode none (that condition
does not depend on the trainer: run default + spatial_mode none); a tier2_only setting (the kidney, which needs a
large-memory machine) unless the job passes tier2_host=true; the official trainer outside official_settings
(lymph/dev/regen), or on a query it cannot run (< 500 genes: annotation()'s calculate_qc_metrics percent_top; fewer
cells or genes than pca_dim), right after loading, before stage 1.

Stage-1 reuse: stage 1 trains on the reference only (the query is never passed to it: a 0-cell placeholder stands
in for Transfer's spatial_data), so one DNN can serve several queries and spatial conditions. A producer row
(stage1_keep: true) keeps its DNN as the run output stage1_learn_sc_dnn.bgi and records its stage-1 identity; a
consumer row (stage1_from: <producer run dir>) reuses it only if the identity matches exactly (reference file
sha256, seed, threads, stage-1 params and label key, shared_only, adapter sha256, stage-1 code pins, the runner's
loader code (common/io.py, adapters/_lib/yf_py_helpers.py: the run-snapshot copies that ran), env (incl. cuDNN and
the NVIDIA driver), stage-1 device and host, smoke) and the checkpoint sha256 is the one recorded (checked again
after stage 2); otherwise it refuses before loading any data. Neither stage1_keep nor stage1_from runs with
shared_only: true (the reference would be cut to the query-dependent shared_genes.txt). Reuse runs are marked
(versions.json stage1.mode "reused", d16_timing "exclude"): runtime figures come from non-reuse runs only.
"""
import copy
import fnmatch
import hashlib
import importlib
import importlib.machinery
import importlib.util
import json
import os
import pathlib
import platform
import random
import shutil
import socket
import sys
import time

_here = pathlib.Path(__file__).resolve().parent
sys.path[:] = [q for q in sys.path if pathlib.Path(q or ".").resolve() != _here]
_s = importlib.util.spec_from_file_location("yf_py_helpers", _here / "_lib" / "yf_py_helpers.py")
H = importlib.util.module_from_spec(_s)
_s.loader.exec_module(H)
rio = H.load_rio()

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import scipy.sparse as sp  # noqa: E402

TRAINERS = ("spatial_train", "compiled", "official")
# the stage2.train keys the compiled trainer .pyc reads (bytecode: set_model feat_dim, kd_T; train epochs, w_cls,
# w_dae, w_gae; set_optimizer reads none)
COMPILED_KEYS = ("feat_dim", "kd_T", "epochs", "w_cls", "w_dae", "w_gae")
STAGE2_REPRO_DIR = "stage2_repro"        # the run-dir name of the only variant that may take stage1_checkpoint
DNN_LOADER_WORKERS = 16                  # spatialid/trainer.py DnnTrainer.train: DataLoader(num_workers=16), fixed
OFFICIAL_MIN_GENES = 500                 # the official annotation()'s calculate_qc_metrics uses scanpy's default
                                         # percent_top (50, 100, 200, 500): IndexError on a query with < 500 genes
STAGE1_OUT = "stage1_learn_sc_dnn.bgi"   # the kept stage-1 DNN in the run dir (stage1_keep: true)
# the stage-1 identity a consumer must share with its producer (every key must be equal)
STAGE1_ID_KEYS = ("reference_sha256", "seed", "threads", "stage1_params", "label_key", "shared_only", "adapter_sha256",
                  "stage1_code_sha256", "loader_code_sha256", "env", "stage1_device", "device_name", "host",
                  "query_passed_to_stage1", "smoke")


def refuse(msg):
    """A configuration the adapter will not run: message on stderr, exit code 1, before any work."""
    raise SystemExit(f"Spatial-ID adapter REFUSED: {msg}")


def preflight(p, args, mode, setting_id):
    """Checks that need no data and no torch (see the module docstring, "Refusals"). Returns the trainer."""
    trainer = str(p["trainer"])
    if trainer not in TRAINERS:
        refuse(f"trainer must be one of {TRAINERS}, not {trainer!r}")
    if p["tier2_only"] and not p["tier2_host"]:
        refuse("this setting is a Tier-2 job (decision D, 2026-09-29: Spatial-ID kidney runs only in the combined "
               "Tier-2 package, not on GPU1). On the Tier-2 host, pass --param tier2_host=true (job-list params "
               "column: tier2_host=true); see runner/validation/SpatialID/NOTES.md")
    if p["stage1_checkpoint"] or p["stage1_checkpoint_sha256"]:
        if not p["allow_stage1_checkpoint"]:
            refuse("stage1_checkpoint is VALIDATION ONLY: use --variant stage2_repro (never default, compiled_trainer, "
                   "official_trainer or an R1-M1 condition), so that a stage-2-only run can never become a benchmark row")
    if p["allow_stage1_checkpoint"]:
        rd = pathlib.Path(args.out).resolve().parent.name
        if rd != STAGE2_REPRO_DIR or mode != "real":
            refuse(f"allow_stage1_checkpoint is set only by the variant {STAGE2_REPRO_DIR} (real condition); this run "
                   f"writes to {rd!r} (spatial_mode {mode!r})")
        if not (p["stage1_checkpoint"] and p["stage1_checkpoint_sha256"]):
            refuse(f"variant {STAGE2_REPRO_DIR} needs --param stage1_checkpoint=<learn_sc_dnn.bgi> "
                   "stage1_checkpoint_sha256=<sha256>")
    if trainer == "compiled":
        missing = [k for k in COMPILED_KEYS if k not in (p["stage2"]["train"] or {})]
        if missing:
            refuse(f"the compiled trainer (the .pyc imported by the MERFISH script) reads stage2.train {missing}, which "
                   "this setting's configuration lacks (lymph_*: the producers ran only their custom spatial_train.py "
                   "there). The X18 sensitivity row runs on dev_s54_s44")
    if trainer == "official" and not any(fnmatch.fnmatchcase(setting_id, pat) for pat in p["official_settings"]):
        refuse(f"the official trainer is scoped to {p['official_settings']} (R1-M1 lymph/dev/regen; Yunfei 2026-09-29 "
               f"21:20), not {setting_id!r}")
    if (p["stage1_from"] or p["stage1_keep"]) and p["shared_only"]:   # a reusable stage 1 must not depend on the query
        refuse("stage-1 reuse needs shared_only: false: with shared_only the reference is cut to the "
               "query-dependent shared_genes.txt, so stage 1 would depend on the query's gene list")
    if p["stage1_from"]:
        if p["stage1_checkpoint"] or p["allow_stage1_checkpoint"]:
            refuse("stage1_from (reuse of a producer run's stage 1) and stage1_checkpoint / stage2_repro exclude each other")
        if p["stage1_keep"]:
            refuse("a reuse run (stage1_from) is not a producer: drop stage1_keep")
        if not pathlib.Path(str(p["stage1_from"])).is_absolute():
            refuse(f"stage1_from must be the producer's absolute run dir, not {p['stage1_from']!r}")
    if trainer == "official" and mode == "none":
        refuse("spatial_mode none is Spatial-ID's stage-1 prediction, which does not depend on the stage-2 trainer: run "
               "it once as --variant default --param spatial_mode=none (R1-M1 N), not under official_trainer")
    return trainer


def thread_record(args, s1_where, torch_threads_start, pinned):
    """The effective thread counts of this run (versions.json 'threads')."""
    import torch
    rec = {"args_threads": int(args.threads), "pinned": pinned,
           "env": {k: os.environ.get(k) for k in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS")},
           "torch_num_threads_start": torch_threads_start, "torch_num_threads_end": torch.get_num_threads(),
           "torch_num_interop_threads": torch.get_num_interop_threads(),
           "torch_set_num_threads_called": False,   # torch 1.8: threads come from OMP_NUM_THREADS (see main())
           "stage1_device": s1_where,
           "stage1_dataloader_workers": DNN_LOADER_WORKERS if s1_where in ("cpu", "cuda") else 0}
    try:
        from threadpoolctl import threadpool_info
        rec["threadpoolctl"] = [{k: d.get(k) for k in ("user_api", "internal_api", "num_threads", "version")}
                                for d in threadpool_info()]
    except Exception as e:  # noqa: BLE001
        rec["threadpoolctl"] = repr(e)
    return rec


def stage1_identity(p, args, info, s1_where, dev_name):
    """What stage 1 depends on: a consumer may reuse a producer's DNN only if all STAGE1_ID_KEYS are equal."""
    import torch
    ref = pathlib.Path(rio.resolve_input(args.input, "ref.h5ad")).resolve()
    hist = pathlib.Path(sys.prefix) / "conda-meta" / "history"
    cpu = ""
    try:
        cpu = next((ln.split(":", 1)[1].strip() for ln in open("/proc/cpuinfo") if ln.startswith("model name")), "")
    except OSError:
        pass
    drv = None                              # the NVIDIA driver version (first line, read-only)
    try:
        with open("/proc/driver/nvidia/version") as fh:
            drv = fh.readline().strip()
    except OSError:
        pass
    return {"reference_file": str(ref), "reference_sha256": H.sha256_file(ref), "seed": int(args.seed),
            "threads": int(args.threads), "stage1_params": dict(p["stage1"]),
            "label_key": p["source_label_key"] or rio.LABEL_KEY, "shared_only": bool(p["shared_only"]),
            "adapter_sha256": H.sha256_file(__file__), "stage1_code_sha256": dict(p["spatialid_code_pins"]),
            # the runner code that loads and shapes the reference (run.py code_fingerprint scope);
            # RUNNER_ROOT is the run's snapshot, so these are the copies that ran
            "loader_code_sha256": {"common/io.py": H.sha256_file(rio.__file__),
                                   "adapters/_lib/yf_py_helpers.py": H.sha256_file(H.HERE)},
            "env": {"prefix": sys.prefix, "python": platform.python_version(), "torch": torch.__version__,
                    "torch_cuda": getattr(torch.version, "cuda", None), "cudnn": torch.backends.cudnn.version(),
                    "nvidia_driver": drv,
                    "conda_meta_history_sha256": H.sha256_file(hist) if hist.is_file() else None},
            "stage1_device": s1_where, "device_name": dev_name if s1_where == "cuda" else cpu,
            "host": socket.gethostname(), "query_passed_to_stage1": "none (0-cell placeholder)",
            "smoke": bool(info["smoke"])}


def ckpt_digest(path):
    """sha256 of the stage-1 DNN's state dict (sorted keys, dtype, shape, bytes) and label/marker lists, to compare
    the weights of two runs (the file sha is recorded too)."""
    import torch
    ck = torch.load(str(path), map_location="cpu")
    sd = ck["model"].state_dict()
    h = hashlib.sha256()
    for k in sorted(sd):
        a = sd[k].detach().cpu().contiguous()
        h.update(f"{k}|{a.dtype}|{tuple(a.shape)}|".encode())
        h.update(a.numpy().tobytes())
    h.update(json.dumps([[str(x) for x in ck["label_names"]], [str(x) for x in ck["marker_genes"]],
                         int(ck["batch_size"])]).encode())
    return h.hexdigest()


def check_reuse(p, ident):
    """The producer run named by stage1_from must be finished, keep its DNN, and share the stage-1 identity.
    Returns (checkpoint path, the producer's stage-1 record); refuses otherwise."""
    src = pathlib.Path(str(p["stage1_from"]))
    try:
        rt = json.loads((src / "runtime.json").read_text())
        pv = json.loads((src / "versions.json").read_text())
    except (OSError, json.JSONDecodeError) as e:
        refuse(f"stage1_from {src}: no finished producer run there ({e})")
    if rt.get("status") != "ok":
        refuse(f"stage1_from {src}: producer status {rt.get('status')!r}, not 'ok' (run the producer list first)")
    rec = pv.get("stage1") or {}
    if not rec.get("kept") or rec.get("mode") != "trained":
        refuse(f"stage1_from {src}: not a producer (it must have trained stage 1 with stage1_keep: true)")
    pid = rec.get("identity") or {}
    bad = {k: {"producer": pid.get(k), "this job": ident.get(k)} for k in STAGE1_ID_KEYS if pid.get(k) != ident.get(k)}
    if bad:
        refuse(f"stage1_from {src}: the stage-1 identity differs in {sorted(bad)}: {json.dumps(bad, default=str)[:1500]}")
    ck = src / STAGE1_OUT
    if not ck.is_file() or H.sha256_file(ck) != rec.get("checkpoint_sha256"):
        refuse(f"stage1_from {src}: {STAGE1_OUT} is missing or differs from the recorded checkpoint_sha256")
    return ck, rec


def check_pins(root, pins, what):
    root = pathlib.Path(root).resolve()
    got = {rel: H.sha256_file(root / rel) if (root / rel).is_file() else "missing" for rel in pins}
    bad = {k: {"pinned": v, "found": got[k]} for k, v in pins.items() if got[k] != v}
    if bad:
        raise RuntimeError(f"{what} at {root} differs from its pins: {bad}")
    return got


def import_code(p, log):
    sys.dont_write_bytecode = True          # the pinned code trees may be read-only: never write __pycache__
    code = pathlib.Path(p["spatialid_code"]).resolve()
    shas = check_pins(code, p["spatialid_code_pins"], "Spatial-ID code")
    for k in [k for k in sys.modules if k in ("spatialid", "spatial_train") or k.startswith("spatialid.")]:
        raise RuntimeError(f"{k} was imported before the pinned tree")
    sys.path.insert(0, str(code))
    try:
        spatialid = importlib.import_module("spatialid")
        spatial_train = importlib.import_module("spatial_train")
    finally:
        sys.path.remove(str(code))
    for m in (spatialid, spatial_train):
        if not str(pathlib.Path(m.__file__).resolve()).startswith(str(code) + os.sep):
            raise RuntimeError(f"{m.__name__} imported from {m.__file__}, not from {code}")
    compiled = None
    if p["trainer"] == "compiled":
        pyc = pathlib.Path(p["compiled_trainer_pyc"]).resolve()
        if H.sha256_file(pyc) != p["compiled_trainer_pyc_sha256"]:
            raise RuntimeError(f"compiled trainer {pyc} differs from compiled_trainer_pyc_sha256")
        loader = importlib.machinery.SourcelessFileLoader("cell_type_annotation_model", str(pyc))
        spec = importlib.util.spec_from_loader("cell_type_annotation_model", loader)
        compiled = importlib.util.module_from_spec(spec)
        loader.exec_module(compiled)
        shas["compiled_trainer_pyc"] = p["compiled_trainer_pyc_sha256"]
    log(f"Spatial-ID code {code} ({len(p['spatialid_code_pins'])} pinned files)"
        + (f"; compiled trainer {p['compiled_trainer_pyc']}" if compiled else ""))
    return spatialid, spatial_train, compiled, shas


def import_official(p, log):
    """The official SpatialID 1.0.4 package (the PyPI wheel, identical to STOmics/SpatialID 8cda5b2), pinned. It has
    the same module name and absolute imports (`from spatialid import ...`) as the original scripts' tree, so that
    tree's spatialid modules (stage 1 is done by now) are dropped from sys.modules first. Stage 1's checkpoint then
    unpickles to the official spatialid.dnn.DNNModel, whose file is identical to the original tree's (same sha256 pin)."""
    code = pathlib.Path(p["official_code"]).resolve()
    shas = check_pins(code, p["official_code_pins"], "official SpatialID 1.0.4 code")
    for k in [k for k in sys.modules if k == "spatialid" or k.startswith("spatialid.")]:
        del sys.modules[k]
    sys.path.insert(0, str(code))
    try:
        off = importlib.import_module("spatialid")
    finally:
        sys.path.remove(str(code))
    for k, m in list(sys.modules.items()):
        if (k == "spatialid" or k.startswith("spatialid.")) and getattr(m, "__file__", None):
            if not str(pathlib.Path(m.__file__).resolve()).startswith(str(code) + os.sep):
                raise RuntimeError(f"{k} imported from {m.__file__}, not from {code}")
    log(f"official SpatialID 1.0.4 code {code} ({len(p['official_code_pins'])} pinned files)")
    return off, {f"official/{k}": v for k, v in shas.items()}


def seed_all(seed):
    import torch
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True


def clean_spatial(sp_arr):
    """clean_spatial_obsm() of the stage-2 scripts for a numeric array: first two columns, float32, NaN rows marked."""
    a = np.asarray(sp_arr, dtype=float)[:, :2]
    keep = ~np.any(np.isnan(a), axis=1)
    return a.astype(np.float32), keep


def sha256_array(a):
    return hashlib.sha256(np.ascontiguousarray(a).tobytes()).hexdigest()


def stage2(adata, ckpt_path, p, dev, spatial_train, compiled, log, first_stage_only=False):
    """spatial_classification_tool() of the original stage-2 scripts, without the truth-based evaluation lines.
    adata: the query (counts in X, obsm['spatial']). Returns per-cell outputs for the cells that stage 2 keeps."""
    import scanpy as sc
    import torch
    import torch_geometric
    s2 = p["stage2"]
    pre = s2.get("preprocess") or {}
    if s2.get("lymph_filters"):              # humanLymph_annotation.py: the dataset == 'HumanLymph' branch
        if pre.get("filter_mt", True):
            adata.var["mt"] = adata.var_names.str.startswith(("Mt-", "mt-"))
            sc.pp.calculate_qc_metrics(adata, qc_vars=["mt"], inplace=True)
            adata = adata[adata.obs["pct_counts_mt"] < 10].copy()
        if pre.get("cell_min_counts", 0) > 0:
            sc.pp.filter_cells(adata, min_counts=pre["cell_min_counts"])
        if pre.get("gene_min_cells", 0) > 0:
            sc.pp.filter_genes(adata, min_cells=pre["gene_min_cells"])
        if pre.get("cell_max_counts_percent", 100) < 100:
            max_counts = np.percentile(adata.X.sum(1), pre["cell_max_counts_percent"])
            sc.pp.filter_cells(adata, max_counts=max_counts)
    if not isinstance(adata.X, np.ndarray):
        adata.X = adata.X.toarray()
    if s2.get("drop_mask"):                  # every other script: `if dataset != 'Stereoseq'` (drop_rate 0: a no-op
        drop = (np.random.random(adata.shape) > float(pre.get("drop_rate", 0))) * 1.   # that still draws the RNG)
        adata.X = adata.X * drop
    checkpoint = torch.load(ckpt_path)
    dnn_model = checkpoint["model"].to(dev)
    dnn_model.eval()
    marker_genes = checkpoint["marker_genes"]
    gene_indices = adata.var_names.get_indexer(marker_genes)
    adata_X = np.pad(adata.X, ((0, 0), (0, 1)))[:, gene_indices]
    norm = np.linalg.norm(adata_X, axis=1, keepdims=True)
    norm[norm == 0] = 1
    inputs = torch.Tensor(adata_X / norm).split(int(s2.get("transfer_batch_size", 512)))
    outs = []
    with torch.no_grad():
        for x in inputs:
            outs.append(dnn_model(x.to(dev)).detach().cpu().numpy())
    label_names = list(checkpoint["label_names"])
    pseudo = np.concatenate(outs)
    adata.obsm["pseudo_label"] = pseudo
    pseudo_class = [label_names[i] for i in pseudo.argmax(1)]
    if first_stage_only:                     # spatial_mode none: Spatial-ID's first-stage (DNN) predictions, before the graph
        prob = torch.softmax(torch.from_numpy(pseudo), dim=1).numpy()
        out = pd.DataFrame({"celltype_pred": pseudo_class, "pseudo_class": pseudo_class}, index=adata.obs_names)
        return out, pd.DataFrame(prob, index=adata.obs_names, columns=label_names), {
            "first_stage_only": True, "n_pseudo_classes": len(label_names), "n_cells_stage2": int(adata.n_obs)}

    sc.pp.normalize_total(adata, target_sum=1e4)
    sc.pp.log1p(adata)
    X = (adata.X - adata.X.mean(0)) / (adata.X.std(0) + float(s2.get("zscore_eps", 1e-10)))
    gene_mat = torch.Tensor(X)
    coords = np.asarray(adata.obsm["spatial"], dtype=float)
    if s2.get("translate_to_section_min"):   # mouse.py 'Hyp_3D' block: each section moved to its minimum (one section)
        coords = coords - coords.min(0)
    coords, keep = clean_spatial(coords)
    if not keep.all():
        raise RuntimeError(f"{int((~keep).sum())} query cells have no coordinates")
    cfg = copy.deepcopy(s2["train"])
    data = torch_geometric.data.Data(x=gene_mat, pos=torch.from_numpy(coords))
    data = torch_geometric.transforms.KNNGraph(k=int(cfg["k_graph"]), loop=True)(data)
    if cfg.get("edge_weight", True):
        data = torch_geometric.transforms.Distance()(data)
        data.edge_weight = 1 - data.edge_attr[:, 0]
    else:
        data.edge_weight = torch.ones(data.edge_index.size(1))
    input_dim = data.num_features
    K = len(label_names)
    remap = None
    probs = None
    extra = {"coords_sha256": sha256_array(coords)}   # structural record: the coordinates the graph was built on
    if p["trainer"] == "compiled":           # as the MERFISH script mouse.py
        data.y = torch.Tensor(pseudo)
        trainer = compiled.SpatialModelTrainer(input_dim, K, dev, cfg)
        trainer.train(data, cfg)
        # The scores. The .pyc's valid() (bytecode L200-L216) is: model.eval(); with no_grad:
        # data.to(device); outputs, _, _ = model(x, edge_index, edge_weight); return outputs.argmax(1). That pass is
        # replicated once here; the label (argmax) and the scores (softmax of the same logits) both come from it, so
        # pred = argmax(probs) exactly. valid() itself is also called, and its agreement with this label is recorded
        # (two GPU passes can flip near-ties through the scatter-add jitter; no RNG draw reaches the logits).
        trainer.model.eval()
        with torch.no_grad():
            d = data.to(trainer.device)
            logits = trainer.model(d.x, d.edge_index, d.edge_weight)[0].float()
        idx = logits.argmax(dim=1).cpu().numpy()
        prob = torch.softmax(logits, dim=1).cpu().numpy()
        idx_valid = np.asarray(trainer.valid(data)).astype(int)
        probs = pd.DataFrame(prob, index=adata.obs_names, columns=label_names)
        extra.update({"label_source": "argmax of one eval pass replicating the compiled trainer's valid() (review R1)",
                      "compiled_valid_agreement": float(np.mean(idx_valid == idx)),
                      "compiled_valid_n_differ": int(np.sum(idx_valid != idx))})
    else:                                    # humanLymph_annotation.py et al.: hard pseudo-labels + spatial_train
        y = torch.as_tensor(pseudo.argmax(axis=1)).to(torch.long)
        uni = torch.unique(y)
        if uni.min().item() != 0 or not torch.equal(uni, torch.arange(len(uni))):
            sorted_uni, _ = torch.sort(uni)
            y = torch.searchsorted(sorted_uni, y)
            remap = sorted_uni.numpy()
        data.y = y
        num_classes = int(data.y.max().item() + 1)
        trainer = spatial_train.SpatialModelTrainer(input_dim, num_classes, dev, cfg)
        trainer.train(data, cfg)
        logits = trainer.predict(data)
        idx = logits.argmax(dim=1).cpu().numpy()
        prob = torch.softmax(logits, dim=1).cpu().numpy()
        if remap is not None:                # FIX: model class j is pseudo class remap[j] (the scripts used pseudo[j])
            idx = remap[idx]
            full = np.zeros((prob.shape[0], K), dtype=prob.dtype)
            full[:, remap] = prob
            prob = full
        probs = pd.DataFrame(prob, index=adata.obs_names, columns=label_names)
    celltype = [label_names[int(i)] for i in idx]
    out = pd.DataFrame({"celltype_pred": celltype, "pseudo_class": pseudo_class}, index=adata.obs_names)
    return out, probs, {"n_classes_model": int(K if remap is None else len(remap)), "n_pseudo_classes": K,
                        "remap_applied": remap is not None, "n_cells_stage2": int(adata.n_obs),
                        "n_genes_stage2": int(adata.n_vars), "n_edges": int(data.edge_index.size(1)), **extra}


def stage2_official(adata, ckpt_path, p, off, work, log):
    """The official SpatialID 1.0.4 stage 2, as released: Transfer.sc2st() (the DNN pseudo-labels) and
    Transfer.annotation() (filter(), a no-op on cells and genes as in learn_sc; normalize_per_cell to 1e4, which drops
    cells with no counts; log1p; z-score; torch.pca_lowrank to pca_dim on the CPU; KNNGraph(k=n_neigh, loop=True) +
    Distance edge weights on obsm['spatial']; SpatialTrainer: KD loss on the soft pseudo-labels, Adam lr 0.01 wd 1e-4,
    StepLR(1, 0.95), w_cls 20, w_dae 1, w_gae 1, 200 epochs; infer = argmax). Plumbing only: device=0 (the
    runner's GPU; the package default 1 would name a second GPU), show_results=False (no plots), and the package's own
    files (model.csv, annotation.bgi, annotation.h5ad) go to the run's _work. Labels only: annotation() keeps no scores."""
    kw = dict(p["official_annotation"])
    n0, g0 = adata.shape
    if min(n0, g0) < int(kw["pca_dim"]):
        raise RuntimeError(f"official annotation(): torch.pca_lowrank needs pca_dim {kw['pca_dim']} <= min(cells, "
                           f"genes) = {min(n0, g0)}")
    coords_sha = sha256_array(np.asarray(adata.obsm["spatial"], dtype=np.float32))
    work.mkdir(parents=True, exist_ok=True)
    tr = off.Transfer(spatial_data=adata, single_data=None, output_path=str(work),
                      device=0 if str(p["device"]).lower() != "cpu" else -1)
    tr.sc2st(sc_pht=str(ckpt_path))
    pseudo_all = tr.st_data.obs["pseudo_class"].astype(str).copy()   # before annotation() may drop empty cells
    n_pseudo_classes = len(tr.st_data.uns["pseudo_classes"])
    log(f"official annotation({kw}) on {tr.device}")
    tr.annotation(show_results=False, **kw)
    st = tr.st_data
    out = pd.DataFrame({"celltype_pred": st.obs["celltype_pred"].astype(str).values}, index=st.obs_names)
    out = out.reindex(pseudo_all.index)
    out["pseudo_class"] = pseudo_all.values
    return out, None, {"trainer_code": "official SpatialID 1.0.4: Transfer.sc2st() + Transfer.annotation()",
                       "annotation_kwargs": kw, "device": str(tr.device), "n_cells_stage2": int(st.n_obs),
                       "n_cells_dropped_by_normalize_per_cell": int(n0 - st.n_obs), "n_genes_stage2": int(st.n_vars),
                       "n_pseudo_classes": n_pseudo_classes, "coords_sha256": coords_sha}


def main():
    t0 = time.time()
    args = rio.parse_args()
    info = H.input_info(args.input)
    p, applied = H.resolve_setting_params(args.params, info["setting_id"], rio.log)
    mode = str(p.get("spatial_mode") or "real").lower()
    if mode not in ("real", "none", "permuted"):
        raise ValueError(f"spatial_mode {mode!r} not supported")
    if mode == "permuted" and not os.environ.get("RUNNER_COORD_PERM"):
        raise RuntimeError("spatial_mode=permuted but RUNNER_COORD_PERM is not set (run through run.py)")
    trainer_kind = preflight(p, args, mode, info["setting_id"])
    # no torch.set_num_threads() here: with torch 1.8 an explicit call > 1 makes the DataLoader workers of stage 1
    # (num_workers=16) segfault; torch takes the thread count from OMP_NUM_THREADS (= --threads, set by the runner)
    import torch
    rio.require_cuda()
    dev_name = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu"
    torch_threads_start = torch.get_num_threads()
    rio.log(f"torch {torch.__version__}: {dev_name}; torch threads {torch_threads_start} (OMP_NUM_THREADS="
            f"{os.environ.get('OMP_NUM_THREADS')!r}); CUDA_VISIBLE_DEVICES={os.environ.get('CUDA_VISIBLE_DEVICES')!r}")
    s1 = dict(p["stage1"])
    skip_s1 = bool(p["stage1_checkpoint"])  # only through the stage2_repro variant (preflight)
    reuse = bool(p["stage1_from"])          # a consumer row: reuses another run's stage-1 DNN
    s1_dev = 0 if (str(s1["device"]).lower() != "cpu" and torch.cuda.is_available()) else -1
    s1_device = "cuda" if s1_dev >= 0 else "cpu"
    s1_where = "skipped" if skip_s1 else (f"reused ({s1_device})" if reuse else s1_device)
    # thread pin: the CPU-trained stage-1 DNN changes with the thread count (synthetic check:
    # different weights at 4 vs 1-2 threads), so every CPU stage 1 (MERFISH, snRNA, kidney) runs at the validated 16;
    # so does the official trainer, whose torch.pca_lowrank runs on the CPU (different bits at 1/6/16 threads)
    pin_why = [w for w, c in (("stage 1 runs on the CPU", s1_where == "cpu"),
                              ("the official trainer's PCA runs on the CPU", trainer_kind == "official")) if c]
    if pin_why and int(args.threads) != int(p["required_threads"]):
        refuse(f"{' and '.join(pin_why)} in this job, and its result depends on the thread count; run with "
               f"--threads {p['required_threads']} (got --threads {args.threads})")
    ident = reuse_ck = reuse_rec = None
    if reuse or p["stage1_keep"]:           # the stage-1 identity of a producer or a consumer
        ident = stage1_identity(p, args, info, s1_device, dev_name)
    if reuse:
        reuse_ck, reuse_rec = check_reuse(p, ident)
        rio.log(f"stage 1 REUSED from {p['stage1_from']} (identity matches; checkpoint {reuse_rec['checkpoint_sha256'][:12]})")
    spatialid, spatial_train, compiled, shas = import_code(p, rio.log)

    ref, query, types = rio.load_inputs(args.input, shared_only=p["shared_only"])
    if trainer_kind == "official":          # refuse what the released annotation() cannot run, before stage 1
        kw = p["official_annotation"]
        n_counts = int((np.asarray(query.X.sum(1)).ravel() > 0).sum())
        if query.n_vars < OFFICIAL_MIN_GENES:
            refuse(f"the official annotation() needs >= {OFFICIAL_MIN_GENES} query genes (calculate_qc_metrics' default "
                   f"percent_top); this query has {query.n_vars}")
        if int(kw["pca_dim"]) > min(n_counts, query.n_vars):
            refuse(f"the official annotation() needs pca_dim {kw['pca_dim']} <= min(cells with counts, genes) = "
                   f"{min(n_counts, query.n_vars)}")
    work = pathlib.Path(args.out) / "_work" / "spatialid"
    work.mkdir(parents=True, exist_ok=True)
    import anndata as ad
    src_key = p.get("source_label_key")
    recode = dict(p.get("label_recode") or {})
    label = rio.LABEL_KEY
    if src_key:
        H.check_recode(ref.obs, src_key, recode, label)
        ann = ref.obs[src_key].astype(str)
    else:
        ann = ref.obs[label].astype(str)
    sc_data = ad.AnnData(X=ref.X.astype(np.float32), obs=pd.DataFrame({"ann": pd.Categorical(ann.values)}, index=ref.obs_names),
                         var=pd.DataFrame(index=ref.var_names))
    st_data = ad.AnnData(X=query.X.astype(np.float32), obs=pd.DataFrame(index=query.obs_names),
                         var=pd.DataFrame(index=query.var_names))
    st_data.obsm["spatial"] = np.asarray(query.obsm["spatial"], dtype=float)
    query_ids = [str(x) for x in query.obs_names]
    del ref, query
    t_load = time.time()

    # stage 1 (DNN on the reference)
    ckpt = work / "learn_sc_dnn.bgi"
    if reuse:                               # the producer's kept DNN (identity and sha checked above)
        ckpt = reuse_ck
    elif skip_s1:                             # VALIDATION ONLY (variant stage2_repro): a given stage-1 DNN
        c = pathlib.Path(p["stage1_checkpoint"]).resolve()
        if H.sha256_file(c) != p["stage1_checkpoint_sha256"]:
            raise RuntimeError(f"stage1_checkpoint {c} does not match stage1_checkpoint_sha256")
        ckpt = c
        rio.log(f"stage 1 SKIPPED (variant {STAGE2_REPRO_DIR}): using the given DNN checkpoint {c}")
    else:
        seed_all(args.seed)
        # stage 1 trains on the reference only; learn_sc() never reads spatial_data, so a 0-cell placeholder stands in
        # for the query (the DNN is query-independent by construction and can be reused across conditions and queries)
        no_query = ad.AnnData(X=np.zeros((0, st_data.n_vars), dtype=np.float32), var=pd.DataFrame(index=st_data.var_names))
        tr = spatialid.Transfer(spatial_data=no_query, single_data=sc_data, output_path=str(work), device=s1_dev)
        rio.log(f"stage 1: learn_sc({s1}) on {'cuda' if s1_dev >= 0 else 'cpu'}")
        tr.learn_sc(filter_mt=s1["filter_mt"], min_cell=s1["min_cell"], min_gene=s1["min_gene"], max_cell=s1["max_cell"],
                    ann_key="ann", batch_size=int(s1["batch_size"]), epoch=int(s1["epoch"]), lr=float(s1["lr"]))
    t_s1 = time.time()

    # stage 2 (graph model on the query)
    seed_all(args.seed)
    q = ad.AnnData(X=st_data.X.copy() if not sp.issparse(st_data.X) else st_data.X.copy(), obs=pd.DataFrame(index=query_ids),
                   var=pd.DataFrame(index=st_data.var_names))
    q.obsm["spatial"] = st_data.obsm["spatial"].copy()
    dev = torch.device("cuda" if (str(p.get("device", "cuda")).lower() != "cpu" and torch.cuda.is_available()) else "cpu")
    if trainer_kind == "official":
        off, off_shas = import_official(p, rio.log)
        shas.update(off_shas)
        out, probs, rec = stage2_official(q, ckpt, p, off, work / "official", rio.log)
    else:
        out, probs, rec = stage2(q, str(ckpt), p, dev, spatial_train, compiled, rio.log,
                                 first_stage_only=(mode == "none"))
    kept = out["celltype_pred"].notna()
    rec["stage2_vs_stage1_agreement"] = float((out["celltype_pred"][kept] == out["pseudo_class"][kept]).mean())
    t_s2 = time.time()
    if reuse and H.sha256_file(reuse_ck) != reuse_rec["checkpoint_sha256"]:   # the DNN must not change between
        raise RuntimeError(f"{reuse_ck} changed while this run used it")   # check_reuse and stage 2 (e.g. a --force producer)

    lab = out["celltype_pred"].reindex(query_ids)
    if src_key:
        native_src = lab.copy()
        lab = H.recode_labels(lab.fillna("unassigned"), recode)
        lab[native_src.isna()] = "unassigned"
        if probs is not None:
            probs = H.recode_scores(probs, recode, types)
    lab = lab.fillna("unassigned")
    native = pd.DataFrame({"pseudo_class": out["pseudo_class"].reindex(query_ids)}, index=query_ids)
    if src_key:
        native["pred_source_label"] = native_src
    if probs is not None:
        native["q_max"] = probs.max(axis=1).reindex(query_ids)
    pred = pd.DataFrame({"cell_id": query_ids, "pred_label": lab.values})
    # the stage-1 record (every run); a producer keeps its DNN as a run output
    if reuse:
        s1_rec = {"mode": "reused", "kept": False, "from": str(p["stage1_from"]), "checkpoint": str(reuse_ck),
                  "checkpoint_sha256": reuse_rec["checkpoint_sha256"], "state_dict_sha256": reuse_rec["state_dict_sha256"],
                  "producer_job_json_sha256": (H.sha256_file(reuse_ck.parent / "job.json")   # traces the producer run
                                               if (reuse_ck.parent / "job.json").is_file() else None),
                  "identity": ident, "d16_timing": "exclude (stage 1 reused; D16 timings come from non-reuse runs)"}
    else:
        s1_rec = {"mode": "skipped (stage2_repro)" if skip_s1 else "trained", "kept": False,
                  "checkpoint_sha256": H.sha256_file(ckpt), "state_dict_sha256": ckpt_digest(ckpt),
                  "query_passed_to_stage1": "none (0-cell placeholder)" if not skip_s1 else None}
        if p["stage1_keep"] and not skip_s1:
            shutil.copyfile(ckpt, pathlib.Path(args.out) / STAGE1_OUT)
            if H.sha256_file(pathlib.Path(args.out) / STAGE1_OUT) != s1_rec["checkpoint_sha256"]:
                raise RuntimeError(f"the copy of the stage-1 DNN to {STAGE1_OUT} differs from its source")
            s1_rec.update({"kept": True, "checkpoint": STAGE1_OUT, "identity": ident})
    versions = rio.package_versions("torch", "torch-geometric", "torch-sparse", "torch-scatter", "torch-cluster",
                                    "scanpy", "anndata")
    versions.update(H.provenance(__file__, {
        "setting_id": info["setting_id"], "setting_overrides_applied": applied, "resolved_params": p, "seed": args.seed,
        "device": str(dev), "device_name": dev_name, "code_sha256": shas, "trainer": trainer_kind, "stage2": rec,
        "threads": thread_record(args, s1_where, torch_threads_start, bool(pin_why)), "stage1": s1_rec,
        "n_unassigned": int((lab == "unassigned").sum()),
        "timings_s": {"load": round(t_load - t0, 1), "stage1": round(t_s1 - t_load, 1), "stage2": round(t_s2 - t_s1, 1),
                      "stage1_reused": reuse}}))
    rio.write_outputs(args.out, pred, probs_df=probs, native_df=native, versions=versions)


if __name__ == "__main__":
    main()
