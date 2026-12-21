#!/usr/bin/env python
"""scCello adapter (the scCello code of the published runs, imported in place from params['sccello_code'] and
pinned by sha256; checkpoint katarinayuan/scCello-zeroshot from Hugging Face at a pinned revision). Reads the
standard inputs and writes pred.csv, probs.csv, native.csv and versions.json. Two modes (params['mode']):

  head_tuning       sccello/script/head_tuning.py --training_type linear_probing (the published "head tuning", 0.585;
                    the same file as scCello/head_tuning.py in this repository; the published run used an earlier
                    script, run_cell_type_classification.py, with the same model and trainer functions):
                    load_model_supervised() freezes model.bert, only the linear classifier trains;
                    cell_type_classification_bert_training_probing.json (lr 5e-3, 25 epochs, batch 24, warmup 500).
  partial_finetune  fine_tune_with_umap.py --training_type partial_finetune --unfreeze_layers 2
                    --change_learning_rate 5e-5 --change_num_train_epochs 15 (the published "partial fine-tuning",
                    0.632; scCello/fine_tune.py in this repository plus UMAP plotting, with the same
                    load_model_supervised and build_supervised_trainer): top-2 BERT layers + bert.pooler +
                    bert.embeddings.LayerNorm + classifier train; cell_type_classification_bert_training.json.

The original functions are called as they are: ProcessSingleCellData.from_h5ad_adata(is_cellxgene=False)
(tokenisation: vocabulary genes, size factor 1e4, divide by the Geneformer gene medians, rank, <cls> first),
utils.config.build_training_args (the JSON config + change_* overrides), load_model_supervised and
build_supervised_trainer from the original script of each mode (HF Trainer, the pad-to-2048 collator,
compute_metrics, softmax preprocess_logits_for_metrics).

Changes (docs/methods/scCello.md):
  * inputs: the standard reference (raw counts) and query; the class space = the reference types. The original
    runs trained on section 6 but mapped labels with the QUERY's id map and evaluated on two halves of the query.
  * epochs: the variants in methods/scCello.yaml use the package defaults (head_tuning 20, partial_finetune 10)
    instead of the published 25 / 15.
  * validation on a stratified 10% split of the REFERENCE (= upstream scCello's 10% split of the training data),
    and the weights of the epoch with the best validation macro-F1 predict the query (upstream
    load_best_model_at_end by macro-F1; the original config.py forced save_strategy='no' and kept the last epoch).
    The best weights are kept in memory (no checkpoints on disk).
    validation_source 'input_block' (the *_valblock variants, a sensitivity row): ALL reference cells train and
    the input dir's labelled validation block val.h5ad (e.g. section 7) is the evaluation set; same metric.
  * seeds: helpers.set_seed + TrainingArguments(seed=data_seed=--seed) (the original runs: 42 everywhere).
  * report_to 'none', WANDB_MODE=disabled (wandb.init(mode='disabled') so the model's wandb.log is a no-op); a
    1-process torch.distributed group (file:// init) because the model's forward calls dist.get_rank().
  * the pretrained weights are verified: every checkpoint tensor that the classification model has is equal after
    loading (max |diff| = 0), the only model tensors not in the checkpoint are classifier.*; freezing is asserted.
  * probs.csv = softmax(logits) once (the original CSV applied softmax to the already-softmaxed predictions).
  * pad_to_max_length=false (method-file default): pad each batch to its longest cell instead of 2,048 tokens
    (4.5-7x faster; attention masks make the <cls> output the same up to float rounding: max |dlogit| 2.5e-6 on the
    smoke query). true = the published padding.
pred.csv = argmax of the class probabilities (= argmax of the logits, the published y_pred);
native.csv = pred_label, prob_max/second, n_tied_max, best_epoch.
"""
import argparse
import importlib.util
import os
import pathlib
import sys
import time

_here = pathlib.Path(__file__).resolve().parent
sys.path[:] = [q for q in sys.path if pathlib.Path(q or ".").resolve() != _here]
_s = importlib.util.spec_from_file_location("fm_common", _here / "_lib" / "fm_common.py")
F = importlib.util.module_from_spec(_s)
_s.loader.exec_module(F)
rio, H = F.rio, F.H

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import scipy.sparse as sp  # noqa: E402

MODES = ("head_tuning", "partial_finetune")
PRODUCER = {"head_tuning": ("sccello/script/head_tuning.py", "linear_probing"),
            "partial_finetune": ("fine_tune_with_umap.py", "partial_finetune")}
DATA_SOURCE = "reference_val"          # metric-name prefix (the original runs: 'frac_indist' = their query halves)


def load_module(path, name):
    spec = importlib.util.spec_from_file_location(name, str(path))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def resolve_checkpoint(p):
    """Local snapshot dir if params['checkpoint_dir'] exists, else a Hugging Face download of the pinned revision
    into the run's _work (deleted by the runner on success). The weights / config md5 pins apply either way."""
    d = p.get("checkpoint_dir")
    if d and pathlib.Path(d).is_dir():
        src = {"source": "local", "dir": str(d)}
    else:
        from huggingface_hub import snapshot_download
        dest = F.work_dir() / "hf_checkpoint"
        d = snapshot_download(p["hf_repo"], revision=p["hf_revision"], local_dir=str(dest),
                              cache_dir=str(F.work_dir() / "hf_cache"))
        src = {"source": "huggingface", "repo": p["hf_repo"], "revision": p["hf_revision"], "dir": str(d),
               "requested_local_dir": p.get("checkpoint_dir")}
    d = pathlib.Path(d)
    src["weights_md5"] = F.check_pin(d / "pytorch_model.bin", p.get("weights_md5"), "scCello weights")
    src["config_md5"] = F.check_pin(d / "config.json", p.get("config_md5"), "scCello config")
    return d, src


def to_counts_adata(ad, adata, labels, ids):
    """AnnData in the tokenisation input format of the original runs: raw counts in X (preprocess_anndata asserts
    integers when there is no .raw), obs cell_type + cell_ids, var_names = gene symbols."""
    X = sp.csr_matrix(adata.X).astype(np.float32)
    obs = pd.DataFrame({"cell_type": list(labels), "cell_ids": list(ids)}, index=pd.Index(list(ids), dtype=str))
    return ad.AnnData(X=X, obs=obs, var=pd.DataFrame(index=pd.Index(list(map(str, adata.var_names)))))


def main():
    timer = F.Timer()
    args = rio.parse_args()
    info = H.input_info(args.input)
    p, applied = H.resolve_setting_params(args.params, info["setting_id"], rio.log)
    mode = p.get("mode")
    if mode not in MODES:
        raise SystemExit(f"params 'mode' must be one of {MODES}, not {mode!r}: run with --variant <mode>")
    os.environ.setdefault("WANDB_MODE", "disabled")
    code = pathlib.Path(p["sccello_code"])            # the scCello code tree of the published runs
    vocab_root = pathlib.Path(p["sccello_vocab_root"])  # data/token_vocabulary/*.pkl (not in that tree)
    F.add_sys_path(code, "sccello_code")
    import torch
    import torch.distributed as dist
    import anndata as ad
    import datasets
    import transformers
    import wandb
    from transformers import TrainerCallback, TrainingArguments
    from sccello.src.utils import data_loading, helpers
    from sccello.src.utils import config as utils_config
    if not str(pathlib.Path(data_loading.__file__).resolve()).startswith(str(code.resolve())):
        raise RuntimeError(f"sccello imported from {data_loading.__file__}, expected {code}")
    data_loading.EXC_DIR = str(vocab_root)           # get_prestored_data() reads f"{EXC_DIR}/data/token_vocabulary/..."
    tv = vocab_root / "data" / "token_vocabulary"
    pins = {k: F.check_pin(tv / f, (p.get("vocab_md5") or {}).get(k), f"scCello {f}")
            for k, f in (("token_dictionary", "token_dictionary.pkl"), ("gene_median_dictionary", "gene_median_dictionary.pkl"),
                         ("vocab_id2name", "vocab_id2name.csv"))}
    from sccello.src.data.data_proc import ProcessSingleCellData
    from sccello.src.collator.collator_for_classification import DataCollatorForCellClassification
    script_rel, training_type = PRODUCER[mode]
    prod = load_module(code / script_rel, f"sccello_producer_{mode}")
    code_pins = p.get("sccello_code_pins") or {}      # {relpath: sha256} of the published code; a different tree stops here
    if code_pins:
        bad = {}
        for rel, want in code_pins.items():
            f = code / rel
            got = H.sha256_file(f) if f.is_file() else "missing"
            if got != want:
                bad[rel] = got
        if bad:
            raise RuntimeError(f"scCello code at {code} differs from the pinned code of the published runs "
                               f"(sccello_code_pins): {bad}. Compare it with that code before running; do not unpin silently.")
        rio.log(f"scCello code: {len(code_pins)} files match the pinned sha256")
    device, dev_name = H.torch_setup(args.threads, want_gpu=True, log=rio.log)
    ckpt_dir, ckpt_src = resolve_checkpoint(p)

    # ---- process group + wandb as the published torchrun runs had them (forward calls dist.get_rank / wandb.log) ---
    if not dist.is_initialized():
        init_file = F.work_dir() / "dist_init"
        if init_file.exists():
            init_file.unlink()
        dist.init_process_group(backend="gloo", init_method=f"file://{init_file}", rank=0, world_size=1)
    wandb.init(mode="disabled")

    # ---- seeds -------------------------------------------------------------------------------------------------
    helpers.set_seed(args.seed)                       # random, numpy, torch, cuda, cudnn.deterministic (original helper)
    seeded = ["sccello helpers.set_seed (random, numpy, torch, torch.cuda, cudnn.deterministic)",
              "TrainingArguments.seed", "TrainingArguments.data_seed"]
    rio.log(f"mode {mode}; seed {args.seed} -> {seeded}; params {p}")

    # ---- inputs -> tokens (ProcessSingleCellData.from_h5ad_adata, is_cellxgene=False) --------------------------
    ref, query, types = rio.load_inputs(args.input, shared_only=p["shared_only"])
    sp_rec = H.apply_spatial_mode(query, p.get("spatial_mode", "real"), rio.log)
    query_ids = list(map(str, query.obs_names))
    ref_labels = ref.obs[rio.LABEL_KEY].astype(str).values
    type2id = {t: i for i, t in enumerate(types)}
    vsrc = F.validation_source(p)
    val, val_rep = (F.load_validation_block(args.input, ref, types, query_ids=query_ids) if vsrc == "input_block"
                    else (None, None))
    if val is None:
        tr_idx, va_idx = F.reference_split(ref_labels, float(p["val_fraction"]), args.seed)
        rio.log(f"reference split (stratified, seed {args.seed}): train {len(tr_idx)}, val {len(va_idx)}; query {query.n_obs}")
    else:                                             # *_valblock variants: all reference cells train
        tr_idx, va_idx = np.arange(ref.n_obs), np.arange(0)
        rio.log(f"validation block: train {len(tr_idx)} (all reference cells), val {val.n_obs}; query {query.n_obs}")
    ref_ids = list(map(str, ref.obs_names))
    ref_ds = ProcessSingleCellData.from_h5ad_adata(
        to_counts_adata(ad, ref, ref_labels, ref_ids), "reference", is_cellxgene=False)
    qry_ds = ProcessSingleCellData.from_h5ad_adata(
        to_counts_adata(ad, query, ["query"] * query.n_obs, query_ids), "query", is_cellxgene=False)
    val_ds, val_ids = None, None
    if val is not None:
        val_ids = list(map(str, val.obs_names))
        val_ds = ProcessSingleCellData.from_h5ad_adata(
            to_counts_adata(ad, val, val.obs[rio.LABEL_KEY].astype(str).values, val_ids), "validation", is_cellxgene=False)
    del ref, query, val

    def prep(ds):                                     # get_fracdata: cell_type -> label, gene_token_ids -> input_ids
        return ds.rename_columns({"cell_type": "label", "gene_token_ids": "input_ids"})
    ref_ds = prep(ref_ds)
    qry_ds = prep(qry_ds).remove_columns(["label"])     # the query carries no label
    ref_ds = ref_ds.map(lambda e: {"label": int(type2id[e["label"]])}, num_proc=None)
    ref_ds = ref_ds.cast_column("label", datasets.Value("int64"))
    if list(ref_ds["cell_id"]) != ref_ids:
        raise RuntimeError("tokenised reference order differs from ref.h5ad")
    if list(qry_ds["cell_id"]) != query_ids:
        raise RuntimeError("tokenised query order differs from query.h5ad")
    if val_ds is None:
        trainset, evalset = ref_ds.select(tr_idx), ref_ds.select(va_idx)
    else:
        val_ds = prep(val_ds).map(lambda e: {"label": int(type2id[e["label"]])}, num_proc=None)
        val_ds = val_ds.cast_column("label", datasets.Value("int64"))
        if list(val_ds["cell_id"]) != val_ids:
            raise RuntimeError("tokenised validation block order differs from val.h5ad")
        trainset, evalset = ref_ds, val_ds
    lens = np.array([len(x) for x in qry_ds["input_ids"]])
    tok_stats = {"median_tokens_per_query_cell_incl_cls": float(np.median(lens)), "max_tokens_query": int(lens.max()),
                 "n_query_cells_over_max_len": int((lens > int(p["model_max_length"])).sum()),
                 "median_tokens_per_ref_cell_incl_cls": float(np.median([len(x) for x in ref_ds["input_ids"]]))}
    rio.log(f"tokens: {tok_stats}")
    timer.mark("tokenize")

    # ---- training arguments: the original build_training_args on the JSON config, then the runner's changes ----
    ns = argparse.Namespace(
        objective="cell_type_classification", training_type=training_type, unfreeze_layers=int(p["unfreeze_layers"]),
        training_config=str(code / p["training_config"]), pretrained_ckpt=str(ckpt_dir), seed=args.seed,
        output_dir=str(F.work_dir() / "hf_trainer"), data_source=DATA_SOURCE, model_source="model_prototype_contrastive",
        model_class="PrototypeContrastiveForSequenceClassification", indist=1, normalize=int(p["normalize"]),
        pass_cell_cls=int(p["pass_cell_cls"]), batch_effect=None, use_class_weights=int(p["use_class_weights"]),
        wandb_run_name="runner", change_num_train_epochs=p.get("num_train_epochs"),
        change_learning_rate=p.get("learning_rate"), change_per_device_train_batch_size=p.get("per_device_train_batch_size"),
        change_lr_scheduler_type=p.get("lr_scheduler_type"), change_report_to="none",
        change_dataloader_num_workers=p.get("dataloader_num_workers"), change_disable_tqdm=True)
    pathlib.Path(ns.output_dir).mkdir(parents=True, exist_ok=True)
    _, cfg = utils_config.build_training_args(ns, metric_for_best_model=f"{DATA_SOURCE}/macro_f1")
    cfg.update(seed=int(args.seed), data_seed=int(args.seed), report_to="none", save_strategy="no",
               load_best_model_at_end=False)       # best epoch: kept in memory by BestByMetric below
    if cfg.get("eval_strategy") != "epoch" or not cfg.get("do_eval") or not cfg.get("do_train"):
        raise RuntimeError(f"unexpected training config {cfg}")
    if p.get("max_steps"):                           # timing probes only (never in a benchmark run)
        cfg.update(max_steps=int(p["max_steps"]), eval_strategy="steps", eval_steps=int(p["max_steps"]))
    training_args = TrainingArguments(**cfg)
    rio.log(f"training config ({p['training_config']} + changes): { {k: cfg[k] for k in sorted(cfg) if k not in ('output_dir',)} }")

    # ---- model: the original load_model_supervised (from_pretrained + freezing), then verified ----------------
    model = prod.load_model_supervised(ns, training_args, cfg, {t: i for i, t in enumerate(types)})
    ck = torch.load(ckpt_dir / "pytorch_model.bin", map_location="cpu", weights_only=False)
    md = model.state_dict()
    missing = sorted(k for k in md if k not in ck)
    unexpected = sorted(k for k in ck if k not in md)
    # bert.pooler.dense is not in the checkpoint; the pinned BertPooler.forward returns hidden[:, 0] and never uses it.
    # Allowed only after proving that here (the pooler output must not depend on the dense weights).
    pooler_unused = False
    if any(k.startswith("bert.pooler.") for k in missing):
        with torch.no_grad():
            h = torch.randn(2, 5, model.config.hidden_size, device=model.device)
            pooler_unused = bool(torch.equal(model.bert.pooler(h), h[:, 0]))
    bad_missing = [k for k in missing if not (k.startswith("classifier.") or (pooler_unused and k.startswith("bert.pooler.")))]
    if bad_missing:
        raise RuntimeError(f"scCello: model tensors not in the checkpoint (would be random): {bad_missing[:10]}")
    maxdiff = F.compare_loaded(model, ck, what="scCello bert")
    if maxdiff != 0.0:
        raise RuntimeError(f"scCello weights differ from the checkpoint after loading (max |diff| {maxdiff})")
    load_rep = {"n_checkpoint_tensors": len(ck), "n_model_tensors": len(md), "n_loaded": len(md) - len(missing),
                "missing_in_checkpoint (new, randomly initialised)": missing,
                "unexpected_in_checkpoint (unused pretraining heads)": F.summarise_names(unexpected),
                "n_unexpected": len(unexpected), "max_abs_diff_after_load": maxdiff,
                "pooler_dense_unused_by_forward (checked)": pooler_unused,
                "attn_implementation": getattr(model.config, "_attn_implementation", None)}
    rio.log(f"scCello weights: {load_rep}")
    del ck
    n_top = int(p["unfreeze_layers"])
    n_layers = len(model.bert.encoder.layer)
    top = [f"bert.encoder.layer.{i}." for i in range(n_layers - n_top, n_layers)]

    def expect(n):
        if n.startswith("classifier."):
            return True
        if mode == "head_tuning":
            return False
        return any(n.startswith(t) for t in top) or n.startswith("bert.pooler.") or n.startswith("bert.embeddings.LayerNorm.")
    train_rep = F.trainable_report(model, expect=expect, what=f"scCello {mode}")

    # ---- trainer: the original build_supervised_trainer, + best-epoch memory, first-gradient check -------------
    trainer = prod.build_supervised_trainer(ns, training_args, model, trainset, evalset)
    if not p["pad_to_max_length"]:
        base = DataCollatorForCellClassification

        class BatchLongestCollator(base):
            """The original collator, but padded to the longest cell of the batch (<= model_max_length)."""

            def _prepare_batch(self, features):
                full = self.max_length
                self.max_length = min(max(len(f["input_ids"]) for f in features), full)
                try:
                    return super()._prepare_batch(features)
                finally:
                    self.max_length = full
        trainer.data_collator = BatchLongestCollator(model_input_name=["input_ids"], pad_to_multiple_of=None,
                                                     model_max_length=int(p["model_max_length"]))
    history, best, grad_box = [], {"f1": -1.0, "epoch": None, "state": None}, {}
    key = f"eval_{DATA_SOURCE}/macro_f1"

    class BestByMetric(TrainerCallback):
        def on_epoch_begin(self, a, state, control, **kw):
            grad_box["t"] = time.time()

        def on_pre_optimizer_step(self, a, state, control, **kw):
            if "rep" not in grad_box:
                grad_box["rep"] = F.grad_report(kw.get("model") or model)
                rio.log(f"first optimizer step: {grad_box['rep']}")

        def on_evaluate(self, a, state, control, metrics=None, **kw):
            m = metrics or {}
            f1 = float(m[key])
            rec = {"epoch": round(float(state.epoch or 0), 3), "global_step": int(state.global_step),
                   "val_macro_f1": round(f1, 5), "val_acc": round(float(m.get(f"eval_{DATA_SOURCE}/accuracy", np.nan)), 5),
                   "val_loss": round(float(m.get("eval_loss", np.nan)), 5),
                   "epoch_s": round(time.time() - grad_box.get("t", time.time()), 1),
                   "eval_s": round(float(m.get("eval_runtime", np.nan)), 1)}
            history.append(rec)
            if f1 > best["f1"]:                        # strictly better (HF load_best_model_at_end rule)
                best.update(f1=f1, epoch=rec["epoch"],
                            state={k: v.detach().to("cpu", copy=True) for k, v in model.state_dict().items()})
            rio.log(f"eval {rec}; best macro-F1 {best['f1']:.5f} @ epoch {best['epoch']}")
    trainer.add_callback(BestByMetric())
    trainer.train()
    timer.mark("train")
    if best["state"] is None:
        raise RuntimeError("no evaluation ran")
    model.load_state_dict(best["state"])
    rio.log(f"best epoch {best['epoch']} (validation macro-F1 {best['f1']:.5f}) of {len(history)}")

    # ---- query: trainer.predict (predictions = softmax(logits) via preprocess_logits_for_metrics) --------------
    # Row order: with group_by_length=True (set in the original JSON), transformers 4.52 also uses a random
    # LengthGroupedSampler for evaluate()/predict(), so trainer.predict() returns the rows in a shuffled
    # length-grouped order, not in dataset order. The original _save_predictions_as_csv paired those rows with
    # dataset-order cell_ids (the published per-cell labels came from a sequential DataLoader instead). The query
    # is predicted with a SequentialSampler; row alignment is checked below.
    from torch.utils.data import SequentialSampler
    trainer._get_eval_sampler = lambda ds: SequentialSampler(ds)
    out = trainer.predict(qry_ds)
    probs = np.asarray(out.predictions, dtype=np.float64)
    timer.mark("predict")
    if probs.shape != (len(query_ids), len(types)) or not np.isfinite(probs).all():
        raise RuntimeError(f"bad predictions {probs.shape}")
    if np.abs(probs.sum(axis=1) - 1).max() > 1e-4:
        raise RuntimeError("predictions are not probabilities")
    rng = np.random.default_rng(args.seed)
    chk = np.unique(np.concatenate([np.arange(min(24, len(query_ids))),
                                    rng.choice(len(query_ids), size=min(40, len(query_ids)), replace=False)]))
    model.eval()
    with torch.no_grad():
        feats = [{"input_ids": list(qry_ds[int(i)]["input_ids"])} for i in chk]
        b = trainer.data_collator(feats)
        lg = model(input_ids=b["input_ids"].to(model.device), attention_mask=b["attention_mask"].to(model.device)).logits
        manual = torch.softmax(lg.float(), dim=-1).cpu().numpy()
    order_check = {"n_cells_checked": int(chk.size), "max_abs_diff": float(np.abs(manual - probs[chk]).max()),
                   "argmax_agreement": float((manual.argmax(1) == probs[chk].argmax(1)).mean())}
    rio.log(f"row-order check (manual forward of {chk.size} query cells vs trainer.predict rows): {order_check}")
    if order_check["max_abs_diff"] > 1e-3 or order_check["argmax_agreement"] < 1.0:
        raise RuntimeError(f"trainer.predict rows are not in query order: {order_check}")
    versions = rio.package_versions("torch", "transformers", "datasets", "anndata", "wandb", "huggingface_hub")
    versions["sccello_path"] = data_loading.__file__
    croot = code.resolve()                           # the published code tree is imported in place (not in the runner snapshot)
    used = sorted({pathlib.Path(m.__file__).resolve() for m in list(sys.modules.values())
                   if getattr(m, "__file__", None) and str(pathlib.Path(m.__file__).resolve()).startswith(str(croot))})
    versions["sccello_code_sha256"] = {str(f.relative_to(croot)): H.sha256_file(f) for f in used}
    versions.update(H.provenance(__file__, F.jsonable({
        "fm_common_sha256": H.sha256_file(F.HERE), "producer_script": str(code / script_rel),
        "producer_script_sha256": H.sha256_file(code / script_rel), "setting_id": info["setting_id"],
        "setting_overrides_applied": applied, "resolved_params": p, "mode": mode, "seed": args.seed, "seeded": seeded,
        "device": device, "device_name": dev_name, "spatial": sp_rec, "checkpoint": ckpt_src, "vocab_md5": pins,
        "weights_load": load_rep, "trainable": train_rep, "first_step_gradients": grad_box.get("rep"),
        "tokens": tok_stats, "predict_row_order_check": order_check, "reference_split": {"train": int(len(tr_idx)), "val": int(len(va_idx)), "stratified": True},
        "validation_source": vsrc, "validation_block": val_rep,
        "training_config": {k: cfg[k] for k in sorted(cfg) if k != "output_dir"},
        "history": history, "best_epoch": best["epoch"], "best_val_macro_f1": best["f1"],
        "adapter_peak_gpu_alloc_mib": H.peak_gpu_mib(), "timings_s": {**timer.marks, "total": timer.total()}})))
    F.write_outputs(args.out, query_ids, types, probs, pred_idx=probs.argmax(axis=1),
                    native_extra={"best_epoch": np.full(len(query_ids), best["epoch"])}, versions=versions)
    if dist.is_initialized():
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
