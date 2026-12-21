#!/usr/bin/env python
"""Nicheformer adapter (theislab/nicheformer installed in editable mode; pytorch-lightning 2.6, torch 2.8;
checkpoint data/nicheformer.ckpt). Reads the standard inputs and writes pred.csv, probs.csv, native.csv and
versions.json. Two modes (params['mode']):

  head_tuning       as Nicheformer/head_tuning.py (the published "head tuning"):
                    NicheformerFineTune(freeze=True) -> backbone.freeze(), only linear_head trains; AdamW lr 1e-4, wd 1e-3.
  partial_finetune  as Nicheformer/Lymph_Partial_fineTune_embedding.py: embeddings, positional embedding and the
                    encoder layers in params['freeze_layers'] frozen; the other layers (AdamW group lr
                    params['backbone_lr']) + linear_head (params['head_lr']) train. The original script froze 0-8
                    (layers 9-11 train) with backbone lr 1e-5; the method file's default freezes 0-9 (the top two
                    layers train, the same rule as for scGPT and scCello) with the package's single lr 1e-4 for both
                    groups.

Pipeline shared with the original scripts: tokenisation as in the original lymph-node notebook + NicheformerDataset
(genes in the model's 20,310-gene order via symbol -> Ensembl, sf_normalize to 1e4, divide by the technology mean,
rank non-zero genes, 1,500 tokens, 30 aux ids; modality 4 = spatial, specie 5 = human, assay 9 = Xenium as in the
published runs), extract layer 11, mean pooling without the 3 context tokens, niche_classification head, batch 32,
gradient clip 1.0, accumulate 10, CosineWarmupScheduler(warmup 10, max_epochs 100, per optimizer step).

Changes (docs/methods/Nicheformer.md):
  * technology mean: the original runs divided by xenium_mean_script.npy, 18,575/20,310 NaN, so every NaN-mean gene
    became a token whatever its expression. The mean is passed through np.nan_to_num (as the Nicheformer
    tokenisation notebooks do); genes without a mean are then divided by 1. The file / NaN rule are parameters.
  * inputs are raw counts (the notebook tokenised log1p(normalize_total(X)) of an X that was already log-normalised).
  * validation: a stratified 10% split of the REFERENCE (the original runs used section 7, which is not in the
    standard inputs); early stopping where its loss plateaus, and the best-loss weights predict the query (the
    original runs used the last of 100 epochs, never looking at the query).
    validation_source 'input_block' (the *_valblock variants, a sensitivity row closest to the original design):
    ALL reference cells train and the input dir's labelled validation block val.h5ad (e.g. section 7) validates.
  * the pretrained weights are verified (all 164 checkpoint tensors present and equal after load_from_checkpoint,
    which the original call made with strict=False); freezing is asserted per mode; seeds from --seed (original:
    pl.seed_everything(42)).
  * head_feature_cache (head_tuning): the frozen, eval-mode backbone's representation is computed once and the same
    Lightning loop trains linear_head on it (exact: identical losses / predictions on the smoke inputs; ~40x faster).
  * the gene map is the published runs' own mygene result, rebuilt offline from their tokenisation input
    (runner/data/Nicheformer/gene_map_symbol_to_ensembl.tsv, md5-pinned).
pred.csv = argmax of the class logits (= the original predict_step argmax); probs.csv = softmax(logits);
native.csv = pred_label, prob_max/second, n_tied_max, best_epoch.
"""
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
LABEL = "original_clusters"          # label column name of the original scripts (NicheformerFineTune(label=...))


def model_gene_space(adata, gene_map_path, model_genes):
    """Raw counts in the model's 20,310-gene order (as the original tokenisation: symbol -> ENSG, keep genes of model.h5ad,
    ad.concat([model, data], join='outer') -> zeros for absent genes)."""
    gm = pd.read_csv(gene_map_path, sep="\t", dtype=str)
    sym2ens = dict(zip(gm["symbol"], gm["ensembl_id"]))
    col = pd.Index(model_genes)
    src, dst = [], []
    for j, g in enumerate(adata.var_names):
        e = sym2ens.get(g)
        if e is not None:
            k = col.get_loc(e) if e in col else -1
            if k >= 0:
                src.append(j)
                dst.append(k)
    src, dst = np.array(src), np.array(dst)
    if len(set(dst)) != len(dst):
        raise RuntimeError("gene map sends two symbols to one model gene")
    X = sp.csr_matrix(adata.X)[:, src].tocoo()
    Xm = sp.csr_matrix((X.data.astype(np.float32), (X.row, dst[X.col])), shape=(adata.n_obs, len(model_genes)))
    return Xm, len(src)


def cached_representations(ft, loaders, device, torch, complete_masking, n_classes):
    """Head tuning trains only linear_head on NicheformerFineTune.forward()['representation'] (layer-11 output, mean
    over the positions after the 3 context tokens). With freeze=True the backbone is frozen AND in eval mode
    (LightningModule.freeze() calls eval(); Lightning 2.x keeps submodule modes), and complete_masking(p=0.0) masks
    nothing, so the representation of a cell is a fixed function of its tokens: computing it once gives the
    same training problem as recomputing it in every step (the original loop). Asserted here: backbone in eval
    mode with no trainable tensor; head config = single layer, mean, no extractor/softmax, without_context; and
    linear_head(representation) == cls_prediction on the first batch. The CPU RNG state is restored afterwards,
    so the training DataLoader draws the same shuffles as without the cache."""
    hp = ft.hparams
    bad = []
    if ft.backbone.training:
        bad.append("backbone in train mode")
    if any(q.requires_grad for q in ft.backbone.parameters()):
        bad.append("backbone has trainable tensors")
    if hp.extractor or hp.regress_distribution or not hp.without_context or hp.function_layers != "mean" \
            or len(hp.extract_layers) != 1 or hp.pool != "mean" or hp.dim_prediction != 1:
        bad.append(f"head config {dict(hp)}")
    if bad:
        raise RuntimeError(f"head_feature_cache is not exact here: {bad}")
    rng = torch.get_rng_state()
    ft.to(device)
    feats, check = {}, None
    t0 = time.time()
    with torch.no_grad():
        for split, dl in loaders.items():
            xs, ys = [], []
            for b in dl:
                b = {k: v.to(device) for k, v in b.items()}
                b = ft.on_after_batch_transfer(b, 0)
                b = complete_masking(b, 0.0, ft.backbone.hparams.n_tokens + 5)
                o = ft.forward(b["masked_indices"], b["attention_mask"])
                if check is None:
                    check = (ft.linear_head(o["representation"]) - o["cls_prediction"]).abs().max().item()
                    if check != 0.0:
                        raise RuntimeError(f"linear_head(representation) != cls_prediction (max |diff| {check})")
                xs.append(o["representation"].float().cpu())
                ys.append(b[LABEL].cpu())
            feats[split] = (torch.cat(xs), torch.cat(ys))
    torch.set_rng_state(rng)
    rep = {"exact_conditions_asserted": True, "head_vs_forward_max_abs_diff": check,
           "n_cells": {s: int(v[0].shape[0]) for s, v in feats.items()}, "dim": int(feats["test"][0].shape[1]),
           "seconds": round(time.time() - t0, 1), "cpu_rng_restored": True}
    rio.log(f"head_feature_cache: representations {rep}")
    return feats, rep


class FeatureDataset:
    """(representation, label) pairs in the NicheformerDataset item format ({'feat': ..., LABEL: ...})."""

    def __init__(self, x, y):
        self.x, self.y = x, y

    def __len__(self):
        return int(self.x.shape[0])

    def __getitem__(self, i):
        return {"feat": self.x[i], LABEL: self.y[i]}


class CachedHead:
    @staticmethod
    def build(pl, torch, ft):
        """A LightningModule holding the SAME NicheformerFineTune object; training/validation steps are the
        library's niche_classification steps from linear_head onwards; optimiser + scheduler are
        ft.configure_optimizers() (AdamW over ft.parameters(), wd 1e-3, CosineWarmupScheduler per step)."""

        class _CachedHead(pl.LightningModule):
            def __init__(self, ft):
                super().__init__()
                self.ft = ft

            def _step(self, batch, stage):
                n_cls, dim = self.ft.hparams.n_classes, self.ft.hparams.dim_prediction
                pred = self.ft.linear_head(batch["feat"]).view(-1, n_cls, dim)
                label = batch[LABEL].to(torch.float32).view(-1, 1)      # on_after_batch_transfer: float32 label
                loss = self.ft.cls_loss(pred, label.long())
                self.log(f"{stage}/classification_loss", loss, sync_dist=True)
                acc = (torch.argmax(pred, dim=1) == label).float().mean()
                self.log(f"{stage}/accuracy", acc, sync_dist=True)
                return loss

            def training_step(self, batch, batch_idx):
                return self._step(batch, "train")

            def validation_step(self, batch, batch_idx):
                return self._step(batch, "val")

            def configure_optimizers(self):
                return self.ft.configure_optimizers()

        return _CachedHead(ft)


def main():
    timer = F.Timer()
    args = rio.parse_args()
    info = H.input_info(args.input)
    p, applied = H.resolve_setting_params(args.params, info["setting_id"], rio.log)
    mode = p.get("mode")
    if mode not in MODES:
        raise SystemExit(f"params 'mode' must be one of {MODES}, not {mode!r}: run with --variant <mode>")
    repo = pathlib.Path(p["nicheformer_repo"])
    F.add_sys_path(repo / "src", "nicheformer_repo/src")
    import torch
    import anndata as ad
    import pytorch_lightning as pl
    import torch.optim as optim
    from torch.utils.data import DataLoader
    import nicheformer
    from nicheformer.models._nicheformer import Nicheformer, CosineWarmupScheduler
    from nicheformer.models._nicheformer_fine_tune import NicheformerFineTune
    from nicheformer.models._utils import complete_masking
    from nicheformer.data.dataset import NicheformerDataset
    if not str(pathlib.Path(nicheformer.__file__).resolve()).startswith(str((repo / "src").resolve())):
        raise RuntimeError(f"nicheformer imported from {nicheformer.__file__}, expected {repo / 'src'}")
    device, dev_name = H.torch_setup(args.threads, want_gpu=True, log=rio.log)
    if p.get("float32_matmul_precision"):
        torch.set_float32_matmul_precision(p["float32_matmul_precision"])
    ckpt_path = pathlib.Path(p["checkpoint"])
    mean_path = pathlib.Path(p["technology_mean_dir"]) / f"{p['technology_mean']}_mean_script.npy"
    pins = {"checkpoint": F.check_pin(ckpt_path, p.get("checkpoint_md5"), "Nicheformer checkpoint"),
            "technology_mean": F.check_pin(mean_path, (p.get("technology_mean_md5") or {}).get(p["technology_mean"]),
                                           "technology mean"),
            "model_genes": F.check_pin(p["model_genes_h5ad"], p.get("model_genes_md5"), "model.h5ad (gene order)"),
            "gene_map": F.check_pin(p["gene_map"], p.get("gene_map_md5"), "symbol->Ensembl map")}

    # ---- inputs -> the tokenisation input of the original runs -------------------------------------------------
    ref, query, types = rio.load_inputs(args.input, shared_only=p["shared_only"])
    sp_rec = H.apply_spatial_mode(query, p.get("spatial_mode", "real"), rio.log)
    query_ids = list(map(str, query.obs_names))
    seeded = F.seed_everything(args.seed)
    pl.seed_everything(args.seed, workers=True)
    seeded.append("pl.seed_everything(workers=True)")
    rio.log(f"mode {mode}; seed {args.seed} -> {seeded}; params {p}")
    model_genes = list(ad.read_h5ad(p["model_genes_h5ad"], backed="r").var_names)
    vsrc = F.validation_source(p)
    val, val_rep = (F.load_validation_block(args.input, ref, types, query_ids=query_ids) if vsrc == "input_block"
                    else (None, None))
    Xr, n_mapped = model_gene_space(ref, p["gene_map"], model_genes)
    Xq, _ = model_gene_space(query, p["gene_map"], model_genes)
    rio.log(f"genes: {ref.n_vars} shared symbols -> {n_mapped} in the model's {len(model_genes)}-gene vocabulary")
    type2id = {t: i for i, t in enumerate(types)}                 # sorted reference types (= the original category codes)
    y_ref = ref.obs[rio.LABEL_KEY].astype(str).map(type2id).to_numpy().astype(int)
    if val is None:
        tr_idx, va_idx = F.reference_split(ref.obs[rio.LABEL_KEY].astype(str).values, float(p["val_fraction"]), args.seed)
    else:                                                          # *_valblock variants: all reference cells train
        tr_idx, va_idx = np.arange(ref.n_obs), np.arange(0)
    split = np.array(["train"] * ref.n_obs, dtype=object)
    split[va_idx] = "val"
    blocks_x, blocks_split, blocks_y, names = [Xr], [split], [y_ref], [f"r{i}" for i in range(ref.n_obs)]
    if val is not None:
        Xv, _ = model_gene_space(val, p["gene_map"], model_genes)
        blocks_x.append(Xv)
        blocks_split.append(np.array(["val"] * val.n_obs, dtype=object))
        blocks_y.append(val.obs[rio.LABEL_KEY].astype(str).map(type2id).to_numpy().astype(int))
        names += [f"v{i}" for i in range(val.n_obs)]
    blocks_x.append(Xq)
    blocks_split.append(np.array(["test"] * query.n_obs, dtype=object))
    blocks_y.append(np.full(query.n_obs, -1))
    names += [f"q{i}" for i in range(query.n_obs)]
    obs = pd.DataFrame({"nicheformer_split": np.concatenate(blocks_split), LABEL: np.concatenate(blocks_y).astype(int)})
    obs["modality"], obs["assay"], obs["specie"] = int(p["modality_token"]), int(p["assay_token"]), int(p["specie_token"])
    obs.index = names
    adata = ad.AnnData(X=sp.vstack(blocks_x).tocsr(), obs=obs, var=pd.DataFrame(index=model_genes))
    rio.log(f"validation {vsrc}: train {len(tr_idx)}, val {int((obs.nicheformer_split == 'val').sum())} "
            f"({'stratified reference split, seed ' + str(args.seed) if val is None else 'labelled validation block'}); "
            f"query {query.n_obs}")
    del Xr, Xq, blocks_x

    tech_mean = np.load(mean_path).astype(np.float64)
    n_nan = int(np.isnan(tech_mean).sum())
    nan_rule = p["technology_mean_nan"]
    if nan_rule == "zero":            # np.nan_to_num -> 0 -> NicheformerDataset: tech_mean += tech_mean == 0 -> 1
        tech_mean = np.nan_to_num(tech_mean, nan=0.0)
    elif nan_rule != "keep":          # 'keep' reproduces the published (NaN) tokens, for validation only
        raise ValueError("technology_mean_nan must be 'zero' or 'keep'")
    rio.log(f"technology mean {mean_path.name}: {n_nan}/{tech_mean.size} NaN -> rule {nan_rule!r}")
    round_mean = bool(p.get("technology_mean_round", False))
    if round_mean:                    # the package's tokenisation notebooks: nan_to_num, round half up to integers, 0 -> 1.
        #                               The published training did NOT do this (it passed the raw np.load mean to
        #                               NicheformerDataset); the method file's default is no rounding.
        rounded = np.where((tech_mean % 1) >= 0.5, np.ceil(tech_mean), np.floor(tech_mean))
        tech_mean = np.where(rounded == 0, 1.0, rounded)
        rio.log(f"technology mean rounded to integers (notebook rule): {int(np.unique(tech_mean[np.isfinite(tech_mean)]).size)} "
                f"distinct values")
    common_obs = [LABEL, "modality", "assay", "specie"]
    dkw = dict(max_seq_len=int(p["max_seq_len"]), aux_tokens=int(p["aux_tokens"]), chunk_size=int(p["chunk_size"]),
               metadata_fields={"obs": common_obs})
    datasets = {s: NicheformerDataset(adata=adata, technology_mean=tech_mean.copy(), split=s, **dkw)
                for s in ("train", "val", "test")}
    for s_, prefix, n_ in (("train", "r", None), ("test", "q", query.n_obs)):   # row order = input order (asserted)
        names = list(map(str, datasets[s_].adata.obs_names))
        want = [f"q{i}" for i in range(n_)] if s_ == "test" else [f"r{i}" for i in sorted(tr_idx)]
        if names != want:
            raise RuntimeError(f"NicheformerDataset({s_}) rows are not in input order")
    tok = datasets["test"].tokens
    n_tok = (tok > 0).sum(axis=1)
    x_q = adata[adata.obs.nicheformer_split == "test"].X
    n_expr = np.diff(sp.csr_matrix(x_q).indptr)
    tok_stats = {"median_tokens_per_query_cell": float(np.median(n_tok)),
                 "median_expressed_model_genes_per_query_cell": float(np.median(n_expr)),
                 "tech_mean_nan": n_nan, "tech_mean_nan_rule": nan_rule, "tech_mean_rounded": round_mean}
    rio.log(f"tokens: {tok_stats}")
    del adata, x_q
    timer.mark("tokenize")
    nw = int(p["num_workers"])
    bs = int(p["batch_size"])
    loaders = {"train": DataLoader(datasets["train"], batch_size=bs, shuffle=True, num_workers=nw, pin_memory=True),
               "val": DataLoader(datasets["val"], batch_size=bs, shuffle=False, num_workers=nw, pin_memory=True),
               "test": DataLoader(datasets["test"], batch_size=bs, shuffle=False, num_workers=nw, pin_memory=True)}

    # ---- model (calls of the original scripts) ------------------------------------------------------------------
    ck = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    backbone = Nicheformer.load_from_checkpoint(checkpoint_path=str(ckpt_path), strict=False, weights_only=False,
                                                map_location="cpu")
    bsd = backbone.state_dict()
    missing = sorted(set(bsd) - set(ck["state_dict"]))
    unexpected = sorted(set(ck["state_dict"]) - set(bsd))
    if missing or unexpected:
        raise RuntimeError(f"Nicheformer checkpoint: missing {missing[:10]}, unexpected {unexpected[:10]} (strict=False "
                           "would have hidden this)")
    maxdiff = F.compare_loaded(backbone, ck["state_dict"], what="Nicheformer backbone")
    if maxdiff != 0.0:
        raise RuntimeError(f"Nicheformer weights differ from the checkpoint after loading (max |diff| {maxdiff})")
    load_rep = {"n_checkpoint_tensors": len(ck["state_dict"]), "n_model_tensors": len(bsd), "missing": missing,
                "unexpected": unexpected, "max_abs_diff_after_load": maxdiff,
                "backbone_hparams": {k: ck["hyper_parameters"].get(k) for k in
                                     ("dim_model", "nlayers", "nheads", "context_length", "n_tokens", "dropout",
                                      "specie", "assay", "modality")}}
    del ck
    freeze = mode == "head_tuning"
    lr = float(p["head_lr"]) if mode == "partial_finetune" else float(p["lr"])
    ft = NicheformerFineTune(backbone=backbone, supervised_task="niche_classification", extract_layers=list(p["extract_layers"]),
                             function_layers=p["function_layers"], lr=lr, warmup=int(p["warmup"]),
                             max_epochs=int(p["scheduler_max_epochs"]), dim_prediction=1, n_classes=len(types),
                             freeze=freeze, reinit_layers=False, extractor=False, regress_distribution=False,
                             pool=p["pool"], predict_density=False, ignore_zeros=False, organ=p["organ"], label=LABEL,
                             without_context=True)
    nl = len(ft.backbone.encoder.layers)
    frozen_layers = [int(i) for i in p["freeze_layers"]] if mode == "partial_finetune" else []
    if mode == "partial_finetune":        # Nicheformer/Lymph_Partial_fineTune_embedding.py L175-L257
        for q in ft.backbone.embeddings.parameters():
            q.requires_grad = False
        if hasattr(ft.backbone, "positional_embedding"):
            for q in ft.backbone.positional_embedding.parameters():
                q.requires_grad = False
        for i in frozen_layers:
            for q in ft.backbone.encoder.layers[i].parameters():
                q.requires_grad = False

        def configure_optimizers_with_different_lrs():
            backbone_params = [q for _, q in ft.backbone.named_parameters() if q.requires_grad]
            head_params = [q for q in ft.linear_head.parameters() if q.requires_grad]
            groups = []
            if backbone_params:
                groups.append({"params": backbone_params, "lr": float(p["backbone_lr"]), "weight_decay": float(p["weight_decay"])})
            if head_params:
                groups.append({"params": head_params, "lr": float(p["head_lr"]), "weight_decay": float(p["weight_decay"])})
            opt = optim.AdamW(groups)
            sch = CosineWarmupScheduler(opt, warmup=int(p["warmup"]), max_epochs=int(p["scheduler_max_epochs"]))
            return [opt], [{"scheduler": sch, "interval": "step"}]
        ft.configure_optimizers = configure_optimizers_with_different_lrs

        def expect(n):
            if n.startswith("backbone.embeddings.") or n.startswith("backbone.positional_embedding."):
                return False
            return not any(n.startswith(f"backbone.encoder.layers.{i}.") for i in frozen_layers)
    else:
        def expect(n):
            return n.startswith("linear_head.")
    train_rep = F.trainable_report(ft, expect=expect, what=f"Nicheformer {mode}")

    # ---- head tuning: optional cache of the frozen representation (exact; see cached_representations) -----------
    use_cache = bool(p.get("head_feature_cache", False))
    cache_rep = None
    if use_cache:
        if mode != "head_tuning":
            raise ValueError("head_feature_cache is only valid for mode head_tuning (frozen backbone in eval mode)")
        ext = {s: DataLoader(datasets[s], batch_size=bs, shuffle=False, num_workers=nw, pin_memory=True)
               for s in ("train", "val", "test")}
        feats, cache_rep = cached_representations(ft, ext, device, torch, complete_masking, len(types))
        del ext
        timer.mark("representations")
        fit_module = CachedHead.build(pl, torch, ft)
        fit_loaders = {"train": DataLoader(FeatureDataset(*feats["train"]), batch_size=bs, shuffle=True, num_workers=0),
                       "val": DataLoader(FeatureDataset(*feats["val"]), batch_size=bs, shuffle=False, num_workers=0)}
    else:
        fit_module, fit_loaders = ft, loaders

    # ---- training: validation on the reference split, early stopping, best weights kept in memory --------------
    history, best = [], {"loss": float("inf"), "epoch": None, "state": None}
    grad_box = {}

    class Monitor(pl.Callback):
        def on_after_backward(self, trainer, module):
            if "rep" not in grad_box:
                grad_box["rep"] = F.grad_report(module)
                rio.log(f"first backward: {grad_box['rep']}")

        def on_train_epoch_start(self, trainer, module):
            grad_box["t"] = time.time()

        def on_validation_epoch_start(self, trainer, module):
            grad_box["tv"] = time.time()

        def on_validation_epoch_end(self, trainer, module):
            if trainer.sanity_checking:
                return
            m = trainer.callback_metrics
            vl = float(m["val/classification_loss"])
            now = time.time()
            t0, tv = grad_box.get("t", now), grad_box.get("tv", now)
            rec = {"epoch": int(trainer.current_epoch), "val_loss": round(vl, 5),
                   "val_acc": round(float(m.get("val/accuracy", float("nan"))), 5),
                   "train_loss_last_step": round(float(m.get("train/classification_loss", float("nan"))), 5),
                   "global_step": int(trainer.global_step), "epoch_s": round(now - t0, 1),
                   "train_s": round(tv - t0, 1), "val_s": round(now - tv, 1),
                   "n_train_batches": int(trainer.num_training_batches)}
            history.append(rec)
            if vl < best["loss"]:
                best.update(loss=vl, epoch=rec["epoch"],
                            state={k: v.detach().to("cpu", copy=True) for k, v in ft.state_dict().items()})
            rio.log(f"epoch {rec}; best {best['loss']:.5f} @ {best['epoch']}")

    es = None                                  # early_stopping_patience null = train max_epochs, keep the best-val epoch
    if p.get("early_stopping_patience") is not None:
        es = pl.callbacks.EarlyStopping(monitor="val/classification_loss", mode="min",
                                        patience=int(p["early_stopping_patience"]),
                                        min_delta=float(p["early_stopping_min_delta"]), check_finite=True)
    limit = p.get("limit_train_batches")       # timing probes only (never in a benchmark run)
    trainer = pl.Trainer(max_epochs=int(p["max_epochs"]), accelerator="gpu" if device.startswith("cuda") else "cpu",
                         devices=1, default_root_dir=str(F.work_dir()), precision=int(p["precision"]),
                         gradient_clip_val=float(p["gradient_clip_val"]),
                         accumulate_grad_batches=int(p["accumulate_grad_batches"]), callbacks=[Monitor()] + ([es] if es is not None else []),
                         enable_checkpointing=False, logger=False, enable_progress_bar=False,
                         num_sanity_val_steps=0, limit_train_batches=limit if limit else 1.0, deterministic=False)
    trainer.fit(model=fit_module, train_dataloaders=fit_loaders["train"], val_dataloaders=fit_loaders["val"])
    timer.mark("train")
    rio.log(f"stopped after {len(history)} epochs (early stopping: {(es.stopped_epoch or 'no') if es is not None else 'off'}); best epoch "
            f"{best['epoch']} val loss {best['loss']:.5f}")
    ft.load_state_dict(best["state"])

    # ---- query: the original predict_step, keeping the logits --------------------------------------------------
    ft.to(device)
    ft.eval()
    logits = []
    with torch.no_grad():
        if use_cache:              # linear_head(representation) == forward()['cls_prediction'] (asserted above)
            xq = feats["test"][0]
            for i in range(0, xq.shape[0], bs):
                logits.append(ft.linear_head(xq[i:i + bs].to(device)).view(-1, len(types)).float().cpu().numpy())
        else:
            for b in loaders["test"]:
                b = {k: v.to(device) for k, v in b.items()}
                b = ft.on_after_batch_transfer(b, 0)
                b = complete_masking(b, 0.0, ft.backbone.hparams.n_tokens + 5)
                out = ft.forward(b["masked_indices"], b["attention_mask"])
                logits.append(out["cls_prediction"].view(-1, len(types)).float().cpu().numpy())
    logits = np.concatenate(logits, axis=0)
    timer.mark("predict")
    if logits.shape[0] != len(query_ids) or not np.isfinite(logits).all():
        raise RuntimeError(f"bad logits {logits.shape}")
    versions = rio.package_versions("torch", "pytorch-lightning", "anndata", "scanpy", "numba", "nicheformer")
    versions["nicheformer_path"] = nicheformer.__file__
    nroot = pathlib.Path(nicheformer.__file__).resolve().parent      # the imported library tree (may carry local edits)
    versions["nicheformer_code_sha256"] = {
        str(pathlib.Path(m.__file__).resolve().relative_to(nroot)): H.sha256_file(m.__file__)
        for m in list(sys.modules.values())
        if getattr(m, "__file__", None) and str(pathlib.Path(m.__file__).resolve()).startswith(str(nroot))}
    versions.update(H.provenance(__file__, F.jsonable({
        "fm_common_sha256": H.sha256_file(F.HERE), "setting_id": info["setting_id"], "setting_overrides_applied": applied,
        "resolved_params": p, "mode": mode, "seed": args.seed, "seeded": seeded, "device": device,
        "device_name": dev_name, "spatial": sp_rec, "pins_md5": pins, "weights_load": load_rep, "trainable": train_rep,
        "first_backward_gradients": grad_box.get("rep"), "tokens": tok_stats, "n_genes_mapped": n_mapped,
        "reference_split": {"train": int(len(tr_idx)), "val": int(len(va_idx)), "stratified": True},
        "validation_source": vsrc, "validation_block": val_rep,
        "head_feature_cache": cache_rep,
        "history": history, "best_epoch": best["epoch"], "best_val_loss": best["loss"],
        "epochs_run": len(history), "early_stopped_epoch": int(es.stopped_epoch) if es is not None else None,
        "adapter_peak_gpu_alloc_mib": H.peak_gpu_mib(), "timings_s": {**timer.marks, "total": timer.total()}})))
    F.write_outputs(args.out, query_ids, types, F.softmax(logits), pred_idx=logits.argmax(axis=1),
                    native_extra={"best_epoch": np.full(len(query_ids), best["epoch"])}, versions=versions)


if __name__ == "__main__":
    main()
