#!/usr/bin/env python
"""scGPT adapter (the scGPT code tree of the published runs = bowang-lab/scGPT 0.2.4 @0cd3c73 + a return_attn patch,
in the environment of the published runs, torch 2.1.2; checkpoint scGPT_human/best_model.pt). Reads the standard
inputs and writes pred.csv, probs.csv, native.csv and versions.json. One adapter, five modes (params['mode']):

  reference_mapping   scGPT/reference_mapping.py: scg.tasks.embed_data (zero-shot CLS embedding, max_length 1200)
                      of reference and query, faiss IndexFlatL2 k=10, majority vote (value_counts().index[0]).
  head_tuning         scGPT/head_tuning.py (the published 2025-12-31 run used an earlier copy, linear_probing.py, on
                      2 GPUs): only cls_decoder trains.
  partial_finetune    the top-2 script of the original authors (0.508 in their run, not in the paper; not in this
                      repository): last 2 transformer layers + cls_decoder (+ decoder, which gets no gradient) train.
  full_finetune       freeze=False, as in the single-GPU script behind the published "partial fine-tuning" 0.672 and in
                      scGPT/fine_tune_lymph.py (L125): everything trains. The paper's "partial fine-tuning" was this mode.
  partial_finetune_frozen_embeddings
                      the definition in the paper's Methods text (p.16) = scGPT's own freeze=True rule
                      ("encoder" in name and "transformer_encoder" not in name -> frozen): gene + value encoders frozen,
                      all 12 transformer layers + head train. Not in the default grid.

The trained modes share the original pipeline: scGPT Preprocessor (normalize_total 1e4, binning 51), genes in the
scGPT vocabulary, 90/10 random split of the REFERENCE (train_test_split, as the original scripts), tokenize_and_pad_batch
(max_len 3001, <cls>, no zero genes), TransformerModel(nlayers_cls=3, dropout 0.2, CLS objective only), Adam lr 1e-4,
StepLR(1, 0.9), grad-clip 1.0, 10 epochs, model with the lowest validation loss (reference split) predicts the query.

Changes (docs/methods/scGPT.md):
  * pretrained weights: the original exact-name loader (scGPT/head_tuning.py L847-863) silently skipped all 24 Q/K/V
    tensors (checkpoint Wqkv.*, model in_proj_* because flash-attn 1.x is absent), so every published trained scGPT
    number started from partly random attention weights. Keys are renamed as scgpt.utils.load_pretrained does,
    and the load is asserted: only cls_decoder.* may be missing, only flag_encoder/mvc_decoder.* unused; every loaded
    tensor equals the checkpoint.
  * freezing matches the mode name and is asserted (the published "partial fine-tuning" was freeze=False).
  * inputs are raw counts (the original runs binned log-normalised X; per-cell binning is rank-based, so the bins
    are the same); seeds from --seed everywhere; single GPU (global batch 32 as in the 2-GPU DDP run).
  * validation_source 'input_block' (the *_valblock variants, a sensitivity row): train on ALL reference
    cells and validate on the input dir's labelled validation block val.h5ad (e.g. section 7), preprocessed like the
    reference; the default 'reference_split' is the random 10% split above.
pred.csv = argmax of the CLS logits (reference mapping: the k-NN vote); probs.csv = softmax(logits) (vote fractions);
native.csv = pred_label, score_max/second, n_tied_max (+ best_epoch; reference mapping: knn_mean_l2).
"""
import copy
import importlib.util
import json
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

MODES = ("reference_mapping", "head_tuning", "partial_finetune", "full_finetune",
         "partial_finetune_frozen_embeddings")
PAD_TOKEN, SPECIAL_TOKENS = "<pad>", ["<pad>", "<cls>", "<eoc>"]
# checkpoint tensors that the classification model does not have (generative-training flag, MVC head)
ALLOWED_UNEXPECTED = (r"^flag_encoder\.", r"^mvc_decoder\.")
ALLOWED_MISSING = (r"^cls_decoder\.",)          # the new classification head


def qkv_rename(model):
    """scgpt.utils.load_pretrained: flash-attn checkpoints store Q/K/V as Wqkv.*; nn.TransformerEncoderLayer
    (the fallback when flash-attn 1.x is absent) calls them in_proj_*."""
    if getattr(model, "use_fast_transformer", True):
        return None
    return lambda k: k.replace("Wqkv.", "in_proj_")


def trainable_rule(mode, n_unfrozen_layers, nlayers):
    """name -> requires_grad for each mode (the rules of the original scripts)."""
    head_keys = ("cls_decoder", "classifier", "classification_head", "head")          # scGPT/head_tuning.py L867
    top = {f"transformer_encoder.layers.{i}." for i in range(nlayers - n_unfrozen_layers, nlayers)}
    if mode == "head_tuning":
        return lambda n: any(k in n for k in head_keys)
    if mode == "partial_finetune":                                                    # the original top-2 script
        return lambda n: any(n.startswith(t) for t in top) or any(k in n for k in ("cls_decoder", "classifier", "decoder"))
    if mode == "partial_finetune_frozen_embeddings":                                  # scGPT tutorial freeze=True
        return lambda n: not ("encoder" in n and "transformer_encoder" not in n)
    if mode == "full_finetune":
        return lambda n: True
    raise ValueError(mode)


def expected_trainable(mode, n_unfrozen_layers, nlayers):
    """Independent spec (explicit module prefixes per mode) that the trainable set is checked against; written apart
    from trainable_rule (the original substring rules) so that the check can fail."""
    heads = ("cls_decoder.",)
    top = tuple(f"transformer_encoder.layers.{i}." for i in range(nlayers - n_unfrozen_layers, nlayers))
    if mode == "head_tuning":
        prefixes = heads
    elif mode == "partial_finetune":
        prefixes = heads + top + ("decoder.",)                 # decoder.*: trainable in the original rule, no gradient
    elif mode == "partial_finetune_frozen_embeddings":
        prefixes = heads + ("decoder.",) + tuple(f"transformer_encoder.layers.{i}." for i in range(nlayers))
    elif mode == "full_finetune":
        return lambda n: True
    else:
        raise ValueError(mode)
    return lambda n: n.startswith(prefixes)


def assert_attention(model, what):
    """The Q/K/V rename is only right for nn.TransformerEncoderLayer (flash-attn 1.x absent). A rebuilt env with flash-attn
    would switch silently to FlashMHA (Wqkv names, fp16 kernels): stop instead."""
    if getattr(model, "use_fast_transformer", None) is not False:
        raise RuntimeError(f"{what}: model.use_fast_transformer is {getattr(model, 'use_fast_transformer', None)!r}; this "
                           "adapter is validated only with the nn.TransformerEncoderLayer fallback (flash-attn absent)")
    layer = model.transformer_encoder.layers[0]
    return {"use_fast_transformer": False, "encoder_layer_class": type(layer).__name__}


def load_vocab(model_dir):
    from scgpt.tokenizer.gene_tokenizer import GeneVocab
    vocab = GeneVocab.from_file(pathlib.Path(model_dir) / "vocab.json")
    for s in SPECIAL_TOKENS:
        if s not in vocab:
            vocab.append_token(s)
    return vocab


# ============================================================================ reference mapping
def reference_mapping(p, ref, query, types, device, seed, pins):
    """scGPT/reference_mapping.py; embed_data() is re-expressed with its own calls so that the weight load can be
    verified (scg.tasks.embed_data = vocab filter + TransformerModel + load_pretrained + get_batch_cell_embeddings)."""
    import torch
    import faiss
    from scgpt.model import TransformerModel
    from scgpt.tasks import cell_emb
    model_dir = pathlib.Path(p["model_dir"])
    cfg = json.loads((model_dir / "args.json").read_text())
    vocab = load_vocab(model_dir)
    embs, load_rep = {}, None
    nw = int(p["dataloader_workers"])

    class _OsShim:          # get_batch_cell_embeddings uses min(len(os.sched_getaffinity(0)), batch_size) workers
        def __getattr__(self, k):
            return getattr(os, k)

        @staticmethod
        def sched_getaffinity(pid):
            return set(range(nw))
    cell_emb.os = _OsShim()

    for name, a in (("ref", ref), ("query", query)):
        a.var["gene_name"] = a.var_names
        a.var["id_in_vocab"] = [vocab[g] if g in vocab else -1 for g in a.var["gene_name"]]
        n_in, n_all = int((a.var["id_in_vocab"] >= 0).sum()), a.n_vars
        a = a[:, a.var["id_in_vocab"] >= 0]
        rio.log(f"embed_data({name}): match {n_in}/{n_all} genes in vocabulary of size {len(vocab)}")
        vocab.set_default_index(vocab["<pad>"])
        gene_ids = np.array(vocab(a.var["gene_name"].tolist()), dtype=int)
        model = TransformerModel(ntoken=len(vocab), d_model=cfg["embsize"], nhead=cfg["nheads"], d_hid=cfg["d_hid"],
                                 nlayers=cfg["nlayers"], nlayers_cls=cfg["n_layers_cls"], n_cls=1, vocab=vocab,
                                 dropout=cfg["dropout"], pad_token=cfg["pad_token"], pad_value=cfg["pad_value"],
                                 do_mvc=True, do_dab=False, use_batch_labels=False, domain_spec_batchnorm=False,
                                 explicit_zero_prob=False, use_fast_transformer=True, fast_transformer_backend="flash",
                                 pre_norm=False)
        sd = torch.load(model_dir / "best_model.pt", map_location=device)
        rep = F.load_state_dict_verified(model, sd, rename=qkv_rename(model), allowed_missing=ALLOWED_MISSING,
                                         allowed_unexpected=(r"^flag_encoder\.",), what=f"scGPT checkpoint ({name})")
        rep["attention"] = assert_attention(model, f"scGPT embed model ({name})")
        load_rep = load_rep or rep
        model.to(device)
        model.eval()
        torch.manual_seed(seed + (0 if name == "ref" else 1))
        np.random.seed(seed + (0 if name == "ref" else 1))
        e = cell_emb.get_batch_cell_embeddings(a, cell_embedding_mode="cls", model=model, vocab=vocab,
                                               max_length=int(p["embed_max_length"]), batch_size=int(p["embed_batch_size"]),
                                               model_configs=cfg, gene_ids=gene_ids, use_batch_labels=False)
        embs[name] = np.asarray(e, dtype=np.float32)
        del model
        torch.cuda.empty_cache()
    ref_e, q_e = embs["ref"], embs["query"]
    if not (np.isfinite(ref_e).all() and np.isfinite(q_e).all()):
        raise RuntimeError("non-finite scGPT embeddings")
    k = int(p["knn_k"])
    index = faiss.IndexFlatL2(ref_e.shape[1])
    index.add(ref_e)
    distances, labels = index.search(q_e, k)
    ref_lab = ref.obs[rio.LABEL_KEY].astype(str).reset_index(drop=True)
    preds = [ref_lab.iloc[labels[i]].value_counts().index[0] for i in range(q_e.shape[0])]   # vote as scGPT/reference_mapping.py L136
    col = {t: j for j, t in enumerate(types)}
    votes = np.zeros((q_e.shape[0], len(types)))
    for i in range(q_e.shape[0]):
        for lab in ref_lab.iloc[labels[i]].values:
            votes[i, col[lab]] += 1.0 / k
    pred_idx = np.array([col[x] for x in preds])
    extra = {"knn_mean_l2": np.sqrt(np.maximum(distances, 0)).mean(axis=1)}
    info = {"weights_load": load_rep, "knn_k": k, "embedding_dim": int(ref_e.shape[1]),
            "n_genes_in_vocab": int((ref.var["id_in_vocab"] >= 0).sum())}
    return votes, pred_idx, extra, info


# ============================================================================ fine-tuning modes
def fine_tune(p, ref, query, types, device, seed, pins, timer, val=None):
    import torch
    from torch import nn
    from torch.utils.data import Dataset, DataLoader
    from scipy.sparse import issparse
    from sklearn.model_selection import train_test_split
    from scgpt.model import TransformerModel
    from scgpt.tokenizer import tokenize_and_pad_batch, random_mask_value
    from scgpt.preprocess import Preprocessor

    mode = p["mode"]
    model_dir = pathlib.Path(p["model_dir"])
    cfg = json.loads((model_dir / "args.json").read_text())
    vocab = load_vocab(model_dir)
    n_bins, max_seq_len = int(p["n_bins"]), int(p["max_seq_len"])
    mask_value, pad_value, n_input_bins = -1, -2, n_bins          # input_emb_style "continuous"
    mask_ratio, include_zero_gene = float(p["mask_ratio"]), bool(p["include_zero_gene"])

    # ---- data (original: ref = section 6, test = section 19, gene_name = var_names, genes in vocab) -------------
    label = rio.LABEL_KEY
    for a in (ref, query):
        a.var["gene_name"] = a.var_names
    in_vocab = np.array([g in vocab for g in ref.var["gene_name"]])
    rio.log(f"match {int(in_vocab.sum())}/{in_vocab.size} genes in vocabulary of size {len(vocab)}")
    adata, adata_test = ref[:, in_vocab].copy(), query[:, in_vocab].copy()
    type2id = {t: i for i, t in enumerate(types)}                 # = sorted category codes, as the original scripts
    adata.obs["celltype_id"] = adata.obs[label].astype(str).map(type2id).astype(int)
    preprocessor = Preprocessor(use_key="X", filter_gene_by_counts=0, filter_cell_by_counts=False,
                                normalize_total=float(p["normalize_total"]), result_normed_key="X_normed",
                                log1p=bool(p["data_is_raw"]), result_log1p_key="X_log1p", subset_hvg=False,
                                hvg_flavor="seurat_v3" if p["data_is_raw"] else "cell_ranger",
                                binning=n_bins, result_binned_key="X_binned")
    preprocessor(adata, batch_key=None)
    preprocessor(adata_test, batch_key=None)
    all_counts = adata.layers["X_binned"].A if issparse(adata.layers["X_binned"]) else adata.layers["X_binned"]
    genes = adata.var["gene_name"].tolist()
    celltypes_labels = adata.obs["celltype_id"].to_numpy()
    batch_ids = np.zeros(adata.n_obs, dtype=int)
    if val is None:        # default: random split of the reference (the original / tutorial train_test_split)
        (train_data, valid_data, train_celltype_labels, valid_celltype_labels, train_batch_labels,
         valid_batch_labels) = train_test_split(all_counts, celltypes_labels, batch_ids, test_size=float(p["valid_fraction"]),
                                                shuffle=True, random_state=seed)
    else:                  # *_valblock variants: all reference cells train; the labelled validation block validates
        adata_val = val[:, in_vocab].copy()
        adata_val.obs["celltype_id"] = adata_val.obs[label].astype(str).map(type2id).astype(int)
        preprocessor(adata_val, batch_key=None)
        train_data, train_celltype_labels, train_batch_labels = all_counts, celltypes_labels, batch_ids   # order: reshuffled per epoch
        valid_data = adata_val.layers["X_binned"].A if issparse(adata_val.layers["X_binned"]) else adata_val.layers["X_binned"]
        valid_celltype_labels = adata_val.obs["celltype_id"].to_numpy()
        valid_batch_labels = np.zeros(adata_val.n_obs, dtype=int)
        del adata_val
    vocab.set_default_index(vocab[PAD_TOKEN])
    gene_ids = np.array(vocab(genes), dtype=int)
    tok = dict(max_len=max_seq_len, vocab=vocab, pad_token=PAD_TOKEN, pad_value=pad_value, append_cls=True,
               include_zero_gene=include_zero_gene)
    tokenized_train = tokenize_and_pad_batch(train_data, gene_ids, **tok)
    tokenized_valid = tokenize_and_pad_batch(valid_data, gene_ids, **tok)
    rio.log(f"train set number of samples: {tokenized_train['genes'].shape[0]}, feature length: "
            f"{tokenized_train['genes'].shape[1]}; valid (reference split) {tokenized_valid['genes'].shape[0]}, "
            f"feature length {tokenized_valid['genes'].shape[1]}")
    del all_counts, train_data, valid_data
    timer.mark("preprocess_tokenize")

    def prepare_data():
        mv_tr = random_mask_value(tokenized_train["values"], mask_ratio=mask_ratio, mask_value=mask_value, pad_value=pad_value)
        mv_va = random_mask_value(tokenized_valid["values"], mask_ratio=mask_ratio, mask_value=mask_value, pad_value=pad_value)
        tr = {"gene_ids": tokenized_train["genes"], "values": mv_tr, "target_values": tokenized_train["values"],
              "batch_labels": torch.from_numpy(train_batch_labels).long(),
              "celltype_labels": torch.from_numpy(train_celltype_labels).long()}
        va = {"gene_ids": tokenized_valid["genes"], "values": mv_va, "target_values": tokenized_valid["values"],
              "batch_labels": torch.from_numpy(valid_batch_labels).long(),
              "celltype_labels": torch.from_numpy(valid_celltype_labels).long()}
        return tr, va

    class SeqDataset(Dataset):
        def __init__(self, data):
            self.data = data

        def __len__(self):
            return self.data["gene_ids"].shape[0]

        def __getitem__(self, idx):
            return {k: v[idx] for k, v in self.data.items()}

    # ---- model (the original TransformerModel call; architecture from the checkpoint's args.json) -------------
    model = TransformerModel(len(vocab), cfg["embsize"], cfg["nheads"], cfg["d_hid"], cfg["nlayers"], nlayers_cls=3,
                             n_cls=len(types), vocab=vocab, dropout=float(p["dropout"]), pad_token=PAD_TOKEN,
                             pad_value=pad_value, do_mvc=False, do_dab=False, use_batch_labels=False, num_batch_labels=1,
                             domain_spec_batchnorm=False, input_emb_style="continuous", n_input_bins=n_input_bins,
                             cell_emb_style="cls", mvc_decoder_style="inner product", ecs_threshold=0.0,
                             explicit_zero_prob=False, use_fast_transformer=bool(p["fast_transformer"]),
                             fast_transformer_backend="flash", pre_norm=False)
    sd = torch.load(model_dir / "best_model.pt", map_location="cpu")
    load_rep = F.load_state_dict_verified(model, sd, rename=qkv_rename(model), allowed_missing=ALLOWED_MISSING,
                                          allowed_unexpected=ALLOWED_UNEXPECTED, what="scGPT checkpoint")
    load_rep["attention"] = assert_attention(model, "scGPT fine-tune model")
    qkv = [k for k in model.state_dict() if "self_attn.in_proj_weight" in k or "self_attn.Wqkv.weight" in k]
    load_rep["qkv_tensors_loaded"] = len(qkv)
    assert len(qkv) == cfg["nlayers"], f"expected {cfg['nlayers']} Q/K/V tensors, found {len(qkv)}"
    model.to(device)
    rule = trainable_rule(mode, int(p["n_unfrozen_layers"]), cfg["nlayers"])
    for name, para in model.named_parameters():
        para.requires_grad = bool(rule(name))
    train_rep = F.trainable_report(model, expect=expected_trainable(mode, int(p["n_unfrozen_layers"]), cfg["nlayers"]),
                                   what=f"scGPT {mode}")
    trainable_params = [q for q in model.parameters() if q.requires_grad]
    criterion_cls = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(trainable_params, lr=float(p["lr"]), eps=1e-8)
    scheduler = torch.optim.lr_scheduler.StepLR(optimizer, 1, gamma=float(p["schedule_ratio"]))
    bs, micro = int(p["batch_size"]), int(p.get("micro_batch_size") or p["batch_size"])
    assert bs % micro == 0, "batch_size must be a multiple of micro_batch_size"
    nw = int(p["dataloader_workers"])
    pad_id = vocab[PAD_TOKEN]

    def forward(batch):
        input_gene_ids = batch["gene_ids"].to(device)
        input_values = batch["values"].to(device)
        src_key_padding_mask = input_gene_ids.eq(pad_id)
        out = model(input_gene_ids, input_values, src_key_padding_mask=src_key_padding_mask, batch_labels=None,
                    CLS=True, CCE=False, MVC=False, ECS=False, do_sample=False)
        return out["cls_output"]

    def evaluate(loader):
        model.eval()
        tot_loss, tot_err, n = 0.0, 0.0, 0
        with torch.no_grad():
            for b in loader:
                logits = forward(b)
                y = b["celltype_labels"].to(device)
                tot_loss += criterion_cls(logits, y).item() * len(y)
                tot_err += (logits.argmax(1) != y).sum().item()
                n += len(y)
        return tot_loss / n, tot_err / n

    history, best_val, best_state, best_epoch, grad_rep = [], float("inf"), None, None, None
    epochs = int(p["epochs"])
    max_batches = p.get("max_train_batches_per_epoch")        # timing probes only (never in a benchmark run)
    for epoch in range(1, epochs + 1):
        t_ep = time.time()
        tr_pt, va_pt = prepare_data()
        g = torch.Generator()
        g.manual_seed(seed * 1000 + epoch)
        train_loader = DataLoader(SeqDataset(tr_pt), batch_size=bs, shuffle=bool(p["shuffle_each_epoch"]),
                                  generator=g, num_workers=nw, pin_memory=True, drop_last=False)
        valid_loader = DataLoader(SeqDataset(va_pt), batch_size=int(p["eval_batch_size"]), shuffle=False,
                                  num_workers=nw, pin_memory=True)
        model.train()
        tl, te, nb = 0.0, 0.0, 0
        for bi, b in enumerate(train_loader):
            if max_batches and bi >= int(max_batches):
                break
            model.zero_grad()
            n_all = b["gene_ids"].shape[0]
            loss_sum, err_sum = 0.0, 0.0
            for s in range(0, n_all, micro):      # micro-batches: global batch = batch_size (DDP-equivalent)
                mb = {k: v[s:s + micro] for k, v in b.items()}
                logits = forward(mb)
                y = mb["celltype_labels"].to(device)
                loss = criterion_cls(logits, y) * (len(y) / n_all)
                loss.backward()
                loss_sum += loss.item()
                err_sum += (logits.argmax(1) != y).sum().item()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
            if grad_rep is None:
                grad_rep = F.grad_report(model)
                rio.log(f"first step: {grad_rep}")
            optimizer.step()
            tl += loss_sum
            te += err_sum / n_all
            nb += 1
            if bi % int(p["log_interval"]) == 0 and bi > 0:
                rio.log(f"| epoch {epoch:3d} | {bi:4d}/{len(train_loader):4d} batches | lr {scheduler.get_last_lr()[0]:.2e} "
                        f"| {(time.time() - t_ep) * 1000 / (bi + 1):6.1f} ms/batch | cls {tl / nb:5.3f} | err {te / nb:5.3f}")
        val_loss, val_err = evaluate(valid_loader)
        rec = {"epoch": epoch, "train_loss": round(tl / max(nb, 1), 5), "train_err": round(te / max(nb, 1), 5),
               "val_loss": round(val_loss, 5), "val_err": round(val_err, 5), "lr": scheduler.get_last_lr()[0],
               "n_batches": nb, "epoch_s": round(time.time() - t_ep, 1)}
        history.append(rec)
        rio.log(f"| end of epoch {epoch:3d} | {rec}")
        if val_loss < best_val:                     # original: best_model = deepcopy(model) on the lowest valid loss
            best_val, best_epoch = val_loss, epoch
            best_state = {k: v.detach().to("cpu", copy=True) for k, v in model.state_dict().items()}
            rio.log(f"Best model with score {best_val:5.4f} (epoch {epoch})")
        scheduler.step()
    timer.mark("train")
    model.load_state_dict(best_state)

    # ---- query (the original test(): tokenize the binned query, argmax of cls_output) --------------------------
    q_counts = adata_test.layers["X_binned"].A if issparse(adata_test.layers["X_binned"]) else adata_test.layers["X_binned"]
    tokenized_test = tokenize_and_pad_batch(q_counts, gene_ids, **tok)
    input_values_test = random_mask_value(tokenized_test["values"], mask_ratio=mask_ratio, mask_value=mask_value,
                                          pad_value=pad_value)
    test_pt = {"gene_ids": tokenized_test["genes"], "values": input_values_test}
    test_loader = DataLoader(SeqDataset(test_pt), batch_size=int(p["eval_batch_size"]), shuffle=False,
                             num_workers=nw, pin_memory=True)
    model.eval()
    logits = []
    with torch.no_grad():
        for b in test_loader:
            logits.append(forward(b).float().cpu().numpy())
    logits = np.concatenate(logits, axis=0)
    timer.mark("predict")
    if not np.isfinite(logits).all():
        raise RuntimeError("non-finite logits")
    info = {"weights_load": load_rep, "trainable": train_rep, "first_step_gradients": grad_rep, "history": history,
            "best_epoch": best_epoch, "best_val_loss": best_val, "n_genes_in_vocab": int(in_vocab.sum()),
            "n_train": int(tokenized_train["genes"].shape[0]),
            "n_valid_reference_split" if val is None else "n_valid_validation_block": int(tokenized_valid["genes"].shape[0]),
            "feature_length": {"train": int(tokenized_train["genes"].shape[1]), "query": int(tokenized_test["genes"].shape[1])}}
    return F.softmax(logits), logits.argmax(axis=1), {"best_epoch": np.full(len(logits), best_epoch)}, info


def main():
    timer = F.Timer()
    args = rio.parse_args()
    info = H.input_info(args.input)
    p, applied = H.resolve_setting_params(args.params, info["setting_id"], rio.log)
    mode = p.get("mode")
    if mode not in MODES:
        raise SystemExit(f"params 'mode' must be one of {MODES}, not {mode!r}: run with --variant <mode> "
                         "(methods/scGPT.yaml has one variant per mode; there is no default)")
    os.environ.setdefault("WANDB_MODE", "disabled")
    repo = F.add_sys_path(p["scgpt_repo"], "scgpt_repo")
    import torch
    import scgpt
    if not str(pathlib.Path(scgpt.__file__).resolve()).startswith(repo):
        raise RuntimeError(f"scgpt imported from {scgpt.__file__}, expected {repo}")
    device, dev_name = H.torch_setup(args.threads, want_gpu=True, log=rio.log)
    model_dir = pathlib.Path(p["model_dir"])
    pins = {"best_model.pt": F.check_pin(model_dir / "best_model.pt", p.get("checkpoint_md5"), "scGPT checkpoint"),
            "vocab.json": F.check_pin(model_dir / "vocab.json", p.get("vocab_md5"), "scGPT vocab"),
            "args.json": F.check_pin(model_dir / "args.json", p.get("args_md5"), "scGPT args")}
    ref, query, types = rio.load_inputs(args.input, shared_only=p["shared_only"])
    sp_rec = H.apply_spatial_mode(query, p.get("spatial_mode", "real"), rio.log)
    query_ids = list(map(str, query.obs_names))
    seeded = F.seed_everything(args.seed, deterministic=bool(p.get("cudnn_deterministic", True)))
    rio.log(f"mode {mode}; seed {args.seed} -> {seeded}; params {p}")
    vsrc = F.validation_source(p)
    val, val_rep = None, None
    if vsrc == "input_block":
        if mode == "reference_mapping":
            raise ValueError("reference_mapping trains nothing and has no validation: validation_source input_block does not apply")
        val, val_rep = F.load_validation_block(args.input, ref, types, query_ids=query_ids)
    timer.mark("load")
    if mode == "reference_mapping":
        scores, pred_idx, extra, minfo = reference_mapping(p, ref, query, types, device, args.seed, pins)
        timer.mark("embed_knn")
        score_name = "vote"
    else:
        scores, pred_idx, extra, minfo = fine_tune(p, ref, query, types, device, args.seed, pins, timer, val=val)
        score_name = "prob"
    versions = rio.package_versions("torch", "scanpy", "anndata", "faiss-gpu", "torchtext", "scikit-learn")
    versions["scgpt"] = getattr(scgpt, "__version__", None)
    versions["scgpt_path"] = scgpt.__file__
    versions.update(H.provenance(__file__, F.jsonable({
        "fm_common_sha256": H.sha256_file(F.HERE), "setting_id": info["setting_id"], "setting_overrides_applied": applied,
        "resolved_params": p, "mode": mode, "seed": args.seed, "seeded": seeded, "device": device,
        "device_name": dev_name, "spatial": sp_rec, "checkpoint_md5": pins, "validation_source": vsrc,
        "validation_block": val_rep, **minfo,
        "adapter_peak_gpu_alloc_mib": H.peak_gpu_mib(), "timings_s": {**timer.marks, "total": timer.total()}})))
    F.write_outputs(args.out, query_ids, types, scores, pred_idx=pred_idx, native_extra=extra, versions=versions,
                    score_name=score_name)


if __name__ == "__main__":
    main()
