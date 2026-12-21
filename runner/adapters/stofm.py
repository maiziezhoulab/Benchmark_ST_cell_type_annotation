#!/usr/bin/env python
"""SToFM adapter: PharMolix/SToFM @2354d57 with the edits of the original benchmark scripts, imported read-only from
site.yaml repos.stofm; checkpoint = ckpt/ of that tree (the README's Google Drive release).
Two modes (params['mode']):

  head_tuning        the package's downstream path (README "Downstream tasks"; get_embeddings.py): frozen cell encoder +
                     frozen SE(2) Transformer give one embedding per cell (each section is one slice: Leiden virtual
                     cells over the whole slice + ~1,000-cell spatial sub-slices, model.extraction.load_data), then a
                     task head is trained on the embeddings. Head = the paper's (arXiv 2507.11588, App. C.2): three
                     fully connected layers with LeakyReLU; 10% of the training set validates, early stopping on it.
                     The values the package / paper do not give are fixed in the method file.
  subslice_finetune  the training loop of the original fine-tuning script fine_tune_embedding.py (task finetune):
                     batches of sub-slices, its MLPClassifier, class weights, the last `unfreeze_layers` SE(2) layers
                     train, evaluation every `eval_every` epochs, best balanced accuracy, patience. Used for the
                     sensitivity rows with the original script's settings.

The functions of the original scripts are called as they are (imported from the pinned tree, not copied):
preprocess_lymph.tokenize (the gene-mapping fix: Geneformer gene_name_id_dict symbol -> Ensembl, size factor 1e4,
divide by the Geneformer medians, rank, 2,048 tokens), model.extraction.encode_cell / load_data / SToFM_Collator,
model.se2transformer.SToFMModel / SToFMConfig, and from fine_tune_embedding.py: Pooler, MLPClassifier,
get_class_weights, run_model_on_graphs. SToFM/fine_tune_embedding.py in this repository is a different version of
that script; the version the runner imports is pinned by sha256 in methods/SToFM.yaml.

Changes (docs/methods/SToFM.md):
  * inputs: the standard reference (raw counts, obsm['spatial']) and query; each section is its own slice (as the
    original preprocess_lymph.py: one data.h5ad + hf.dataset per section); class space = the reference types.
  * validation on the REFERENCE (the published runs chose the checkpoint on the query): a stratified 10% cell split
    of the reference (fm_common.reference_split, as the other foundation models). Its labels are never trained on.
    head_tuning: the embeddings are label-free (frozen model), so the split is drawn on the embedding rows.
    subslice_finetune: the split cells stay in the reference sub-slices as unlabelled context (cell_labels -100,
    ignored by the loss) and are scored there, so this validation is transductive within the reference section.
    validation_source 'input_block' (the *_valblock variants, a sensitivity row): ALL reference cells train and the
    input dir's labelled validation block val.h5ad (another section, its own slice) validates, as in the original
    script's design.
  * best-epoch weights are kept in memory (the original script saved best_model.pt / best_classifier.pt into its
    save_dir).
  * single GPU (runner contract): the original 2-GPU DDP (batch 4 per GPU) = batch 4 with 2 gradient-accumulation steps.
  * virtual-cell clustering and sub-slice neighbours on the CPU (device=-1), i.e. the path the original environment
    (no rapids_singlecell) took; with device>=0 an env WITH rapids would switch to GPU neighbours.
  * seeds: python / numpy / torch (+CUDA) = --seed (original fine-tuning script: 42 + rank; get_embeddings.py: 42).
  * verified weights (SE(2): strict, max |diff| 0; cell BERT + projection compared with the files), asserted
    freezing + first-step gradients, every cell in exactly one sub-slice (each query cell gets one prediction).
  * probs.csv = softmax(logits) of the head (the original script wrote only argmax labels).
  * spatial ablation: spatial_mode real | permuted only. There is no faithful switch-off ('none' is refused): the
    coordinates define the sub-slices, the virtual cells and the attention bias. Permuted = the runner's
    query-coordinate permutation (common/io.py); the reference coordinates are read as given.
  * env: params['python_overlay'] (igraph / leidenalg / texttable, which the env lacks and the original runs took
    from a user site-packages directory) is APPENDED to sys.path after the env's site-packages, so it never shadows
    an env package.
pred.csv = argmax of the class probabilities (first maximum = torch argmax of the logits);
native.csv = pred_label, prob_max/second, n_tied_max, best_epoch, subslice (the query sub-slice of the cell).
"""
import importlib.util
import math
import os
import pathlib
import sys
import time

sys.dont_write_bytecode = True      # the pinned SToFM tree may be read-only: never write __pycache__ into it

_here = pathlib.Path(__file__).resolve().parent
sys.path[:] = [q for q in sys.path if pathlib.Path(q or ".").resolve() != _here]
_s = importlib.util.spec_from_file_location("fm_common", _here / "_lib" / "fm_common.py")
F = importlib.util.module_from_spec(_s)
_s.loader.exec_module(F)
rio, H = F.rio, F.H

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import scipy.sparse as sp  # noqa: E402

MODES = ("head_tuning", "subslice_finetune")
CKPT_FILES = {"se2transformer": "se2transformer.pth", "config": "config.json",
              "cell_bert_config": "cell_encoder/cell_bert/config.json",
              "cell_bert_weights": "cell_encoder/cell_bert/model.safetensors",
              "cell_proj": "cell_encoder/cell_proj.bin"}
VOCAB_FILES = {"token_dictionary": "token_dictionary.pkl", "gene_median_dictionary": "gene_median_dictionary.pkl",
               "gene_name_id_dict": "gene_name_id_dict.pkl"}


def load_module(path, name):
    spec = importlib.util.spec_from_file_location(name, str(path))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def check_code_pins(root, pins, what):
    bad = {}
    for rel, want in (pins or {}).items():
        f = pathlib.Path(root) / rel
        got = H.sha256_file(f) if f.is_file() else "missing"
        if got != want:
            bad[rel] = got
    if bad:
        raise RuntimeError(f"{what} at {root} differs from the pinned code: {bad}. Compare it with the code of the "
                           "published runs before running; do not unpin silently.")
    rio.log(f"{what}: {len(pins or {})} files match the pinned sha256")


def tree_digest(root):
    """sha256 over the sorted lines '<file sha256>  <relative path>\\n' of every file under root (no __pycache__);
    = sha256 of a `sha256sum` listing of the tree, sorted by path."""
    import hashlib
    root = pathlib.Path(root)
    rels = sorted(str(f.relative_to(root)) for f in root.rglob("*") if f.is_file() and "__pycache__" not in f.parts)
    text = "".join(f"{H.sha256_file(root / r)}  {r}\n" for r in rels)
    return hashlib.sha256(text.encode()).hexdigest(), len(rels)


def import_producers(p):
    """The pinned SToFM tree's model package, geneformer_001 (the Geneformer 0.0.1 copy the original scripts put first
    on sys.path), fine_tune_embedding.py and preprocessing/preprocess_lymph.py, each asserted to come from that tree."""
    repo = pathlib.Path(p["stofm_repo"]).resolve()
    gdir = pathlib.Path(p["geneformer_dir"]).resolve()
    check_code_pins(repo, p.get("stofm_code_pins"), "SToFM code")
    ov = p.get("python_overlay")
    overlay = {"path": ov}
    if ov:                                          # packages the env lacks (igraph, leidenalg, texttable): APPENDED after the
        ovp = pathlib.Path(ov).resolve()            # env's site-packages, so a module the env has is never shadowed
        if not ovp.is_dir():
            raise FileNotFoundError(f"python_overlay {ovp} is not a directory (methods/SToFM.yaml; how to build it: docs/installation.md)")
        digest, n_files = tree_digest(ovp)
        want = p.get("python_overlay_sha256")          # any value that is set is compared as a string (a pin parsed as a
        if want is not None and str(want) != digest:   # number, e.g. all zeros -> 0, must not switch the check off)
            raise RuntimeError(f"python_overlay {ovp}: tree digest {digest} != pinned python_overlay_sha256 {want}; "
                               "check the overlay against docs/installation.md before running (do not unpin silently)")
        if str(ovp) not in sys.path:
            sys.path.append(str(ovp))
        import importlib.metadata as md
        import igraph
        import leidenalg
        overlay.update({"order": "appended after env site-packages", "tree_sha256": digest, "n_files": n_files,
                        "pinned_tree_sha256": want, "distributions": {d.metadata["Name"]: d.version
                                                                      for d in md.distributions(path=[str(ovp)])},
                        "modules": {m.__name__: m.__file__ for m in (igraph, leidenalg)}})
        rio.log(f"python_overlay {ovp}: {n_files} files, tree sha256 {digest}"
                f"{' (matches pin)' if want is not None else ' (no pin)'}; {overlay['distributions']}")
    F.add_sys_path(repo, "stofm_repo")
    F.add_sys_path(gdir, "geneformer_dir")          # inserted last = first on sys.path (as the original sys.path.insert(0, ...))
    import geneformer
    import model as stofm_model_pkg
    from model import extraction, se2transformer
    for mod, root in ((geneformer, gdir), (stofm_model_pkg, repo), (extraction, repo), (se2transformer, repo)):
        if not str(pathlib.Path(mod.__file__).resolve()).startswith(str(root)):
            raise RuntimeError(f"{mod.__name__} imported from {mod.__file__}, expected under {root}")
    ft = load_module(repo / p["finetune_script"], "stofm_fine_tune_embedding")
    pre = load_module(repo / p["preprocess_script"], "stofm_preprocess_lymph")
    return repo, extraction, se2transformer, ft, pre, overlay


def map_genes(var_names, vocab):
    """The gene mapping of preprocess_lymph.main(), as written: symbols -> Ensembl with gene_name_id_dict, keep genes
    in both the token and the median dictionary."""
    token_dict, median_dict, name2id = vocab["token_dictionary"], vocab["gene_median_dictionary"], vocab["gene_name_id_dict"]
    ensembl = np.array([name2id.get(g, g) for g in pd.Index(var_names).astype(str)])
    in_vocab = np.array([(e in token_dict) and (e in median_dict) for e in ensembl])
    gene_tokens = np.array([token_dict[e] for e in ensembl[in_vocab]])
    gene_medians = np.array([median_dict[e] for e in ensembl[in_vocab]], dtype=np.float64)
    return ensembl, in_vocab, gene_tokens, gene_medians


def write_block(name, adata, coords, pre, genes, ad, Dataset):
    """One slice in the original on-disk format (preprocess_lymph.py): hf.dataset (input_ids, length) + data.h5ad (raw counts in
    X, obsm['spatial']), rows in input order. Returns the block dict and token stats."""
    ensembl, in_vocab, gene_tokens, gene_medians = genes
    d = F.work_dir() / "blocks" / name
    d.mkdir(parents=True, exist_ok=True)
    X = sp.csr_matrix(adata.X)
    counts = X[:, in_vocab].astype(np.float64)
    tokens = pre.tokenize(counts, gene_tokens, gene_medians)
    lengths = np.array([len(t) for t in tokens])
    Dataset.from_dict({"input_ids": tokens, "length": lengths.tolist()}).save_to_disk(str(d / "hf.dataset"))
    a = ad.AnnData(X=X.astype(np.float32), obs=pd.DataFrame(index=pd.Index(list(map(str, adata.obs_names)), dtype=str)),
                   var=pd.DataFrame({"ensembl_id": ensembl}, index=pd.Index(list(map(str, adata.var_names)), dtype=str)))
    a.obsm["spatial"] = np.asarray(coords, dtype=np.float64)[:, :2]
    a.write_h5ad(d / "data.h5ad")
    info = {"data_root": str(d), "data_path": str(d / "data.h5ad"), "spatial_path": None,
            "model_input_path": str(d / "hf.dataset"), "emb_path": str(d / "ce_emb.npy")}
    stats = {"n_cells": int(adata.n_obs), "tokens_median": float(np.median(lengths)), "tokens_min": int(lengths.min()),
             "tokens_max": int(lengths.max()), "n_cells_zero_tokens": int((lengths == 0).sum())}
    return info, stats


def build_graphs(extraction, info, n, p, labels=None):
    """model.extraction.load_data as the original scripts / get_embeddings.py call it (new_emb False, filter False), on the CPU
    path (device -1). Checks that every cell is in exactly one sub-slice."""
    graphs = extraction.load_data(**info, new_emb=False, device=-1, filter=False, split_num=int(p["split_num"]),
                                  leiden_res=float(p["leiden_res"]), alpha=float(p["leiden_alpha"]), labels=labels)
    cnt = np.zeros(n, dtype=np.int64)
    sub = np.full(n, -1, dtype=np.int64)
    sizes = []
    for gi, g in enumerate(graphs):
        idx = g["indices"].numpy().astype(np.int64)
        idx = idx[idx != -1]
        np.add.at(cnt, idx, 1)
        sub[idx] = gi
        sizes.append(int(idx.size))
    if not (cnt == 1).all():
        raise RuntimeError(f"sub-slices do not cover each cell exactly once: {int((cnt == 0).sum())} missing, "
                           f"{int((cnt > 1).sum())} repeated")
    n_hyper = int((graphs[0]["token_types"] == 2).sum())
    rec = {"n_subslices": len(graphs), "cells_per_subslice_min_median_max": [int(min(sizes)), float(np.median(sizes)),
           int(max(sizes))], "n_virtual_cells": n_hyper, "coverage_exactly_once": True}
    return graphs, sub, rec


def frozen_embeddings(model, extraction, graphs, n, batch_size, device):
    """As get_embeddings.py: SToFM_Collator(mask=False, mask_pair=False), shuffle False, model.eval(),
    embeddings[indices] = last_hidden_state (under no_grad; values unchanged)."""
    import torch
    from torch.utils.data import DataLoader
    dl = DataLoader(graphs, collate_fn=extraction.SToFM_Collator(mask=False, mask_pair=False), batch_size=batch_size,
                    shuffle=False)
    emb = torch.zeros(n, model.config.hidden_size)
    model.eval()
    with torch.no_grad():
        for g in dl:
            idx = g["indices"]
            g = {k: v.to(device) for k, v in g.items()}
            rep = model(**g)["last_hidden_state"].detach().cpu()
            m = idx != -1
            emb[idx[m].long()] = rep[m]
    return emb.numpy()


class _Head:
    """The paper's head (App. C.2): three fully connected layers with LeakyReLU in between."""

    @staticmethod
    def build(nn, d_in, hidden, n_out, slope):
        layers, d = [], d_in
        for h in hidden:
            layers += [nn.Linear(d, int(h)), nn.LeakyReLU(negative_slope=float(slope))]
            d = int(h)
        layers.append(nn.Linear(d, n_out))
        return nn.Sequential(*layers)


def metrics(y, yhat):
    from sklearn.metrics import balanced_accuracy_score, f1_score
    return {"acc": float(np.mean(y == yhat)), "macro_f1": float(f1_score(y, yhat, average="macro", zero_division=0)),
            "bal_acc": float(balanced_accuracy_score(y, yhat))}


def train_head(p, Xtr, ytr, Xva, yva, n_cls, device, seed):
    """head_tuning: the head on the frozen embeddings, cell minibatches (values from the method file)."""
    import torch
    import torch.nn as nn
    from transformers import get_linear_schedule_with_warmup
    head = _Head.build(nn, Xtr.shape[1], p["head_hidden"], n_cls, p["head_leaky_slope"]).to(device)
    opt = torch.optim.AdamW(head.parameters(), lr=float(p["lr"]), weight_decay=float(p["weight_decay"]))
    bs, acc = int(p["batch_size"]), max(int(p["grad_accum_steps"]), 1)
    steps_per_epoch = math.ceil(math.ceil(len(ytr) / bs) / acc)
    t_total = steps_per_epoch * int(p["epochs"])
    sched = get_linear_schedule_with_warmup(opt, num_warmup_steps=int(p["warmup_steps"]), num_training_steps=t_total)
    crit = nn.CrossEntropyLoss()
    Xt = torch.from_numpy(Xtr).float().to(device)
    yt = torch.from_numpy(ytr).long().to(device)
    Xv = torch.from_numpy(Xva).float().to(device)
    gen = torch.Generator().manual_seed(int(seed))
    sel = p["selection_metric"]
    best = {"score": -1.0, "epoch": None, "state": None}
    hist, bad_rounds, first_grad = [], 0, None
    for ep in range(int(p["epochs"])):
        t0 = time.time()
        head.train()
        perm = torch.randperm(len(ytr), generator=gen).to(device)
        opt.zero_grad()
        run_loss, n_b = 0.0, 0
        nb = math.ceil(len(ytr) / bs)
        for b in range(nb):
            ii = perm[b * bs:(b + 1) * bs]
            loss = crit(head(Xt[ii]), yt[ii]) / acc
            loss.backward()
            run_loss += float(loss.item()) * acc
            n_b += 1
            if (b + 1) % acc == 0 or b == nb - 1:
                if first_grad is None:
                    first_grad = F.grad_report(head)
                opt.step()
                sched.step()
                opt.zero_grad()
        if (ep + 1) % int(p["eval_every"]) != 0:
            hist.append({"epoch": ep + 1, "train_loss": round(run_loss / max(n_b, 1), 5), "epoch_s": round(time.time() - t0, 2)})
            continue
        head.eval()
        with torch.no_grad():
            lg = head(Xv)
            vloss = float(crit(lg, torch.from_numpy(yva).long().to(device)).item())
            m = metrics(yva, lg.argmax(1).cpu().numpy())
        rec = {"epoch": ep + 1, "train_loss": round(run_loss / max(n_b, 1), 5), "val_loss": round(vloss, 5),
               **{f"val_{k}": round(v, 5) for k, v in m.items()}, "epoch_s": round(time.time() - t0, 2)}
        hist.append(rec)
        if m[sel] > best["score"]:                    # strictly better: ties keep the earlier epoch
            best.update(score=m[sel], epoch=ep + 1, state={k: v.detach().cpu().clone() for k, v in head.state_dict().items()})
            bad_rounds = 0
        else:
            bad_rounds += 1
        if bad_rounds >= int(p["patience"]):
            rio.log(f"early stop after epoch {ep + 1} (no better validation {sel} for {p['patience']} evaluations)")
            break
    rio.log(f"head: {len(hist)} epochs; best validation {sel} {best['score']:.5f} @ epoch {best['epoch']}")
    if best["state"] is None:
        raise RuntimeError("no validation evaluation ran")
    head.load_state_dict(best["state"])
    head.eval()
    return head, hist, best, first_grad, {"steps_per_epoch": steps_per_epoch, "t_total": t_total}


def predict_graphs(model, classifier, extraction, graphs, n, n_cls, batch_size, device):
    """Logits of every cell of the graphs (mirror of the original run_model_on_graphs, keeping the logits)."""
    import torch
    from torch.utils.data import DataLoader
    dl = DataLoader(graphs, collate_fn=extraction.SToFM_Collator(mask=False, mask_pair=False), batch_size=batch_size,
                    shuffle=False)
    out = np.full((n, n_cls), np.nan, dtype=np.float64)
    model.eval()
    classifier.eval()
    with torch.no_grad():
        for batch in dl:
            idx = batch["indices"].reshape(-1)
            inputs = {k: v.to(device) for k, v in batch.items() if k != "cell_labels"}
            rep = model(**inputs)["last_hidden_state"]
            flat = rep.reshape(-1, rep.shape[-1])
            m = idx != -1
            lg = classifier(flat[m.to(device)])
            out[idx[m].long().numpy()] = lg.float().cpu().numpy()
    if not np.isfinite(out).all():
        raise RuntimeError("some cells got no logits")
    return out


def finetune_subslices(p, model, extraction, ft, train_graphs, train_labels, eval_graphs, eval_n, eval_idx, eval_y,
                       n_cls, device):
    """fine_tune_embedding.py run_finetune (task finetune), single process: freezing, classifier, param
    groups, AdamW, class weights, CE, linear warmup schedule, gradient accumulation + flush, clipping, evaluation every
    eval_every epochs with balanced accuracy, patience; best state kept in memory (the original: best_model.pt)."""
    import torch
    import torch.nn as nn
    from sklearn.metrics import balanced_accuracy_score, f1_score
    from torch.utils.data import DataLoader
    from transformers import get_linear_schedule_with_warmup
    loader = DataLoader(train_graphs, collate_fn=extraction.SToFM_Collator(mask=False, mask_pair=False),
                        batch_size=int(p["batch_size"]), shuffle=True)
    backbone = model
    num_layers = len(backbone.encoder.layers)
    for prm in backbone.parameters():
        prm.requires_grad = False
    unf = int(p["unfreeze_layers"])
    if unf > 0:
        for layer in backbone.encoder.layers[-min(unf, num_layers):]:
            for prm in layer.parameters():
                prm.requires_grad = True
    top = [f"encoder.layers.{i}." for i in range(num_layers - min(unf, num_layers), num_layers)] if unf > 0 else []
    train_rep = F.trainable_report(backbone, expect=lambda nm: any(nm.startswith(t) for t in top), what=f"SToFM backbone (unfreeze {unf})")
    hidden = backbone.config.hidden_size
    if p["classifier_type"] == "mlp":
        classifier = ft.MLPClassifier(input_dim=hidden, num_classes=n_cls, hidden_dim=int(p["classifier_hidden"]),
                                      dropout=float(p["classifier_dropout"]),
                                      num_hidden_layers=int(p["classifier_num_layers"])).to(device)
    else:
        classifier = nn.Linear(hidden, n_cls).to(device)
    cls_params = list(classifier.parameters())
    groups = []
    bb_trainable = [q for q in backbone.parameters() if q.requires_grad]
    if bb_trainable:
        groups.append({"params": bb_trainable, "lr": float(p["lr"]), "name": "backbone"})
    cls_lr = float(p["classifier_lr"]) if p.get("classifier_lr") is not None else float(p["lr"])
    groups.append({"params": cls_params, "lr": cls_lr, "name": "classifier"})
    all_trainable = bb_trainable + cls_params
    opt = torch.optim.AdamW(groups, weight_decay=float(p["weight_decay"]))
    lab_tr = train_labels[train_labels >= 0]
    cw = None
    if p["use_class_weights"]:
        cw = ft.get_class_weights(lab_tr, n_cls, p["class_weight_method"]).to(device)
    crit = nn.CrossEntropyLoss(weight=cw)
    acc = max(int(p["grad_accum_steps"]), 1)
    steps_per_epoch = math.ceil(len(loader) / acc)
    t_total = steps_per_epoch * int(p["epochs"])
    warm = int(p["warmup_steps"]) if int(p["warmup_steps"]) > 0 else int(t_total * 0.05)
    sched = get_linear_schedule_with_warmup(opt, num_warmup_steps=warm, num_training_steps=t_total)
    best = {"score": -1.0, "epoch": None, "bb": None, "cls": None}
    hist, patience_counter, first_grad = [], 0, None
    for epoch in range(int(p["epochs"])):
        t0 = time.time()
        if unf > 0:
            model.train()
        else:
            model.eval()
        classifier.train()
        step_count, run_loss, run_ok, run_n = 0, 0.0, 0, 0
        opt.zero_grad()
        for batch in loader:
            step_count += 1
            cell_labels = batch["cell_labels"].to(device)
            inputs = {k: v.to(device) for k, v in batch.items() if k != "cell_labels"}
            if unf > 0:
                outputs = model(**inputs)
            else:
                with torch.no_grad():
                    outputs = model(**inputs)
            node_rep = outputs["last_hidden_state"]
            if unf == 0:
                node_rep = node_rep.detach()
            flat_rep = node_rep.reshape(-1, node_rep.shape[-1])
            flat_labels = cell_labels.reshape(-1)
            valid = inputs["indices"].reshape(-1) != -1
            logits = classifier(flat_rep[valid])
            targets = flat_labels[valid]
            if targets.numel() == 0:
                continue
            loss = crit(logits, targets) / acc          # targets -100 (validation cells) are ignored by the loss
            loss.backward()
            run_loss += loss.item() * acc
            lab = targets != -100
            run_ok += int((logits.argmax(-1)[lab] == targets[lab]).sum().item())
            run_n += int(lab.sum().item())
            if step_count % acc == 0:
                if first_grad is None:
                    first_grad = {"backbone": F.grad_report(backbone), "classifier": F.grad_report(classifier)}
                if float(p["max_grad_norm"]) > 0:
                    torch.nn.utils.clip_grad_norm_(all_trainable, max_norm=float(p["max_grad_norm"]))
                opt.step()
                sched.step()
                opt.zero_grad()
        if step_count % acc != 0:                         # the original "flush remaining gradients" step
            if first_grad is None:
                first_grad = {"backbone": F.grad_report(backbone), "classifier": F.grad_report(classifier)}
            if float(p["max_grad_norm"]) > 0:
                torch.nn.utils.clip_grad_norm_(all_trainable, max_norm=float(p["max_grad_norm"]))
            opt.step()
            sched.step()
            opt.zero_grad()
        rec = {"epoch": epoch + 1, "train_loss": round(run_loss / max(step_count, 1), 5),
               "train_acc": round(run_ok / max(run_n, 1), 5), "epoch_s": round(time.time() - t0, 1)}
        if int(p["eval_every"]) > 0 and (epoch + 1) % int(p["eval_every"]) == 0:
            preds, _ = ft.run_model_on_graphs(backbone, classifier, eval_graphs, eval_n, int(p["batch_size"]), device)
            if (preds[eval_idx] < 0).any():
                raise RuntimeError("validation cells without a prediction")
            yh = preds[eval_idx]
            bal = float(balanced_accuracy_score(eval_y, yh))
            rec.update(val_acc=round(float(np.mean(yh == eval_y)), 5), val_bal_acc=round(bal, 5),
                       val_macro_f1=round(float(f1_score(eval_y, yh, average="macro", zero_division=0)), 5))
            if bal > best["score"]:
                best.update(score=bal, epoch=epoch + 1,
                            bb={k: v.detach().cpu().clone() for k, v in backbone.state_dict().items()},
                            cls={k: v.detach().cpu().clone() for k, v in classifier.state_dict().items()})
                patience_counter = 0
            else:
                patience_counter += 1
            hist.append(rec)
            rio.log(f"epoch {rec}; best bal_acc {best['score']:.5f} @ {best['epoch']}")
            if patience_counter >= int(p["patience"]):
                rio.log(f"early stop: no improvement for {p['patience']} evaluation rounds")
                break
        else:
            hist.append(rec)
    if best["bb"] is not None:                          # the original rule: the best validation checkpoint if one exists
        backbone.load_state_dict(best["bb"])
        classifier.load_state_dict(best["cls"])
    else:
        rio.log("no validation round ran: the final weights predict (the original script's fallback)")
    return classifier, hist, best, first_grad, train_rep, {"steps_per_epoch": steps_per_epoch, "t_total": t_total,
                                                           "warmup_steps": warm, "n_train_batches": len(loader)}


def main():
    timer = F.Timer()
    args = rio.parse_args()
    info = H.input_info(args.input)
    p, applied = H.resolve_setting_params(args.params, info["setting_id"], rio.log)
    mode = p.get("mode")
    if mode not in MODES:
        raise SystemExit(f"params 'mode' must be one of {MODES}, not {mode!r}: run with --variant <variant>")
    smode = (p.get("spatial_mode") or "real").lower()
    if smode not in ("real", "permuted"):
        raise SystemExit(f"spatial_mode {smode!r}: SToFM runs only 'real' and 'permuted' (no faithful "
                         "switch-off exists; its sub-slices and virtual cells are built from the coordinates)")
    os.environ.setdefault("HF_DATASETS_CACHE", str(F.work_dir() / "hf_datasets_cache"))
    repo, extraction, se2, ft, pre, overlay = import_producers(p)
    import torch
    import anndata as ad
    from datasets import Dataset
    from transformers import BertModel
    from safetensors.torch import load_file as load_safetensors
    device, dev_name = H.torch_setup(args.threads, want_gpu=True, log=rio.log)
    seeded = F.seed_everything(args.seed, deterministic=bool(p.get("cudnn_deterministic", False)))
    if p.get("cudnn_benchmark") is not None:
        torch.backends.cudnn.benchmark = bool(p["cudnn_benchmark"])
    rio.log(f"mode {mode}; seed {args.seed} -> {seeded}; params {p}")

    # ---- pinned files ------------------------------------------------------------------------------------------------
    ck = pathlib.Path(p["ckpt_dir"])
    ck_md5 = {k: F.check_pin(ck / f, (p.get("ckpt_md5") or {}).get(k), f"SToFM {f}") for k, f in CKPT_FILES.items()}
    vroot = pathlib.Path(p["stofm_vocab_root"])
    import pickle
    vocab, vocab_md5 = {}, {}
    for k, f in VOCAB_FILES.items():
        vocab_md5[k] = F.check_pin(vroot / f, (p.get("vocab_md5") or {}).get(k), f"SToFM {f}")
        with open(vroot / f, "rb") as fh:
            vocab[k] = pickle.load(fh)

    # ---- inputs --------------------------------------------------------------------------------------------------------
    ref, query, types = rio.load_inputs(args.input, shared_only=p["shared_only"])
    sp_rec = H.apply_spatial_mode(query, smode, rio.log)
    sp_rec.update(method_uses_coordinates=True, reads_reference_coordinates=True,
                  coordinates_used="obsm['spatial'][:, :2] (load_data)")
    for a, what in ((ref, "reference"), (query, "query")):
        if "spatial" not in a.obsm:
            raise RuntimeError(f"{what} has no obsm['spatial']: SToFM needs coordinates")
        if "section" in a.obs.columns and a.obs["section"].astype(str).nunique() > 1:
            raise RuntimeError(f"{what} holds several sections ({sorted(set(a.obs['section'].astype(str)))}): "
                               "this adapter builds one slice per input block")
    query_ids = list(map(str, query.obs_names))
    ref_ids = list(map(str, ref.obs_names))
    ref_labels = ref.obs[rio.LABEL_KEY].astype(str).values
    type2id = {t: i for i, t in enumerate(types)}
    y_ref = np.array([type2id[t] for t in ref_labels], dtype=np.int64)
    vsrc = F.validation_source(p)
    val, val_rep = (F.load_validation_block(args.input, ref, types, query_ids=query_ids) if vsrc == "input_block"
                    else (None, None))
    if val is None:
        tr_idx, va_idx = F.reference_split(ref_labels, float(p["val_fraction"]), args.seed)
        rio.log(f"reference split (stratified, seed {args.seed}): train {len(tr_idx)}, val {len(va_idx)}; query {query.n_obs}")
    else:
        if "spatial" not in val.obsm:
            raise RuntimeError("validation block has no obsm['spatial']")
        tr_idx, va_idx = np.arange(ref.n_obs), np.arange(0)
        rio.log(f"validation block: train {len(tr_idx)} (all reference cells), val {val.n_obs}; query {query.n_obs}")
    genes = map_genes(ref.var_names, vocab)
    n_vocab_genes = int(genes[1].sum())
    rio.log(f"genes mapped into the Geneformer vocabulary: {n_vocab_genes}/{ref.n_vars}")
    if n_vocab_genes < int(p["min_vocab_genes"]):
        raise SystemExit(f"only {n_vocab_genes} input genes map into SToFM's (human Geneformer) vocabulary "
                         f"(< min_vocab_genes {p['min_vocab_genes']}); the mouse homologue mapping is not implemented")
    blocks, tok = {}, {}
    blocks["reference"], tok["reference"] = write_block("reference", ref, ref.obsm["spatial"], pre, genes, ad, Dataset)
    blocks["query"], tok["query"] = write_block("query", query, query.obsm["spatial"], pre, genes, ad, Dataset)
    if val is not None:
        y_val = np.array([type2id[t] for t in val.obs[rio.LABEL_KEY].astype(str).values], dtype=np.int64)
        blocks["validation"], tok["validation"] = write_block("validation", val, val.obsm["spatial"], pre, genes, ad, Dataset)
    n_val_cells = int(val.n_obs) if val is not None else 0
    del ref, query, val
    rio.log(f"tokens: {tok}")
    timer.mark("tokenize")

    # ---- models: SE(2) Transformer (strict, verified) + cell encoder (BERT + projection pooler, verified) --------------
    config = se2.SToFMConfig.from_pretrained(str(ck / CKPT_FILES["config"]))
    model = se2.SToFMModel(config).to(device)
    sd = torch.load(ck / CKPT_FILES["se2transformer"], map_location="cpu")
    se2_load = F.load_state_dict_verified(model, sd, what="SToFM SE(2) Transformer")
    del sd
    cell_encoder = BertModel.from_pretrained(str(ck / "cell_encoder" / "cell_bert"))
    bert_sd = load_safetensors(str(ck / CKPT_FILES["cell_bert_weights"]))
    bert_missing = sorted(k for k in cell_encoder.state_dict() if k not in bert_sd and not k.startswith("pooler."))
    if bert_missing:
        raise RuntimeError(f"cell BERT tensors not in the checkpoint (random): {bert_missing[:10]}")
    bert_diff = F.compare_loaded(cell_encoder, bert_sd, what="SToFM cell BERT")
    bert_unexp = sorted(k for k in bert_sd if k not in cell_encoder.state_dict())
    cell_encoder.pooler = ft.Pooler(cell_encoder.config, pretrained_proj=str(ck / CKPT_FILES["cell_proj"]), proj_dim=256)
    proj_sd = torch.load(ck / CKPT_FILES["cell_proj"], map_location="cpu")
    proj_diff = max(float((cell_encoder.pooler.proj.state_dict()[k].float() - v.float()).abs().max()) for k, v in proj_sd.items())
    if bert_diff != 0.0 or proj_diff != 0.0:
        raise RuntimeError(f"cell encoder weights differ from the checkpoint (BERT {bert_diff}, projection {proj_diff})")
    if cell_encoder.training:
        raise RuntimeError("cell BERT is in training mode (from_pretrained returns eval mode)")
    cell_encoder = cell_encoder.to(device)
    enc_rep = {"bert_tensors_compared": len([k for k in bert_sd if k in cell_encoder.state_dict()]),
               "bert_unexpected_in_checkpoint": bert_unexp, "bert_pooler_replaced_by": "fine_tune_embedding.Pooler(cell_proj.bin)",
               "max_abs_diff_bert": bert_diff, "max_abs_diff_projection": proj_diff,
               "attn_implementation": getattr(cell_encoder.config, "_attn_implementation", None)}
    del bert_sd
    timer.mark("load_models")

    # ---- cell embeddings (encode_cell, frozen) and graphs (load_data) per block ---------------------------------------
    for name, b in blocks.items():
        extraction.encode_cell(cell_encoder, b["model_input_path"], b["emb_path"], save=True,
                               batch_size=int(p["cell_encoder_batch_size"]))
    del cell_encoder
    torch.cuda.empty_cache()
    timer.mark("cell_encoder")
    n_ref, n_q = len(ref_ids), len(query_ids)
    g_rec = {}
    if mode == "subslice_finetune":
        lab_train = y_ref.copy()
        lab_train[va_idx] = -100                         # validation cells: context only, never trained on
        ref_graphs, ref_sub, g_rec["reference"] = build_graphs(extraction, blocks["reference"], n_ref, p, labels=lab_train)
    else:
        ref_graphs, ref_sub, g_rec["reference"] = build_graphs(extraction, blocks["reference"], n_ref, p)
    q_graphs, q_sub, g_rec["query"] = build_graphs(extraction, blocks["query"], n_q, p)
    v_graphs = None
    if "validation" in blocks:
        v_graphs, _, g_rec["validation"] = build_graphs(extraction, blocks["validation"], n_val_cells, p,
                                                        labels=y_val if mode == "subslice_finetune" else None)
    rio.log(f"graphs: {g_rec}")
    timer.mark("graphs")

    hist, best, first_grad, train_rep, sched_rep, head_rep = None, None, None, None, None, None
    if mode == "head_tuning":
        for prm in model.parameters():
            prm.requires_grad = False
        train_rep = F.trainable_report(model, expect=lambda nm: False, what="SToFM backbone (frozen)")
        e_ref = frozen_embeddings(model, extraction, ref_graphs, n_ref, int(p["graph_batch_size"]), device)
        e_q = frozen_embeddings(model, extraction, q_graphs, n_q, int(p["graph_batch_size"]), device)
        if v_graphs is not None:
            e_v = frozen_embeddings(model, extraction, v_graphs, n_val_cells, int(p["graph_batch_size"]), device)
            Xtr, ytr, Xva, yva = e_ref, y_ref, e_v, y_val
        else:
            Xtr, ytr, Xva, yva = e_ref[tr_idx], y_ref[tr_idx], e_ref[va_idx], y_ref[va_idx]
        timer.mark("se2_embeddings")
        head, hist, best, first_grad, sched_rep = train_head(p, Xtr, ytr, Xva, yva, len(types), device, args.seed)
        head_rep = {"layers": str(head), "n_params": int(sum(q.numel() for q in head.parameters()))}
        timer.mark("train")
        with torch.no_grad():
            logits = head(torch.from_numpy(e_q).float().to(device)).float().cpu().numpy()
        best_epoch, best_score = best["epoch"], best["score"]
        consistency = {"query_embeddings_finite": bool(np.isfinite(e_q).all())}
    else:
        if v_graphs is not None:
            eval_graphs, eval_n, eval_idx, eval_y = v_graphs, n_val_cells, np.arange(n_val_cells), y_val
        else:
            eval_graphs, eval_n, eval_idx, eval_y = ref_graphs, n_ref, va_idx, y_ref[va_idx]
        classifier, hist, best, first_grad, train_rep, sched_rep = finetune_subslices(
            p, model, extraction, ft, ref_graphs, lab_train, eval_graphs, eval_n, eval_idx, eval_y, len(types), device)
        head_rep = {"layers": str(classifier), "n_params": int(sum(q.numel() for q in classifier.parameters()))}
        timer.mark("train")
        logits = predict_graphs(model, classifier, extraction, q_graphs, n_q, len(types), int(p["batch_size"]), device)
        her_preds, _ = ft.run_model_on_graphs(model, classifier, q_graphs, n_q, int(p["batch_size"]), device)
        consistency = {"her_run_model_on_graphs_cells_without_prediction": int((her_preds < 0).sum()),
                       "argmax_agreement_with_her_run_model_on_graphs": float((her_preds == logits.argmax(1)).mean())}
        if consistency["her_run_model_on_graphs_cells_without_prediction"] or \
                consistency["argmax_agreement_with_her_run_model_on_graphs"] < 1.0:
            raise RuntimeError(f"query predictions disagree with the original script's run_model_on_graphs: {consistency}")
        best_epoch, best_score = best["epoch"], best["score"]
    timer.mark("predict")
    rio.log(f"query consistency: {consistency}")
    probs = F.softmax(logits)
    if probs.shape != (n_q, len(types)) or not np.isfinite(probs).all():
        raise RuntimeError(f"bad predictions {probs.shape}")

    versions = rio.package_versions("torch", "transformers", "datasets", "anndata", "scanpy", "scikit-learn", "safetensors",
                                    "igraph", "leidenalg", "texttable", "pynndescent", "umap-learn", "numba", "llvmlite",
                                    "numpy", "scipy")
    versions["has_rapids_singlecell"] = bool(getattr(extraction, "HAS_RAPIDS", None))
    versions["python_overlay"] = overlay
    rroot = repo.resolve()
    used = sorted({pathlib.Path(m.__file__).resolve() for m in list(sys.modules.values())
                   if getattr(m, "__file__", None) and str(pathlib.Path(m.__file__).resolve()).startswith(str(rroot))})
    versions["stofm_code_sha256"] = {str(f.relative_to(rroot)): H.sha256_file(f) for f in used}
    versions.update(H.provenance(__file__, F.jsonable({
        "fm_common_sha256": H.sha256_file(F.HERE), "setting_id": info["setting_id"], "setting_overrides_applied": applied,
        "resolved_params": p, "mode": mode, "seed": args.seed, "seeded": seeded, "device": device, "device_name": dev_name,
        "spatial": sp_rec, "checkpoint_md5": ck_md5, "vocab_md5": vocab_md5, "n_vocab_genes": n_vocab_genes,
        "se2_weights_load": se2_load, "cell_encoder_load": enc_rep, "trainable": train_rep,
        "first_step_gradients": first_grad, "head": head_rep, "tokens": tok, "graphs": g_rec,
        "reference_split": ({"train": int(len(tr_idx)), "val": int(len(va_idx)), "stratified": True} if vsrc == "reference_split"
                            else {"train": int(len(tr_idx)), "val": 0, "stratified": None, "note": "not used (validation block)"}),
        "validation_source": vsrc, "validation_block": val_rep, "schedule": sched_rep, "history": hist,
        "best_epoch": best_epoch, "best_val_score": best_score, "selection_metric": p.get("selection_metric"),
        "query_consistency": consistency, "adapter_peak_gpu_alloc_mib": H.peak_gpu_mib(),
        "timings_s": {**timer.marks, "total": timer.total()}})))
    F.write_outputs(args.out, query_ids, types, probs, pred_idx=probs.argmax(axis=1),
                    native_extra={"best_epoch": np.full(n_q, best_epoch if best_epoch is not None else -1),
                                  "subslice": q_sub}, versions=versions)


if __name__ == "__main__":
    main()
