#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
Trainer for SpatialModel without masks.
All nodes in `data.y` are used for training and evaluation.
"""

import os
import copy
import math
from typing import Dict, Any, Optional

import torch
import torch.nn as nn
from torch.optim import Adam, AdamW
from torch.optim.lr_scheduler import ReduceLROnPlateau, CosineAnnealingLR

from spatialid.spatial import SpatialModel  # your model


def _default_cfg(cfg: Optional[Dict[str, Any]]) -> Dict[str, Any]:
    c = dict(cfg or {})
    c.setdefault("optimizer", "adamw")
    c.setdefault("lr", 1e-3)
    c.setdefault("weight_decay", 1e-4)
    c.setdefault("betas", (0.9, 0.999))
    c.setdefault("eps", 1e-8)
    c.setdefault("epochs", 200)
    c.setdefault("grad_clip_norm", 5.0)
    c.setdefault("print_every", 10)
    c.setdefault("amp", False)
    c.setdefault("lambda_cls", 1.0)
    c.setdefault("lambda_dae", 1.0)
    c.setdefault("lambda_gae", 1.0)
    c.setdefault("scheduler", "plateau")  # "plateau", "cosine", or None
    c.setdefault("plateau_factor", 0.5)
    c.setdefault("plateau_patience", 10)
    c.setdefault("cosine_T_max", 100)
    c.setdefault("cosine_eta_min", 1e-5)
    return c


def _accuracy(logits: torch.Tensor, y: torch.Tensor) -> float:
    pred = logits.argmax(dim=-1)
    return float((pred == y).sum().item() / max(1, y.numel()))


class SpatialModelTrainer:
    def __init__(
        self,
        input_dim: int,
        num_classes: int,
        device: torch.device,
        train_cfg: Optional[Dict[str, Any]] = None,
        model_kwargs: Optional[Dict[str, Any]] = None,
    ):
        self.cfg = _default_cfg(train_cfg)
        self.device = device
        self.num_classes = num_classes

        mk = model_kwargs or {}
        self.model = SpatialModel(
            input_dim=input_dim,
            num_classes=num_classes,
            gae_dim=mk.get("gae_dim", (64, 16)),
            dae_dim=mk.get("dae_dim", (256, 64)),
            feat_dim=mk.get("feat_dim", 64),
            return_embed = True
        ).to(device)

        opt_name = str(self.cfg["optimizer"]).lower()
        if opt_name == "adamw":
            self.optimizer = AdamW(
                self.model.parameters(),
                lr=self.cfg["lr"],
                weight_decay=self.cfg["weight_decay"],
                betas=self.cfg["betas"],
                eps=self.cfg["eps"],
            )
        elif opt_name == "adam":
            self.optimizer = Adam(
                self.model.parameters(),
                lr=self.cfg["lr"],
                weight_decay=self.cfg["weight_decay"],
                betas=self.cfg["betas"],
                eps=self.cfg["eps"],
            )
        else:
            raise ValueError(f"Unsupported optimizer: {self.cfg['optimizer']}")

        if self.cfg["scheduler"] == "plateau":
            self.scheduler = ReduceLROnPlateau(
                self.optimizer, mode="min", factor=self.cfg["plateau_factor"],
                patience=self.cfg["plateau_patience"], verbose=False
            )
        elif self.cfg["scheduler"] == "cosine":
            self.scheduler = CosineAnnealingLR(
                self.optimizer, T_max=self.cfg["cosine_T_max"], eta_min=self.cfg["cosine_eta_min"]
            )
        else:
            self.scheduler = None

        self.scaler = torch.cuda.amp.GradScaler(enabled=bool(self.cfg["amp"]))
        self.ce_loss = nn.CrossEntropyLoss()

        self.best_state = None
        self.best_metric = math.inf  # we’ll track val_loss only
        self.no_improve = 0

    def train(self, data, train_cfg: Optional[Dict[str, Any]] = None):
        if train_cfg:
            self.cfg.update(train_cfg)
        data = data.to(self.device)

        for epoch in range(self.cfg["epochs"]):
            train_log = self._train_one_epoch(data)
            val_log = self._eval(data)

            if isinstance(self.scheduler, ReduceLROnPlateau):
                self.scheduler.step(val_log["loss"])
            elif isinstance(self.scheduler, CosineAnnealingLR):
                self.scheduler.step()

            if val_log["loss"] < self.best_metric - 1e-6:
                self.best_metric = val_log["loss"]
                self.best_state = copy.deepcopy(self.model.state_dict())
                self.no_improve = 0
            else:
                self.no_improve += 1

            if (epoch + 1) % int(max(1, self.cfg["print_every"])) == 0:
                print(
                    f"[Epoch {epoch+1:03d}] "
                    f"train_loss={train_log['loss']:.4f} "
                    f"train_acc={train_log['acc']:.4f} "
                    f"val_loss={val_log['loss']:.4f} "
                    f"val_acc={val_log['acc']:.4f}"
                )
            '''
            if self.no_improve >= int(self.cfg["early_stop_patience"]):
                print(f"Early stopping at epoch {epoch+1}")
                break
            '''
        if self.best_state is not None:
            self.model.load_state_dict(self.best_state)
    #------------ new added 
    @torch.no_grad()
    def extract_embeddings(self, data, which: str = "z_cat_raw"):
        """
        提取模型的中间表示 
        which 可选: "z_x_raw", "z_g_raw", "z_cat_raw", "z_x_proj", "z_g_proj", "z_cat_proj"
        默认 "z_cat_raw"：分类头直接用的拼接表示，判别性强，建议用于下游 KNN/可视化/label transfer。
        """
        self.model.eval()
        data = data.to(self.device)
        # 关键：return_embed=True
        _, _, _, embs = self.model(
            data.x, data.edge_index, data.edge_weight, return_embed=True
        )
        if which not in embs:
            raise ValueError(f"Unknown embedding key '{which}'. Choose from {list(embs.keys())}")
        return embs[which]  # [N, D]
####-------------------------
    @torch.no_grad()
    def evaluate(self, data):
        data = data.to(self.device)
        return self._eval(data)

    @torch.no_grad()
    def predict(self, data):
        self.model.eval()
        data = data.to(self.device)
        logits, _, _,_ = self.model(data.x, data.edge_index, data.edge_weight)
        return logits

    def save_checkpoint(self, path: str):
        os.makedirs(os.path.dirname(path), exist_ok=True)
        torch.save(self.model.state_dict(), path)
        print(f"[Checkpoint] saved -> {path}")

    def load_checkpoint(self, path: str, strict: bool = True):
        state = torch.load(path, map_location=self.device)
        self.model.load_state_dict(state, strict=strict)
        print(f"[Checkpoint] loaded <- {path}")

    # ---------------- internals ----------------

    def _compose_loss(self, logits_all, dae_loss, gae_loss, y_true):
        
        loss_cls = self.ce_loss(logits_all, y_true)
        total = (
            self.cfg["lambda_cls"] * loss_cls
            + self.cfg["lambda_dae"] * dae_loss
            + self.cfg["lambda_gae"] * gae_loss
        )
        
        return total, loss_cls

    def _train_one_epoch(self, data):
        self.model.train()
        self.optimizer.zero_grad(set_to_none=True)

        with torch.cuda.amp.autocast(enabled=bool(self.cfg["amp"])):
            logits, dae_loss, gae_loss,_ = self.model(data.x, data.edge_index, data.edge_weight)
            total_loss, loss_cls = self._compose_loss(logits, dae_loss, gae_loss, data.y)

        self.scaler.scale(total_loss).backward()
        if self.cfg["grad_clip_norm"] and self.cfg["grad_clip_norm"] > 0:
            self.scaler.unscale_(self.optimizer)
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.cfg["grad_clip_norm"])
        self.scaler.step(self.optimizer)
        self.scaler.update()

        acc = _accuracy(logits, data.y)
        return {
            "loss": float(total_loss.item()),
            "loss_cls": float(loss_cls.item()),
            "loss_dae": float(dae_loss.item()),
            "loss_gae": float(gae_loss.item()),
            "acc": acc,
        }

    @torch.no_grad()
    def _eval(self, data):
        self.model.eval()
        logits, dae_loss, gae_loss,_ = self.model(data.x, data.edge_index, data.edge_weight)
        total_loss, loss_cls = self._compose_loss(logits, dae_loss, gae_loss, data.y)
        acc = _accuracy(logits, data.y)
        return {
            "loss": float(total_loss.item()),
            "loss_cls": float(loss_cls.item()),
            "loss_dae": float(dae_loss.item()),
            "loss_gae": float(gae_loss.item()),
            "acc": acc,
        }
