# coding: utf-8
"""
Loss, optimiseur et planning du learning rate.

Config attendue :
    loss:
      name: CrossEntropyLoss
      label_smoothing: 0.0
    optim:
      algo: AdamW
      lr_backbone: 1.0e-4    # backbone pré-entraîné : on l'ajuste doucement
      lr_head: 1.0e-3        # tête neuve (initialisée au hasard) : elle doit apprendre vite
      weight_decay: 0.05
      warmup_epochs: 1       # montée linéaire du LR depuis ~0
      min_lr_ratio: 0.01     # LR final = 1 % du LR de départ
"""

# Standard imports
import math

# External imports
import torch
import torch.nn as nn


def get_loss(loss_cfg):
    # Compatibilité avec l'ancien format du template : loss: "CrossEntropyLoss"
    if isinstance(loss_cfg, str):
        loss_cfg = {"name": loss_cfg}
    if loss_cfg["name"] != "CrossEntropyLoss":
        raise ValueError(f"Loss inconnue : {loss_cfg['name']}")
    return nn.CrossEntropyLoss(label_smoothing=loss_cfg.get("label_smoothing", 0.0))


def get_param_groups(model, cfg):
    """
    Sépare les paramètres en 4 groupes :
      backbone / tête   -> learning rates différents
      avec / sans weight decay -> pas de weight decay sur les biais et les couches de
      normalisation (paramètres 1D) : les pousser vers 0 n'a pas de sens et dégrade le modèle.
    """
    # timm expose la tête de classification via get_classifier()
    head = model.get_classifier() if hasattr(model, "get_classifier") else None
    head_ids = {id(p) for p in head.parameters()} if head is not None else set()

    groups = {
        "backbone_decay": {"params": [], "lr": cfg["lr_backbone"], "weight_decay": cfg["weight_decay"]},
        "backbone_no_decay": {"params": [], "lr": cfg["lr_backbone"], "weight_decay": 0.0},
        "head_decay": {"params": [], "lr": cfg["lr_head"], "weight_decay": cfg["weight_decay"]},
        "head_no_decay": {"params": [], "lr": cfg["lr_head"], "weight_decay": 0.0},
    }
    for p in model.parameters():
        if not p.requires_grad:
            continue
        part = "head" if id(p) in head_ids else "backbone"
        decay = "no_decay" if p.ndim <= 1 else "decay"
        groups[f"{part}_{decay}"]["params"].append(p)

    # Nom gardé dans chaque groupe pour pouvoir logger le LR de la tête et du backbone
    return [dict(g, name=name) for name, g in groups.items() if g["params"]]


def get_optimizer(cfg, model):
    if cfg["algo"] != "AdamW":
        raise ValueError(f"Optimiseur inconnu : {cfg['algo']}")
    return torch.optim.AdamW(get_param_groups(model, cfg))


def get_scheduler(cfg, optimizer, steps_per_epoch, nepochs):
    """
    LR mis à jour à CHAQUE itération (scheduler.step() après optimizer.step()) :
      - warmup : facteur 0 -> 1 linéairement pendant warmup_epochs
        (évite que la tête aléatoire envoie de gros gradients qui abîment le backbone au début)
      - puis décroissance en cosinus de 1 -> min_lr_ratio jusqu'à la fin
    Le facteur multiplie le LR de chaque groupe : le rapport tête/backbone est conservé.
    """
    total_steps = steps_per_epoch * nepochs
    warmup_steps = int(cfg.get("warmup_epochs", 1) * steps_per_epoch)
    min_ratio = cfg.get("min_lr_ratio", 0.01)

    def factor(step):
        if step < warmup_steps:
            return (step + 1) / warmup_steps
        progress = min(1.0, (step - warmup_steps) / max(1, total_steps - warmup_steps))
        return min_ratio + (1 - min_ratio) * 0.5 * (1 + math.cos(math.pi * progress))

    return torch.optim.lr_scheduler.LambdaLR(optimizer, factor)
