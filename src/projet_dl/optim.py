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
      layer_decay: 0.8       # optionnel (ViT) : LR plus faible pour les premières couches du backbone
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


def get_layer_decay_groups(model, cfg):
    """
    « Layer-wise LR decay » (recette standard pour fine-tuner un ViT comme EVA-02) :
    la couche k (sur L) du backbone reçoit lr_backbone * layer_decay^(L - k).
    Les premières couches (motifs génériques : bords, textures) bougent peu, les dernières
    (motifs proches de la tâche) davantage ; la tête neuve garde lr_head.
    Les groupes et facteurs viennent de timm (param_groups_layer_decay), qui connaît la structure du modèle.
    """
    from timm.optim import param_groups_layer_decay

    no_wd = model.no_weight_decay() if hasattr(model, "no_weight_decay") else ()
    groups = param_groups_layer_decay(model, weight_decay=cfg["weight_decay"], no_weight_decay_list=no_wd,
                                      layer_decay=cfg["layer_decay"])
    head_ids = {id(p) for p in model.get_classifier().parameters()}
    backbone, head = [], []
    for g in groups:
        params = [p for p in g["params"] if p.requires_grad]
        is_head = [id(p) in head_ids for p in params]
        decay = "decay" if g["weight_decay"] > 0 else "no_decay"
        if any(is_head):
            # La tête est dans le dernier groupe de timm : on la sépare pour lui donner lr_head
            hp = [p for p, h in zip(params, is_head) if h]
            head.append({"params": hp, "lr": cfg["lr_head"], "weight_decay": g["weight_decay"], "name": f"head_{decay}"})
            params = [p for p, h in zip(params, is_head) if not h]
        if params:
            backbone.append({"params": params, "lr": cfg["lr_backbone"] * g["lr_scale"],
                             "weight_decay": g["weight_decay"], "scale": g["lr_scale"], "name": f"layer_{decay}"})
    # Nom « backbone_decay » donné au groupe le plus haut (facteur 1) : c'est le LR affiché dans les logs
    top = max((g for g in backbone if g["weight_decay"] > 0), key=lambda g: g["scale"])
    top["name"] = "backbone_decay"
    for g in backbone:
        g.pop("scale")
    return backbone + head  # tête en dernier : main.py lit le LR de la tête dans param_groups[-1]


def get_optimizer(cfg, model):
    if cfg["algo"] != "AdamW":
        raise ValueError(f"Optimiseur inconnu : {cfg['algo']}")
    groups = get_layer_decay_groups(model, cfg) if cfg.get("layer_decay") else get_param_groups(model, cfg)
    return torch.optim.AdamW(groups)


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
