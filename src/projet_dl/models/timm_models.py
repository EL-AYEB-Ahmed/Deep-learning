# coding: utf-8
"""
Modèles pré-entraînés chargés via timm.

Règle anti-leakage (règles du challenge) : uniquement des poids ImageNet-1k.
Sans tag explicite, timm choisit souvent des poids pré-entraînés sur ImageNet-12k/21k
(ex. convnext_tiny -> in12k_ft_in1k) : on impose donc le tag complet et on refuse les tags douteux.
"""

# External imports
import timm

# Morceaux de tag interdits ou en zone grise (iNaturalist, ImageNet-12k/21k/22k, CLIP/LAION…)
FORBIDDEN_TAG_PARTS = ("inat", "in12k", "in21k", "in22k", "clip", "laion", "dino", "bioclip")


def check_pretrained_tag(name):
    if "." not in name:
        raise ValueError(
            f"Modèle '{name}' sans tag de poids : timm choisirait des poids par défaut, peut-être pas ImageNet-1k. "
            "Écrire le nom complet, ex. 'convnext_tiny.fb_in1k'."
        )
    tag = name.split(".", 1)[1].lower()
    bad = [p for p in FORBIDDEN_TAG_PARTS if p in tag]
    if bad:
        raise ValueError(f"Tag de poids '{tag}' refusé ({bad}) : seuls les poids ImageNet-1k sont autorisés.")


def TimmModel(cfg, input_size, num_classes):
    """
    cfg :
      name            nom timm AVEC tag, ex. convnext_tiny.fb_in1k
      pretrained      True par défaut
      drop_path_rate  stochastic depth (régularisation), 0.1 par défaut
    La tête de classification ImageNet (1000 classes) est remplacée par une tête
    neuve à num_classes sorties, initialisée aléatoirement.
    """
    pretrained = cfg.get("pretrained", True)
    if pretrained:
        check_pretrained_tag(cfg["name"])
    return timm.create_model(
        cfg["name"],
        pretrained=pretrained,
        num_classes=num_classes,
        drop_path_rate=cfg.get("drop_path_rate", 0.1),
    )
