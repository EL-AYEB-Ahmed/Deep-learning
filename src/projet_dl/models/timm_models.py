# coding: utf-8
"""
Modèles pré-entraînés chargés via timm.

Règle anti-leakage (consigne du prof, 2026-12-25) : pas de modèle entraîné sur iNaturalist ; le reste est autorisé
(ImageNet-1k/12k/21k/22k, CLIP/LAION…).
On impose le tag complet des poids : sans tag, timm choisit des poids par défaut, et on veut savoir exactement
lesquels on utilise (traçabilité des expériences).
"""

# External imports
import timm

# Morceaux de tag interdits : poids entraînés sur iNaturalist (même base d'images que le challenge)
FORBIDDEN_TAG_PARTS = ("inat", "bioclip", "treeoflife")


def check_pretrained_tag(name):
    if "." not in name:
        raise ValueError(
            f"Modèle '{name}' sans tag de poids : timm choisirait des poids par défaut, peut-être pas ImageNet-1k. "
            "Écrire le nom complet, ex. 'convnext_tiny.fb_in1k'."
        )
    tag = name.split(".", 1)[1].lower()
    bad = [p for p in FORBIDDEN_TAG_PARTS if p in tag]
    if bad:
        raise ValueError(f"Tag de poids '{tag}' refusé ({bad}) : poids entraînés sur iNaturalist interdits.")


def TimmModel(cfg, input_size, num_classes):
    """
    cfg :
      name            nom timm AVEC tag, ex. convnext_tiny.fb_in1k
      pretrained      True par défaut
      drop_path_rate  stochastic depth (régularisation), 0.1 par défaut
      kwargs          arguments supplémentaires de timm.create_model (ex. img_size)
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
        **cfg.get("kwargs", {}),  # ex. img_size: 224 pour un modèle pré-entraîné en 448 px (EVA-02)
    )
