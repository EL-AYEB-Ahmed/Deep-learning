# coding: utf-8

# Local imports
from .base_models import Linear
from .cnn_models import VanillaCNN
from .timm_models import TimmModel

# Modèles disponibles, choisis par la clé `class` de la config
# (un dictionnaire plutôt que eval() : une faute de frappe donne une erreur claire)
MODELS = {
    "Linear": Linear,
    "VanillaCNN": VanillaCNN,
    "TimmModel": TimmModel,
}


def build_model(cfg, input_size, num_classes):
    if cfg["class"] not in MODELS:
        raise ValueError(f"Modèle inconnu '{cfg['class']}'. Disponibles : {list(MODELS)}")
    return MODELS[cfg["class"]](cfg, input_size, num_classes)
