# Challenge iNaturalist (espèces marines) — 3MD4040

Classification de 2185 espèces, métrique macro-F1. Résultats détaillés et démarche : [`results/README.md`](results/README.md)
et rapport [`rapport/rapport.tex`](rapport/rapport.tex).

## Configuration optimale (à ce jour)

| Rôle | Config | Val macro-F1 | Public LB |
|---|---|---|---|
| **Meilleur modèle seul (config d'entraînement optimale)** | [`configs/eva02_base.yaml`](configs/eva02_base.yaml) — EVA-02 Base ImageNet-22k, 20 epochs | 0.894 | 0.883 |
| Second modèle de l'ensemble | [`configs/convnext_s_in22k.yaml`](configs/convnext_s_in22k.yaml) — ConvNeXt-Small ImageNet-22k, 30 epochs | 0.873 (TTA) | 0.857 |
| **Meilleure soumission** | [`configs/ensemble_eva_convnext.yaml`](configs/ensemble_eva_convnext.yaml) — EVA-02 0.7 + ConvNeXt-S 0.3 | 0.910 (val pondérée) | **0.895** |

## Commandes

Entraînement (le chemin des données d'entraînement est `data.root` dans la config) :
```bash
uv run python -m projet_dl.main configs/eva02_base.yaml train
# sur le cluster DCE (job Slurm, copie des images sur le SSD du nœud, reprise automatique) :
uv run --no-project submit-slurm.py configs/eva02_base.yaml
```

Test (dossier des images de test + modèle -> CSV prêt à soumettre `id,label`) :
```bash
uv run python -m projet_dl.main configs/eva02_base.yaml test /chemin/vers/test runs/eva02_base/best_model.pt
```

Ensemble (chaque modèle prédit avec `test.save_topk: 20`, puis combinaison) :
```bash
uv run python -m projet_dl.ensemble runs/eva02_base runs/convnext_s_in22k   # poids sur la validation pondérée
uv run python -m projet_dl.combine configs/ensemble_eva_convnext.yaml          # CSV d'ensemble
```

---

*Notes du template du cours :*

## Setup

Install uv if needed:

```bash
curl -LsSf https://astral.sh/uv/install.sh | sh
```

Then create the environment from the lockfile:

```bash
uv sync
```

## Usage

Copy the sample config and edit it:

```bash
cp config-sample.yaml config.yaml
```

Train locally
```bash
uv run python -m projet_dl.main config.yaml train
```

Run the model test functions (from `src/projet_dl/models/__main__.py`):

```bash
uv run python -m projet_dl.models
```

## Training on the DCE cluster

```bash
uv run --no-project submit-slurm.py config.yaml [nruns]
```

SLURM outputs go into `logslurms/`.

## Data

On the DCE the dataset can be found in `/mounts/datasets/datasets/2026-iNaturalist`:

- `train/`: training images
- `test/`: test images
