# Résultats des expériences

Métrique : **macro-F1** (F1 par espèce puis moyenne, 2185 espèces).
Validation : 25 images par espèce (54 625 images, `splits/val_split.csv`, seed 42), identique pour toutes les expériences.
« Val pondérée » : même validation, chaque image pondérée par la fréquence de son espèce dans le train
(imite un test tiré comme le train, voir `src/projet_dl/ensemble.py`).

| # | Expérience | Config | Epochs | Val macro-F1 | Val pondérée | Public LB |
|---|---|---|---|---|---|---|
| 1 | ConvNeXt-Tiny ImageNet-1k (baseline) | `configs/baseline.yaml` | 30 | 0.8430 | — | **0.827** |
| 1b | idem + TTA flip + logit adjustment τ=1.8 | `configs/baseline_tta_tau.yaml` | — | 0.8572 | — | 0.798 |
| 2 | ConvNeXt-Small ImageNet-22k | `configs/convnext_s_in22k.yaml` | 30 | 0.8698 | — | — |
| 2b | idem + TTA flip (τ=0) | `configs/convnext_s_in22k_final_tta.yaml` | — | 0.8725 | 0.8778 | **0.857** |
| 3 | EVA-02 Base ImageNet-22k (MIM) | `configs/eva02_base.yaml` | 20 | en cours (0.800 à l'epoch 4) | | |
| 4 | ConvNeXt-Base ImageNet-22k | `configs/convnext_b_in22k.yaml` | 25 | en file d'attente | | |
| 5 | EVA-02 Small | `configs/eva02_small.yaml` | 30 | en file d'attente | | |
| 6 | ViT-B/16 ImageNet-21k | `configs/vit_b_in21k.yaml` | 20 | en file d'attente | | |

Comparaison à epoch égale (val macro-F1) :

| Epoch | 0 | 1 | 2 | 3 | 4 |
|---|---|---|---|---|---|
| ConvNeXt-T 1k | 0.567 | 0.652 | 0.680 | 0.700 | 0.717 |
| ConvNeXt-S 22k | 0.630 | 0.701 | 0.724 | 0.745 | 0.757 |
| EVA-02 B | 0.664 | 0.738 | 0.766 | 0.785 | 0.800 |

## Contenu des dossiers
- `metrics.csv` : une ligne par epoch (loss, macro-F1 et accuracy de validation, LR, durée).
- `f1_per_class_best.csv` : F1 de chaque espèce pour le meilleur checkpoint.
- `config.yaml` : config exacte du run.
- `baseline_convnext_t/calibration.json` : réglage de τ sur la validation équilibrée.
- `convnext_s_in22k/ensemble.json`, `analyse_erreurs.log` : validation pondérée et analyse des erreurs.

## Enseignements principaux
1. **Pré-entraînement** : passer d'ImageNet-1k à ImageNet-22k (et Tiny -> Small) : +2,7 pts en validation, +3 pts au LB.
2. **Logit adjustment** : +1,4 pt sur la validation équilibrée mais -2,9 pts au LB. Le test suit la répartition
   déséquilibrée du train ; la validation pondérée le prédit (τ=0 optimal).
3. **Erreurs** : top-5 à 96,5 % pour un top-1 à 87 % ; seulement 23 % des erreurs sont entre espèces du même genre.
   Les grosses classes ont la précision la plus faible (0.75) : le modèle les sur-prédit.
4. **Pipeline de données** : lecture aléatoire sur disque mécanique = 75 img/s (GPU inactif 90 % du temps) ;
   copie au début du job d'une moitié du train sur le SSD local, dans l'ordre des inodes : epoch de 3 h 45 -> 24 min.
