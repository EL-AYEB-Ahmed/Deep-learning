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
| 3 | EVA-02 Base ImageNet-22k (MIM) | `configs/eva02_base.yaml` | 20 | 0.8935 (0.8949 TTA) | 0.8995 | — |
| 3b | idem sans TTA (prédiction sur 2080 Ti) | `configs/eva02_base_notta.yaml` | — | 0.8933 | — | **0.8826** |
| 3c | EVA-02 Base prolongé 20 -> 40 epochs (warm restart, batch 32 x 2) | `configs/eva02_base_ft40.yaml` | +20 | en cours (3080) : 0.8723 -> 0.8980 après 13 epochs (> 0.8935) | | |
| 4 | ConvNeXt-Base ImageNet-22k | `configs/convnext_b_in22k.yaml` | 25 | en file (3090) | | |
| 5 | EVA-02 Small | `configs/eva02_small.yaml` | 30 | 0.8439 (0.8456 TTA) | 0.8530 | — |
| 6 | ViT-B/16 ImageNet-21k | `configs/vit_b_in21k.yaml` | 20 | annulé (même famille qu'EVA) | | |
| 7 | **Ensemble EVA-02 B 0.7 + ConvNeXt-S 0.3** (poids sur la val pondérée) | `configs/ensemble_eva_convnext.yaml` | — | — | **0.9103** | **0.895** |
| 8 | ViT-B/16 CLIP LAION-2B (même recette qu'EVA-02) | `configs/vit_b_clip_laion2b.yaml` | 5 (arrêté) | 0.6049 -> 0.7383 (EVA au même stade : 0.664 -> 0.800) | | abandonné |
| 8a | Mini-duel à budget égal (80 000 images, val 5/espèce, 2080 Ti) : EVA-02 B | `configs/mini_eva02_base.yaml` | 2 | 0.4046 -> **0.5295** (130 img/s) | | |
| 8b | Mini-duel à budget égal : ViT-B CLIP | `configs/mini_vit_b_clip.yaml` | 2 | 0.3446 -> 0.4736 (**240 img/s**) | | |
| 9a | Présentation au test : 3 carrés (gauche/centre/droite), EVA-02 B | `configs/eva02_base_3crops.yaml` | — | 0.8997 (TTA) | **0.9049** (centre : 0.8996) | |
| 9b | idem ConvNeXt-S | `configs/convnext_s_in22k_3crops.yaml` | — | 0.8750 (TTA) | 0.8812 (centre : 0.8780) | |
| 9c | Image entière écrasée en carré (EVA / ConvNeXt-S) | `src/projet_dl/eval_modes.py` | — | 0.8837 / 0.8577 | 0.8892 / 0.8642 | abandonné |
| 9d | Image entière au format d'origine, sans réentraînement (EVA-02 B) : natif 238 px / natif224 | `src/projet_dl/eval_modes.py` (EVAL_MODES) | — | 0.8624 / 0.8869 | 0.8686 / 0.8926 (3 carrés : 0.9049) | abandonné |
| 10 | **Ensemble 0.7/0.3 en 3 carrés** | `configs/ensemble_3crops.yaml` | — | — | **0.9121** | **0.8973** |
| 11 | **Ensemble EVA-02 prolongé 0.6 + EVA-02 0.1 + ConvNeXt-S 0.3, 3 carrés** | `configs/ensemble_ft40_3crops.yaml` | — | — | **0.9202** | **0.9082** |
| 12 | EVA-02 B à 280 px (reprise du 40 epochs, +10 epochs, 3 carrés) | `configs/eva02_base_ft280.yaml` | 10 | 0.9191 | 0.9253 | |
| 12a | ConvNeXt-B 22k, 25 epochs, 3 carrés | `configs/convnext_b_in22k.yaml` | 25 | 0.8760 | 0.8871 | 0.8683 |
| 12b | EfficientNetV2-M 21k, 15 epochs (nuits), 3 carrés | `configs/effnetv2_m_in21k.yaml` | 15 | 0.8387 | 0.8566 | poids 0 dans l'ensemble |
| 13 | **Ensemble EVA-02 280 px 0.7 + EVA-02 prolongé 0.1 + ConvNeXt-S 0.1 + ConvNeXt-B 0.1, 3 carrés** | `configs/ensemble_ft280_3crops.yaml` | — | — | **0.9292** | **0.9183** |
| 14 | ViT-B/16 ImageNet-21k d'Urielle (son code et son découpage), évalué avec notre code, 3 carrés. Mesuré sur les 9 318 images de notre val qu'il n'a pas vues : seul 0.8516 / pondérée 0.8610 (ConvNeXt-B sur les mêmes images : 0.8643) ; ajouté à l'ensemble n° 13 : 0.9118 -> 0.9123 au mieux (poids 0.05), dans le bruit | `runs/vit_b_in21k_urielle/vit_b_in21k_urielle.yaml` | 3 (Urielle) | — | (0.9115, gonflée : a vu ~90 % de notre val) | pas soumis |
| 15 | **Ensemble EVA-02 280 px 0.5 + EVA-02 Large (9 epochs) 0.4 + ConvNeXt-S 0.1, 3 carrés** (Large seul : 0.9088 / pondérée 0.9146 ; EVA-02 prolongé, ConvNeXt-B et Swin-B : poids 0 ; test du Large prédit en 5 parts sur gpu_tp) | `configs/ensemble_large_3crops.yaml` | — | — | **0.9326** | **0.9229** |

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
- `convnext_s_in22k/`, `eva02_base/`, `eva02_small/` : `analyse_erreurs.log` (analyse des erreurs) ;
  `eva02_base/ensemble.json` : validation pondérée, τ et poids de l'ensemble.

## Enseignements principaux
1. **Pré-entraînement** : passer d'ImageNet-1k à ImageNet-22k (et Tiny -> Small) : +2,7 pts en validation, +3 pts au LB.
2. **Logit adjustment** : +1,4 pt sur la validation équilibrée mais -2,9 pts au LB. Le test suit la répartition
   déséquilibrée du train ; la validation pondérée le prédit (τ=0 optimal).
3. **Erreurs** : top-5 à 96,5 % pour un top-1 à 87 % ; seulement 23 % des erreurs sont entre espèces du même genre.
   Les grosses classes ont la précision la plus faible (0.75) : le modèle les sur-prédit.
4. **Pipeline de données** : lecture aléatoire sur disque mécanique = 75 img/s (GPU inactif 90 % du temps) ;
   copie au début du job d'une moitié du train sur le SSD local, dans l'ordre des inodes : epoch de 3 h 45 -> 24 min.
5. **Backbone** : EVA-02 Base (ViT, MIM ImageNet-22k) dépasse ConvNeXt-S de +2,1 pts en validation et +2,6 pts au LB.
6. **Ensemble** : EVA-02 + ConvNeXt-S (deux familles, d'accord sur 92 % des images de test) : +1,3 pt au LB sur EVA seul,
   comme prévu par la validation pondérée (+1,1). EVA-02 Small n'apporte rien à l'ensemble (poids 0).
7. **Écart validation pondérée -> LB** : 2,1 pts (ConvNeXt-S), ~1,7 pt (EVA, mesuré avec TTA en val et sans au LB), 1,5 pt (ensemble) : la validation pondérée classe
   les soumissions dans le même ordre que Kaggle.
8. **Mini-duel CLIP vs EVA-02** (budget minuscule) : à nombre d'images égal EVA-02 apprend plus vite (+5,6 pts),
   mais CLIP est 1,85x plus rapide. Non concluant à cette échelle -> test long de nuit au même planning qu'EVA-02.
9. **Test de nuit CLIP** (même recette et planning qu'EVA-02) : 6 pts sous EVA-02 à chaque epoch -> abandonné.
10. **Présentation de l'image au test** : 3 carrés > carré central (+0,5 EVA, +0,3 ConvNeXt-S, +0,2 ensemble) ;
    l'image entière écrasée perd 1 à 1,4 pt. Détail : `eva02_base/eval_modes.txt`, `convnext_s_in22k/eval_modes.txt`.
11. **Format d'origine au test** (sans réentraîner) : perd 1,2 pt (petit côté 224) à 3,6 pts (grand côté 238) face aux
    3 carrés. Le modèle a appris sur des carrés de 16 x 16 morceaux à une échelle donnée : changer la grille ou l'échelle
    au seul moment du test le perturbe. Il faudrait l'entraîner ainsi, trop coûteux à 11 jours de la fin. Détail :
    `eva02_base/eval_modes_3crops_natif_natif224.txt`.
