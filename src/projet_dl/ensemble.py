# coding: utf-8
"""
Validation « façon test » et réglage d'un ensemble de modèles, à partir des logits de validation sauvegardés
par analyze_errors.py (<run>/val_logits.npy, image + miroir sommés).

    python -m projet_dl.ensemble <run_dir> [<run_dir> ...]

Pourquoi une validation pondérée :
  notre validation est ÉQUILIBRÉE (25 images/classe), alors que le test suit sans doute la répartition
  DÉSÉQUILIBRÉE du train (le logit adjustment τ=1.8 a gagné +1.4 pt en val mais perdu -2.9 pts sur Kaggle).
  On donne donc à chaque image de validation un poids ∝ n_train(classe) / n_val(classe) :
  la macro-F1 pondérée imite ce que verrait un test tiré comme le train (« importance weighting »).
  C'est cette métrique qu'on utilise pour choisir τ et les poids de l'ensemble.

Ensemble : moyenne pondérée des log-probabilités des modèles ; poids cherchés sur une grille.
Écrit ensemble.json dans le dossier du premier run.
"""

# Standard imports
import csv
import itertools
import json
import os
import pathlib
import sys

# External imports
import numpy as np
from sklearn.metrics import f1_score

PROJECT = pathlib.Path(__file__).resolve().parents[2]
TAUS = [round(-0.5 + 0.25 * i, 2) for i in range(0, 11)]  # -0.5 -> 2.0


def load_counts():
    with open(PROJECT / "splits" / "class_counts.csv", newline="") as f:
        rows = sorted(csv.DictReader(f), key=lambda r: int(r["label"]))
    return np.array([int(r["n_train"]) for r in rows]), np.array([int(r["n_val"]) for r in rows])


def log_softmax(x):
    x = x - x.max(axis=1, keepdims=True)
    return x - np.log(np.exp(x).sum(axis=1, keepdims=True))


def macro_f1(labels, pred, num_classes, weights=None):
    return f1_score(labels, pred, average="macro", labels=range(num_classes), zero_division=0, sample_weight=weights)


def main(run_dirs):
    n_train, n_val = load_counts()
    num_classes = len(n_train)
    log_prior = np.log(n_train / n_train.sum())

    models = {}
    labels = None
    for d in run_dirs:
        d = pathlib.Path(d)
        # Variante de présentation de l'image (eval_modes.py) : ENSEMBLE_LOGITS=3crops -> val_logits_3crops.npy
        name = f"val_logits_{os.environ['ENSEMBLE_LOGITS']}.npy" if os.environ.get("ENSEMBLE_LOGITS") else "val_logits.npy"
        lg = np.load(d / name).astype(np.float32) / 2  # 2 vues (TTA) sommées -> moyenne
        lab = np.load(d / "val_labels.npy")
        acc = float((lg.argmax(1) == lab).mean())
        if acc < 0.3:  # nos modèles font > 0,8 : un score proche de 0 = lignes des logits et labels désalignées
            raise RuntimeError(f"{d} : accuracy {acc:.4f} avec val_labels.npy -> logits dans un autre ordre "
                               "(lus sur le NAS ? labels copiés d'un autre dossier ?)")
        if labels is not None and not np.array_equal(lab, labels):
            raise RuntimeError(f"{d} : images de validation dans un autre ordre")
        labels = lab
        models[d.name] = log_softmax(lg)
    w_test = (n_train / n_val)[labels]  # poids « façon test »

    print(f"{'modèle':22s} {'val équilibrée':>15s} {'val pondérée (≈ test)':>22s}")
    for name, lp in models.items():
        pred = lp.argmax(1)
        print(f"{name:22s} {macro_f1(labels, pred, num_classes):15.4f} {macro_f1(labels, pred, num_classes, w_test):22.4f}")

    # τ sous les deux métriques (vérifie que la métrique pondérée prédit bien la baisse vue sur Kaggle)
    first = next(iter(models))
    print(f"\nLogit adjustment sur {first} : τ | val équilibrée | val pondérée")
    for tau in TAUS:
        pred = (models[first] - tau * log_prior).argmax(1)
        print(f"  τ={tau:+.2f} | {macro_f1(labels, pred, num_classes):.4f} | {macro_f1(labels, pred, num_classes, w_test):.4f}")

    result = {"modeles": list(models), "poids_ensemble": None}
    if len(models) > 1:
        names = list(models)
        grid = np.arange(0, 1.01, 0.1)
        best = (-1, None)
        for w in itertools.product(grid, repeat=len(names)):
            if abs(sum(w) - 1) > 1e-6:
                continue
            lp = sum(wi * models[n] for wi, n in zip(w, names) if wi > 0)
            score = macro_f1(labels, lp.argmax(1), num_classes, w_test)
            if score > best[0]:
                best = (score, w)
        print(f"\nMeilleur ensemble (val pondérée) : {best[0]:.4f} avec poids "
              + ", ".join(f"{n}={wi:.1f}" for n, wi in zip(names, best[1])))
        result["poids_ensemble"] = dict(zip(names, map(float, best[1])))
        result["val_ponderee"] = round(best[0], 4)

    out = pathlib.Path(run_dirs[0]) / "ensemble.json"
    with open(out, "w") as f:
        json.dump(result, f, indent=2, ensure_ascii=False)
    print(f"\n-> {out}")


if __name__ == "__main__":
    if len(sys.argv) < 2:
        sys.exit(f"Usage : {sys.argv[0]} <run_dir> [<run_dir> ...]")
    main(sys.argv[1:])
