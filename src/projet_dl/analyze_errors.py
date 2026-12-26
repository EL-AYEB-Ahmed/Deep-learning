# coding: utf-8
"""
Analyse des erreurs d'un modèle sur la validation (25 images/classe) : OÙ se trompe-t-il ?

    python -m projet_dl.analyze_errors config.yaml [checkpoint.pt]

Affiche :
  - la part des erreurs entre espèces du MÊME GENRE (ex. Mytilus edulis prédit Mytilus galloprovincialis)
    -> si elle est grande, le problème est la finesse visuelle (résolution, modèle plus fort), pas les données ;
  - les paires d'espèces les plus confondues ;
  - précision / rappel selon la taille de la classe dans le train
    -> un rappel faible sur les petites classes = biais vers les grosses classes.
Écrit <run>/val_logits.npy (float16, logits image + miroir sommés), réutilisable pour régler un ensemble de modèles,
et <run>/val_labels.npy.
"""

# Standard imports
import collections
import csv
import logging
import os
import pathlib
import sys

# External imports
import numpy as np
import torch
import yaml
from sklearn.metrics import f1_score, precision_recall_fscore_support

# Local imports
from . import calibrate
from . import data
from . import predict


def main(config, checkpoint=None):
    run_dir = pathlib.Path(config["logging"]["logdir"]) / config["logging"]["run_name"]
    checkpoint = checkpoint or str(run_dir / "best_model.pt")
    device = torch.device("cuda")
    amp_dtype = torch.bfloat16 if torch.cuda.is_bf16_supported(including_emulation=False) else torch.float16
    num_classes = data.read_num_classes(config["data"]["classes"])
    with open(config["data"]["classes"], newline="") as f:
        names = [row["name"] for row in csv.DictReader(f)]
    counts_csv = os.path.join(os.path.dirname(config["data"]["classes"]), "class_counts.csv")
    with open(counts_csv, newline="") as f:
        n_train = np.array([int(r["n_train"]) for r in sorted(csv.DictReader(f), key=lambda r: int(r["label"]))])

    model = predict.load_model(config, checkpoint, num_classes, device)
    logits, logits_flip, labels = calibrate.val_logits(model, config, device, amp_dtype)
    tta = logits + logits_flip
    np.save(run_dir / "val_logits.npy", tta.astype(np.float16))
    np.save(run_dir / "val_labels.npy", labels)

    for name, lg in (("sans TTA", logits), ("TTA flip", tta)):
        pred = lg.argmax(1)
        logging.info(f"{name} : macro-F1 {f1_score(labels, pred, average='macro', labels=range(num_classes), zero_division=0):.4f}"
                     f" | accuracy {(pred == labels).mean():.4f}")
    pred = tta.argmax(1)

    genus = np.array([n.split()[0] for n in names])
    wrong = pred != labels
    same_genus = wrong & (genus[pred] == genus[labels])
    logging.info(f"Erreurs : {wrong.sum()} / {len(labels)} ({wrong.mean():.1%}) ; dont MÊME GENRE : "
                 f"{same_genus.sum()} ({same_genus.sum() / wrong.sum():.1%} des erreurs)")

    # Top-5 : la bonne réponse est-elle « presque » trouvée ?
    top5 = np.argsort(-tta, axis=1)[:, :5]
    logging.info(f"Top-5 accuracy : {(top5 == labels[:, None]).any(1).mean():.4f} "
                 f"(si bien plus haute que la top-1 : le modèle hésite entre quelques espèces proches)")

    pairs = collections.Counter(zip(labels[wrong].tolist(), pred[wrong].tolist()))
    logging.info("Paires les plus confondues (vraie -> prédite : nb sur 25) :")
    for (t, p), c in pairs.most_common(15):
        logging.info(f"  {names[t]:32s} -> {names[p]:32s} {c}")

    prec, rec, f1, _ = precision_recall_fscore_support(labels, pred, labels=range(num_classes), zero_division=0)
    logging.info("Par taille de classe (n_train) : précision / rappel / F1 moyens")
    for a, b in [(0, 1200), (1200, 1800), (1800, 3000), (3000, 6000), (6000, 11000)]:
        m = (n_train >= a) & (n_train < b)
        logging.info(f"  {a:5d}-{b:5d} ({m.sum():4d} classes) : précision {prec[m].mean():.3f} | rappel {rec[m].mean():.3f}"
                     f" | F1 {f1[m].mean():.3f}")


if __name__ == "__main__":
    logging.basicConfig(stream=sys.stdout, level=logging.INFO, format="%(asctime)s %(message)s", datefmt="%H:%M:%S")
    if len(sys.argv) not in (2, 3):
        sys.exit(f"Usage : {sys.argv[0]} config.yaml [checkpoint.pt]")
    main(yaml.safe_load(open(sys.argv[1])), *sys.argv[2:])
