# coding: utf-8
"""
Recrée data/train_index.csv (non versionné) dans un autre clone du dépôt, par exemple sur le compte d'un coéquipier,
en gardant EXACTEMENT notre validation (splits/val_split.csv, versionné).

    python3 src/projet_dl/make_train_index.py --root /mounts/datasets/datasets/2026-iNaturalist

Pourquoi pas build_index.py : il retire la validation au hasard parmi les images présentes. Si le dossier train/
a changé, même d'une image, le tirage change et la validation n'est plus la même que celle de l'équipe : les scores
ne seraient plus comparables et un ensemble serait réglé sur des images vues à l'entraînement.
Ici : train = toutes les images de train/ SAUF celles de splits/val_split.csv. Labels = splits/classes.csv.
Bibliothèque standard uniquement (pas besoin de l'environnement uv).
"""

# Standard imports
import argparse
import csv
import logging
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from build_index import list_classes, list_images  # noqa: E402  (même règles de listage des images)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", required=True, help="dossier du dataset (contient train/)")
    parser.add_argument("--splits-dir", default="splits")
    parser.add_argument("--data-dir", default="data")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s", datefmt="%H:%M:%S")

    train_dir = os.path.join(args.root, "train")
    with open(os.path.join(args.splits_dir, "classes.csv"), newline="") as f:
        classes = [r["name"] for r in sorted(csv.DictReader(f), key=lambda r: int(r["label"]))]
    found = list_classes(train_dir)
    if found != classes:
        sys.exit(f"ERREUR : les dossiers de {train_dir} ne correspondent pas à splits/classes.csv "
                 f"({len(found)} trouvés, {len(classes)} attendus) : labels différents, on s'arrête.")
    with open(os.path.join(args.splits_dir, "val_split.csv"), newline="") as f:
        val = {r["path"] for r in csv.DictReader(f)}
    logging.info(f"{len(classes)} classes, {len(val)} images de validation à exclure")

    os.makedirs(args.data_dir, exist_ok=True)
    out = os.path.join(args.data_dir, "train_index.csv")
    n_train, n_val_seen, t0 = 0, 0, time.time()
    with open(out + ".tmp", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["path", "label"])
        for label, name in enumerate(classes):
            images, _ = list_images(os.path.join(train_dir, name))
            for img in images:
                path = f"{name}/{img}"
                if path in val:
                    n_val_seen += 1
                else:
                    w.writerow([path, label])
                    n_train += 1
            if (label + 1) % 100 == 0:
                logging.info(f"  {label + 1}/{len(classes)} classes ({time.time() - t0:.0f} s)")
    if n_val_seen != len(val):
        os.remove(out + ".tmp")
        sys.exit(f"ERREUR : {len(val) - n_val_seen} images de validation introuvables dans {train_dir}.")
    os.replace(out + ".tmp", out)
    logging.info(f"{out} : {n_train} images d'entraînement (validation exclue : {n_val_seen})")


if __name__ == "__main__":
    main()
