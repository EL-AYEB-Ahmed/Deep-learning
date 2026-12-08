# coding: utf-8
"""
Construit une seule fois l'index des images d'entraînement et le split de validation.

Pourquoi : parcourir les ~8M fichiers à chaque entraînement (comme ImageFolder) prend
beaucoup de temps ; et le split de validation doit être IDENTIQUE pour toutes les
expériences, sinon les macro-F1 ne sont pas comparables.

Usage (bibliothèque standard uniquement, pas besoin de l'environnement uv) :
    python3 src/projet_dl/build_index.py --root /mounts/datasets/datasets/2026-iNaturalist

Sorties :
    splits/classes.csv       label,name                         (versionné)
    splits/class_counts.csv  label,name,n_total,n_train,n_val   (versionné, sert de prior)
    splits/val_split.csv     path,label                         (versionné)
    data/train_index.csv     path,label                         (NON versionné, ~8M lignes)

Les chemins sont RELATIFS au dossier train/ : le même index marche avec
/scratch/datasets/2026-iNaturalist (nœuds GPU) et le NAS.
"""

# Standard imports
import argparse
import csv
import logging
import os
import random
import sys
import time

IMG_EXTENSIONS = {".jpg", ".jpeg", ".png"}


def list_classes(train_dir):
    # Ordre alphabétique Python (= ordre d'ImageFolder) -> label entier.
    # ATTENTION : correspondance avec les labels Kaggle à confirmer.
    return sorted(e.name for e in os.scandir(train_dir) if e.is_dir())


def list_images(class_dir):
    images, ignored = [], 0
    for e in os.scandir(class_dir):
        if not e.is_file():
            continue
        if os.path.splitext(e.name)[1].lower() in IMG_EXTENSIONS:
            images.append(e.name)
        else:
            ignored += 1
    # Tri pour que le résultat ne dépende pas de l'ordre du système de fichiers
    images.sort()
    return images, ignored


def n_val_for(n_images, n_val_per_class):
    # 25 images par classe, mais jamais plus de 10 % d'une classe (sécurité pour les très petites classes)
    return max(1, min(n_val_per_class, n_images // 10))


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--root", required=True, help="dossier du dataset (contient train/)")
    parser.add_argument("--n-val", type=int, default=25, help="images de validation par classe")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--splits-dir", default="splits")
    parser.add_argument("--data-dir", default="data")
    args = parser.parse_args()

    logging.basicConfig(stream=sys.stdout, level=logging.INFO, format="%(message)s")

    train_dir = os.path.join(args.root, "train")
    if not os.path.isdir(train_dir):
        logging.error(f"Dossier introuvable : {train_dir}")
        sys.exit(1)

    os.makedirs(args.splits_dir, exist_ok=True)
    os.makedirs(args.data_dir, exist_ok=True)

    classes = list_classes(train_dir)
    logging.info(f"{len(classes)} classes trouvées dans {train_dir}")

    rng = random.Random(args.seed)
    t0 = time.time()
    total_train, total_val, total_ignored = 0, 0, 0
    counts = []

    with open(os.path.join(args.data_dir, "train_index.csv"), "w", newline="") as f_train, \
         open(os.path.join(args.splits_dir, "val_split.csv"), "w", newline="") as f_val:
        w_train, w_val = csv.writer(f_train), csv.writer(f_val)
        w_train.writerow(["path", "label"])
        w_val.writerow(["path", "label"])

        for label, name in enumerate(classes):
            images, ignored = list_images(os.path.join(train_dir, name))
            total_ignored += ignored

            # Tirage stratifié : n_val images de CETTE classe vont en validation
            n_val = n_val_for(len(images), args.n_val)
            shuffled = images[:]
            rng.shuffle(shuffled)
            val_set = set(shuffled[:n_val])

            for img in images:
                row = [f"{name}/{img}", label]
                (w_val if img in val_set else w_train).writerow(row)

            counts.append([label, name, len(images), len(images) - n_val, n_val])
            total_train += len(images) - n_val
            total_val += n_val

            if (label + 1) % 100 == 0:
                logging.info(f"  {label + 1}/{len(classes)} classes ({time.time() - t0:.0f} s)")

    with open(os.path.join(args.splits_dir, "classes.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["label", "name"])
        w.writerows([[i, n] for i, n in enumerate(classes)])

    with open(os.path.join(args.splits_dir, "class_counts.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["label", "name", "n_total", "n_train", "n_val"])
        w.writerows(counts)

    # Résumé pour vérifier que tout est cohérent avec l'énoncé
    sizes = sorted(counts, key=lambda c: c[2])
    logging.info(f"Terminé en {time.time() - t0:.0f} s")
    logging.info(f"Images : {total_train + total_val} (train {total_train}, val {total_val}), "
                 f"fichiers ignorés (extension inconnue) : {total_ignored}")
    logging.info(f"Plus petites classes : {[(c[1], c[2]) for c in sizes[:3]]}")
    logging.info(f"Plus grosses classes : {[(c[1], c[2]) for c in sizes[-3:]]}")


if __name__ == "__main__":
    main()
