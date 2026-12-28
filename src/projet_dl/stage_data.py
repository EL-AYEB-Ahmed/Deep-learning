# coding: utf-8
"""
Copie d'une partie du train de /scratch (disque mécanique) vers le SSD local ($TMPDIR) au début d'un job.

Pourquoi : lire les images au hasard sur /scratch plafonne à ~75 img/s (le GPU attend 90 % du temps).
Mesures (2026-12-09 et 2026-12-24) :
  - lecture triée par numéro d'inode (≈ ordre physique sur le disque) : ~2350 fichiers/s
  - lecture de fichiers éparpillés, même triés : ~105 fichiers/s
  - DataLoader depuis le SSD, 8 workers : ~1900 img/s
On copie donc beaucoup de fichiers proches sur le disque, dans l'ordre des inodes.

Ce qui est copié (option A, décision du 2026-12-24) :
  - train : une FRACTION de chaque classe (ex. 0.5), tirée au hasard -> la répartition des classes
    est conservée (la baseline reste une vraie baseline). Le tirage change à chaque job
    (seed + n° de job Slurm) : au fil des jobs, toutes les images servent.
  - val : les 54 625 images de validation, en entier (sinon chaque évaluation relit /scratch au hasard).
  - vérification : aucune image de validation dans le train copié.

Résultat : $TMPDIR/inat/train/<classe>/<fichier> et $TMPDIR/inat/train_index.csv.
$TMPDIR est effacé à la fin du job : rien à nettoyer.

Test seul (petit nombre de classes) :
    python -m projet_dl.stage_data configs/baseline.yaml --fraction 0.5 --max-classes 50
"""

# Standard imports
import argparse
import csv
import logging
import os
import random
import shutil
import sys
import time

# External imports
import numpy as np
import yaml

# Local imports
from . import data


def list_inodes(src_train, class_dirs):
    """Numéros d'inode via os.scandir : lus dans les dossiers, sans un accès disque par fichier."""
    inode_of = {}
    for d in class_dirs:
        with os.scandir(os.path.join(src_train, d)) as it:
            for e in it:
                inode_of[d + "/" + e.name] = e.inode()
    return inode_of


def select_train(paths, labels, fraction, seed):
    """Tire au hasard `fraction` des images de chaque classe (au moins 1 image par classe)."""
    rng = random.Random(seed)
    by_class = {}
    for i, lab in enumerate(labels):
        by_class.setdefault(int(lab), []).append(i)
    keep = []
    for lab in sorted(by_class):
        idx = by_class[lab]
        keep.extend(rng.sample(idx, max(1, round(fraction * len(idx)))))
    keep.sort()
    return keep


def copy_sorted(src_train, dst_train, rel_paths, inode_of, log_every=100_000, threads=1):
    """
    Copie dans l'ordre des inodes. threads=1 pour le disque mécanique local (/scratch : la tête de lecture avance
    dans l'ordre, ~2350 fichiers/s ; plusieurs threads la font sauter et ralentissent). Pour le NAS (stockage réseau),
    chaque fichier coûte un aller-retour réseau : ~150 fichiers/s avec un thread, ~1180 avec 8 (bench_io) -> threads > 1.
    """
    from concurrent.futures import ThreadPoolExecutor

    order = sorted(range(len(rel_paths)), key=lambda i: inode_of[rel_paths[i]])
    for d in sorted({os.path.dirname(p) for p in rel_paths}):
        os.makedirs(os.path.join(dst_train, d), exist_ok=True)
    t0 = time.time()
    nbytes = 0

    def copy_one(i):
        p = rel_paths[i]
        src = os.path.join(src_train, p)
        shutil.copyfile(src, os.path.join(dst_train, p))
        return os.path.getsize(src)

    with ThreadPoolExecutor(max_workers=threads) as pool:
        # map garde l'ordre de soumission ; par paquets pour ne pas créer 3 millions de tâches d'un coup
        chunk = 20_000
        n = 0
        for start in range(0, len(order), chunk):
            for size in pool.map(copy_one, order[start:start + chunk]):
                nbytes += size
                n += 1
                if n % log_every == 0 or n == len(order):
                    rate = n / (time.time() - t0)
                    logging.info(f"  copie {n}/{len(order)} | {rate:.0f} fichiers/s | {nbytes / 1e9:.1f} Go | "
                                 f"reste ~{(len(order) - n) / rate / 60:.0f} min")
    return len(order) / (time.time() - t0)


def stage(data_config, fraction, seed, max_classes=None):
    """
    Copie le sous-ensemble et renvoie une NOUVELLE config data pointant vers le SSD
    (root et train_index changent ; val_split reste le même fichier, ses chemins sont relatifs à train/).
    """
    t0 = time.time()
    tmp = os.environ.get("TMPDIR")
    if not tmp:
        raise RuntimeError("TMPDIR non défini : la copie sur SSD ne marche que dans un job Slurm.")
    dst_root = os.path.join(tmp, "inat")
    dst_train = os.path.join(dst_root, "train")
    dst_index = os.path.join(dst_root, "train_index.csv")
    src_train = os.path.join(data_config["root"], "train")
    if not os.path.isdir(src_train):
        raise FileNotFoundError(f"Dossier d'images introuvable : {src_train}")

    new_config = dict(data_config, root=dst_root, train_index=dst_index)
    if os.path.exists(os.path.join(dst_root, "DONE")):  # déjà copié dans ce job (relance interactive)
        logging.info(f"= Données déjà sur le SSD : {dst_root}")
        return new_config

    logging.info(f"= Copie vers le SSD : fraction {fraction} du train + toute la validation, tirage seed {seed}")
    train_paths, train_labels = data.read_index(data_config["train_index"])
    val_paths, _ = data.read_index(data_config["val_split"])
    if max_classes is not None:  # petits tests uniquement
        train_mask = train_labels < max_classes
        train_paths, train_labels = train_paths[train_mask], train_labels[train_mask]
        classes_kept = {p.split(b"/", 1)[0] for p in train_paths}
        val_paths = np.array([p for p in val_paths if p.split(b"/", 1)[0] in classes_kept])

    keep = select_train(train_paths, train_labels, fraction, seed)
    sel_train = [train_paths[i].decode("utf-8") for i in keep]
    sel_val = [p.decode("utf-8") for p in val_paths]

    # Anti-leakage : aucune image de validation ne doit se retrouver dans le train
    overlap = set(sel_train) & set(sel_val)
    if overlap:
        raise RuntimeError(f"{len(overlap)} images de validation dans le train copié, ex. {sorted(overlap)[:3]}")

    # Place disponible (31 Ko/image en moyenne, mesuré) avec une marge de 10 Go
    need = (len(sel_train) + len(sel_val)) * 31e3
    free = shutil.disk_usage(tmp).free
    logging.info(f"  {len(sel_train)} images train + {len(sel_val)} val ≈ {need / 1e9:.0f} Go "
                 f"(libre sur le SSD : {free / 1e9:.0f} Go)")
    if need + 10e9 > free:
        raise RuntimeError("Pas assez de place sur le SSD : baisser data.stage_fraction")

    class_dirs = sorted({p.split("/", 1)[0] for p in sel_train + sel_val})
    t_list = time.time()
    inode_of = list_inodes(src_train, class_dirs)
    logging.info(f"  inodes de {len(inode_of)} fichiers listés en {time.time() - t_list:.0f} s")

    # Train et val copiés ensemble, dans l'ordre des inodes (un seul passage sur le disque)
    # Disque local (/scratch) : 1 thread ; stockage réseau (NAS) : 16 threads (voir copy_sorted)
    threads = 1 if os.path.realpath(src_train).startswith("/scratch") else 16
    logging.info(f"  copie avec {threads} thread(s)")
    rate = copy_sorted(src_train, dst_train, sel_train + sel_val, inode_of, threads=threads)

    with open(dst_index, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["path", "label"])
        for i in keep:
            writer.writerow([train_paths[i].decode("utf-8"), int(train_labels[i])])
    open(os.path.join(dst_root, "DONE"), "w").close()
    logging.info(f"= Copie terminée en {(time.time() - t0) / 60:.0f} min ({rate:.0f} fichiers/s) -> {dst_root}")
    return new_config


def staging_seed(seed):
    """Tirage différent à chaque job (n° de job Slurm), reproductible à job égal."""
    return seed * 1_000_003 + int(os.environ.get("SLURM_JOB_ID", 0))


if __name__ == "__main__":
    logging.basicConfig(stream=sys.stdout, level=logging.INFO, format="%(asctime)s %(message)s",
                        datefmt="%H:%M:%S")
    parser = argparse.ArgumentParser(description="Copie test d'un sous-ensemble du train vers $TMPDIR")
    parser.add_argument("config")
    parser.add_argument("--fraction", type=float, default=0.5)
    parser.add_argument("--max-classes", type=int, default=None, help="limiter aux N premières classes (test)")
    args = parser.parse_args()
    cfg = yaml.safe_load(open(args.config))
    stage(cfg["data"], args.fraction, staging_seed(cfg.get("seed", 42)), args.max_classes)
