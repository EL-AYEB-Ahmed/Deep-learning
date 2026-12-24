"""Mesure de la vitesse de lecture des images (lecture seule, bibliothèque standard uniquement).

But : savoir si copier un sous-ensemble du train vers $TMPDIR (SSD) au début de chaque job est viable.
Pour cela il faut lire ~1000 fichiers/s ou plus depuis /scratch (disque mécanique) ou le NAS.

Chaque test lit des CLASSES DIFFÉRENTES (tirées au hasard) pour que le cache mémoire de Linux
ne fausse pas la mesure : un fichier déjà lu serait servi depuis la RAM.

Tests :
  - ordre "dossier" : ordre renvoyé par le système de fichiers (quasi aléatoire sur ext4, comme tar)
  - ordre "inode"   : fichiers triés par numéro d'inode ≈ position physique sur le disque
  - nombre de threads : plusieurs lectures en parallèle (le disque / le NAS peut réordonner les requêtes)

Usage :
  python3 src/projet_dl/bench_io.py --files-per-test 3000
"""

import argparse
import csv
import os
import random
import time
from concurrent.futures import ThreadPoolExecutor

SCRATCH = "/scratch/datasets/2026-iNaturalist/train"
NAS = "/mounts/datasets/datasets/2026-iNaturalist/train"

# (source, ordre, nb de threads)
TESTS = [
    ("scratch", "dossier", 1),
    ("scratch", "inode", 1),
    ("scratch", "inode", 8),
    ("scratch", "inode", 32),
    ("nas", "dossier", 8),
    ("nas", "dossier", 32),
]

# Taille des sous-ensembles plafonnés à K images/classe (calculée sur class_counts.csv)
POOLS = {"K=1000": 2_170_000, "K=1500": 2_970_000}


def read_class_names(classes_csv):
    with open(classes_csv, newline="") as f:
        return [row["name"] for row in csv.DictReader(f)]


def list_files(root, classes, n_files, order):
    """Liste au moins n_files fichiers pris dans les classes données (dans l'ordre de la liste)."""
    entries = []
    used = []
    for name in classes:
        with os.scandir(os.path.join(root, name)) as it:
            # entry.inode() ne coûte pas d'accès disque supplémentaire (vient de readdir)
            entries.extend((e.inode(), e.path) for e in it if e.is_file())
        used.append(name)
        if len(entries) >= n_files:
            break
    entries = entries[:n_files]
    if order == "inode":
        entries.sort()
    return [p for _, p in entries], used


def read_file(path):
    with open(path, "rb") as f:
        return len(f.read())


def run_test(paths, threads, max_seconds):
    """Lit les fichiers, s'arrête après max_seconds. Renvoie (nb fichiers, octets, secondes)."""
    t0 = time.time()
    n, nbytes = 0, 0
    with ThreadPoolExecutor(max_workers=threads) as pool:
        for size in pool.map(read_file, paths):
            n += 1
            nbytes += size
            if time.time() - t0 > max_seconds:
                break
        # les lectures déjà lancées se terminent avant la sortie du with : on ne les compte pas
        elapsed = time.time() - t0
        pool.shutdown(cancel_futures=True)
    return n, nbytes, elapsed


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--classes", default="splits/classes.csv")
    parser.add_argument("--files-per-test", type=int, default=3000)
    parser.add_argument("--max-seconds", type=float, default=150.0, help="durée max d'un test")
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    roots = {"scratch": SCRATCH, "nas": NAS}
    classes = read_class_names(args.classes)
    random.Random(args.seed).shuffle(classes)  # classes différentes pour chaque test

    print(f"{'source':8} {'ordre':8} {'threads':>7} {'fichiers':>8} {'fichiers/s':>10} {'Mo/s':>6}  "
          + "  ".join(f"copie {k}" for k in POOLS), flush=True)
    for source, order, threads in TESTS:
        root = roots[source]
        if not os.path.isdir(root):
            print(f"{source:8} absent ({root}), test ignoré", flush=True)
            continue
        t_list = time.time()
        paths, used = list_files(root, classes, args.files_per_test, order)
        t_list = time.time() - t_list
        classes = classes[len(used):]  # ne jamais relire les mêmes classes

        n, nbytes, elapsed = run_test(paths, threads, args.max_seconds)
        fps = n / elapsed
        estimates = "  ".join(f"{POOLS[k] / fps / 3600:9.1f} h" for k in POOLS)
        print(f"{source:8} {order:8} {threads:7d} {n:8d} {fps:10.0f} {nbytes / elapsed / 1e6:6.1f}  {estimates}"
              f"   (listage {len(used)} dossiers : {t_list:.1f} s)", flush=True)


if __name__ == "__main__":
    main()
