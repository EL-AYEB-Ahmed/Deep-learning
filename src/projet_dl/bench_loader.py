"""Test B : vitesse du chargement des images par le CPU, une fois les images sur le SSD ($TMPDIR).

1. Copie ~20 000 images d'entraînement tirées au hasard (toutes classes) de /scratch vers $TMPDIR,
   triées par numéro d'inode (≈ ordre physique sur le disque) -> vitesse de copie réelle.
2. Fait tourner le DataLoader du projet (décodage JPEG/PNG + RandomResizedCrop + flip + normalisation)
   SANS modèle, pour plusieurs nombres de workers -> plafond de vitesse imposé par le CPU.

Rien n'est écrit en dehors de $TMPDIR (effacé à la fin du job).
Usage : python -m projet_dl.bench_loader
"""

import argparse
import os
import random
import shutil
import time

import numpy as np
import torch

from projet_dl.data import IndexDataset, build_transforms, read_index


def stage(src_root, dst_root, rel_paths):
    """Copie les fichiers triés par inode. Renvoie fichiers/s."""
    # Numéros d'inode via os.scandir (lu dans le dossier, pas de seek par fichier comme os.stat)
    t0 = time.time()
    inode_of = {}
    for d in sorted({os.path.dirname(p) for p in rel_paths}):
        with os.scandir(os.path.join(src_root, d)) as it:
            for e in it:
                inode_of[d + "/" + e.name] = e.inode()
    inodes = [inode_of[p] for p in rel_paths]
    t_stat = time.time() - t0
    order = np.argsort(inodes)
    t0 = time.time()
    for i in order:
        p = rel_paths[i]
        dst = os.path.join(dst_root, p)
        os.makedirs(os.path.dirname(dst), exist_ok=True)
        shutil.copyfile(os.path.join(src_root, p), dst)
    t_copy = time.time() - t0
    print(f"listage des inodes ({len(inode_of)} entrées) : {t_stat:.1f} s", flush=True)
    return len(rel_paths) / t_copy


def bench_loader(dataset, workers, batch, n_batches):
    loader = torch.utils.data.DataLoader(
        dataset, batch_size=batch, shuffle=True, num_workers=workers,
        persistent_workers=False, prefetch_factor=4, drop_last=True,
    )
    it = iter(loader)
    for _ in range(3):  # démarrage des workers
        next(it)
    t0 = time.time()
    n = 0
    for _ in range(n_batches):
        x, _ = next(it)
        n += x.shape[0]
    return n / (time.time() - t0)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", default="/scratch/datasets/2026-iNaturalist/train")
    parser.add_argument("--index", default="data/train_index.csv")
    parser.add_argument("--n-files", type=int, default=20000)
    parser.add_argument("--batch", type=int, default=128)
    parser.add_argument("--n-batches", type=int, default=100)
    parser.add_argument("--seed", type=int, default=1)
    args = parser.parse_args()

    tmp = os.environ["TMPDIR"]
    dst_root = os.path.join(tmp, "bench_train")

    paths, labels = read_index(args.index)
    idx = np.array(random.Random(args.seed).sample(range(len(labels)), args.n_files))
    rel = [p.decode("utf-8") for p in paths[idx]]

    fps = stage(args.root, dst_root, rel)
    print(f"COPIE /scratch -> SSD (tri par inode) : {fps:.0f} fichiers/s "
          f"-> 3 M d'images en {3e6 / fps / 3600:.1f} h", flush=True)

    train_tf, _ = build_transforms(224)
    dataset = IndexDataset(dst_root, paths[idx], labels[idx], train_tf)
    for workers in (4, 6, 8):
        ips = bench_loader(dataset, workers, args.batch, args.n_batches)
        print(f"DATALOADER depuis le SSD, {workers} workers : {ips:.0f} img/s", flush=True)

    shutil.rmtree(dst_root)


if __name__ == "__main__":
    main()
