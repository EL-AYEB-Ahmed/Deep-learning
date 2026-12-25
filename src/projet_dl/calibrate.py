# coding: utf-8
"""
Réglage, SANS réentraîner, de deux options d'inférence sur la validation (25 images/classe) :

1. Ajustement des logits par la fréquence des classes (« logit adjustment ») :
       score_c = logit_c - τ · log(p_c)        p_c = part de la classe c dans le train
   Le modèle a appris sur un train déséquilibré (900 à 10 000 images/classe) : il prédit trop
   souvent les grosses classes. Retirer τ·log(p_c) favorise les classes rares. τ = 0 : pas d'ajustement.
   La macro-F1 compte toutes les classes autant : on choisit le τ qui la maximise.
2. TTA flip : moyenne des logits de l'image et de son miroir horizontal.

Usage : python -m projet_dl.calibrate config.yaml [checkpoint.pt]
Écrit <run>/calibration.json (meilleur τ, avec/sans TTA) que la commande test peut utiliser.

⚠️ τ est choisi sur la validation : la macro-F1 obtenue est un peu optimiste (un seul paramètre réglé,
54 625 images : biais faible). Le vrai juge reste le score Kaggle, car la répartition des classes
du test est inconnue (s'il est déséquilibré comme le train, le meilleur τ peut être plus petit).
"""

# Standard imports
import csv
import json
import logging
import os
import pathlib
import sys
import time

# External imports
import numpy as np
import torch
import yaml
from sklearn.metrics import f1_score

# Local imports
from . import data
from . import predict
from . import stage_data

TAUS = [round(0.1 * i, 1) for i in range(0, 21)]  # 0.0 -> 2.0


def read_log_prior(class_counts_csv, num_classes):
    """log(p_c) à partir des effectifs du train (splits/class_counts.csv, colonne n_train)."""
    counts = np.zeros(num_classes)
    with open(class_counts_csv, newline="") as f:
        for row in csv.DictReader(f):
            counts[int(row["label"])] = int(row["n_train"])
    return np.log(counts / counts.sum())


def val_logits(model, config, device, amp_dtype):
    """Logits de la validation (normaux et flip), images lues dans l'ordre des inodes."""
    data_cfg = config["data"]
    image_dir = os.path.join(data_cfg["root"], "train")
    paths, labels = data.read_index(data_cfg["val_split"])
    rel = [p.decode("utf-8") for p in paths]
    inode_of = stage_data.list_inodes(image_dir, sorted({p.split("/", 1)[0] for p in rel}))
    order = np.argsort([inode_of[p] for p in rel])
    paths, labels = paths[order], labels[order]

    _, eval_tf = data.build_transforms(data_cfg["img_size"], *data.norm_stats(data_cfg))
    dataset = data.IndexDataset(image_dir, paths, labels, eval_tf)
    loader = torch.utils.data.DataLoader(dataset, batch_size=256, shuffle=False,
                                         num_workers=data_cfg["num_workers"], pin_memory=True)
    out, out_flip = [], []
    t0 = time.time()
    with torch.no_grad(), torch.autocast("cuda", dtype=amp_dtype):
        for i, (x, _) in enumerate(loader):
            x = x.to(device, non_blocking=True)
            out.append(model(x).float().cpu())
            out_flip.append(model(torch.flip(x, dims=[3])).float().cpu())
            if i % 50 == 0:
                logging.info(f"  val {min((i + 1) * 256, len(labels))}/{len(labels)} ({time.time() - t0:.0f} s)")
    return torch.cat(out).numpy(), torch.cat(out_flip).numpy(), labels


def scores(logits, labels, log_prior, num_classes):
    rows = []
    for tau in TAUS:
        pred = (logits - tau * log_prior).argmax(axis=1)
        rows.append((tau, f1_score(labels, pred, average="macro", labels=range(num_classes), zero_division=0),
                     float((pred == labels).mean())))
    return rows


def main(config, checkpoint=None):
    run_dir = pathlib.Path(config["logging"]["logdir"]) / config["logging"]["run_name"]
    checkpoint = checkpoint or str(run_dir / "best_model.pt")
    device = torch.device("cuda")
    amp_dtype = torch.bfloat16 if torch.cuda.is_bf16_supported(including_emulation=False) else torch.float16
    num_classes = data.read_num_classes(config["data"]["classes"])
    class_counts = os.path.join(os.path.dirname(config["data"]["classes"]), "class_counts.csv")
    log_prior = read_log_prior(class_counts, num_classes)

    logging.info(f"= {torch.cuda.get_device_name()} | {checkpoint}")
    model = predict.load_model(config, checkpoint, num_classes, device)
    logits, logits_flip, labels = val_logits(model, config, device, amp_dtype)

    results = {}
    for name, lg in (("sans TTA", logits), ("TTA flip", logits + logits_flip)):
        rows = scores(lg, labels, log_prior, num_classes)
        logging.info(f"--- {name}")
        for tau, f1, acc in rows:
            logging.info(f"  τ={tau:.1f}  macro-F1 {f1:.4f}  accuracy {acc:.4f}")
        best = max(rows, key=lambda r: r[1])
        results[name] = {"tau": best[0], "macro_f1": round(best[1], 4), "macro_f1_tau0": round(rows[0][1], 4)}
        logging.info(f"  => meilleur τ = {best[0]:.1f} : macro-F1 {best[1]:.4f} (τ=0 : {rows[0][1]:.4f})")

    results["checkpoint"] = checkpoint
    with open(run_dir / "calibration.json", "w") as f:
        json.dump(results, f, indent=2, ensure_ascii=False)
    logging.info(f"= Écrit {run_dir / 'calibration.json'} : {results}")


if __name__ == "__main__":
    logging.basicConfig(stream=sys.stdout, level=logging.INFO, format="%(asctime)s %(message)s", datefmt="%H:%M:%S")
    if len(sys.argv) not in (2, 3):
        sys.exit(f"Usage : {sys.argv[0]} config.yaml [checkpoint.pt]")
    main(yaml.safe_load(open(sys.argv[1])), *sys.argv[2:])
