# coding: utf-8
"""
Rassemble les parts d'une prédiction du test découpée (PREDICT_PART=k/n, voir predict.py) en une soumission complète.

    python -m projet_dl.merge_parts config.yaml n

Lit <test.output sans extension>.part1ofn.npz ... .partnofn.npz et écrit, comme une prédiction en un seul job :
  - <test.output>            le CSV Kaggle (id,label), trié par id ;
  - <test.output>.topk.npz   les top-K log-probabilités pour combine.py (si la prédiction les a gardées).
Vérifie que les ids sont tous différents et au nombre attendu (1 371 810) : une part manquante ou en double
fait échouer la fusion au lieu de produire une soumission incomplète.
Calcul léger (numpy seulement) : peut tourner sur la frontale.
"""

# Standard imports
import logging
import os
import pathlib
import sys

# External imports
import numpy as np
import yaml

# Local imports
from . import data
from .predict import EXPECTED_TEST_COUNT, check_submission, write_submission


def main():
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s", datefmt="%H:%M:%S")
    if len(sys.argv) != 3:
        sys.exit("Usage : python -m projet_dl.merge_parts config.yaml n_parts")
    config = yaml.safe_load(open(sys.argv[1], "r"))
    n_parts = int(sys.argv[2])
    test_cfg = config.get("test", {}) or {}
    run_dir = pathlib.Path(config["logging"]["logdir"]) / config["logging"]["run_name"]
    output = pathlib.Path(test_cfg.get("output") or run_dir / "submission.csv")
    expected_count = test_cfg.get("expected_count", EXPECTED_TEST_COUNT)
    num_classes = data.read_num_classes(config["data"]["classes"])

    parts = [pathlib.Path(f"{output.with_suffix('')}.part{k}of{n_parts}.npz") for k in range(1, n_parts + 1)]
    missing = [str(p) for p in parts if not p.exists()]
    if missing:
        raise FileNotFoundError(f"Parts manquantes : {missing}")
    loaded = [np.load(p) for p in parts]
    for p, z in zip(parts, loaded):
        logging.info(f"  {p.name} : {len(z['ids'])} images, {int(z['bad'].sum())} illisibles")

    ids = np.concatenate([z["ids"] for z in loaded])
    preds = np.concatenate([z["preds"] for z in loaded])
    bad = np.concatenate([z["bad"] for z in loaded])
    errors = check_submission(list(ids), preds, num_classes, expected_count)
    if errors:
        raise RuntimeError("Soumission NON écrite : " + " ; ".join(errors))

    write_submission(output, list(ids), preds)
    if all("idx" in z for z in loaded):
        order = np.argsort(ids)
        idx = np.concatenate([z["idx"] for z in loaded])
        logp = np.concatenate([z["logp"] for z in loaded])
        topk_path = output.with_suffix(".topk.npz")
        np.savez(str(topk_path) + ".tmp.npz", ids=ids[order], idx=idx[order], logp=logp[order], bad=bad[order])
        os.replace(str(topk_path) + ".tmp.npz", topk_path)
        logging.info(f"  Top-K pour l'ensemble : {topk_path}")
    logging.info(f"= Soumission écrite : {output} ({len(ids)} lignes, {len(set(preds.tolist()))} classes différentes)")


if __name__ == "__main__":
    main()
