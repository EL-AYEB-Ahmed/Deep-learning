# coding: utf-8
"""
Soumission d'ENSEMBLE : combine les prédictions de test de plusieurs modèles, déjà calculées une par une.

    python -m projet_dl.combine configs/ensemble_xxx.yaml

Chaque modèle est d'abord prédit séparément avec `test.save_topk: 20` dans sa config (predict.py) :
on garde pour chaque image ses 20 meilleures classes et leurs log-probabilités (~110 Mo par modèle,
au lieu de 6 Go pour les 2185 classes). On peut ainsi ajouter un modèle à l'ensemble sans tout reprédire.

Score d'une classe c = Σ_m poids_m · log p_m(c)   (même règle que ensemble.py sur la validation,
où les poids ont été choisis). Si c n'est pas dans le top-20 du modèle m, on prend la 20e
log-probabilité de m : c'est une borne haute (la vraie valeur est plus petite), et le cas est rare
(la bonne classe est dans le top-5 de convnext_s pour 96,5 % des images de validation).

Config :
    modeles:
      - topk: runs/eva02_base/submission_tta.topk.npz
        poids: 0.6
      - topk: runs/convnext_s_in22k/submission_tta.topk.npz
        poids: 0.4
    output: runs/ensemble/submission_ensemble.csv
"""

# Standard imports
import logging
import pathlib
import sys

# External imports
import numpy as np
import yaml

# Local imports
from .predict import EXPECTED_TEST_COUNT, check_submission, write_submission

NUM_CLASSES = 2185
CHUNK = 50_000  # images traitées à la fois (limite la mémoire)


def combine_scores(idx_list, logp_list, weights):
    """
    idx_list[m] : (N, K) classes du top-K du modèle m ; logp_list[m] : (N, K) log-probabilités.
    Retourne la classe prédite (N,) par l'ensemble pondéré.
    """
    candidates = np.concatenate(idx_list, axis=1)  # (N, M·K) : union (avec doublons) des tops
    score = np.zeros(candidates.shape, dtype=np.float32)
    for idx, logp, w in zip(idx_list, logp_list, weights):
        logp = logp.astype(np.float32)
        match = candidates[:, :, None] == idx[:, None, :]  # (N, M·K, K)
        found = match.any(axis=2)
        value = np.where(found, (match * logp[:, None, :]).sum(axis=2), logp[:, -1:])  # absent -> K-ième valeur
        score += w * value
    best = score.argmax(axis=1)
    return candidates[np.arange(len(candidates)), best]


def main(config_path):
    cfg = yaml.safe_load(open(config_path))
    weights = np.array([m["poids"] for m in cfg["modeles"]], dtype=np.float32)
    if abs(weights.sum() - 1) > 1e-3:
        logging.warning(f"Les poids ne somment pas à 1 ({weights.sum():.3f}) : sans effet sur l'argmax, mais à vérifier")

    loaded = []
    for m in cfg["modeles"]:
        z = np.load(m["topk"])
        loaded.append(z)
        logging.info(f"  {m['topk']} : {len(z['ids'])} images, top-{z['idx'].shape[1]}, poids {m['poids']}")
    ids = loaded[0]["ids"]
    for z, m in zip(loaded[1:], cfg["modeles"][1:]):
        if not np.array_equal(z["ids"], ids):
            raise RuntimeError(f"{m['topk']} : pas les mêmes images de test que {cfg['modeles'][0]['topk']}")

    preds = np.empty(len(ids), dtype=np.int64)
    for start in range(0, len(ids), CHUNK):
        sl = slice(start, start + CHUNK)
        preds[sl] = combine_scores([z["idx"][sl].astype(np.int64) for z in loaded],
                                   [z["logp"][sl] for z in loaded], weights)

    # Image illisible pour un modèle : predict.py lui a donné la classe la plus fréquente ; on garde ce choix
    bad = np.zeros(len(ids), dtype=bool)
    for z in loaded:
        bad |= z["bad"]
    if bad.any():
        preds[bad] = loaded[0]["idx"][bad, 0]
        logging.warning(f"{bad.sum()} images illisibles")

    ids = [str(i) for i in ids]
    errors = check_submission(ids, preds, NUM_CLASSES, cfg.get("expected_count", EXPECTED_TEST_COUNT))
    if errors:
        raise RuntimeError("Soumission NON écrite : " + " ; ".join(errors))
    out = pathlib.Path(cfg["output"])
    out.parent.mkdir(parents=True, exist_ok=True)
    write_submission(out, ids, preds)

    for z, m in zip(loaded, cfg["modeles"]):
        agree = (z["idx"][:, 0] == preds).mean()
        logging.info(f"  accord avec {pathlib.Path(m['topk']).parent.name} : {agree:.1%}")
    logging.info(f"= Soumission d'ensemble écrite : {out} ({len(ids)} lignes)")


if __name__ == "__main__":
    logging.basicConfig(stream=sys.stdout, level=logging.INFO, format="%(asctime)s %(message)s", datefmt="%H:%M:%S")
    if len(sys.argv) != 2:
        sys.exit(f"Usage : {sys.argv[0]} config_ensemble.yaml")
    main(sys.argv[1])
