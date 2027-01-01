# coding: utf-8
"""
Commande de test : prédit les images de test et écrit le CSV de soumission Kaggle.

    python -m projet_dl.main config.yaml test [dossier_images_test] [checkpoint.pt]

Sans arguments, les chemins viennent de la section `test:` de la config, sinon des valeurs par défaut :
  image_dir   <data.root>/test
  checkpoint  <logging.logdir>/<logging.run_name>/best_model.pt
  output      <logging.logdir>/<logging.run_name>/submission.csv

Format Kaggle (vérifié sur sample_submission.csv) :
    id,label
    0000000,1597
id = nom du fichier sans extension, gardé en TEXTE (les zéros de tête comptent).
label = rang de l'espèce dans splits/classes.csv (ordre alphabétique des dossiers du train).
"""

# Standard imports
import csv
import logging
import os
import pathlib
import time

# External imports
import numpy as np
import torch
import torch.utils.data
from PIL import Image

# Local imports
from . import data
from . import models

EXPECTED_TEST_COUNT = 1_371_810  # compté le 2026-12-08 sur test/


def list_test_images(image_dir):
    """
    Liste tous les fichiers du dossier, triés par numéro d'inode (≈ ordre physique sur le disque) :
    sur /scratch (disque mécanique), lire dans cet ordre est ~14x plus rapide (mesure du 2026-12-09).
    Aucun fichier n'est écarté : chaque image de test doit avoir une prédiction.
    """
    with os.scandir(image_dir) as it:
        entries = [(e.inode(), e.name) for e in it if e.is_file()]
    entries.sort()
    return [name for _, name in entries]


class TestDataset(torch.utils.data.Dataset):
    """Renvoie (image, indice, ok). ok=False si l'image est illisible : on ne plante pas sur un fichier corrompu."""

    def __init__(self, image_dir, names, transform, img_size, n_views=1):
        self.image_dir = image_dir
        self.names = np.array([n.encode("utf-8") for n in names])  # bytes : économe en RAM avec plusieurs workers
        self.transform = transform
        self.img_size = img_size
        self.n_views = n_views

    def __len__(self):
        return len(self.names)

    def __getitem__(self, idx):
        path = os.path.join(self.image_dir, self.names[idx].decode("utf-8"))
        try:
            with Image.open(path) as img:
                img = img.convert("RGB")
            return self.transform(img), idx, True
        except Exception:
            shape = (3, self.img_size, self.img_size) if self.n_views == 1 else (self.n_views, 3, self.img_size, self.img_size)
            return torch.zeros(shape), idx, False


def load_model(config, checkpoint, num_classes, device):
    model_cfg = dict(config["model"])
    model_cfg["pretrained"] = False  # les poids viennent du checkpoint, rien à télécharger
    input_size = (3, config["data"]["img_size"], config["data"]["img_size"])
    model = models.build_model(model_cfg, input_size, num_classes)
    state = torch.load(checkpoint, map_location="cpu", weights_only=True)
    if "model" in state and isinstance(state["model"], dict):  # last.pt contient aussi l'optimiseur, etc.
        state = state["model"]
    model.load_state_dict(state)
    return model.to(device).eval()


def write_submission(path, ids, labels):
    """Écrit le CSV trié par id, de façon atomique (.tmp puis renommage)."""
    order = np.argsort(ids)
    tmp = str(path) + ".tmp"
    with open(tmp, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["id", "label"])
        for i in order:
            writer.writerow([ids[i], int(labels[i])])
    os.replace(tmp, path)


def check_submission(ids, labels, num_classes, expected_count):
    errors = []
    if len(set(ids)) != len(ids):
        errors.append(f"{len(ids) - len(set(ids))} id en double (même nom avec deux extensions ?)")
    if labels.min() < 0 or labels.max() >= num_classes:
        errors.append(f"labels hors de [0, {num_classes - 1}]")
    if expected_count is not None and len(ids) != expected_count:
        errors.append(f"{len(ids)} images au lieu de {expected_count}")
    return errors


def test(config, image_dir=None, checkpoint=None):
    t0 = time.time()
    test_cfg = config.get("test", {}) or {}
    run_dir = pathlib.Path(config["logging"]["logdir"]) / config["logging"]["run_name"]
    image_dir = image_dir or test_cfg.get("image_dir") or os.path.join(config["data"]["root"], "test")
    checkpoint = checkpoint or test_cfg.get("checkpoint") or str(run_dir / "best_model.pt")
    output = pathlib.Path(test_cfg.get("output") or run_dir / "submission.csv")
    batch_size = test_cfg.get("batch_size", 512)
    num_workers = test_cfg.get("num_workers", config["data"]["num_workers"])
    tta_flip = test_cfg.get("tta_flip", False)
    # Ajustement des logits par la fréquence des classes (τ réglé sur la validation par calibrate.py)
    tau = test_cfg.get("logit_adjust_tau", 0.0)
    expected_count = test_cfg.get("expected_count", EXPECTED_TEST_COUNT)
    # Pour l'ensemble (combine.py) : garder les K meilleures classes et leurs log-probabilités par image
    save_topk = test_cfg.get("save_topk", 0)
    # Présentation de l'image (voir eval_modes.py) : "centre" (défaut) ou "3crops" (3 carrés le long du grand côté,
    # logits moyennés : +0,5 pt pour EVA-02 et +0,3 pt pour ConvNeXt-S en validation pondérée)
    eval_mode = test_cfg.get("eval_mode", "centre")
    img_size = config["data"]["img_size"]

    if not os.path.isdir(image_dir):
        raise FileNotFoundError(f"Dossier des images de test introuvable : {image_dir}")
    if not os.path.isfile(checkpoint):
        raise FileNotFoundError(f"Checkpoint introuvable : {checkpoint}")

    use_cuda = torch.cuda.is_available()
    device = torch.device("cuda") if use_cuda else torch.device("cpu")
    amp_dtype = None
    if use_cuda:
        amp_dtype = torch.bfloat16 if torch.cuda.is_bf16_supported(including_emulation=False) else torch.float16
        logging.info(f"GPU : {torch.cuda.get_device_name(0)} | précision {amp_dtype}")

    num_classes = data.read_num_classes(config["data"]["classes"])
    logging.info(f"= Modèle : {config['model'].get('name')} <- {checkpoint}")
    model = load_model(config, checkpoint, num_classes, device)
    logging.info(f"  TTA flip : {tta_flip} | logit adjustment τ = {tau} | présentation : {eval_mode}")
    adjust = None
    if tau:
        from .calibrate import read_log_prior
        class_counts = os.path.join(os.path.dirname(config["data"]["classes"]), "class_counts.csv")
        adjust = torch.tensor(tau * read_log_prior(class_counts, num_classes), dtype=torch.float32, device=device)

    logging.info(f"= Listage de {image_dir}")
    names = list_test_images(image_dir)
    logging.info(f"  {len(names)} fichiers ({time.time() - t0:.0f} s)")
    # Découpage en parts (PREDICT_PART=k/n, k de 1 à n) : pour tenir dans les jobs de 2 h de gpu_tp.
    # Chaque part prend une tranche contiguë de la liste (même liste à chaque job : dossier inchangé) et écrit
    # <output>.part<k>of<n>.npz ; merge_parts.py rassemble les n parts et vérifie que le test est complet.
    part = os.environ.get("PREDICT_PART")
    if part:
        k, n_parts = (int(v) for v in part.split("/"))
        if not 1 <= k <= n_parts:
            raise ValueError(f"PREDICT_PART={part} : k doit être entre 1 et n")
        n_total = len(names)
        names = names[n_total * (k - 1) // n_parts: n_total * k // n_parts]
        logging.info(f"  Part {k}/{n_parts} : {len(names)} images sur {n_total}")

    if eval_mode == "centre":
        _, eval_tf = data.build_transforms(img_size, *data.norm_stats(config["data"]))
        n_crops = 1
    else:
        from .eval_modes import Views
        eval_tf = Views(eval_mode, img_size, *data.norm_stats(config["data"]))
        n_crops = 3 if eval_mode == "3crops" else 1
    dataset = TestDataset(image_dir, names, eval_tf, img_size, n_views=n_crops if eval_mode != "centre" else 1)
    loader = torch.utils.data.DataLoader(
        dataset, batch_size=batch_size, shuffle=False,  # garder l'ordre des inodes
        num_workers=num_workers, pin_memory=use_cuda, prefetch_factor=4 if num_workers > 0 else None,
    )

    preds = np.full(len(names), -1, dtype=np.int64)
    if save_topk:
        topk_idx = np.zeros((len(names), save_topk), dtype=np.int16)
        topk_logp = np.zeros((len(names), save_topk), dtype=np.float16)
    n_views = 2 if tta_flip else 1
    bad = []
    n_done, t_pred = 0, time.time()
    with torch.no_grad(), torch.autocast("cuda", dtype=amp_dtype, enabled=amp_dtype is not None):
        for i, (x, idx, ok) in enumerate(loader):
            x = x.to(device, non_blocking=True)
            if x.dim() == 5:  # plusieurs vues par image (3crops) : moyenne des logits des vues
                b, v = x.shape[:2]
                x = x.flatten(0, 1)
                fwd = lambda t: model(t).float().view(b, v, -1).mean(1)
            else:
                fwd = lambda t: model(t).float()
            logits = fwd(x)
            if tta_flip:
                logits = logits + fwd(torch.flip(x, dims=[3]))
            if adjust is not None:
                logits = logits - adjust
            preds[idx.numpy()] = logits.argmax(dim=1).cpu().numpy()
            if save_topk:
                # Même calcul que ensemble.py sur la validation : moyenne des vues puis log-softmax
                logp = torch.log_softmax(logits / n_views, dim=1)
                values, indices = logp.topk(save_topk, dim=1)
                topk_idx[idx.numpy()] = indices.cpu().numpy().astype(np.int16)
                topk_logp[idx.numpy()] = values.cpu().numpy().astype(np.float16)
            bad.extend(idx[~ok].tolist())
            n_done += len(idx)
            if i % 100 == 0:
                rate = n_done / (time.time() - t_pred)
                logging.info(f"  {n_done}/{len(names)} images | {rate:.0f} img/s | "
                             f"reste ~{(len(names) - n_done) / rate / 60:.0f} min")

    if bad:
        # Image illisible : on prédit la classe la plus fréquente du train plutôt que de planter
        logging.warning(f"{len(bad)} images illisibles, ex. {[names[j] for j in bad[:5]]} : classe la plus fréquente")
        train_counts = np.bincount(data.read_index(config["data"]["train_index"])[1], minlength=num_classes)
        preds[bad] = int(train_counts.argmax())

    ids = [os.path.splitext(n)[0] for n in names]
    if part:
        # Une part seule n'est pas une soumission : on garde tout (prédictions et top-K), merge_parts.py fera le reste
        bad_mask = np.zeros(len(names), dtype=bool)
        bad_mask[bad] = True
        part_path = pathlib.Path(f"{output.with_suffix('')}.part{k}of{n_parts}.npz")
        arrays = dict(ids=np.array(ids), preds=preds, bad=bad_mask)
        if save_topk:
            arrays.update(idx=topk_idx, logp=topk_logp)
        np.savez(str(part_path) + ".tmp.npz", **arrays)
        os.replace(str(part_path) + ".tmp.npz", part_path)
        logging.info(f"= Part {k}/{n_parts} écrite : {part_path} ({len(ids)} images) en "
                     f"{(time.time() - t0) / 60:.0f} min")
        return
    errors = check_submission(ids, preds, num_classes, expected_count)
    if errors:
        raise RuntimeError("Soumission NON écrite : " + " ; ".join(errors))

    write_submission(output, ids, preds)
    if save_topk:
        bad_mask = np.zeros(len(names), dtype=bool)
        bad_mask[bad] = True
        order = np.argsort(ids)
        topk_path = output.with_suffix(".topk.npz")
        np.savez(str(topk_path) + ".tmp.npz", ids=np.array(ids)[order], idx=topk_idx[order],
                 logp=topk_logp[order], bad=bad_mask[order])
        os.replace(str(topk_path) + ".tmp.npz", topk_path)
        logging.info(f"  Top-{save_topk} des log-probabilités pour l'ensemble : {topk_path}")
    logging.info(f"= Soumission écrite : {output} ({len(ids)} lignes, {len(set(preds.tolist()))} classes "
                 f"différentes prédites) en {(time.time() - t0) / 60:.0f} min")
