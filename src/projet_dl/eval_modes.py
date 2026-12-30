# coding: utf-8
"""
Option A : comment présenter l'image au modèle au moment du test ? (sans réentraîner)

    python -m projet_dl.eval_modes config.yaml [checkpoint.pt]

Toutes les images font 240 px de grand côté (en général 240 x 180). L'évaluation actuelle (« centre ») agrandit le
petit côté à 224 puis coupe un carré central : 25 % de l'image est perdue (12,5 % de chaque côté).
Variantes testées, chacune avec et sans miroir (TTA) :
  centre    : Resize(224) + CenterCrop(224)            (actuel)
  entier    : toute l'image écrasée en 224 x 224        (rien n'est coupé ; déformation vue à l'entraînement,
                                                         RandomResizedCrop tire des rapports largeur/hauteur 3/4–4/3)
  3crops    : Resize(224) + 3 carrés le long du grand côté (gauche/centre/droite), logits moyennés
  entier+centre : moyenne des deux premières
  natif     : image entière, format d'origine conservé, grand côté 238 px (côtés multiples de 14 : 240x180 -> 238x182)
  natif224  : idem mais petit côté 224 px (240x180 -> 294x224), même échelle des objets que « centre »
              (les modes natif* demandent un modèle qui accepte une entrée non carrée : EVA-02 avec
              dynamic_img_size=True, ajouté automatiquement ; un ConvNeXt l'accepte toujours)
Variantes à calculer : variable d'environnement EVAL_MODES (défaut « centre,entier,3crops »).
Pour chaque variante : macro-F1 de validation (équilibrée) et pondérée façon test (voir ensemble.py).
Sauvegarde <run>/val_logits_<variante>.npy (somme des vues, float16, ordre des inodes comme val_logits.npy)
pour pouvoir régler un ensemble avec la meilleure variante, <run>/val_labels.npy et <run>/val_paths.txt
(label et chemin de chaque ligne, dans le même ordre).
La validation est toujours lue sur /scratch quand il existe, même si data.root vise le NAS : l'ordre des lignes
doit être le même pour tous les modèles de l'ensemble (les inodes du NAS sont dans un autre ordre).
"""

# Standard imports
import logging
import os
import pathlib
import sys
import time

# External imports
import numpy as np
import torch
import torch.utils.data
import yaml
from sklearn.metrics import f1_score
from torchvision import transforms

# Local imports
from . import data
from . import ensemble
from . import predict
from . import stage_data

# Copie locale des nœuds sh et tx00–03 : son ordre d'inodes sert de référence à toutes les val_logits*.npy
SCRATCH_ROOT = "/scratch/datasets/2026-iNaturalist"


class Views:
    """Transforme une image PIL en un tenseur (V, 3, S, S) : les V vues d'une variante."""

    def __init__(self, mode, size, mean, std):
        self.mode, self.size = mode, size
        self.norm = transforms.Compose([transforms.ToTensor(), transforms.Normalize(mean, std)])

    def __call__(self, img):
        s = self.size
        if self.mode == "centre":
            return self.norm(transforms.CenterCrop(s)(transforms.Resize(s)(img)))[None]
        if self.mode == "entier":
            return self.norm(transforms.Resize((s, s))(img))[None]
        if self.mode == "3crops":
            img = transforms.Resize(s)(img)
            w, h = img.size
            if w >= h:  # paysage : gauche / centre / droite
                boxes = [(x, 0, x + s, s) for x in (0, (w - s) // 2, w - s)]
            else:       # portrait : haut / centre / bas
                boxes = [(0, y, s, y + s) for y in (0, (h - s) // 2, h - s)]
            return torch.stack([self.norm(img.crop(b)) for b in boxes])
        if self.mode in ("natif", "natif224"):
            w, h = img.size
            if self.mode == "natif":  # grand côté 238 = 17 x 14
                scale = 238 / max(w, h)
            else:                     # petit côté 224 = 16 x 14
                scale = 224 / min(w, h)
            nw, nh = (max(14, round(w * scale / 14) * 14), max(14, round(h * scale / 14) * 14))
            return self.norm(img.resize((nw, nh), resample=3))[None]  # 3 = BICUBIC, comme torchvision
        raise ValueError(self.mode)


def logits_variable_size(model, dataset, num_workers, device, amp_dtype, mode, batch=128):
    """Pour les modes natif* : les images n'ont pas toutes la même forme (paysage / portrait / autres rapports).
    On les lit une par une et on forme des batchs par forme identique ; l'ordre d'origine est restauré à la fin."""
    loader = torch.utils.data.DataLoader(dataset, batch_size=None, shuffle=False, num_workers=num_workers,
                                         pin_memory=True)
    n = len(dataset)
    plain, flip = [None] * n, [None] * n
    groups = {}  # forme -> (indices, tenseurs)
    t0 = time.time()

    def run(idx, xs):
        x = torch.cat(xs).to(device, non_blocking=True)
        lp, lf = model(x).float().cpu(), model(torch.flip(x, dims=[3])).float().cpu()
        for k, i in enumerate(idx):
            plain[i], flip[i] = lp[k], lf[k]

    with torch.no_grad(), torch.autocast("cuda", dtype=amp_dtype):
        for i, (x, _) in enumerate(loader):
            idx, xs = groups.setdefault(tuple(x.shape), ([], []))
            idx.append(i)
            xs.append(x)
            if len(idx) == batch:
                run(idx, xs)
                del groups[tuple(x.shape)]
            if i % 12800 == 0:
                logging.info(f"  [{mode}] {i}/{n} ({time.time() - t0:.0f} s, {len(groups)} formes en attente)")
        for idx, xs in groups.values():
            run(idx, xs)
    return torch.stack(plain).numpy(), torch.stack(flip).numpy()


def logits_for_mode(model, config, mode, paths, labels, image_dir, device, amp_dtype):
    data_cfg = config["data"]
    views = Views(mode, data_cfg["img_size"], *data.norm_stats(data_cfg))
    if mode.startswith("natif"):
        dataset = data.IndexDataset(image_dir, paths, labels, views)
        return logits_variable_size(model, dataset, data_cfg["num_workers"], device, amp_dtype, mode)
    dataset = data.IndexDataset(image_dir, paths, labels, views)
    loader = torch.utils.data.DataLoader(dataset, batch_size=128, shuffle=False,
                                         num_workers=data_cfg["num_workers"], pin_memory=True)
    plain, flip = [], []
    t0 = time.time()
    with torch.no_grad(), torch.autocast("cuda", dtype=amp_dtype):
        for i, (x, _) in enumerate(loader):
            b, v = x.shape[:2]
            x = x.flatten(0, 1).to(device, non_blocking=True)
            plain.append(model(x).float().view(b, v, -1).mean(1).cpu())
            flip.append(model(torch.flip(x, dims=[3])).float().view(b, v, -1).mean(1).cpu())
            if i % 100 == 0:
                logging.info(f"  [{mode}] {min((i + 1) * 128, len(labels))}/{len(labels)} ({time.time() - t0:.0f} s)")
    return torch.cat(plain).numpy(), torch.cat(flip).numpy()


def main(config_path, checkpoint=None):
    config = yaml.safe_load(open(config_path))
    run_dir = pathlib.Path(config["logging"]["logdir"]) / config["logging"]["run_name"]
    checkpoint = checkpoint or str(run_dir / "best_model.pt")
    device = torch.device("cuda")
    amp_dtype = torch.bfloat16 if torch.cuda.is_bf16_supported(including_emulation=False) else torch.float16
    num_classes = data.read_num_classes(config["data"]["classes"])
    modes = os.environ.get("EVAL_MODES", "centre,entier,3crops").split(",")
    if any(m.startswith("natif") for m in modes) and config["model"]["name"].startswith("eva"):
        config["model"].setdefault("kwargs", {})["dynamic_img_size"] = True  # entrée non carrée
    model = predict.load_model(config, checkpoint, num_classes, device)
    logging.info(f"Modèle {config['model']['name']} <- {checkpoint} | GPU {torch.cuda.get_device_name(0)}")

    # Validation dans l'ordre des inodes de /scratch (même ordre que calibrate.val_logits / val_logits.npy).
    # Toujours /scratch quand il existe, même si data.root vise le NAS (configs « de nuit ») : les inodes du NAS
    # sont dans un autre ordre, et ensemble.py associerait des images différentes ligne à ligne
    # (bug du 2026-12-30 : logits d'EfficientNetV2-M lus sur le NAS). L'ordre /scratch est le même sur sh et tx.
    data_cfg = config["data"]
    root = SCRATCH_ROOT if os.path.isdir(os.path.join(SCRATCH_ROOT, "train")) else data_cfg["root"]
    if root != data_cfg["root"]:
        logging.info(f"Validation lue sur {root} (et non {data_cfg['root']}) : même ordre que les autres modèles")
    image_dir = os.path.join(root, "train")
    paths, labels = data.read_index(data_cfg["val_split"])
    rel = [p.decode("utf-8") for p in paths]
    inode_of = stage_data.list_inodes(image_dir, sorted({p.split("/", 1)[0] for p in rel}))
    order = np.argsort([inode_of[p] for p in rel])
    paths, labels = paths[order], labels[order]

    # val_labels.npy : labels dans l'ordre des lignes des val_logits*.npy du dossier (ensemble.py le compare
    # entre modèles). Écrit ici plutôt que copié à la main ; s'il existe déjà, il doit être identique.
    labels_path = run_dir / "val_labels.npy"
    if labels_path.exists():
        if not np.array_equal(np.load(labels_path), labels):
            raise RuntimeError(f"{labels_path} : autre ordre d'images que cette évaluation ({image_dir}) ; "
                               "les val_logits de ce dossier ne seraient pas comparables. Vérifier avant de relancer.")
    else:
        np.save(labels_path, labels)
    # val_paths.txt : chemin de l'image de chaque ligne (relatif à train/), pour analyser un sous-ensemble de la
    # validation sans accès à /scratch (ex. images qu'un modèle de coéquipier n'a pas vues à l'entraînement)
    paths_path = run_dir / "val_paths.txt"
    ordered = "".join(rel[i] + "\n" for i in order)
    if not paths_path.exists():
        paths_path.write_text(ordered, encoding="utf-8")
    elif paths_path.read_text(encoding="utf-8") != ordered:
        raise RuntimeError(f"{paths_path} : autre ordre d'images que cette évaluation ({image_dir})")

    n_train, n_val = ensemble.load_counts()  # effectifs par classe (splits/class_counts.csv)
    w_test = (n_train / n_val)[labels]  # poids « façon test », comme ensemble.py

    def f1(lg, weights=None):
        return f1_score(labels, lg.argmax(1), average="macro", labels=range(num_classes), zero_division=0,
                        sample_weight=weights)

    results = {}
    for mode in modes:
        plain, flip = logits_for_mode(model, config, mode, paths, labels, image_dir, device, amp_dtype)
        results[mode] = (plain, flip)
        np.save(run_dir / f"val_logits_{mode}.npy", (plain + flip).astype(np.float16))

    def soft(x):  # log-softmax, pour moyenner des variantes à égalité
        x = x - x.max(1, keepdims=True)
        return x - np.log(np.exp(x).sum(1, keepdims=True))

    lines = [f"{'variante':16s} {'sans miroir':>12s} {'avec miroir':>12s} {'avec miroir, pondérée (≈ test)':>32s}"]
    variants = {m: results[m] for m in results}
    for a, b in (("entier", "centre"), ("entier", "3crops"), ("natif", "3crops"), ("natif224", "3crops"),
                 ("natif", "natif224")):
        if a in results and b in results:
            variants[f"{a}+{b}"] = tuple(soft(results[a][k]) + soft(results[b][k]) for k in (0, 1))
    for name, (plain, flip) in variants.items():
        both = soft(plain) + soft(flip)
        lines.append(f"{name:16s} {f1(plain):12.4f} {f1(both):12.4f} {f1(both, w_test):32.4f}")
    report = "\n".join(lines)
    print(report)
    out = "eval_modes.txt" if modes == ["centre", "entier", "3crops"] else f"eval_modes_{'_'.join(modes)}.txt"
    (run_dir / out).write_text(report + "\n")


if __name__ == "__main__":
    logging.basicConfig(stream=sys.stdout, level=logging.INFO, format="%(asctime)s %(message)s", datefmt="%H:%M:%S")
    main(*sys.argv[1:])
