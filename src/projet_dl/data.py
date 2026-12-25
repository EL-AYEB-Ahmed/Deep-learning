# coding: utf-8
"""
Chargement des données à partir de l'index figé construit par build_index.py.

- train : data/train_index.csv (path,label), chemins relatifs à <root>/train
- val   : splits/val_split.csv (25 images/classe, seed 42), identique pour toutes les expériences
- les images font au plus 240 px (240x180 ou 180x240) : on travaille en 224 px.
"""

# Standard imports
import csv
import logging
import os

# External imports
import numpy as np
import torch
import torch.utils.data
from PIL import Image
from torchvision import transforms

# Normalisation attendue par les poids ImageNet
IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


def read_index(csv_path, max_per_class=None):
    """
    Lit un fichier path,label.
    Les chemins sont stockés dans un tableau NumPy de bytes, pas dans une liste Python :
    avec plusieurs workers, une liste de 6M chaînes est recopiée petit à petit dans chaque
    worker (compteurs de références Python) et peut coûter plusieurs Go de RAM.
    max_per_class : garde seulement les k premières images de chaque classe (tests rapides).
    """
    paths, labels, kept = [], [], {}
    with open(csv_path, newline="") as f:
        for row in csv.DictReader(f):
            label = int(row["label"])
            if max_per_class is not None:
                if kept.get(label, 0) >= max_per_class:
                    continue
                kept[label] = kept.get(label, 0) + 1
            paths.append(row["path"].encode("utf-8"))
            labels.append(label)
    return np.array(paths), np.array(labels, dtype=np.int64)


def read_num_classes(classes_csv):
    with open(classes_csv, newline="") as f:
        return sum(1 for _ in csv.DictReader(f))


class IndexDataset(torch.utils.data.Dataset):
    def __init__(self, image_dir, paths, labels, transform):
        self.image_dir = image_dir
        self.paths = paths
        self.labels = labels
        self.transform = transform

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, idx):
        path = os.path.join(self.image_dir, self.paths[idx].decode("utf-8"))
        # convert("RGB") : gère les PNG avec transparence / palette et les éventuels JPEG en niveaux de gris
        with Image.open(path) as img:
            img = img.convert("RGB")
        return self.transform(img), int(self.labels[idx])


def norm_stats(data_config):
    """Moyenne / écart-type de normalisation : ceux du pré-entraînement du modèle (ImageNet par défaut, CLIP pour EVA-02)."""
    return tuple(data_config.get("mean", IMAGENET_MEAN)), tuple(data_config.get("std", IMAGENET_STD))


def build_transforms(img_size, mean=IMAGENET_MEAN, std=IMAGENET_STD):
    train_tf = transforms.Compose(
        [
            # scale min 0.35 (au lieu de 0.08 par défaut) : les images sont déjà petites (240 px),
            # un crop trop petit ne garderait presque rien de l'animal.
            transforms.RandomResizedCrop(img_size, scale=(0.35, 1.0)),
            transforms.RandomHorizontalFlip(),
            transforms.ToTensor(),
            transforms.Normalize(mean, std),
        ]
    )
    # Validation / test : déterministe. Petit côté -> img_size, puis crop central carré.
    eval_tf = transforms.Compose(
        [
            transforms.Resize(img_size),
            transforms.CenterCrop(img_size),
            transforms.ToTensor(),
            transforms.Normalize(mean, std),
        ]
    )
    return train_tf, eval_tf


def get_dataloaders(data_config, use_cuda, seed=42):
    """
    Clés attendues dans data_config :
      root               dossier du dataset (contient train/), ex. /scratch/datasets/2026-iNaturalist
      train_index        data/train_index.csv
      val_split          splits/val_split.csv
      classes            splits/classes.csv
      img_size           224
      batch_size, num_workers
      samples_per_epoch  nb d'images tirées au hasard (sans remise) à chaque epoch, ex. 1000000
    Clés optionnelles : mean, std (normalisation du pré-entraînement, ImageNet par défaut),
                        train_max_per_class, val_max_per_class (tests rapides)
    """
    image_dir = os.path.join(data_config["root"], "train")
    if not os.path.isdir(image_dir):
        raise FileNotFoundError(f"Dossier d'images introuvable : {image_dir}")

    train_tf, eval_tf = build_transforms(data_config["img_size"], *norm_stats(data_config))

    logging.info("  - Lecture de l'index")
    train_paths, train_labels = read_index(
        data_config["train_index"], data_config.get("train_max_per_class")
    )
    val_paths, val_labels = read_index(
        data_config["val_split"], data_config.get("val_max_per_class")
    )
    num_classes = read_num_classes(data_config["classes"])
    logging.info(f"  - {len(train_labels)} images train, {len(val_labels)} images val, {num_classes} classes")

    train_dataset = IndexDataset(image_dir, train_paths, train_labels, train_tf)
    valid_dataset = IndexDataset(image_dir, val_paths, val_labels, eval_tf)

    # Baseline « uniforme » : à chaque epoch, samples_per_epoch images tirées au hasard parmi
    # toutes les images (le déséquilibre naturel entre classes est conservé).
    # Un nouveau tirage est fait à chaque epoch -> on finit par voir tout le dataset.
    samples_per_epoch = min(data_config["samples_per_epoch"], len(train_dataset))
    generator = torch.Generator().manual_seed(seed)
    train_sampler = torch.utils.data.RandomSampler(
        train_dataset, replacement=False, num_samples=samples_per_epoch, generator=generator
    )

    num_workers = data_config["num_workers"]
    loader_kwargs = dict(
        batch_size=data_config["batch_size"],
        num_workers=num_workers,
        pin_memory=use_cuda,
        persistent_workers=num_workers > 0,
        prefetch_factor=4 if num_workers > 0 else None,
    )
    train_loader = torch.utils.data.DataLoader(
        train_dataset, sampler=train_sampler, drop_last=True, **loader_kwargs
    )
    valid_loader = torch.utils.data.DataLoader(valid_dataset, shuffle=False, **loader_kwargs)

    input_size = (3, data_config["img_size"], data_config["img_size"])
    return train_loader, valid_loader, input_size, num_classes
