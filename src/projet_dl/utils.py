# coding: utf-8
"""
Briques de l'entraînement : seed, une epoch d'entraînement, évaluation (macro-F1),
sauvegarde / reprise des checkpoints.
"""

# Standard imports
import logging
import os
import random
import time

# External imports
import numpy as np
import torch
import torch.nn
from sklearn.metrics import f1_score


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def generate_unique_logpath(logdir, raw_run_name):
    """
    Generate a unique directory name
    Argument:
        logdir: the prefix directory
        raw_run_name(str): the base name
    Returns:
        log_path: a non-existent path like logdir/raw_run_name_xxxx
                  where xxxx is an int
    """
    i = 0
    while True:
        run_name = raw_run_name + "_" + str(i)
        log_path = os.path.join(logdir, run_name)
        if not os.path.isdir(log_path):
            return log_path
        i = i + 1


def get_amp_dtype(amp):
    """amp: 'bf16' (3090, 5080), 'fp16' (2080 Ti, 1080 Ti) ou 'none'."""
    return {"bf16": torch.bfloat16, "fp16": torch.float16, "none": None}[amp]


class ModelCheckpoint(object):
    """
    Sauvegarde les poids du modèle quand le score s'améliore.
    Pour nous : score = macro-F1 de validation, donc min_is_best=False.
    """

    def __init__(
        self,
        model: torch.nn.Module,
        savepath,
        min_is_best: bool = True,
    ) -> None:
        self.model = model
        self.savepath = savepath
        self.best_score = None
        if min_is_best:
            self.is_better = self.lower_is_better
        else:
            self.is_better = self.higher_is_better

    def lower_is_better(self, score):
        return self.best_score is None or score < self.best_score

    def higher_is_better(self, score):
        return self.best_score is None or score > self.best_score

    def update(self, score):
        if self.is_better(score):
            atomic_save(self.model.state_dict(), self.savepath)
            self.best_score = score
            return True
        return False


def atomic_save(obj, path):
    """
    Écrit d'abord dans un fichier temporaire puis renomme : si le job est tué pendant
    l'écriture, l'ancien checkpoint reste intact (un renommage est instantané).
    """
    tmp_path = str(path) + ".tmp"
    torch.save(obj, tmp_path)
    os.replace(tmp_path, path)


def save_checkpoint(path, model, optimizer, scheduler, scaler, epoch, best_score):
    """last.pt : tout ce qu'il faut pour reprendre l'entraînement exactement là où il s'est arrêté."""
    atomic_save(
        {
            "epoch": epoch,  # dernière epoch TERMINÉE
            "model": model.state_dict(),
            "optimizer": optimizer.state_dict(),
            "scheduler": scheduler.state_dict(),
            "scaler": scaler.state_dict() if scaler is not None else None,
            "best_score": best_score,
            "torch_rng": torch.get_rng_state(),
        },
        path,
    )


def load_checkpoint(path, model, optimizer, scheduler, scaler, device):
    """Retourne (prochaine epoch à faire, meilleur score déjà atteint)."""
    ckpt = torch.load(path, map_location=device, weights_only=False)
    model.load_state_dict(ckpt["model"])
    optimizer.load_state_dict(ckpt["optimizer"])
    scheduler.load_state_dict(ckpt["scheduler"])
    if scaler is not None and ckpt["scaler"] is not None:
        scaler.load_state_dict(ckpt["scaler"])
    # map_location=device a pu envoyer cet état sur le GPU ; set_rng_state exige un tenseur CPU
    torch.set_rng_state(ckpt["torch_rng"].cpu())
    return ckpt["epoch"] + 1, ckpt["best_score"]


def train_one_epoch(model, loader, f_loss, optimizer, scheduler, scaler, device, amp_dtype, log_every=100,
                    accum_steps=1):
    """
    Une epoch d'entraînement. Le LR est mis à jour à chaque itération (scheduler.step()).
    Affiche toutes les `log_every` itérations : loss, LR, débit (images/s) et la part du temps
    passée à ATTENDRE les données. Si cette part est grande (> 30 %), le GPU attend le
    dataloader : le goulot est le disque ou le décodage, pas le modèle.
    accum_steps > 1 (« accumulation de gradient ») : on additionne les gradients de accum_steps batchs avant
    chaque mise à jour des poids. Batch 32 x 2 ≈ batch 64, avec la mémoire d'un batch de 32
    (pour faire tenir EVA-02 Base sur une RTX 3080 10 Go). Le LR suit les MISES À JOUR, pas les batchs.
    Retourne (loss moyenne, débit moyen en images/s).
    """
    model.train()
    optimizer.zero_grad(set_to_none=True)

    total_loss, num_samples = 0.0, 0
    window_samples, window_data_time = 0, 0.0
    t_epoch = t_window = t_last = time.time()

    for i, (inputs, targets) in enumerate(loader):
        window_data_time += time.time() - t_last

        inputs = inputs.to(device, non_blocking=True)
        targets = targets.to(device, non_blocking=True)

        with torch.autocast(device_type=device.type, dtype=amp_dtype, enabled=amp_dtype is not None):
            outputs = model(inputs)
            loss = f_loss(outputs, targets)

        # Loss divisée par accum_steps : la somme des gradients accumulés = gradient moyen du grand batch
        scaled = loss / accum_steps
        if scaler is not None:  # fp16 : mise à l'échelle de la loss pour éviter les gradients nuls
            scaler.scale(scaled).backward()
        else:
            scaled.backward()
        if (i + 1) % accum_steps == 0 or (i + 1) == len(loader):  # mise à jour (et à la fin de l'epoch)
            if scaler is not None:
                scaler.step(optimizer)
                scaler.update()
            else:
                optimizer.step()
            optimizer.zero_grad(set_to_none=True)
            scheduler.step()

        batch_size = inputs.shape[0]
        total_loss += batch_size * loss.item()  # .item() synchronise le GPU : les temps mesurés sont réels
        num_samples += batch_size
        window_samples += batch_size

        if (i + 1) % log_every == 0:
            elapsed = time.time() - t_window
            lrs = {g["name"]: g["lr"] for g in optimizer.param_groups}
            logging.info(
                f"  it {i + 1}/{len(loader)} | loss {total_loss / num_samples:.3f} | "
                f"lr tête {lrs.get('head_decay', 0):.2e} backbone {lrs.get('backbone_decay', 0):.2e} | "
                f"{window_samples / elapsed:.0f} img/s | attente données {100 * window_data_time / elapsed:.0f} %"
            )
            window_samples, window_data_time, t_window = 0, 0.0, time.time()

        t_last = time.time()

    return total_loss / num_samples, num_samples / (time.time() - t_epoch)


@torch.no_grad()
def evaluate(model, loader, f_loss, device, amp_dtype, num_classes):
    """
    Évaluation sur la validation. Retourne un dict avec :
      loss, accuracy, macro_f1 (LA métrique du challenge), et f1_per_class (pour analyser
      quelles classes échouent).
    """
    model.eval()

    total_loss, num_samples = 0.0, 0
    all_preds, all_targets = [], []
    for inputs, targets in loader:
        inputs = inputs.to(device, non_blocking=True)
        targets = targets.to(device, non_blocking=True)

        with torch.autocast(device_type=device.type, dtype=amp_dtype, enabled=amp_dtype is not None):
            outputs = model(inputs)
            loss = f_loss(outputs, targets)

        total_loss += inputs.shape[0] * loss.item()
        num_samples += inputs.shape[0]
        all_preds.append(outputs.argmax(dim=1).cpu())
        all_targets.append(targets.cpu())

    preds = torch.cat(all_preds).numpy()
    targets = torch.cat(all_targets).numpy()

    # labels=range(num_classes) : une classe jamais prédite compte avec F1 = 0 (comme sur Kaggle)
    labels = list(range(num_classes))
    return {
        "loss": total_loss / num_samples,
        "accuracy": float((preds == targets).mean()),
        "macro_f1": float(f1_score(targets, preds, labels=labels, average="macro", zero_division=0)),
        "f1_per_class": f1_score(targets, preds, labels=labels, average=None, zero_division=0),
    }
