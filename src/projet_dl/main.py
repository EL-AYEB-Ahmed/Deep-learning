# coding: utf-8
"""
Point d'entrée.
    python -m projet_dl.main config.yaml train
    python -m projet_dl.main config.yaml test [dossier_images_test] [checkpoint.pt]

Le chemin des données d'entraînement est dans la config (data.root).
Le dossier du run est FIXE (logging.logdir / logging.run_name) : relancer la même config
reprend automatiquement depuis last.pt s'il existe.
"""

# Standard imports
import csv
import logging
import math
import os
import pathlib
import sys
import time

# External imports
import yaml
import torch

# Local imports
from . import data
from . import models
from . import optim
from . import predict
from . import stage_data
from . import utils

METRICS_FIELDS = [
    "epoch", "train_loss", "train_img_s", "val_loss", "val_accuracy", "val_macro_f1",
    "lr_head", "epoch_minutes", "best",
]


def setup_run_dir(config):
    run_dir = pathlib.Path(config["logging"]["logdir"]) / config["logging"]["run_name"]
    run_dir.mkdir(parents=True, exist_ok=True)

    config_path = run_dir / "config.yaml"
    if config_path.exists():
        # Reprise : on vérifie qu'on reprend bien la même expérience
        old = yaml.safe_load(open(config_path))
        if old != config:
            logging.warning("ATTENTION : la config diffère de celle du run existant "
                            f"({config_path}). On garde l'ancienne copie ; vérifier que c'est voulu.")
    else:
        with open(config_path, "w") as f:
            yaml.dump(config, f)
    return run_dir


def resolve_amp(amp, device):
    """bf16 n'est pas disponible sur les anciens GPU (1080 Ti, 2080 Ti) : on passe alors en fp16."""
    if device.type != "cuda":
        return None
    if amp == "bf16" and not torch.cuda.is_bf16_supported(including_emulation=False):
        logging.warning("bf16 non supporté par ce GPU : passage en fp16")
        amp = "fp16"
    return utils.get_amp_dtype(amp)


def append_metrics(path, row):
    new_file = not path.exists()
    with open(path, "a", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=METRICS_FIELDS)
        if new_file:
            writer.writeheader()
        writer.writerow(row)


def save_f1_per_class(path, f1_per_class, classes_csv):
    with open(classes_csv, newline="") as f:
        names = [row["name"] for row in csv.DictReader(f)]
    with open(path, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["label", "name", "f1"])
        for label, (name, f1) in enumerate(zip(names, f1_per_class)):
            writer.writerow([label, name, f"{f1:.4f}"])


def train(config):
    t_start = time.time()
    max_seconds = config.get("max_hours", 1e9) * 3600
    utils.set_seed(config.get("seed", 42))

    use_cuda = torch.cuda.is_available()
    device = torch.device("cuda") if use_cuda else torch.device("cpu")
    if use_cuda:
        logging.info(f"GPU : {torch.cuda.get_device_name(0)}")
    else:
        logging.warning("Pas de GPU détecté : entraînement sur CPU (très lent)")
    amp_dtype = resolve_amp(config.get("amp", "bf16"), device)
    logging.info(f"Précision : {amp_dtype}")

    run_dir = setup_run_dir(config)
    logging.info(f"Dossier du run : {run_dir}")

    # Données
    logging.info("= Données")
    data_config = config["data"]
    if data_config.get("stage_fraction"):
        # Copie d'une fraction du train + toute la val sur le SSD du nœud (voir stage_data.py)
        data_config = stage_data.stage(data_config, data_config["stage_fraction"],
                                       stage_data.staging_seed(config.get("seed", 42)))
    train_loader, valid_loader, input_size, num_classes = data.get_dataloaders(
        data_config, use_cuda, seed=config.get("seed", 42)
    )

    # Modèle
    logging.info("= Modèle")
    model = models.build_model(config["model"], input_size, num_classes).to(device)
    n_params = sum(p.numel() for p in model.parameters())
    logging.info(f"  {config['model'].get('name', config['model']['class'])} : {n_params / 1e6:.1f} M paramètres")

    # Loss, optimiseur, scheduler
    f_loss = optim.get_loss(config["loss"])
    optimizer = optim.get_optimizer(config["optim"], model)
    # Accumulation de gradient (optionnelle) : le planning du LR compte les mises à jour des poids, pas les batchs
    accum_steps = config["optim"].get("grad_accum_steps", 1)
    steps_per_epoch = math.ceil(len(train_loader) / accum_steps)
    scheduler = optim.get_scheduler(config["optim"], optimizer, steps_per_epoch, config["nepochs"])
    scaler = torch.amp.GradScaler("cuda") if amp_dtype == torch.float16 else None

    # Reprise automatique
    last_path = run_dir / "last.pt"
    best_checkpoint = utils.ModelCheckpoint(model, str(run_dir / "best_model.pt"), min_is_best=False)
    start_epoch = 0
    if last_path.exists():
        start_epoch, best_checkpoint.best_score = utils.load_checkpoint(
            last_path, model, optimizer, scheduler, scaler, device
        )
        logging.info(f"= REPRISE depuis {last_path} : epoch {start_epoch}, meilleure macro-F1 {best_checkpoint.best_score:.4f}")
    elif config.get("init_from"):
        # Prolongation d'un run terminé (« warm restart ») : on part des POIDS d'un ancien run,
        # avec un optimiseur et un planning de LR neufs (définis par cette config).
        # Seulement au premier lancement : ensuite, la reprise se fait depuis last.pt comme d'habitude.
        state = torch.load(config["init_from"], map_location=device, weights_only=True)
        # Changement de résolution (ex. 224 -> 280 px) : la grille de morceaux passe de 16x16 à 20x20,
        # les encodages de position absolus sont interpolés (même méthode que timm pour les poids pré-entraînés).
        own = model.state_dict()
        for k, v in state.items():
            if k.endswith("pos_embed") and k in own and v.shape != own[k].shape:
                from timm.layers import resample_abs_pos_embed
                n_prefix = v.shape[1] - int(v.shape[1] ** 0.5) ** 2  # jeton [CLS]
                side = int((own[k].shape[1] - n_prefix) ** 0.5)
                state[k] = resample_abs_pos_embed(v, (side, side), num_prefix_tokens=n_prefix)
                logging.info(f"= {k} interpolé : {tuple(v.shape)} -> {tuple(state[k].shape)}")
        model.load_state_dict(state)
        logging.info(f"= INITIALISATION depuis {config['init_from']} (poids seuls, optimiseur et LR neufs)")

    wandb_log = None
    if "wandb" in config["logging"]:
        import wandb
        wandb.init(project=config["logging"]["wandb"]["project"], entity=config["logging"]["wandb"]["entity"],
                   config=config, name=config["logging"]["run_name"], resume="allow")
        wandb_log = wandb.log

    logging.info(f"= Entraînement : epochs {start_epoch} -> {config['nepochs'] - 1}, "
                 f"{len(train_loader)} itérations/epoch")
    last_epoch_seconds = None
    for epoch in range(start_epoch, config["nepochs"]):
        # Garde-fou de temps : ne pas commencer une epoch qui ne finira pas avant la fin du job
        elapsed = time.time() - t_start
        if last_epoch_seconds is not None and elapsed + 1.2 * last_epoch_seconds > max_seconds:
            logging.info(f"= ARRÊT PROPRE : plus assez de temps pour l'epoch {epoch} "
                         f"({elapsed / 3600:.1f} h écoulées, max_hours={config['max_hours']}). "
                         "Relancer le même job pour reprendre depuis last.pt.")
            return

        t_epoch = time.time()
        logging.info(f"--- Epoch {epoch}/{config['nepochs'] - 1}")
        train_loss, train_img_s = utils.train_one_epoch(
            model, train_loader, f_loss, optimizer, scheduler, scaler, device, amp_dtype,
            log_every=config["logging"].get("log_every", 100), accum_steps=accum_steps,
        )
        val = utils.evaluate(model, valid_loader, f_loss, device, amp_dtype, num_classes)

        is_best = best_checkpoint.update(val["macro_f1"])
        if is_best:
            save_f1_per_class(run_dir / "f1_per_class_best.csv", val["f1_per_class"], data_config["classes"])
        utils.save_checkpoint(last_path, model, optimizer, scheduler, scaler, epoch, best_checkpoint.best_score)

        last_epoch_seconds = time.time() - t_epoch
        row = {
            "epoch": epoch,
            "train_loss": f"{train_loss:.4f}",
            "train_img_s": f"{train_img_s:.0f}",
            "val_loss": f"{val['loss']:.4f}",
            "val_accuracy": f"{val['accuracy']:.4f}",
            "val_macro_f1": f"{val['macro_f1']:.4f}",
            "lr_head": f"{optimizer.param_groups[-1]['lr']:.2e}",
            "epoch_minutes": f"{last_epoch_seconds / 60:.1f}",
            "best": int(is_best),
        }
        append_metrics(run_dir / "metrics.csv", row)
        logging.info(
            f"[Epoch {epoch}] train loss {train_loss:.3f} | val loss {val['loss']:.3f} | "
            f"val acc {val['accuracy']:.4f} | VAL MACRO-F1 {val['macro_f1']:.4f}"
            f"{'  [>> MEILLEUR <<]' if is_best else ''} | {last_epoch_seconds / 60:.1f} min"
        )
        if wandb_log is not None:
            wandb_log({k: float(v) for k, v in row.items()})

    logging.info(f"= Entraînement terminé. Meilleure macro-F1 val : {best_checkpoint.best_score:.4f} "
                 f"-> {run_dir / 'best_model.pt'}")


def test(config, *paths):
    """Écrit le CSV Kaggle. Arguments optionnels : dossier des images de test, puis checkpoint."""
    predict.test(config, *paths)


COMMANDS = {"train": train, "test": test}

if __name__ == "__main__":
    logging.basicConfig(stream=sys.stdout, level=logging.INFO, format="%(asctime)s %(message)s",
                        datefmt="%H:%M:%S")

    n_args = {"train": (3,), "test": (3, 4, 5)}
    if len(sys.argv) < 3 or sys.argv[2] not in COMMANDS or len(sys.argv) not in n_args[sys.argv[2]]:
        logging.error(f"Usage : {sys.argv[0]} config.yaml train\n"
                      f"        {sys.argv[0]} config.yaml test [dossier_images_test] [checkpoint.pt]")
        sys.exit(-1)

    logging.info("Loading {}".format(sys.argv[1]))
    config = yaml.safe_load(open(sys.argv[1], "r"))
    COMMANDS[sys.argv[2]](config, *sys.argv[3:])
