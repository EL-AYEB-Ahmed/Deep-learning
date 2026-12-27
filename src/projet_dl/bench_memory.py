# coding: utf-8
"""
Mesure du pic de mémoire GPU d'un entraînement, sans données (images aléatoires : la mémoire ne dépend pas
du contenu des images). Sert à savoir si une config tient sur une carte plus petite (ex. RTX 3080 10 Go).

    python -m projet_dl.bench_memory config.yaml [batch_size ...]

Reproduit l'itération d'entraînement de main.py : modèle + AdamW (états de l'optimiseur compris),
autocast bf16 (fp16 + GradScaler si le GPU ne supporte pas bf16), forward + backward + step.
"""

# Standard imports
import sys
import time

# External imports
import torch
import yaml

# Local imports
from . import models
from . import optim


def peak_memory(config, batch_size, n_iter=20):
    device = torch.device("cuda")
    model_cfg = dict(config["model"], pretrained=False)  # mêmes tailles de tenseurs, rien à télécharger
    img = config["data"]["img_size"]
    num_classes = 2185
    model = models.build_model(model_cfg, (3, img, img), num_classes).to(device)
    optimizer = optim.get_optimizer(config["optim"], model)
    f_loss = optim.get_loss(config["loss"])
    bf16 = torch.cuda.is_bf16_supported(including_emulation=False)
    dtype = torch.bfloat16 if bf16 else torch.float16
    scaler = None if bf16 else torch.amp.GradScaler("cuda")

    torch.cuda.reset_peak_memory_stats()
    x = torch.randn(batch_size, 3, img, img, device=device)
    y = torch.randint(0, num_classes, (batch_size,), device=device)
    model.train()
    torch.cuda.synchronize()
    t0 = time.time()
    for _ in range(n_iter):
        optimizer.zero_grad(set_to_none=True)
        with torch.autocast("cuda", dtype=dtype):
            loss = f_loss(model(x), y)
        if scaler is None:
            loss.backward()
            optimizer.step()
        else:
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
    torch.cuda.synchronize()
    speed = n_iter * batch_size / (time.time() - t0)
    alloc = torch.cuda.max_memory_allocated() / 2**30
    reserved = torch.cuda.max_memory_reserved() / 2**30
    del model, optimizer, x, y
    torch.cuda.empty_cache()
    return alloc, reserved, speed, dtype


if __name__ == "__main__":
    config = yaml.safe_load(open(sys.argv[1]))
    sizes = [int(b) for b in sys.argv[2:]] or [config["data"]["batch_size"]]
    total = torch.cuda.get_device_properties(0).total_memory / 2**30
    print(f"GPU : {torch.cuda.get_device_name(0)} ({total:.1f} Go) | modèle {config['model']['name']}")
    print("Repère : une RTX 3080 a 10 Go (~9.5 Go utilisables) ; il faut 'réservé' nettement en dessous.")
    for b in sizes:
        try:
            alloc, reserved, speed, dtype = peak_memory(config, b)
            print(f"  batch {b:4d} : pic alloué {alloc:5.2f} Go | pic réservé {reserved:5.2f} Go | "
                  f"{speed:.0f} img/s ({dtype}) -> {'TIENT' if reserved < 9.3 else 'TROP JUSTE / NE TIENT PAS'} sur 3080")
        except torch.OutOfMemoryError:
            print(f"  batch {b:4d} : MÉMOIRE INSUFFISANTE sur ce GPU")
            torch.cuda.empty_cache()
