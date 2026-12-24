"""Test A : vitesse d'ENTRAÎNEMENT de plusieurs backbones sur le GPU, avec des images aléatoires.

Aucune image n'est lue sur le disque : on mesure uniquement ce que le GPU sait faire.
Aucun poids n'est téléchargé (pretrained=False) : la vitesse ne dépend pas des valeurs des poids.
On vérifie seulement que le tag de poids existe dans timm et qu'il est autorisé (ImageNet-1k).

Pour chaque modèle : pas d'entraînement complet (forward + backward + AdamW) en bf16, batch 128, 224 px,
2185 classes -> images/s et mémoire GPU max. Plus la vitesse d'inférence (utile pour le test Kaggle).

Usage : python -m projet_dl.bench_models
"""

import argparse
import time

import timm
import torch

from projet_dl.models.timm_models import check_pretrained_tag

CANDIDATES = [
    "convnext_tiny.fb_in1k",  # baseline actuelle
    "convnextv2_tiny.fcmae_ft_in1k",
    "convnext_small.fb_in1k",
    "tf_efficientnetv2_s.in1k",
    "resnet50.a1_in1k",
    "deit_small_patch16_224.fb_in1k",
    "convnextv2_base.fcmae_ft_in1k",
]


def bench(name, batch, img_size, num_classes, steps, device, dtype):
    arch, tag = name.split(".", 1)
    check_pretrained_tag(name)
    if name not in timm.list_pretrained(arch + ".*"):
        return f"tag '{tag}' introuvable dans timm"

    model = timm.create_model(arch, pretrained=False, num_classes=num_classes).to(device)
    model = model.to(memory_format=torch.channels_last)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-4)
    loss_fn = torch.nn.CrossEntropyLoss()
    x = torch.randn(batch, 3, img_size, img_size, device=device).to(memory_format=torch.channels_last)
    y = torch.randint(0, num_classes, (batch,), device=device)
    n_params = sum(p.numel() for p in model.parameters()) / 1e6

    def train_step():
        with torch.autocast("cuda", dtype=dtype):
            loss = loss_fn(model(x), y)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()

    torch.cuda.reset_peak_memory_stats()
    model.train()
    for _ in range(5):  # échauffement (choix des algos cuDNN, allocations)
        train_step()
    torch.cuda.synchronize()
    t0 = time.time()
    for _ in range(steps):
        train_step()
    torch.cuda.synchronize()
    train_ips = steps * batch / (time.time() - t0)
    mem = torch.cuda.max_memory_allocated() / 1e9

    model.eval()
    with torch.no_grad(), torch.autocast("cuda", dtype=dtype):
        for _ in range(3):
            model(x)
        torch.cuda.synchronize()
        t0 = time.time()
        for _ in range(steps):
            model(x)
        torch.cuda.synchronize()
    infer_ips = steps * batch / (time.time() - t0)

    del model, opt, x, y
    torch.cuda.empty_cache()
    return f"{n_params:6.1f} M  {train_ips:8.0f} img/s train  {infer_ips:8.0f} img/s inférence  {mem:5.1f} Go"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--batch", type=int, default=128)
    parser.add_argument("--img-size", type=int, default=224)
    parser.add_argument("--steps", type=int, default=20)
    args = parser.parse_args()

    device = torch.device("cuda")
    dtype = torch.bfloat16 if torch.cuda.is_bf16_supported(including_emulation=False) else torch.float16
    torch.backends.cudnn.benchmark = True
    print(f"GPU : {torch.cuda.get_device_name()}  |  {dtype}  |  batch {args.batch}  |  {args.img_size} px", flush=True)
    for name in CANDIDATES:
        try:
            res = bench(name, args.batch, args.img_size, 2185, args.steps, device, dtype)
        except torch.cuda.OutOfMemoryError:
            torch.cuda.empty_cache()
            res = "MÉMOIRE GPU INSUFFISANTE à ce batch"
        except Exception as e:  # un modèle qui plante ne doit pas arrêter les autres
            res = f"ERREUR : {type(e).__name__}: {e}"
        print(f"{name:34s} {res}", flush=True)


if __name__ == "__main__":
    main()
