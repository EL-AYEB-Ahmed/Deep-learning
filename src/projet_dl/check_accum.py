# coding: utf-8
"""
Vérifie l'accumulation de gradient de utils.train_one_epoch : 2 batchs de 2 accumulés doivent donner
les mêmes poids qu'un batch de 4 (modèle linéaire, SGD, LR constant).
    python -m projet_dl.check_accum
"""
import torch
from . import utils


def run(batch, accum, device, amp_dtype, use_scaler):
    torch.manual_seed(0)
    model = torch.nn.Linear(16, 5).to(device)
    torch.manual_seed(1)
    x, y = torch.randn(8, 16), torch.randint(0, 5, (8,))
    loader = [(x[i:i + batch], y[i:i + batch]) for i in range(0, 8, batch)]
    opt = torch.optim.SGD(model.parameters(), lr=0.5)
    opt.param_groups[0]["name"] = "head_decay"
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: 1.0)
    scaler = torch.amp.GradScaler("cuda") if use_scaler else None
    utils.train_one_epoch(model, loader, torch.nn.CrossEntropyLoss(), opt, sched, scaler, device, amp_dtype,
                          log_every=1000, accum_steps=accum)
    return torch.cat([p.detach().flatten().float() for p in model.parameters()]), sched.last_epoch


if __name__ == "__main__":
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    for amp, scaler in [(None, False), (torch.float16, True)]:
        ref, n_ref = run(4, 1, device, amp, scaler)
        acc, n_acc = run(2, 2, device, amp, scaler)
        diff = (ref - acc).abs().max().item()
        print(f"amp={amp} : écart max des poids {diff:.2e} | mises à jour {n_ref} vs {n_acc} -> "
              f"{'OK' if diff < 1e-3 and n_ref == n_acc else 'ÉCHEC'}")
