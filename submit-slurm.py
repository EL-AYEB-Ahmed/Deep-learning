#!/usr/bin/env python3
# coding: utf-8
"""
Génère et soumet un job Slurm d'entraînement.

Usage (depuis ~/projet_dl, sur la frontale) :
    python3 submit-slurm.py configs/smoke.yaml --target any-scratch --partition gpu_inter --time 00:30:00
    python3 submit-slurm.py configs/baseline.yaml                 # 3090, gpu_prod_long, 47 h (défauts)
    python3 submit-slurm.py configs/baseline.yaml --dry-run       # affiche le script sans le soumettre

Garanties :
- tout doit être commité : le commit id est écrit dans le log -> on sait quel code a produit quel résultat ;
- la config est figée (copie) au moment de la soumission : la modifier ensuite n'affecte pas le job ;
- relancer la même config reprend l'entraînement depuis last.pt (dossier du run fixe).
"""

# Standard imports
import argparse
import os
import pathlib
import shutil
import subprocess
import sys
import time

PROJECT_DIR = pathlib.Path(__file__).resolve().parent
DATA_DIR = "/scratch/datasets/2026-iNaturalist"

# Nœuds visés (le DCE ne déclare pas les GPU en GRES : on choisit le nœud, son GPU vient avec)
# NB : --exclude et non --nodelist (--nodelist=sh[01-09] exigerait les 9 nœuds pour UN job)
TARGETS = {
    # RTX 3090 uniquement (sh01–sh09) : pour les vrais entraînements
    "3090": "sh00,sh[10-22],tx[00-16],dani[01-17]",
    # tests rapides : nœuds qui ont /scratch ET un GPU supporté par torch 2.15
    # (sh00 3080, sh01–sh09 3090, tx00–tx03 2080 Ti en gpu_inter).
    # Exclus : sh10–sh16 (GTX 1080 Ti, Pascal) -> « no kernel image is available » avec torch 2.15.
    "any-scratch": "sh[10-22],tx[04-16],dani[01-17]",
    # entraînement long sur la première carte libre parmi 3090 (sh01–09) et 3080 10 Go (sh00) :
    # la config doit tenir en 10 Go (ex. batch 32 + grad_accum_steps)
    "3090-3080": "sh[10-22],tx[00-16],dani[01-17]",
}


def git(*args):
    return subprocess.check_output(["git", *args], cwd=PROJECT_DIR).decode().strip()


def make_job(job_name, commit_id, config_path, partition, time_limit, exclude):
    return f"""#!/bin/bash
#SBATCH --job-name={job_name}
#SBATCH --partition={partition}
#SBATCH --time={time_limit}
#SBATCH --nodes=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=28000
#SBATCH --exclude={exclude}
#SBATCH --output={PROJECT_DIR}/logs/%x_%j.out
#SBATCH --error={PROJECT_DIR}/logs/%x_%j.err

set -e
# Images copiées sur le SSD du nœud : effacées explicitement en fin de job (même en cas d'erreur),
# en plus de l'effacement automatique de $TMPDIR par le cluster. Aucune copie ne doit survivre au job.
trap 'rm -rf "$TMPDIR/inat"' EXIT
echo "Job $SLURM_JOB_ID sur $(hostname), démarré le $(date)"
echo "Commit : {commit_id}"
echo "Config : {config_path}"

# 1. Les données doivent être en local sur le nœud
if [ ! -d {DATA_DIR}/train ]; then
    echo "ERREUR : {DATA_DIR}/train introuvable sur $(hostname). Choisir un nœud sh00–sh16 ou tx00–tx03." >&2
    exit 1
fi

# 2. Tous les caches dans $TMPDIR (disque local, effacé en fin de job), jamais dans le home
export UV_CACHE_DIR=$TMPDIR/uv-cache
export HF_HOME=$TMPDIR/hf
export TORCH_HOME=$TMPDIR/torch
export XDG_CACHE_HOME=$TMPDIR/cache
export UV_LINK_MODE=copy
export PATH=$PATH:$HOME/.local/bin

# 3. Copie du code à la version exacte du commit
mkdir -p $TMPDIR/code
rsync -r --exclude logs --exclude runs --exclude data --exclude .venv --exclude wandb {PROJECT_DIR}/ $TMPDIR/code
cd $TMPDIR/code
git checkout --quiet {commit_id}

nvidia-smi --query-gpu=name,memory.total --format=csv

# 4. Environnement Python recréé depuis uv.lock (versions exactes)
echo "uv sync : $(date)"
uv sync --locked
echo "Entraînement : $(date)"

# 5. Entraînement (reprise automatique si last.pt existe dans le dossier du run)
uv run --no-sync python -m projet_dl.main {config_path} train
echo "Fin : $(date)"
"""


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("config", help="config YAML, ex. configs/baseline.yaml")
    parser.add_argument("--partition", default="gpu_prod_long")
    parser.add_argument("--time", default="47:00:00", help="durée max du job (garder max_hours de la config < time)")
    parser.add_argument("--target", choices=TARGETS, default="3090")
    parser.add_argument("--dependency", help="ex. afterok:229631 : ne démarre qu'après la fin réussie de ce job")
    parser.add_argument("--dry-run", action="store_true", help="affiche le script sans le soumettre")
    args = parser.parse_args()

    config_src = pathlib.Path(args.config).resolve()
    if not config_src.exists():
        sys.exit(f"Config introuvable : {config_src}")

    # Tout doit être commité (fichiers modifiés ET nouveaux fichiers) : le commit id sert de certificat
    status = git("status", "--porcelain")
    if status and not args.dry_run:
        print("Modifications non commitées :\n" + status)
        sys.exit("Commiter toutes les modifications avant de soumettre (git add ... && git commit ...).")
    commit_id = git("rev-parse", "HEAD")

    # Copie figée de la config (chemin absolu : le job tourne dans $TMPDIR)
    (PROJECT_DIR / "configs").mkdir(exist_ok=True)
    (PROJECT_DIR / "logs").mkdir(exist_ok=True)
    stamp = time.strftime("%Y%m%d-%H%M%S")
    config_frozen = PROJECT_DIR / "configs" / f"{config_src.stem}-{stamp}-config.yml"

    job_name = config_src.stem
    job = make_job(job_name, commit_id, config_frozen, args.partition, args.time, TARGETS[args.target])

    if args.dry_run:
        print(job)
        print("(dry-run : rien n'a été soumis)")
        return

    shutil.copy(config_src, config_frozen)
    job_path = PROJECT_DIR / "logs" / f"{job_name}-{stamp}.sbatch"
    job_path.write_text(job)
    print(f"Commit {commit_id[:10]}, config figée : {config_frozen.name}")
    extra = [f"--dependency={args.dependency}"] if args.dependency else []
    subprocess.run(["sbatch", *extra, str(job_path)], check=True)
    print(f"Suivi : squeue -u $USER   |   tail -f logs/{job_name}_<JOBID>.out")


if __name__ == "__main__":
    main()
