#!/bin/bash
# Option A : variantes de présentation de l'image au test (centre / entier / 3 crops, avec miroir), sur la validation.
# Job court -> 2080 Ti (gpu_tp), jamais sur 3090. ~30-60 min selon le modèle.
# Usage : sbatch slurm/eval_modes.sbatch configs/eva02_base.yaml [checkpoint.pt]
#SBATCH --job-name=eval_modes
#SBATCH --partition=gpu_tp
#SBATCH --time=02:00:00
#SBATCH --cpus-per-task=8
#SBATCH --mem=28000
#SBATCH --exclude=tx[04-16],dani[01-17]
#SBATCH --output=/usr/users/sdim/sdim_14/projet_dl/logs/%x_%j.out
#SBATCH --error=/usr/users/sdim/sdim_14/projet_dl/logs/%x_%j.err
CONFIG=${1:?config manquante}
source /usr/users/sdim/sdim_14/projet_dl/slurm/_env.sh
echo "Commit : $(git rev-parse HEAD)   Config : $CONFIG"
uv run --no-sync python -m projet_dl.eval_modes "$CONFIG" ${2:-}
echo "Fin : $(date)"
