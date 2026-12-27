#!/bin/bash
# Analyse des erreurs sur la validation + sauvegarde de <run>/val_logits.npy (nécessaire à ensemble.py), ~10-20 min.
# Usage : sbatch slurm/analyze.sbatch configs/eva02_base.yaml [checkpoint.pt]
#SBATCH --job-name=analyze
#SBATCH --partition=gpu_tp
#SBATCH --time=01:00:00
#SBATCH --cpus-per-task=8
#SBATCH --mem=28000
#SBATCH --exclude=tx[04-16],dani[01-17]
#SBATCH --output=/usr/users/sdim/sdim_14/projet_dl/logs/%x_%j.out
#SBATCH --error=/usr/users/sdim/sdim_14/projet_dl/logs/%x_%j.err
CONFIG=${1:?config manquante}
source /usr/users/sdim/sdim_14/projet_dl/slurm/_env.sh
echo "Commit : $(git rev-parse HEAD)   Config : $CONFIG"
uv run --no-sync python -m projet_dl.analyze_errors "$CONFIG" ${2:-}
echo "Fin : $(date)"
