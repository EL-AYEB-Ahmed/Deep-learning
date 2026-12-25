#!/bin/bash
# Réglage de τ (logit adjustment) et test du TTA flip sur la validation, sans réentraîner (~10 min).
# Usage : sbatch slurm/calibrate.sbatch configs/baseline.yaml [checkpoint.pt]
# Tout GPU avec /scratch : 2080 Ti tx00–03 (gpu_tp, 2 h max) ou 3090.
#SBATCH --job-name=calibrate
#SBATCH --partition=gpu_tp
#SBATCH --time=01:00:00
#SBATCH --cpus-per-task=8
#SBATCH --mem=28000
#SBATCH --exclude=tx[04-16],dani[01-17]
#SBATCH --output=/usr/users/sdim/sdim_14/projet_dl/logs/%x_%j.out
#SBATCH --error=/usr/users/sdim/sdim_14/projet_dl/logs/%x_%j.err
CONFIG=${1:?config manquante}
source /usr/users/sdim/sdim_14/projet_dl/slurm/_env.sh
echo "Commit : $(git rev-parse HEAD)"
uv run --no-sync python -m projet_dl.calibrate "$CONFIG" ${2:-}
echo "Fin : $(date)"
