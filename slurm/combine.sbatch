#!/bin/bash
# Soumission d'ensemble à partir des top-20 déjà prédits (pas de GPU utile, ~5 min).
# Usage : sbatch [--dependency=afterok:<job predict>] slurm/combine.sbatch configs/ensemble_xxx.yaml
#SBATCH --job-name=combine
#SBATCH --partition=gpu_tp
#SBATCH --time=00:30:00
#SBATCH --cpus-per-task=4
#SBATCH --mem=16000
#SBATCH --exclude=tx[04-16],dani[01-17]
#SBATCH --output=/usr/users/sdim/sdim_14/projet_dl/logs/%x_%j.out
#SBATCH --error=/usr/users/sdim/sdim_14/projet_dl/logs/%x_%j.err
CONFIG=${1:?config manquante}
REQUIRE_SCRATCH=0 source /usr/users/sdim/sdim_14/projet_dl/slurm/_env.sh
echo "Commit : $(git rev-parse HEAD)   Config : $CONFIG"
uv run --no-sync python -m projet_dl.combine "$CONFIG"
echo "Fin : $(date)"
