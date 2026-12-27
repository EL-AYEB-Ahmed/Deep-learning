#!/bin/bash
# Pic de mémoire GPU d'un entraînement (images aléatoires, pas besoin de /scratch), ~10-15 min.
# Job court : jamais sur les 3090. N'importe quel GPU récent libre (2080 Ti, 5080).
# Usage : sbatch slurm/bench_memory.sbatch configs/eva02_base_ft40.yaml 32 64
#SBATCH --job-name=bench_memory
#SBATCH --partition=gpu_tp,gpu_prod_night
#SBATCH --time=00:30:00
#SBATCH --cpus-per-task=4
#SBATCH --mem=16000
#SBATCH --exclude=sh[00-22]
#SBATCH --output=/usr/users/sdim/sdim_14/projet_dl/logs/%x_%j.out
#SBATCH --error=/usr/users/sdim/sdim_14/projet_dl/logs/%x_%j.err
CONFIG=${1:?config manquante}
shift
REQUIRE_SCRATCH=0 source /usr/users/sdim/sdim_14/projet_dl/slurm/_env.sh
echo "Commit : $(git rev-parse HEAD)   Config : $CONFIG"
uv run --no-sync python -m projet_dl.bench_memory "$CONFIG" "$@"
echo "Fin : $(date)"
