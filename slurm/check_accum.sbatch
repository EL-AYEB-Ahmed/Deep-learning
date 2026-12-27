#!/bin/bash
# Test de l'accumulation de gradient (~5 min, job court : pas de 3090).
#SBATCH --job-name=check_accum
#SBATCH --partition=gpu_tp,gpu_prod_night
#SBATCH --time=00:20:00
#SBATCH --cpus-per-task=4
#SBATCH --mem=8000
#SBATCH --exclude=sh[00-22]
#SBATCH --output=/usr/users/sdim/sdim_14/projet_dl/logs/%x_%j.out
#SBATCH --error=/usr/users/sdim/sdim_14/projet_dl/logs/%x_%j.err
REQUIRE_SCRATCH=0 source /usr/users/sdim/sdim_14/projet_dl/slurm/_env.sh
echo "Commit : $(git rev-parse HEAD)"
uv run --no-sync python -m projet_dl.check_accum
echo "Fin : $(date)"
