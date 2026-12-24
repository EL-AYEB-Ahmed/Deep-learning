#!/bin/bash
# Test A : vitesse d'entraînement des backbones candidats sur une RTX 5080 (dani, partition gpu_tp) (images aléatoires, ~10 min)
#SBATCH --job-name=bench_models
#SBATCH --partition=gpu_tp
#SBATCH --time=00:30:00
#SBATCH --cpus-per-task=8
#SBATCH --mem=28000
#SBATCH --exclude=tx[00-16]
#SBATCH --output=/usr/users/sdim/sdim_14/projet_dl/logs/%x_%j.out
#SBATCH --error=/usr/users/sdim/sdim_14/projet_dl/logs/%x_%j.err
export REQUIRE_SCRATCH=0
source /usr/users/sdim/sdim_14/projet_dl/slurm/_env.sh
nvidia-smi --query-gpu=name,memory.total --format=csv
uv run --no-sync python -m projet_dl.bench_models
echo "Fin : $(date)"
