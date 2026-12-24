#!/bin/bash
# Prédiction des 1 371 810 images de test -> CSV Kaggle (tout GPU avec /scratch : 3090 sh01–09, 3080 sh00, 2080 Ti tx00–03 ; images lues depuis /scratch triées par inode).
# Usage : sbatch slurm/predict.sbatch configs/baseline.yaml [checkpoint.pt]
#SBATCH --job-name=predict
#SBATCH --partition=gpu_prod_long
#SBATCH --time=04:00:00
#SBATCH --cpus-per-task=8
#SBATCH --mem=28000
#SBATCH --exclude=sh[10-22],tx[04-16],dani[01-17]
#SBATCH --output=/usr/users/sdim/sdim_14/projet_dl/logs/%x_%j.out
#SBATCH --error=/usr/users/sdim/sdim_14/projet_dl/logs/%x_%j.err
CONFIG=${1:?config manquante}
CKPT=${2:-}
source /usr/users/sdim/sdim_14/projet_dl/slurm/_env.sh
echo "Commit : $(git rev-parse HEAD)   Config : $CONFIG   Checkpoint : ${CKPT:-best_model.pt du run}"
nvidia-smi --query-gpu=name,memory.total --format=csv
if [ -n "$CKPT" ]; then
    uv run --no-sync python -m projet_dl.main "$CONFIG" test /scratch/datasets/2026-iNaturalist/test "$CKPT"
else
    uv run --no-sync python -m projet_dl.main "$CONFIG" test
fi
echo "Fin : $(date)"
