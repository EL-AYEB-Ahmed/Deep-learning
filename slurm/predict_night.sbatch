#!/bin/bash
# Prédiction du test sur un nœud de NUIT (gpu_prod_night : 5080 dani / 2080 Ti tx09–16, 12 h max), images lues
# directement sur le NAS (8 workers en parallèle, ~1000 fichiers/s : suffisant pour une prédiction).
# Pour les prédictions longues (3 recadrages = 3x plus de calcul) : pas de 3090, et plus de place que les 2 h de gpu_tp.
# La config doit avoir test.image_dir sur le NAS. Usage : sbatch slurm/predict_night.sbatch configs/xxx_3crops.yaml
#SBATCH --job-name=predict_night
#SBATCH --partition=gpu_prod_night
#SBATCH --time=10:00:00
#SBATCH --cpus-per-task=8
#SBATCH --mem=28000
#SBATCH --output=/usr/users/sdim/sdim_14/projet_dl/logs/%x_%j.out
#SBATCH --error=/usr/users/sdim/sdim_14/projet_dl/logs/%x_%j.err
CONFIG=${1:?config manquante}
REQUIRE_SCRATCH=0 source /usr/users/sdim/sdim_14/projet_dl/slurm/_env.sh
echo "Commit : $(git rev-parse HEAD)   Config : $CONFIG"
nvidia-smi --query-gpu=name,memory.total --format=csv
uv run --no-sync python -m projet_dl.main "$CONFIG" test
echo "Fin : $(date)"
