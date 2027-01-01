#!/bin/bash
# Une PART de la prédiction du test sur une 5080 de gpu_tp (2 h max, 1 job à la fois par utilisateur), images lues
# sur le NAS. Pour quand la partition de nuit est fermée (maintenance du 31/12–1/1) ; voir PREDICT_PART dans predict.py.
# Usage : sbatch --export=ALL,PREDICT_PART=k/n slurm/predict_tp.sbatch configs/xxx.yaml   (k = 1..n)
# Enchaîner les n parts avec --dependency=afterany:<part précédente>, puis : python -m projet_dl.merge_parts config n
#SBATCH --job-name=predict_tp
#SBATCH --partition=gpu_tp
#SBATCH --time=02:00:00
#SBATCH --cpus-per-task=8
#SBATCH --mem=28000
#SBATCH --exclude=tx[00-16]
#SBATCH --output=/usr/users/sdim/sdim_14/projet_dl/logs/%x_%j.out
#SBATCH --error=/usr/users/sdim/sdim_14/projet_dl/logs/%x_%j.err
CONFIG=${1:?config manquante}
: "${PREDICT_PART:?PREDICT_PART=k/n manquant}"
REQUIRE_SCRATCH=0 source /usr/users/sdim/sdim_14/projet_dl/slurm/_env.sh
echo "Commit : $(git rev-parse HEAD)   Config : $CONFIG   Part : $PREDICT_PART"
nvidia-smi --query-gpu=name,memory.total --format=csv
uv run --no-sync python -m projet_dl.main "$CONFIG" test
echo "Fin : $(date)"
