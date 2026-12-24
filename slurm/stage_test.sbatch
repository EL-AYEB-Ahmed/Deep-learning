#!/bin/bash
# Petit test de stage_data.py : copie de 50 % de quelques classes vers $TMPDIR, mesure de la vitesse (CPU seulement).
#SBATCH --job-name=stage_test
#SBATCH --partition=gpu_prod_long
#SBATCH --time=00:40:00
#SBATCH --cpus-per-task=8
#SBATCH --mem=28000
#SBATCH --nodelist=sh14
#SBATCH --output=/usr/users/sdim/sdim_14/projet_dl/logs/%x_%j.out
#SBATCH --error=/usr/users/sdim/sdim_14/projet_dl/logs/%x_%j.err
source /usr/users/sdim/sdim_14/projet_dl/slurm/_env.sh
uv run --no-sync python -m projet_dl.stage_data configs/baseline.yaml --fraction 0.5 --max-classes 60
du -sh $TMPDIR/inat; find $TMPDIR/inat/train -type f | wc -l; head -3 $TMPDIR/inat/train_index.csv
echo "Fin : $(date)"
