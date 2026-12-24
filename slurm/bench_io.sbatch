#!/bin/bash
# Mesure de vitesse de lecture /scratch vs NAS (lecture seule, ~15 min, pas de GPU utilisé).
# Cible sh10–sh16 (GTX 1080 Ti inutilisables pour l'entraînement, mais elles ont /scratch).
#SBATCH --job-name=bench_io
#SBATCH --partition=gpu_prod_long
#SBATCH --time=00:30:00
#SBATCH --cpus-per-task=8
#SBATCH --exclude=sh[00-09],sh[17-22],tx[00-16],dani[01-17]
#SBATCH --output=/usr/users/sdim/sdim_14/projet_dl/logs/%x_%j.out
#SBATCH --error=/usr/users/sdim/sdim_14/projet_dl/logs/%x_%j.err

set -u
cd /usr/users/sdim/sdim_14/projet_dl
echo "Nœud : $(hostname)   $(date)"
lsblk -d -o NAME,ROTA,SIZE,MODEL
df -h /tmp /scratch
# python3 système, bibliothèque standard uniquement : rien à installer
python3 src/projet_dl/bench_io.py --files-per-test 3000 --max-seconds 150
echo "Fin : $(date)"
