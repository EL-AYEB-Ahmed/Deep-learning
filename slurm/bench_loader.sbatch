#!/bin/bash
# Test B : copie /scratch -> SSD puis vitesse du DataLoader sans modèle (CPU seulement, ~10 min).
# sh10–sh16 : même CPU (Xeon W-2125, 4 cœurs / 8 threads) que les 3090 sh01–sh09, GPU inutile ici.
#SBATCH --job-name=bench_loader
#SBATCH --partition=gpu_prod_long
#SBATCH --time=00:30:00
#SBATCH --cpus-per-task=8
#SBATCH --mem=28000
#SBATCH --exclude=sh[00-09],sh[17-22],tx[00-16],dani[01-17]
#SBATCH --output=/usr/users/sdim/sdim_14/projet_dl/logs/%x_%j.out
#SBATCH --error=/usr/users/sdim/sdim_14/projet_dl/logs/%x_%j.err
source /usr/users/sdim/sdim_14/projet_dl/slurm/_env.sh
lsblk -d -o NAME,ROTA,MODEL; df -h /tmp
uv run --no-sync python -m projet_dl.bench_loader
echo "Fin : $(date)"
