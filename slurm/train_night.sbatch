#!/bin/bash
# Entraînement de NUIT (gpu_prod_night : 5080 dani / 2080 Ti tx09–16, 12 h max) sur des nœuds SANS /scratch :
# les images sont copiées depuis le NAS (~1180 fichiers/s, mesuré par bench_io) vers le SSD du nœud.
# Utilise la MÊME config et le MÊME dossier de run que l'entraînement sur 3090 : le job suivant (3090)
# reprend automatiquement depuis last.pt. Seuls changent, pour ce job : la source des images (NAS),
# la fraction copiée (selon la place libre), batch 32 x 2 (accumulation, 64 ne tient pas sur 11 Go ; data.night_batch_size
# pour un batch plus petit) et max_hours.
# Usage : sbatch slurm/train_night.sbatch configs/vit_b_clip_laion2b.yaml
#SBATCH --job-name=night
#SBATCH --partition=gpu_prod_night
#SBATCH --time=10:00:00
#SBATCH --cpus-per-task=8
#SBATCH --mem=28000
#SBATCH --output=/usr/users/sdim/sdim_14/projet_dl/logs/%x_%j.out
#SBATCH --error=/usr/users/sdim/sdim_14/projet_dl/logs/%x_%j.err
set -e
# Images copiées sur le SSD du nœud : effacées explicitement en fin de job (même en cas d'erreur),
# en plus de l'effacement automatique de $TMPDIR par le cluster. Aucune copie ne doit survivre au job.
trap 'rm -rf "$TMPDIR/inat"' EXIT
CONFIG=${1:?config manquante}
PROJECT_DIR=/usr/users/sdim/sdim_14/projet_dl
NAS=/mounts/datasets/datasets/2026-iNaturalist
echo "Job $SLURM_JOB_ID sur $(hostname), démarré le $(date)"
[ -d $NAS/train ] || { echo "ERREUR : $NAS/train introuvable" >&2; exit 1; }
export UV_CACHE_DIR=$TMPDIR/uv-cache HF_HOME=$TMPDIR/hf TORCH_HOME=$TMPDIR/torch XDG_CACHE_HOME=$TMPDIR/cache
export UV_LINK_MODE=copy PATH=$PATH:$HOME/.local/bin
COMMIT=$(git -C $PROJECT_DIR rev-parse HEAD)
echo "Commit : $COMMIT"
mkdir -p $TMPDIR/code
rsync -r --exclude logs --exclude runs --exclude data --exclude .venv --exclude wandb $PROJECT_DIR/ $TMPDIR/code
cd $TMPDIR/code && git checkout --quiet $COMMIT
nvidia-smi --query-gpu=name,memory.total --format=csv
df -h $TMPDIR
uv sync --locked --quiet
# Config de ce job : fraction copiée selon la place libre (31 Ko/image, 6,06 M images, 12 Go de marge)
FREE_GB=$(df -BG --output=avail $TMPDIR | tail -1 | tr -dc 0-9)
uv run --no-sync python - "$CONFIG" "$FREE_GB" "$NAS" "$TMPDIR/config_night.yaml" <<'PY'
import sys, yaml
src, free_gb, nas, out = sys.argv[1], float(sys.argv[2]), sys.argv[3], sys.argv[4]
c = yaml.safe_load(open(src))
frac = min(c["data"].get("stage_fraction", 0.5), (free_gb - 12) / 188)
if frac < 0.1:
    sys.exit(f"ERREUR : seulement {free_gb:.0f} Go libres dans $TMPDIR, trop peu pour copier 10 % du train")
# Batch de nuit : 32 par défaut ; data.night_batch_size pour les grandes résolutions (16 Go des 5080).
# L'accumulation garde 64 images par mise à jour des poids, comme le run 3090.
bs = int(c["data"].get("night_batch_size", 32))
c["data"].update(root=nas, stage_fraction=round(frac, 3), batch_size=bs)
c["optim"]["grad_accum_steps"] = max(1, 64 // bs)
c["max_hours"] = 9.4
yaml.safe_dump(c, open(out, "w"), sort_keys=False, allow_unicode=True)
print(f"Config de nuit : {free_gb:.0f} Go libres -> stage_fraction {frac:.3f}, batch {bs} x {max(1, 64 // bs)}, max_hours 9.4, images du NAS")
PY
cp $TMPDIR/config_night.yaml $PROJECT_DIR/logs/night_${SLURM_JOB_ID}_config.yaml
echo "Entraînement : $(date)"
uv run --no-sync python -m projet_dl.main $TMPDIR/config_night.yaml train
echo "Fin : $(date)"
