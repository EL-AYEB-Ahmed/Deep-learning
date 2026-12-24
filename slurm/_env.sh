# Partie commune des petits tests : environnement Python dans $TMPDIR (jamais dans le home)
set -eu
cd /usr/users/sdim/sdim_14/projet_dl
echo "Nœud : $(hostname)   $(date)"
# REQUIRE_SCRATCH=0 pour les tests qui ne lisent pas d'images (ex. test A sur les 5080, sans /scratch)
if [ "${REQUIRE_SCRATCH:-1}" = 1 ] && [ ! -d /scratch/datasets/2026-iNaturalist/train ]; then
    echo "ERREUR : /scratch/datasets/2026-iNaturalist/train introuvable sur $(hostname)" >&2; exit 1
fi
export UV_CACHE_DIR=$TMPDIR/uv-cache
export UV_PROJECT_ENVIRONMENT=$TMPDIR/venv
export HF_HOME=$TMPDIR/hf TORCH_HOME=$TMPDIR/torch XDG_CACHE_HOME=$TMPDIR/cache
export UV_LINK_MODE=copy
export PATH=$PATH:$HOME/.local/bin
uv sync --locked --quiet
echo "Environnement prêt : $(date)"
