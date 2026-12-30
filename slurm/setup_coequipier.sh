#!/bin/bash
# Prépare un clone de la branche « ahmed » sur le compte DCE d'un coéquipier, pour qu'il entraîne / prédise avec
# notre code et NOTRE découpage de validation, sur ses propres quotas GPU.
#
#   git clone -b ahmed git@gitlab-research.centralesupelec.fr:emile.andrieu/projet_dl.git ~/projet_dl_equipe
#   cd ~/projet_dl_equipe && bash slurm/setup_coequipier.sh
#
# Ce que fait le script (sur la frontale, ~30 à 60 min à cause du listage des 6 M d'images sur le NAS) :
#   1. crée une branche locale « coequipier-$USER » (à ne pas pousser sur « ahmed ») ;
#   2. remplace le chemin de notre dossier, écrit en dur dans les configs et les scripts Slurm, par celui de ce clone,
#      et le commite localement (les jobs utilisent le commit courant) ;
#   3. recrée data/train_index.csv (non versionné) = toutes les images du train SAUF notre validation
#      (src/projet_dl/make_train_index.py ; pas build_index.py, qui retirerait une autre validation).
# Aucune image n'est copiée : on ne fait que lister les noms de fichiers.
set -e
NEW=$(cd "$(dirname "$0")/.." && pwd)
OLD=/usr/users/sdim/sdim_14/projet_dl
cd "$NEW"
[ "$NEW" != "$OLD" ] || { echo "ERREUR : à lancer dans le clone du coéquipier, pas dans $OLD" >&2; exit 1; }
git diff --quiet && git diff --cached --quiet || { echo "ERREUR : le clone a des modifications non commitées" >&2; exit 1; }

git switch -c "coequipier-$USER" 2>/dev/null || git switch "coequipier-$USER"
grep -rl "$OLD" configs slurm submit-slurm.py | xargs -r sed -i "s#$OLD#$NEW#g"
mkdir -p logs runs data
git add configs slurm submit-slurm.py
# Commit local seulement : si git ne connaît pas encore l'identité de l'utilisateur, on prend son nom de compte.
ID=(); git config user.email >/dev/null || ID=(-c user.name="$USER" -c user.email="$USER@$(hostname -d 2>/dev/null || echo dce)")
git "${ID[@]}" commit -qm "Chemins de ce clone ($NEW), compte $USER" || echo "(chemins déjà adaptés)"
echo "Chemins adaptés : $(grep -rl "$NEW" configs slurm submit-slurm.py | wc -l) fichiers"

python3 src/projet_dl/make_train_index.py --root /mounts/datasets/datasets/2026-iNaturalist
git diff --quiet -- splits || { echo "ERREUR : splits/ a été modifié" >&2; exit 1; }
echo "Prêt. Entraînement de nuit : sbatch slurm/train_night.sbatch configs/caformer_s36_in22k.yaml"
