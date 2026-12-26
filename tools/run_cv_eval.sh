#!/bin/bash
# tools/run_cv_eval.sh — évaluation de la validation croisée (4 découpages × capteurs), puis regroupement.
# Les prédictions déjà en cache ne sont pas recalculées.
#
# Usage (depuis fall-lead-time, venv activé) :
#   bash tools/run_cv_eval.sh 0 restcon falling-bce 2>&1 | tee logs/cv_eval_restcon_falling.txt
#   bash tools/run_cv_eval.sh 0 restcon ramp-mse    2>&1 | tee logs/cv_eval_restcon_ramp.txt
#   bash tools/run_cv_eval.sh 0 grid falling-bce    (ancienne grille θ, h, k)
#
#   1er argument : tolérance avant le début annoté (s), 0 = strict (règle principale)
#   2e argument  : grid (θ, h, k) ou restcon (contrôleur de RESTCON, protocole principal décidé le 16/10)
#   3e argument  : cible dans le nom du checkpoint (falling-bce ou ramp-mse)
#
# Mode restcon (décisions du 16/10/2026) : contrôleur RESTCON + période réfractaire de 5 s ;
#   - front complet (seuil haut balayé) et point 0,65 / 0,35 « sans réglage » (pool_folds.py --point) ;
#   - résultat à 5 FA/h, seuil de chaque découpage choisi sur les 3 autres découpages (budget_point.py,
#     décidé le 16/10). Le choix sur le sujet de validation (pareto.py --split val, budget_point.py --choix val)
#     reste possible mais demande une inférence GPU ; il a échoué le 16/10 faute de mémoire GPU libre.
# Les modèles dont le checkpoint n'existe pas sont sautés.

PRE=${1:-0}
CTRL=${2:-restcon}
CIBLE=${3:-falling-bce}
# MODELS peut être donné en variable d'environnement (10/11 : comparaison des backbones, caméra 1) :
#   MODELS="2d-cam1-window_mamba_falling-bce 2d-cam1-window_lstm_falling-bce 2d-cam1-window_transformer_falling-bce"
MODELS=${MODELS:-"2d-cam1-window_mamba_${CIBLE} 2d-cam2-window_mamba_${CIBLE} imu-Belt-norm_mamba_${CIBLE} imu-Belt-calib_mamba_${CIBLE}"}
TAGS="test2-4-15-16 test1-5-9-13 test3-6-10-14 test7-8-11-12-17"
CK=results/checkpoints
SEED=${SEED:-42}                     # graine des modèles (variable d'environnement, 42 par défaut)
if [ "$SEED" = "42" ]; then SG=""; else SG="_seed${SEED}"; fi

if [ "$PRE" = "0" ]; then SUF=""; else SUF="_pre${PRE}s"; fi
SUF="${SUF}_refr5s"
if [ "$CTRL" = "restcon" ]; then SUF="${SUF}_restcon"; fi

for m in $MODELS; do
  for t in $TAGS; do
    c=$CK/upfall_T15_${m}_${t}_seed${SEED}_T15_best.pth
    if [ ! -f "$c" ]; then continue; fi
    echo "--- $m $t (pre_s $PRE, contrôleur $CTRL)"
    python3 evaluation/pareto.py --refractory_s 5 --pre_s "$PRE" --controller "$CTRL" --checkpoint "$c" > /dev/null
  done
done

echo "=== évaluations par découpage terminées (pre_s $PRE, contrôleur $CTRL, cible $CIBLE) ==="
for m in $MODELS; do
  g="$CK/upfall_T15_${m}_test*_seed${SEED}_T15_best${SUF}_par_video.csv"
  if ! ls $g > /dev/null 2>&1; then continue; fi
  if [ "$CTRL" = "restcon" ]; then
    python3 evaluation/pool_folds.py --nom "$m (front + point 0,65 / 0,35 sans réglage)" --point 0.65,0.30,3 \
      --out "results/pool_${m}${SUF}${SG}" --glob "$g"
    python3 evaluation/budget_point.py --nom "$m" --budget 5 --choix autres --test_glob "$g"
  else
    python3 evaluation/pool_folds.py --nom "$m" --out "results/pool_${m}${SUF}${SG}" --glob "$g"
  fi
done