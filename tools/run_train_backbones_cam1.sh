#!/bin/bash
# tools/run_train_backbones_cam1.sh — 24 entraînements lancés ensemble : LSTM et Transformer × graines 42, 43, 44
# × 4 découpages, caméra 1, cible falling (BCE), normalisation window. Mêmes réglages et découpages que les
# modèles Mamba du chapitre ICAROB (tools/run_train_seeds_cam1.sh) ; seul --backbone change.
# Les entraînements tournent en parallèle sur le GPU, P à la fois (défaut 24 = tous d'un coup).
# Un entraînement déjà terminé (fichier _history.json présent) est sauté : on peut relancer après une coupure.
# Usage (depuis fall-lead-time, venv activé, dans tmux) :
#   bash tools/run_train_backbones_cam1.sh        # les 24 d'un coup
#   P=8 bash tools/run_train_backbones_cam1.sh    # 8 à la fois si la mémoire GPU ou la RAM ne suffit pas
set -u
P=${P:-24}
mkdir -p logs
nvidia-smi --query-gpu=name,memory.used,memory.total --format=csv
free -g | head -2

run_one() {   # $1 backbone, $2 graine, $3 "test:val"
  local B=$1 SEED=$2 TEST=${3%%:*} VAL=${3##*:}
  local TAG=${TEST//,/-}
  if ls results/checkpoints/*2d-cam1-window_${B}_falling-bce_test${TAG}_seed${SEED}_*history.json >/dev/null 2>&1; then
    echo "déjà fait : $B test $TAG graine $SEED"; return 0
  fi
  echo "$(date '+%H:%M') début $B test $TAG graine $SEED"
  if python3 training/train.py --data_dir data/upfall_T15 --modality 2d --camera 1 --kpts_norm window \
       --target falling --test_subjects $TEST --val_subjects $VAL --seed $SEED --backbone $B \
       > logs/train_cam1_falling_${B}_test${TAG}_seed${SEED}.txt 2>&1; then
    echo "$(date '+%H:%M') fin   $B test $TAG graine $SEED"
  else
    echo "$(date '+%H:%M') ÉCHEC $B test $TAG graine $SEED (voir logs/train_cam1_falling_${B}_test${TAG}_seed${SEED}.txt)"
  fi
}
export -f run_one

for SEED in 42 43 44; do
  for B in lstm transformer; do
    for F in "2,4,15,16:11" "1,5,9,13:7" "3,6,10,14:12" "7,8,11,12,17:3"; do
      echo "$B $SEED $F"
    done
  done
done | xargs -P "$P" -L 1 bash -c 'run_one "$0" "$1" "$2"'

echo "=== $(date '+%H:%M') terminé ==="
echo "checkpoints LSTM / Transformer caméra 1 falling : $(ls results/checkpoints/*2d-cam1-window_{lstm,transformer}_falling-bce*best.pth 2>/dev/null | wc -l) (attendu 24)"
grep -l "Error\|Traceback" logs/train_cam1_falling_{lstm,transformer}_*.txt 2>/dev/null
