#!/bin/bash
# tools/run_tune_cam1.sh (11/11/2026) — réglage des trois backbones, même petite grille pour tous :
#   taux d'apprentissage {3e-4, 1e-3} × dropout {0,1 ; 0,3}, caméra 1, window, falling, graine 42, 4 découpages.
# Les réglages déjà entraînés ne sont pas refaits : Mamba et Transformer « par défaut » = (1e-3 ; 0,1), donc
# 3 réglages nouveaux pour eux ; LSTM par défaut = (1e-3 ; 0,3 entre couches, 0,1 tête), donc 4 nouveaux.
# Total : 10 réglages × 4 découpages = 40 entraînements. P à la fois (défaut 3, ≈ 1 Go de GPU chacun).
# Un entraînement terminé (_history.json présent) est sauté : on peut relancer après une coupure.
# Usage (depuis fall-lead-time, venv activé, dans tmux) :
#   bash tools/run_tune_cam1.sh 2>&1 | tee logs/run_tune.txt
set -u
P=${P:-3}
mkdir -p logs
nvidia-smi --query-gpu=name,memory.used,memory.total --format=csv

run_one() {   # $1 backbone, $2 lr, $3 dropout, $4 "test:val"
  local B=$1 LR=$2 DO=$3 TEST=${4%%:*} VAL=${4##*:}
  local TAG=${TEST//,/-} NAME="$1-lr$2-do$3"
  if ls results/checkpoints/upfall_T15_2d-cam1-window_${NAME}_falling-bce_test${TAG}_seed42_T15_history.json >/dev/null 2>&1; then
    echo "déjà fait : $NAME test $TAG"; return 0
  fi
  echo "$(date '+%H:%M') début $NAME test $TAG"
  if python3 training/train.py --data_dir data/upfall_T15 --modality 2d --camera 1 --kpts_norm window \
       --target falling --test_subjects $TEST --val_subjects $VAL --seed 42 --backbone $B --lr $LR --dropout $DO \
       > logs/train_cam1_falling_${NAME}_test${TAG}_seed42.txt 2>&1; then
    echo "$(date '+%H:%M') fin   $NAME test $TAG"
  else
    echo "$(date '+%H:%M') ÉCHEC $NAME test $TAG (voir logs/train_cam1_falling_${NAME}_test${TAG}_seed42.txt)"
  fi
}
export -f run_one

for C in "mamba 0.0003 0.1" "mamba 0.0003 0.3" "mamba 0.001 0.3" \
         "transformer 0.0003 0.1" "transformer 0.0003 0.3" "transformer 0.001 0.3" \
         "lstm 0.0003 0.1" "lstm 0.0003 0.3" "lstm 0.001 0.1" "lstm 0.001 0.3"; do
  for F in "2,4,15,16:11" "1,5,9,13:7" "3,6,10,14:12" "7,8,11,12,17:3"; do
    echo "$C $F"
  done
done | xargs -P "$P" -L 1 bash -c 'run_one "$0" "$1" "$2" "$3"'

echo "=== $(date '+%H:%M') terminé ==="
echo "checkpoints de réglage : $(ls results/checkpoints/upfall_T15_2d-cam1-window_*-lr*-do*_falling-bce_test*_seed42_T15_best.pth 2>/dev/null | wc -l) (attendu 40)"
