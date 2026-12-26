#!/bin/bash
# tools/run_tuned_seeds.sh (11/11/2026) — graines 43 et 44 pour les réglages retenus sur la graine 42 :
#   LSTM lr 1e-3, dropout 0,1 ; Transformer lr 3e-4, dropout 0,1 ; Mamba : réglage par défaut (déjà entraîné).
# Les graines 43 et 44 n'ont servi à aucun choix : elles donnent une estimation sans biais de sélection.
# 2 backbones × 2 graines × 4 découpages = 16 entraînements, P à la fois (défaut 3). Puis l'évaluation.
# Usage (depuis fall-lead-time, venv, tmux) : bash tools/run_tuned_seeds.sh 2>&1 | tee logs/run_tuned_seeds.txt
set -u
P=${P:-3}
mkdir -p logs
nvidia-smi --query-gpu=name,memory.used,memory.total --format=csv
run_one() {   # $1 backbone $2 lr $3 dropout $4 graine $5 "test:val"
  local B=$1 LR=$2 DO=$3 SEED=$4 TEST=${5%%:*} VAL=${5##*:}
  local TAG=${TEST//,/-} NAME="$1-lr$2-do$3"
  if ls results/checkpoints/upfall_T15_2d-cam1-window_${NAME}_falling-bce_test${TAG}_seed${SEED}_T15_history.json >/dev/null 2>&1; then
    echo "déjà fait : $NAME test $TAG graine $SEED"; return 0; fi
  echo "$(date '+%H:%M') début $NAME test $TAG graine $SEED"
  if python3 training/train.py --data_dir data/upfall_T15 --modality 2d --camera 1 --kpts_norm window \
       --target falling --test_subjects $TEST --val_subjects $VAL --seed $SEED --backbone $B --lr $LR --dropout $DO \
       > logs/train_cam1_falling_${NAME}_test${TAG}_seed${SEED}.txt 2>&1; then
    echo "$(date '+%H:%M') fin   $NAME test $TAG graine $SEED"
  else echo "$(date '+%H:%M') ÉCHEC $NAME test $TAG graine $SEED"; fi
}
export -f run_one
for SEED in 43 44; do for C in "lstm 0.001 0.1" "transformer 0.0003 0.1"; do
  for F in "2,4,15,16:11" "1,5,9,13:7" "3,6,10,14:12" "7,8,11,12,17:3"; do echo "$C $SEED $F"; done
done; done | xargs -P "$P" -L 1 bash -c 'run_one "$0" "$1" "$2" "$3" "$4"'
echo "=== $(date '+%H:%M') entraînements terminés ; évaluation"
for SEED in 43 44; do
  SEED=$SEED MODELS="2d-cam1-window_lstm-lr0.001-do0.1_falling-bce 2d-cam1-window_transformer-lr0.0003-do0.1_falling-bce" \
    bash tools/run_cv_eval.sh 0 restcon falling-bce
done > logs/eval_tuned_seeds_detail.txt 2>&1
grep -E "^=== .*budget|Regroupé" logs/eval_tuned_seeds_detail.txt
python3 tools/compare_backbones.py --names mamba,lstm-lr0.001-do0.1,transformer-lr0.0003-do0.1 --seeds 43,44
