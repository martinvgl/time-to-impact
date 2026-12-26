#!/bin/bash
# tools/run_train_tti_cam1.sh — 12 entraînements : caméra 1, falling + perte auxiliaire tti, 4 découpages × 3 graines.
# Ordre : graine 42 sur les 4 découpages d'abord (de quoi décider seul si le temps manque), puis 43, puis 44.
# Checkpoints dans results/checkpoints_tti (les modèles du papier, dans results/checkpoints, ne sont pas touchés).
# Usage (depuis fall-lead-time, venv activé, dans tmux) :
#   bash tools/run_train_tti_cam1.sh 2>&1 | tee logs/train_tti.txt
set -u
mkdir -p logs results/checkpoints_tti
LAMBDA=${LAMBDA:-1.0}
for SEED in 42 43 44; do
  for SPLIT in "2,4,15,16 11" "1,5,9,13 7" "3,6,10,14 12" "7,8,11,12,17 3"; do
    set -- $SPLIT
    TAG=$(echo "$1" | tr ',' '-')
    echo "=== $(date '+%H:%M') graine $SEED, test $1"
    python3 training/train_tti.py --data_dir data/upfall_T15 --camera 1 --test_subjects "$1" --val_subjects "$2" \
      --seed $SEED --lambda_tti "$LAMBDA" > logs/train_tti_cam1_test${TAG}_seed${SEED}.txt 2>&1 \
      || echo "[!] échec : voir logs/train_tti_cam1_test${TAG}_seed${SEED}.txt"
    tail -1 logs/train_tti_cam1_test${TAG}_seed${SEED}.txt
  done
done
echo "=== $(date '+%H:%M') 12 entraînements terminés"
ls results/checkpoints_tti/*_best.pth
