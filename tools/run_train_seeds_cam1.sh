#!/bin/bash
# tools/run_train_seeds_cam1.sh — 8 entraînements : graines 43 et 44, caméra 1, cible falling (BCE), normalisation window,
# 4 découpages (test / validation identiques à la graine 42). Procédure inchangée (train.py).
# Le nom du checkpoint contient la graine : rien n'est écrasé.
# Usage (depuis fall-lead-time, venv activé, dans tmux) :
#   bash tools/run_train_seeds_cam1.sh
set -u
mkdir -p logs
for SEED in 43 44; do
  python3 training/train.py --data_dir data/upfall_T15 --modality 2d --camera 1 --kpts_norm window --target falling --test_subjects 2,4,15,16 --val_subjects 11 --seed $SEED > logs/train_cam1_falling_test2-4-15-16_seed$SEED.txt 2>&1
  python3 training/train.py --data_dir data/upfall_T15 --modality 2d --camera 1 --kpts_norm window --target falling --test_subjects 1,5,9,13 --val_subjects 7 --seed $SEED > logs/train_cam1_falling_test1-5-9-13_seed$SEED.txt 2>&1
  python3 training/train.py --data_dir data/upfall_T15 --modality 2d --camera 1 --kpts_norm window --target falling --test_subjects 3,6,10,14 --val_subjects 12 --seed $SEED > logs/train_cam1_falling_test3-6-10-14_seed$SEED.txt 2>&1
  python3 training/train.py --data_dir data/upfall_T15 --modality 2d --camera 1 --kpts_norm window --target falling --test_subjects 7,8,11,12,17 --val_subjects 3 --seed $SEED > logs/train_cam1_falling_test7-8-11-12-17_seed$SEED.txt 2>&1
done
echo "=== 8 entraînements terminés ==="
ls results/checkpoints/*2d-cam1-window_mamba_falling-bce*seed4[34]*best.pth
