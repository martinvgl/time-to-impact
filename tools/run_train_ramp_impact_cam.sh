#!/bin/bash
# tools/run_train_ramp_impact_cam.sh — 8 entraînements : rampe ancrée sur l'impact physique (ramp_impact, 17/10), frames après l'impact ignorées, normalisation window,
# caméras 1 et 2, 4 découpages (test / validation). Procédure RESTCON inchangée (train.py).
# Un entraînement après l'autre ; chaque log dans logs/.
# Usage (depuis fall-lead-time, venv activé, dans tmux) :  bash tools/run_train_ramp_impact_cam.sh

python3 training/train.py --data_dir data/upfall_T15 --modality 2d --camera 1 --kpts_norm window --target ramp_impact --test_subjects 2,4,15,16 --val_subjects 11 --seed 42 > logs/train_cam1_ramp_impact_test2-4-15-16.txt 2>&1
python3 training/train.py --data_dir data/upfall_T15 --modality 2d --camera 1 --kpts_norm window --target ramp_impact --test_subjects 1,5,9,13 --val_subjects 7 --seed 42 > logs/train_cam1_ramp_impact_test1-5-9-13.txt 2>&1
python3 training/train.py --data_dir data/upfall_T15 --modality 2d --camera 1 --kpts_norm window --target ramp_impact --test_subjects 3,6,10,14 --val_subjects 12 --seed 42 > logs/train_cam1_ramp_impact_test3-6-10-14.txt 2>&1
python3 training/train.py --data_dir data/upfall_T15 --modality 2d --camera 1 --kpts_norm window --target ramp_impact --test_subjects 7,8,11,12,17 --val_subjects 3 --seed 42 > logs/train_cam1_ramp_impact_test7-8-11-12-17.txt 2>&1
python3 training/train.py --data_dir data/upfall_T15 --modality 2d --camera 2 --kpts_norm window --target ramp_impact --test_subjects 2,4,15,16 --val_subjects 11 --seed 42 > logs/train_cam2_ramp_impact_test2-4-15-16.txt 2>&1
python3 training/train.py --data_dir data/upfall_T15 --modality 2d --camera 2 --kpts_norm window --target ramp_impact --test_subjects 1,5,9,13 --val_subjects 7 --seed 42 > logs/train_cam2_ramp_impact_test1-5-9-13.txt 2>&1
python3 training/train.py --data_dir data/upfall_T15 --modality 2d --camera 2 --kpts_norm window --target ramp_impact --test_subjects 3,6,10,14 --val_subjects 12 --seed 42 > logs/train_cam2_ramp_impact_test3-6-10-14.txt 2>&1
python3 training/train.py --data_dir data/upfall_T15 --modality 2d --camera 2 --kpts_norm window --target ramp_impact --test_subjects 7,8,11,12,17 --val_subjects 3 --seed 42 > logs/train_cam2_ramp_impact_test7-8-11-12-17.txt 2>&1
echo "=== 8 entraînements terminés ==="
