#!/bin/bash
# tools/run_train_imu_calib.sh — 8 entraînements IMU ceinture calibrée (flt/imu_calib.py, --imu_feats calib),
# cibles falling et ramp_impact, 4 découpages. Procédure RESTCON inchangée (train.py).
# Usage (depuis fall-lead-time, venv activé, dans tmux) :  bash tools/run_train_imu_calib.sh

python3 training/train.py --data_dir data/upfall_T15 --modality imu --sites Belt --imu_feats calib --target falling --test_subjects 2,4,15,16 --val_subjects 11 --seed 42 > logs/train_imu_calib_falling_test2-4-15-16.txt 2>&1
python3 training/train.py --data_dir data/upfall_T15 --modality imu --sites Belt --imu_feats calib --target falling --test_subjects 1,5,9,13 --val_subjects 7 --seed 42 > logs/train_imu_calib_falling_test1-5-9-13.txt 2>&1
python3 training/train.py --data_dir data/upfall_T15 --modality imu --sites Belt --imu_feats calib --target falling --test_subjects 3,6,10,14 --val_subjects 12 --seed 42 > logs/train_imu_calib_falling_test3-6-10-14.txt 2>&1
python3 training/train.py --data_dir data/upfall_T15 --modality imu --sites Belt --imu_feats calib --target falling --test_subjects 7,8,11,12,17 --val_subjects 3 --seed 42 > logs/train_imu_calib_falling_test7-8-11-12-17.txt 2>&1
python3 training/train.py --data_dir data/upfall_T15 --modality imu --sites Belt --imu_feats calib --target ramp_impact --test_subjects 2,4,15,16 --val_subjects 11 --seed 42 > logs/train_imu_calib_ramp_impact_test2-4-15-16.txt 2>&1
python3 training/train.py --data_dir data/upfall_T15 --modality imu --sites Belt --imu_feats calib --target ramp_impact --test_subjects 1,5,9,13 --val_subjects 7 --seed 42 > logs/train_imu_calib_ramp_impact_test1-5-9-13.txt 2>&1
python3 training/train.py --data_dir data/upfall_T15 --modality imu --sites Belt --imu_feats calib --target ramp_impact --test_subjects 3,6,10,14 --val_subjects 12 --seed 42 > logs/train_imu_calib_ramp_impact_test3-6-10-14.txt 2>&1
python3 training/train.py --data_dir data/upfall_T15 --modality imu --sites Belt --imu_feats calib --target ramp_impact --test_subjects 7,8,11,12,17 --val_subjects 3 --seed 42 > logs/train_imu_calib_ramp_impact_test7-8-11-12-17.txt 2>&1
echo "=== 8 entraînements IMU terminés ==="
