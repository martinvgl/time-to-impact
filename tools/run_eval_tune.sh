#!/bin/bash
# tools/run_eval_tune.sh (11/11/2026) — évalue les 10 réglages (protocole du chapitre : contrôleur RESTCON, réfractaire
# 5 s, strict), puis choisit le réglage de chaque découpage sans regarder son test (tools/tune_select.py).
# GPU quelques minutes (inférence), puis CPU.
# Usage : bash tools/run_eval_tune.sh 2>&1 | tee logs/eval_tune.txt
set -u
M=""
for N in mamba-lr0.0003-do0.1 mamba-lr0.0003-do0.3 mamba-lr0.001-do0.3 \
         transformer-lr0.0003-do0.1 transformer-lr0.0003-do0.3 transformer-lr0.001-do0.3 \
         lstm-lr0.0003-do0.1 lstm-lr0.0003-do0.3 lstm-lr0.001-do0.1 lstm-lr0.001-do0.3; do
  M="$M 2d-cam1-window_${N}_falling-bce"
done
SEED=42 MODELS="$M" bash tools/run_cv_eval.sh 0 restcon falling-bce > logs/eval_tune_detail.txt 2>&1
grep -E "^=== .*budget|Regroupé" logs/eval_tune_detail.txt
python3 tools/tune_select.py
