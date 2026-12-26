#!/bin/bash
# tools/run_controller_variants.sh — même modèles, autre couche de décision (19/10/2026). Pas d'entraînement, CPU.
# Question : le retard du contrôleur RESTCON (~145 ms sur une rampe : EMA 0,3 + anti-rebond 3 frames)
# peut-il être compensé sans perdre sa robustesse au bruit ?
#   V1 = RESTCON + compensation d'avance de phase de 145 ms (la décision regarde où va r, pas seulement où il est)
#   V2 = sans lissage ni anti-rebond (le plus rapide, le plus sensible au bruit)
# Comparé à V0 = RESTCON (déjà calculé). Mêmes règles : réfractaire 5 s, strict, budget 5 FA/h choisi sur les autres découpages.
# Usage (depuis fall-lead-time, venv activé) :  bash tools/run_controller_variants.sh 2>&1 | tee logs/cv_eval_controleurs.txt

CK=results/checkpoints
TAGS="test2-4-15-16 test1-5-9-13 test3-6-10-14 test7-8-11-12-17"
for m in 2d-cam1-window_mamba_ramp_impact-mse 2d-cam2-window_mamba_ramp_impact-mse 2d-cam1-window_mamba_falling-bce 2d-cam2-window_mamba_falling-bce; do
  for t in $TAGS; do
    c=$CK/upfall_T15_${m}_${t}_seed42_T15_best.pth
    if [ ! -f "$c" ]; then continue; fi
    echo "--- $m $t"
    python3 evaluation/pareto.py --refractory_s 5 --controller restcon --alpha 0.3 --debounce 3 --lead_ms 145 --checkpoint "$c" > /dev/null
    python3 evaluation/pareto.py --refractory_s 5 --controller restcon --alpha 1 --debounce 1 --checkpoint "$c" > /dev/null
  done
  echo "=================== $m : V1 = RESTCON + avance de phase 145 ms ==================="
  g="$CK/upfall_T15_${m}_test*_seed42_T15_best_refr5s_restcon_a0.3_k3_lead145_par_video.csv"
  python3 evaluation/pool_folds.py --nom "$m V1" --point 0.65,0.30,3 --out "results/pool_${m}_restcon_lead145" --glob "$g"
  python3 evaluation/budget_point.py --nom "$m V1" --budget 5 --choix autres --test_glob "$g"
  echo "=================== $m : V2 = sans lissage ni anti-rebond ==================="
  g="$CK/upfall_T15_${m}_test*_seed42_T15_best_refr5s_restcon_a1_k1_lead0_par_video.csv"
  python3 evaluation/pool_folds.py --nom "$m V2" --point 0.65,0.30,1 --out "results/pool_${m}_restcon_a1_k1" --glob "$g"
  python3 evaluation/budget_point.py --nom "$m V2" --budget 5 --choix autres --test_glob "$g"
done
