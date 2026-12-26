#!/bin/bash
# tools/run_chaine_graine.sh — toute la chaîne d'analyse pour UNE graine (caméra 1 ; les capteurs sans checkpoint
# pour cette graine sont sautés). Sorties dans results/prevision_seed<N> (graine 42 : results/prevision, inchangé).
# Étapes :
#   1. alarme : prédictions et fichiers par vidéo (GPU, quelques minutes) ;
#   2. « quand » : états cachés et sondes (GPU au premier lancement, puis CPU) ;
#   3. contrôle de l'alarme, τ (cinématique), garantie, tête sur le modèle gelé (GPU quelques minutes), bootstrap.
# Usage (depuis fall-lead-time, venv activé, dans tmux, après run_train_seeds_cam1.sh) :
#   bash tools/run_chaine_graine.sh 43 2>&1 | tee logs/chaine_seed43.txt
#   bash tools/run_chaine_graine.sh 44 2>&1 | tee logs/chaine_seed44.txt
#   python3 tools/graines_resume.py 2>&1 | tee logs/graines_resume.txt
set -u
SEED=${1:?donner la graine, par exemple 43}
export SEED
if [ "$SEED" = "42" ]; then OUT=results/prevision; else OUT=results/prevision_seed$SEED; fi
mkdir -p "$OUT" logs
n=$(ls results/checkpoints/upfall_T15_2d-cam1-window_mamba_falling-bce_test*_seed${SEED}_T15_best.pth 2>/dev/null | wc -l)
if [ "$n" != "4" ]; then echo "[!] graine $SEED : $n checkpoint(s) caméra 1 sur 4, arrêt"; exit 1; fi

echo "=== graine $SEED : 1. alarme"
bash tools/run_cv_eval.sh 0 restcon falling-bce
echo "=== graine $SEED : 2. quand"
python3 tools/prevision_tests.py --test quand
echo "=== graine $SEED : 3. contrôle de l'alarme"
python3 tools/controle_alarme.py
echo "=== graine $SEED : 4. τ et cinématique"
python3 tools/prevision_tau.py
echo "=== graine $SEED : 5. garantie et quand agir"
python3 tools/prevision_garantie.py
echo "=== graine $SEED : 6. tête sur le modèle gelé"
python3 tools/tete_prevision.py
echo "=== graine $SEED : 7. bootstrap"
python3 tools/bootstrap_ic.py
echo "=== graine $SEED terminée : sorties dans $OUT"
