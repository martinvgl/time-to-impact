#!/bin/bash
# tools/run_chaine_tti.sh — la chaîne d'analyse du papier (run_chaine_graine.sh), inchangée, appliquée aux modèles
# entraînés avec la perte tti (results/checkpoints_tti). Sorties dans results/tti/ : rien n'écrase les résultats du papier.
# Usage (depuis fall-lead-time, venv activé, dans tmux) :
#   bash tools/run_chaine_tti.sh 42 2>&1 | tee logs/chaine_tti_seed42.txt     (puis 43, 44)
set -u
SEED=${1:?donner la graine, par exemple 42}
export SEED
CKD=results/checkpoints_tti
OUT=results/tti/prevision_seed$SEED
mkdir -p "$OUT" logs results/tti
n=$(ls $CKD/upfall_T15_2d-cam1-window_mamba_falling-bce_test*_seed${SEED}_T15_best.pth 2>/dev/null | wc -l)
if [ "$n" != "4" ]; then echo "[!] graine $SEED : $n checkpoint(s) sur 4 dans $CKD, arrêt"; exit 1; fi

# copie de run_cv_eval.sh qui lit $CKD et écrit les fichiers regroupés dans results/tti/
sed -e "s|^CK=results/checkpoints\$|CK=$CKD|" -e "s|results/pool_|results/tti/pool_|g" \
    tools/run_cv_eval.sh > tools/.run_cv_eval_tti.sh
grep -q "^CK=$CKD" tools/.run_cv_eval_tti.sh || { echo "[!] run_cv_eval.sh : ligne CK= introuvable, arrêt"; exit 1; }

echo "=== graine $SEED : 1. alarme";               bash tools/.run_cv_eval_tti.sh 0 restcon falling-bce
echo "=== graine $SEED : 2. quand";                python3 tools/prevision_tests.py --test quand --checkpoints $CKD --out $OUT
echo "=== graine $SEED : 3. contrôle de l'alarme"; python3 tools/controle_alarme.py --checkpoints $CKD --prevision $OUT
echo "=== graine $SEED : 4. τ et cinématique";     python3 tools/prevision_tau.py --checkpoints $CKD --out $OUT
echo "=== graine $SEED : 5. garantie";             python3 tools/prevision_garantie.py --checkpoints $CKD --prevision $OUT
echo "=== graine $SEED : 6. tête";                 python3 tools/tete_prevision.py --checkpoints $CKD --out $OUT
echo "=== graine $SEED : 7. bootstrap";            python3 tools/bootstrap_ic.py --checkpoints $CKD --prevision $OUT
echo "=== graine $SEED : 8. fusion temporelle";    python3 tools/fusion_temporelle.py --checkpoints $CKD --prevision $OUT
echo "=== graine $SEED terminée : sorties dans $OUT"
