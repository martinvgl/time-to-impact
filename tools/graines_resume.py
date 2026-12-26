#!/usr/bin/env python3
"""
tools/graines_resume.py — résultats de la caméra 1 sur plusieurs graines (21/10/2026).

Lit les sorties de la chaîne pour chaque graine (graine 42 : results/prevision ; autres : results/prevision_seed<N>)
et donne, pour chaque chiffre du résumé AROB :
  - la valeur pour chaque graine, la moyenne et l'écart (min–max) ;
  - pour les écarts entre prédicteurs : un bootstrap par sujet sur les 3 graines ensemble (l'erreur de chaque sujet est
    moyennée sur les graines), intervalle à 95 %, SOLIDE si l'intervalle exclut 0 (même règle que §29).
  - la part de chutes protégées à 200 ms au budget de 5 FA/h (seuil choisi sur les autres découpages), par graine.
Une graine dont un fichier manque est signalée et laissée de côté pour ce chiffre.

Usage (depuis fall-lead-time, venv activé, après tools/run_chaine_graine.sh pour 43 et 44) :
    python3 tools/graines_resume.py 2>&1 | tee logs/graines_resume.txt
Sortie : results/prevision_graines/resume_graines.csv
"""

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
for p in (ROOT / "tools", ROOT / "evaluation"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))
import controle_alarme as ca  # noqa: E402
import bootstrap_ic as bo  # noqa: E402

TOL = 1e-6
CAM = "Caméra 1 (côté)"
MODELE = "2d-cam1-window_mamba_falling-bce"
# (fichier, notre prédicteur, l'autre, tranche ; None = fichier déjà restreint à « après l'alarme »)
CHIFFRES = [
    ("quand_caméra_1.csv", "état caché", "constante", (200, 600)),
    ("quand_caméra_1.csv", "état caché", "règle triviale", (200, 600)),
    ("quand_caméra_1.csv", "état caché", "règle par type", (200, 600)),
    ("quand_caméra_1.csv", "état caché", "entrée brute", (200, 600)),
    ("quand_caméra_1.csv", "état caché", "constante médiane", (200, 600)),
    ("quand_caméra_1.csv", "état caché", "règle médiane", (200, 600)),
    ("quand_caméra_1.csv", "état caché", "constante médiane", (0, 100000)),
    ("controle_alarme_fenetres.csv", "état caché", "constante médiane", None),
    ("tau_caméra_1.csv", "état caché", "cinématique apprise", (200, 600)),
    ("tau_caméra_1.csv", "état caché", "cinématique apprise", (200, 400)),
    ("tau_caméra_1.csv", "état caché", "cinématique apprise", (0, 200)),
    ("controle_alarme_fenetres.csv", "état caché", "alarme, optimisée", None),
    ("tete_caméra_1.csv", "tête : état + cinématique", "sonde : état caché", (200, 600)),
]


def dossier(seed):
    return Path("results/prevision" if seed == 42 else f"results/prevision_seed{seed}")


def fenetres(seed, fichier, tr):
    f = dossier(seed) / fichier
    if not f.exists():
        return None
    P = pd.read_csv(f)
    if "capteur" in P.columns:
        P = P[P.capteur == CAM]
    if tr is not None:
        P = P[(P.restant_ms >= tr[0] - TOL) & (P.restant_ms < tr[1] - TOL)]
    return P


def mae(P, c):
    return float(np.mean(np.abs(P[c] - P.restant_ms)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--graines", default="42,43,44")
    ap.add_argument("--checkpoints", default="results/checkpoints")
    ap.add_argument("--suffixe", default="_refr5s_restcon")
    ap.add_argument("--budget", type=float, default=5.0)
    a = ap.parse_args()
    graines = [int(g) for g in a.graines.split(",")]
    rng = np.random.default_rng(0)
    lignes = []

    print(f"=== Caméra 1, graines {graines} : erreur absolue moyenne (ms) ; bootstrap par sujet sur les graines ensemble")
    for fichier, x, y, tr in CHIFFRES:
        lab = ("toute la chute" if tr[1] >= 100000 else f"{tr[0]}–{tr[1]} ms") if tr else "après l'alarme"
        parts, par_graine = [], {}
        for s in graines:
            P = fenetres(s, fichier, tr)
            if P is None or P.empty or x not in P or y not in P:
                print(f"    [!] graine {s} : {fichier} absent ou incomplet ({x} / {y}, {lab})")
                continue
            par_graine[s] = (mae(P, x), mae(P, y))
            parts.append(P[["subject", "restant_ms", x, y]].assign(graine=s))
        if not parts:
            continue
        r = bo.ecart(pd.concat(parts, ignore_index=True), x, y, rng)
        ex = [v[0] for v in par_graine.values()]
        ey = [v[1] for v in par_graine.values()]
        solide = r["ecart_bas"] > 0 or r["ecart_haut"] < 0
        detail = " ; ".join(f"g{s} {v[0]:.0f}/{v[1]:.0f}" for s, v in par_graine.items())
        print(f"    {x:27s} contre {y:20s} {lab:15s} moyenne {np.mean(ex):5.0f} contre {np.mean(ey):5.0f} ms "
              f"(min–max {min(ex):.0f}–{max(ex):.0f} contre {min(ey):.0f}–{max(ey):.0f}) | écart {r['ecart']:+.0f} "
              f"[{r['ecart_bas']:+.0f} ; {r['ecart_haut']:+.0f}] → {'SOLIDE' if solide else 'PAS SOLIDE'} | {detail}")
        lignes.append(dict(prevision=x, contre=y, tranche=lab, graines=len(par_graine),
                           mae_a_moy=np.mean(ex), mae_a_min=min(ex), mae_a_max=max(ex),
                           mae_b_moy=np.mean(ey), mae_b_min=min(ey), mae_b_max=max(ey),
                           ecart=r["ecart"], ecart_bas=r["ecart_bas"], ecart_haut=r["ecart_haut"], solide=solide))

    print(f"\n=== Alarme, caméra 1 : chutes protégées à 200 ms, budget {a.budget:g} FA/h (seuil choisi sur les autres découpages)")
    prot = []
    for s in graines:
        ca.SEED = s                                  # les noms de fichiers sont lus au moment de l'appel
        P = bo.protegees(a.checkpoints, MODELE, a.suffixe, a.budget)
        if P is None:
            print(f"    [!] graine {s} : fichiers par vidéo absents (lancer run_cv_eval.sh avec SEED={s})")
            continue
        prot.append(P.prot.mean())
        print(f"    graine {s} : {100 * P.prot.mean():.0f} % ({int(P.prot.sum())}/{len(P)} chutes)")
    if prot:
        print(f"    moyenne {100 * np.mean(prot):.0f} % (min–max {100 * min(prot):.0f}–{100 * max(prot):.0f} %)")
        lignes.append(dict(prevision="alarme", contre="", tranche="protégées à 200 ms", graines=len(prot),
                           mae_a_moy=100 * np.mean(prot), mae_a_min=100 * min(prot), mae_a_max=100 * max(prot)))

    out = Path("results/prevision_graines")
    out.mkdir(parents=True, exist_ok=True)
    if lignes:
        pd.DataFrame(lignes).to_csv(out / "resume_graines.csv", index=False)
    print(f"\n[i] sortie : {out}/resume_graines.csv")


if __name__ == "__main__":
    main()
