#!/usr/bin/env python3
"""
tools/fusion_temporelle.py — fusion causale des prévisions successives (correctif 3, novembre 2026). CPU seulement.

Idée : le vrai temps restant baisse exactement de 1 ms par ms. Une prévision faite il y a a ms, moins a, est donc
une prévision de MAINTENANT. On moyenne la prévision courante et les précédentes ainsi décalées, avec un poids qui
diminue de moitié toutes les h ms (h = 0 : pas de fusion). Seules les fenêtres passées servent (causal) ; le temps
écoulé entre deux fenêtres est l'horloge de l'appareil (écart des temps restants vrais = écart des instants).
  - Après l'alarme : la fusion repart de l'alarme (un appareil ne fusionne qu'à partir de son alarme).
  - Toute la chute : la fusion part de la première fenêtre évaluée, comme les autres références.
h est choisi, pour chaque sujet, sur les 16 AUTRES sujets (grille fixée ci-dessous), puis appliqué au sujet.
Mêmes fenêtres, mêmes alarmes (5 FA/h, seuil choisi sur les autres découpages) et mêmes intervalles à 90 %
(prevision_garantie.intervalles : quantiles des erreurs des autres sujets, par tranche prévue) que le papier.

Entrée : <prevision>/tete_caméra_1.csv (tools/tete_prevision.py) et les fichiers par vidéo de pareto.py.
Usage (depuis fall-lead-time, venv activé) :
    python3 tools/fusion_temporelle.py                                   (modèles du papier, graine $SEED)
    python3 tools/fusion_temporelle.py --checkpoints results/checkpoints_tti --prevision results/tti/prevision_seed42
Sortie : <prevision>/fusion_resume.csv

Règle de décision (écrite avant, ATTENTES_correctifs.md) : FUSION RETENUE si, pour « tête : état + cinématique »,
après l'alarme (200–600 ms), l'erreur baisse d'au moins 10 % ET la largeur des intervalles d'au moins 15 %,
avec une erreur plus basse dans au moins 3 découpages sur 4.
"""

import argparse
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
for p in (ROOT, ROOT / "tools", ROOT / "evaluation"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))
import controle_alarme as ca  # noqa: E402
import prevision_garantie as ga  # noqa: E402

SEED = int(os.environ.get("SEED", "42"))
MODELE = "2d-cam1-window_mamba_falling-bce"
COLS = ("sonde : état caché", "tête : état + cinématique")
GRILLE_H = (0, 33, 67, 100, 150, 200, 300, 500)          # demi-vie (ms) ; 0 = pas de fusion


def fusion_video(r, p, h):
    """r : temps restants vrais (ms) dans l'ordre du temps (décroissants), p : prévisions. Retourne la fusion."""
    if h <= 0 or len(r) < 2:
        return p.copy()
    out = np.empty_like(p)
    for k in range(len(r)):
        age = r[:k + 1] - r[k]                            # ms écoulées depuis chaque prévision passée
        w = 0.5 ** (age / h)
        out[k] = np.sum(w * (p[:k + 1] - age)) / np.sum(w)
    return np.maximum(out, 0.0)


def fusionne(D, col, h):
    f = np.full(len(D), np.nan)
    for _, idx in D.groupby("vid").indices.items():
        o = idx[np.argsort(-D.restant_ms.to_numpy()[idx], kind="stable")]
        f[o] = fusion_video(D.restant_ms.to_numpy()[o], D[col].to_numpy()[o], h)
    return f


def bande(D, lo=200.0, hi=600.0):
    return (D.restant_ms >= lo - 1e-6) & (D.restant_ms < hi - 1e-6)


def fusion_loso(D, col, masque_score):
    """h choisi pour chaque sujet sur les autres sujets ; retourne la prévision fusionnée et les h choisis."""
    F = {h: fusionne(D, col, h) for h in GRILLE_H}
    err = {h: np.abs(F[h] - D.restant_ms.to_numpy()) for h in GRILLE_H}
    out, choix = np.full(len(D), np.nan), {}
    S = D.subject.to_numpy()
    for s in np.unique(S):
        autres = (S != s) & masque_score
        h = min(GRILLE_H, key=lambda h: np.nanmean(err[h][autres]))
        out[S == s] = F[h][S == s]
        choix[int(s)] = h
    return out, choix


def mae(D, col, m=None):
    m = np.ones(len(D), bool) if m is None else np.asarray(m)
    return float(np.mean(np.abs(D[col].to_numpy()[m] - D.restant_ms.to_numpy()[m])))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoints", default="results/checkpoints")
    ap.add_argument("--prevision", default="results/prevision" if SEED == 42 else f"results/prevision_seed{SEED}")
    ap.add_argument("--suffixe", default="_refr5s_restcon")
    ap.add_argument("--budget", type=float, default=5.0)
    a = ap.parse_args()

    P = pd.read_csv(Path(a.prevision) / "tete_caméra_1.csv")
    TE = ca.charge_par_video(a.checkpoints, MODELE, a.suffixe)
    if len(TE) != 4:
        raise SystemExit(f"[!] {len(TE)} découpage(s) sur 4 dans {a.checkpoints} : lancer d'abord l'alarme (pareto.py)")
    W = ga.fenetres_apres(P, TE, a.budget).reset_index(drop=True)
    print(f"=== Fusion temporelle, caméra 1, graine {SEED} : {P.vid.nunique()} chutes (toute la chute), "
          f"{W.vid.nunique()} chutes après l'alarme ; erreur absolue moyenne (ms)")

    lignes = []
    for col in COLS:
        if col not in P.columns:
            print(f"[!] colonne {col} absente de tete_caméra_1.csv, sautée")
            continue
        fc = col + " (fusion)"
        P[fc], hP = fusion_loso(P, col, np.ones(len(P), bool))
        W[fc], hW = fusion_loso(W, col, bande(W).to_numpy())
        b = bande(W).to_numpy()
        res = dict(prevision=col, h_toute_chute=sorted(set(hP.values())), h_apres_alarme=sorted(set(hW.values())),
                   mae_toute_chute=mae(P, col), mae_toute_chute_fusion=mae(P, fc),
                   mae_apres_200_600=mae(W, col, b), mae_apres_200_600_fusion=mae(W, fc, b))
        for c, suf in ((col, ""), (fc, "_fusion")):
            lo, hi = ga.intervalles(W, c)
            y = W.restant_ms.to_numpy()
            res["couverture" + suf] = float(np.mean((y >= lo) & (y <= hi)))
            res["largeur_ms" + suf] = float(np.mean(hi - lo))
        n_mieux = sum(int(mae(g, fc, bande(g).to_numpy()) < mae(g, col, bande(g).to_numpy()))
                      for _, g in W.groupby("decoupage_alarme"))
        res["decoupages_mieux"] = n_mieux
        lignes.append(res)
        print(f"\n--- {col} (demi-vie choisie : toute la chute {res['h_toute_chute']} ms, après l'alarme "
              f"{res['h_apres_alarme']} ms)")
        print(f"    toute la chute          : {res['mae_toute_chute']:.0f} → {res['mae_toute_chute_fusion']:.0f} ms")
        print(f"    après l'alarme, 200–600 : {res['mae_apres_200_600']:.0f} → {res['mae_apres_200_600_fusion']:.0f} ms "
              f"(plus bas dans {n_mieux} découpage(s) sur 4)")
        print(f"    intervalles à 90 %      : couverture {100 * res['couverture']:.0f} → "
              f"{100 * res['couverture_fusion']:.0f} %, largeur {res['largeur_ms']:.0f} → {res['largeur_ms_fusion']:.0f} ms")
        if col == "tête : état + cinématique":
            ge = 1 - res["mae_apres_200_600_fusion"] / res["mae_apres_200_600"]
            gl = 1 - res["largeur_ms_fusion"] / res["largeur_ms"]
            ok = ge >= 0.10 and gl >= 0.15 and n_mieux >= 3
            print(f"    → {'FUSION RETENUE' if ok else 'FUSION NON RETENUE'} : erreur {100 * ge:+.0f} %, "
                  f"largeur {100 * gl:+.0f} %, {n_mieux} découpage(s) sur 4 (règle : ≥ 10 %, ≥ 15 %, ≥ 3)")
    pd.DataFrame(lignes).to_csv(Path(a.prevision) / "fusion_resume.csv", index=False)
    P.to_csv(Path(a.prevision) / "fusion_toute_chute.csv", index=False)
    W.to_csv(Path(a.prevision) / "fusion_apres_alarme.csv", index=False)


if __name__ == "__main__":
    main()
