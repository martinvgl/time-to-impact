#!/usr/bin/env python3
"""
tools/bootstrap_ic.py — les écarts sont-ils solides ? (§29 des résultats, 21/10/2026)

1. Bootstrap par sujet (5 000 tirages de 17 sujets avec remise) de l'écart d'erreur absolue moyenne entre deux
   prédicteurs, sur les mêmes fenêtres. Intervalle à 95 % = percentiles 2,5 et 97,5. Les prévisions ne sont pas
   réapprises : l'intervalle mesure la variabilité due aux sujets testés (celle de l'entraînement : autres graines).
2. McNemar exact, chute par chute (protégée à 200 ms ou non), au réglage du résumé AROB (budget 5 FA/h, seuil choisi
   sur les 3 autres découpages) : caméra 1 contre IMU calibrée, caméra 1 contre caméra 2.
Règle (écrite avant, §29) : un écart est SOLIDE si son intervalle à 95 % exclut 0.

Entrées déjà produites (results/prevision/ et results/checkpoints/), CPU, quelques secondes.
Usage (depuis fall-lead-time, venv activé) :
    python3 tools/bootstrap_ic.py
Sorties : results/prevision/bootstrap_ic.csv, mcnemar_alarme.csv.
"""

import argparse
import os
SEED = int(os.environ.get("SEED", "42"))          # graine des modèles (variable d'environnement, 42 par défaut)
PREV_DIR = "results/prevision" if SEED == 42 else f"results/prevision_seed{SEED}"
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import binomtest

ROOT = Path(__file__).resolve().parents[1]
for p in (ROOT / "tools", ROOT / "evaluation"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))
import controle_alarme as ca  # noqa: E402  (mêmes réglages d'alarme)

B = 5000
TOL = 1e-6
CAPTEURS = {1: ("Caméra 1 (côté)", "caméra_1", "2d-cam1-window_mamba_falling-bce"),
            2: ("Caméra 2 (face)", "caméra_2", "2d-cam2-window_mamba_falling-bce")}
IMU = ("IMU ceinture calibrée", "imu-Belt-calib_mamba_falling-bce")
# (fichier, notre prédicteur, l'autre, tranche de temps restant ; None = fichier déjà restreint)
COMPARAISONS = [
    ("quand_{c}.csv", "état caché", "règle triviale", (200, 600)),
    ("quand_{c}.csv", "état caché", "règle par type", (200, 600)),
    ("quand_{c}.csv", "état caché", "constante", (200, 600)),
    ("quand_{c}.csv", "état caché", "entrée brute", (200, 600)),
    ("quand_{c}.csv", "état caché", "constante médiane", (200, 600)),
    ("quand_{c}.csv", "état caché", "règle médiane", (200, 600)),
    ("quand_{c}.csv", "état caché", "constante médiane", (0, 100000)),
    ("controle_alarme_fenetres.csv", "état caché", "constante médiane", None),
    ("tau_{c}.csv", "état caché", "cinématique apprise", (200, 600)),
    ("tau_{c}.csv", "état caché", "cinématique apprise", (200, 400)),
    ("tau_{c}.csv", "état caché", "cinématique apprise", (0, 200)),
    ("controle_alarme_fenetres.csv", "état caché", "alarme, optimisée", None),
    ("tete_{c}.csv", "tête : état + cinématique", "sonde : état caché", (200, 600)),
]


def ecart(P, a, b, rng, n_boot=B):
    """Écart d'erreur (b − a, en ms) et gain relatif (1 − a/b), avec intervalles à 95 % par bootstrap des sujets."""
    g = P.assign(ea=(P[a] - P.restant_ms).abs(), eb=(P[b] - P.restant_ms).abs()).groupby("subject")
    sa, sb, n = g.ea.sum().to_numpy(), g.eb.sum().to_numpy(), g.size().to_numpy().astype(float)
    k = len(n)
    idx = rng.integers(0, k, (n_boot, k))
    ma, mb = sa[idx].sum(1) / n[idx].sum(1), sb[idx].sum(1) / n[idx].sum(1)
    d, r = mb - ma, 1.0 - ma / mb
    return dict(mae_a=sa.sum() / n.sum(), mae_b=sb.sum() / n.sum(), ecart=(sb.sum() - sa.sum()) / n.sum(),
                ecart_bas=np.percentile(d, 2.5), ecart_haut=np.percentile(d, 97.5),
                gain=1 - sa.sum() / sb.sum(), gain_bas=np.percentile(r, 2.5), gain_haut=np.percentile(r, 97.5),
                sujets=k, fenetres=len(P))


def protegees(ck, modele, suf, budget):
    """Chute → protégée à 200 ms (0/1) au réglage choisi sur les autres découpages ; et son sujet."""
    TE = ca.charge_par_video(ck, modele, suf)
    if len(TE) != 4:
        return None
    out = []
    for t in sorted(TE):
        src = pd.concat([TE[u] for u in TE if u != t], ignore_index=True)
        c, _ = ca.choose(src, budget)
        X = ca.au_reglage(TE[t], c).drop_duplicates("vid")
        out.append(pd.DataFrame(dict(vid=X.vid, subject=X.subject,
                                     prot=(X.lead_ms.fillna(-1) >= 200 - TOL).astype(int))))
    return pd.concat(out, ignore_index=True).set_index("vid")


def mcnemar(A, Bp):
    commun = A.index.intersection(Bp.index)
    if len(commun) < 0.95 * max(len(A), len(Bp)) or (A.subject[commun] != Bp.subject[commun]).any():
        return None
    a, b = A.prot[commun].to_numpy(), Bp.prot[commun].to_numpy()
    n10, n01 = int(((a == 1) & (b == 0)).sum()), int(((a == 0) & (b == 1)).sum())
    p = binomtest(n10, n10 + n01, 0.5).pvalue if n10 + n01 else 1.0
    return dict(chutes=len(commun), prot_a=a.mean(), prot_b=b.mean(), seulement_a=n10, seulement_b=n01, p=p)


def ecart_sujets(A, Bp, rng, n_boot=B):
    """Point 6 (22/10) : écart de chutes protégées (A − B), apparié chute par chute, bootstrap des sujets."""
    commun = A.index.intersection(Bp.index)
    if len(commun) < 0.95 * max(len(A), len(Bp)) or (A.subject[commun] != Bp.subject[commun]).any():
        return None
    D = pd.DataFrame(dict(subject=A.subject[commun], a=A.prot[commun], b=Bp.prot[commun]))
    g = D.groupby("subject")
    sa, sb, n = g.a.sum().to_numpy(), g.b.sum().to_numpy(), g.size().to_numpy().astype(float)
    k = len(n)
    idx = rng.integers(0, k, (n_boot, k))
    d = (sa[idx].sum(1) - sb[idx].sum(1)) / n[idx].sum(1)
    pa, pb = sa / n, sb / n
    return dict(chutes=len(commun), sujets=k, ecart=(sa.sum() - sb.sum()) / n.sum(),
                ecart_bas=np.percentile(d, 2.5), ecart_haut=np.percentile(d, 97.5),
                sujets_mieux=int((pa > pb).sum()), sujets_egal=int((pa == pb).sum()), sujets_moins=int((pa < pb).sum()))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--prevision", default=PREV_DIR)
    ap.add_argument("--checkpoints", default="results/checkpoints")
    ap.add_argument("--suffixe", default="_refr5s_restcon")
    ap.add_argument("--budget", type=float, default=5.0)
    a = ap.parse_args()
    rng = np.random.default_rng(0)
    d = Path(a.prevision)
    lignes = []
    print(f"=== Bootstrap par sujet ({B} tirages) : écart d'erreur absolue moyenne, intervalle à 95 % ; "
          "SOLIDE si l'intervalle exclut 0")
    for cam, (nom, suf_f, _) in CAPTEURS.items():
        print(f"\n--- {nom}" + ("" if cam == 1 else "  (pour information)"))
        for fichier, x, y, tr in COMPARAISONS:
            f = d / fichier.format(c=suf_f)
            if not f.exists():
                print(f"    [!] {f.name} absent : comparaison {x} / {y} sautée")
                continue
            P = pd.read_csv(f)
            if "capteur" in P.columns:
                P = P[P.capteur == nom]
            if tr is not None:
                P = P[(P.restant_ms >= tr[0] - TOL) & (P.restant_ms < tr[1] - TOL)]
            if P.empty or x not in P or y not in P:
                continue
            r = ecart(P, x, y, rng)
            lab = ("toute la chute" if tr[1] >= 100000 else f"{tr[0]}–{tr[1]} ms") if tr else "après l'alarme"
            solide = r["ecart_bas"] > 0 or r["ecart_haut"] < 0
            sens = "meilleur" if r["ecart"] > 0 else "moins bon"
            print(f"    {x:27s} contre {y:20s} {lab:15s} {r['mae_a']:5.0f} contre {r['mae_b']:5.0f} ms | écart "
                  f"{r['ecart']:+5.0f} ms [{r['ecart_bas']:+.0f} ; {r['ecart_haut']:+.0f}] | gain {100 * r['gain']:+.0f} % "
                  f"[{100 * r['gain_bas']:+.0f} ; {100 * r['gain_haut']:+.0f}] → {'SOLIDE' if solide else 'PAS SOLIDE'} ({sens})")
            lignes.append(dict(capteur=nom, prevision=x, contre=y, tranche=lab, solide=solide, **r))
    print("\n=== Alarme : McNemar exact, chute par chute (protégée à 200 ms), réglage du résumé AROB")
    mc = []
    P1 = protegees(a.checkpoints, CAPTEURS[1][2], a.suffixe, a.budget)
    for nom_b, modele_b in ((CAPTEURS[2][0], CAPTEURS[2][2]), IMU):
        Pb = protegees(a.checkpoints, modele_b, a.suffixe, a.budget)
        r = mcnemar(P1, Pb) if (P1 is not None and Pb is not None) else None
        if r is None:
            print(f"    [!] caméra 1 contre {nom_b} : fichiers absents ou chutes non appariables")
            continue
        print(f"    caméra 1 contre {nom_b:22s} {r['chutes']} chutes | protégées {100 * r['prot_a']:.0f} % contre "
              f"{100 * r['prot_b']:.0f} % | seulement caméra 1 : {r['seulement_a']}, seulement l'autre : {r['seulement_b']} | "
              f"p = {r['p']:.2g}")
        mc.append(dict(contre=nom_b, **r))
        e = ecart_sujets(P1, Pb, rng)
        if e is not None:
            sig = e["ecart_bas"] > 0 or e["ecart_haut"] < 0
            print(f"      par sujet (apparié, bootstrap des {e['sujets']} sujets) : écart {100 * e['ecart']:+.0f} points "
                  f"[{100 * e['ecart_bas']:+.0f} ; {100 * e['ecart_haut']:+.0f}] → {'SIGNIFICATIF' if sig else 'PAS SIGNIFICATIF'} | "
                  f"caméra 1 meilleure chez {e['sujets_mieux']} sujets, égale chez {e['sujets_egal']}, moins bonne chez "
                  f"{e['sujets_moins']} (description)")
            mc[-1].update({f"sujets_{k}": v for k, v in e.items()})
    if lignes:
        pd.DataFrame(lignes).to_csv(d / "bootstrap_ic.csv", index=False)
    if mc:
        pd.DataFrame(mc).to_csv(d / "mcnemar_alarme.csv", index=False)
    print(f"\n[i] sorties : {d}/bootstrap_ic.csv, mcnemar_alarme.csv")


if __name__ == "__main__":
    main()