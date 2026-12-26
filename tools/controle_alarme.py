#!/usr/bin/env python3
"""
tools/controle_alarme.py — contrôle « règle ancrée sur l'alarme » du test « quand » (20/10/2026, §25 des résultats).

Question : l'état caché en dit-il plus sur le temps restant avant l'impact que l'instant de l'alarme ?
La règle du test « quand » part du début annoté, qu'un appareil réel ne connaît pas. Il ne connaît que l'instant
de son alarme. La règle la plus simple qu'il puisse appliquer :
    temps restant = avance de référence − temps écoulé depuis l'alarme   (au moins 0)
Deux avances de référence, apprises sur les 3 AUTRES découpages (jamais sur le test), au réglage du test :
    médiane   : avance médiane des chutes détectées (règle écrite avant, §25) ;
    optimisée : la constante qui minimise l'erreur de la règle sur les fenêtres des autres découpages
                (la version la plus forte de la règle).

Comparaison sur les MÊMES fenêtres : chutes détectées au moins 200 ms avant l'impact ; fenêtres qui finissent
à l'alarme ou après, avec 200 à 600 ms restants (tranche de décision du test « quand »). Les chutes ratées ou
détectées trop tard sont comptées à part.

Entrées déjà produites (aucune inférence, CPU, quelques secondes) :
    results/prevision/quand_*.csv                          tools/prevision_tests.py --test quand
    results/checkpoints/*_refr5s_restcon_par_video.csv      evaluation/pareto.py (corrigé le 20/10)
Réglage de l'alarme : celui du résumé AROB (budget 5 FA/h, seuil choisi sur les 3 autres découpages avec
evaluation/budget_point.choose), comme la variante « fixe » de tools/prix_latence.py.

Règle de décision (écrite avant, §25) : le « quand » reste retenu si l'état caché bat les DEUX versions de la
règle d'au moins 15 % (erreur absolue moyenne), au total et dans au moins 3 découpages sur 4 (caméra 1).

Usage (depuis fall-lead-time, venv activé) :
    python3 tools/controle_alarme.py
Sorties : results/prevision/controle_alarme.csv (résumé) et controle_alarme_fenetres.csv (par fenêtre).
"""

import argparse
import os
SEED = int(os.environ.get("SEED", "42"))          # graine des modèles (variable d'environnement, 42 par défaut)
PREV_DIR = "results/prevision" if SEED == 42 else f"results/prevision_seed{SEED}"
import glob
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "evaluation"))
from budget_point import choose  # noqa: E402  (même choix de réglage que le résumé AROB)

LO, HI = 200.0, 600.0                      # tranche de décision (ms restants), comme tools/prevision_tests.py
TOL = 1e-6
MODELES = [("Caméra 1 (côté)", "2d-cam1-window_mamba_falling-bce", "quand_caméra_1.csv"),
           ("Caméra 2 (face)", "2d-cam2-window_mamba_falling-bce", "quand_caméra_2.csv"),
           ("IMU ceinture calibrée", "imu-Belt-calib_mamba_falling-bce", "quand_imu_ceinture.csv")]
REF = ("alarme, médiane", "alarme, optimisée")
METHODES = ("état caché", "entrée brute", "règle triviale", "constante", "constante médiane", "règle médiane") + REF
GRILLE_MS = np.arange(0.0, 2000.0 + 0.5, 1.0)        # avances de référence essayées (version optimisée)


def tag_of(p):
    return Path(p).name.split("_test")[1].split("_")[0]


def charge_par_video(ck, modele, suf):
    files = sorted(glob.glob(f"{ck}/upfall_T15_{modele}_test*_seed{SEED}_T15_best{suf}_par_video.csv"))
    return {tag_of(p): pd.read_csv(p) for p in files}


def est_chute(X):
    return X.fall.astype(str).str.lower().eq("true")


def au_reglage(X, c):
    """Lignes des chutes au réglage c (seuil, hystérésis, frames), comme prix_latence.py."""
    return X[np.isclose(X.th_on, c.th_on) & np.isclose(X.h, c.h) & (X.k == c.k) & est_chute(X)]


def fenetres_apres_alarme(P, leads):
    """Fenêtres avec 200 à 600 ms restants qui finissent à l'alarme ou après, pour les chutes détectées au moins
    200 ms avant l'impact. leads : Series vid → avance mesurée (ms), NaN = chute ratée."""
    L = P.vid.map(leads)
    m = (L.notna() & (L >= LO - TOL) & (P.restant_ms <= L + TOL)
         & (P.restant_ms >= LO - TOL) & (P.restant_ms < HI - TOL))
    return P[m].assign(avance_ms=L[m])


def erreur_regle(r, L, ref):
    return float(np.mean(np.abs(np.maximum(r + ref - L, 0.0) - r)))


def references(leads_dev, P_dev):
    """Avance de référence apprise sur les autres découpages : médiane des chutes détectées, et constante qui
    minimise l'erreur de la règle sur leurs fenêtres (même sélection que le test)."""
    det = leads_dev.dropna()
    l_med = float(np.median(det)) if len(det) else np.nan
    W = fenetres_apres_alarme(P_dev, leads_dev)
    if not len(W):
        return l_med, l_med
    r, L = W.restant_ms.to_numpy(), W.avance_ms.to_numpy()
    err = np.array([erreur_regle(r, L, g) for g in GRILLE_MS])
    return l_med, float(GRILLE_MS[int(np.argmin(err))])


def controle_coherence(P, TE, nom):
    """Les deux fichiers doivent parler des mêmes chutes : mêmes vidéos, mêmes sujets, même impact."""
    pv = pd.concat([X[est_chute(X)] for X in TE.values()], ignore_index=True)
    chutes = pv.drop_duplicates("vid").set_index("vid").subject
    suj_P = P.groupby("vid").subject.first()
    communes = chutes.index.intersection(suj_P.index)
    if len(communes) < 0.95 * len(chutes):
        raise SystemExit(f"[!] {nom} : fichiers incohérents, {len(communes)} chutes communes sur {len(chutes)}. "
                         "Relancer prevision_tests.py --test quand et pareto.py sur les mêmes données.")
    if (chutes[communes] != suj_P[communes]).any():
        raise SystemExit(f"[!] {nom} : fichiers incohérents, les sujets des vidéos ne correspondent pas.")
    # même impact : une alarme valide tombe après le début annoté, donc avance ≤ temps restant de la première fenêtre
    det = pv[pv.vid.isin(communes) & pv.lead_ms.notna()]
    max_rest = P.groupby("vid").restant_ms.max()
    hors = det.lead_ms.to_numpy() > det.vid.map(max_rest).to_numpy() + 1000.0 / 30 + TOL
    if len(det) and hors.mean() > 0.02:
        raise SystemExit(f"[!] {nom} : fichiers incohérents, {100 * hors.mean():.0f} % des avances dépassent la durée "
                         "de la chute : l'impact n'est pas le même dans les deux fichiers.")
    return len(chutes), len(communes)


def mae(g, c):
    return float(np.mean(np.abs(g[c] - g.restant_ms))) if len(g) else np.nan


def bat(g):
    e = mae(g, "état caché")
    return bool(len(g)) and all(e <= 0.85 * mae(g, c) for c in REF)


def verdict(W, tags):
    n_ok = sum(bat(W[W.decoupage_alarme == t]) for t in tags)
    tot = bat(W)
    if tot and n_ok >= 3:
        return (f"RETENU : l'état caché bat les deux versions de la règle ancrée sur l'alarme d'au moins 15 %, "
                f"au total et dans {n_ok} découpages sur 4")
    return (f"NON RETENU : l'état caché ne bat pas les deux versions de la règle d'au moins 15 % "
            f"(total : {'oui' if tot else 'non'} ; {n_ok} découpage(s) sur 4)")


def analyse(nom, P, TE, budget):
    n_chutes, n_communes = controle_coherence(P, TE, nom)
    parts, refs = [], []
    for t in sorted(TE):
        src = pd.concat([TE[u] for u in TE if u != t], ignore_index=True)
        c, sous_budget = choose(src, budget)
        test, dev = au_reglage(TE[t], c), au_reglage(src, c)
        leads_t = test.drop_duplicates("vid").set_index("vid").lead_ms
        leads_d = dev.drop_duplicates("vid").set_index("vid").lead_ms
        l_med, l_opt = references(leads_d, P[P.vid.isin(leads_d.index)])
        W = fenetres_apres_alarme(P[P.vid.isin(leads_t.index)], leads_t)
        W = W.assign(**{REF[0]: np.maximum(W.restant_ms + l_med - W.avance_ms, 0.0),
                        REF[1]: np.maximum(W.restant_ms + l_opt - W.avance_ms, 0.0)}, decoupage_alarme=t)
        parts.append(W)
        n_tot = len(leads_t)
        n_cmp = W.vid.nunique()
        refs.append(dict(decoupage=t, seuil=float(c.th_on), sous_budget=bool(sous_budget), chutes=n_tot,
                         comparees=n_cmp, ratees_ou_tardives=int((leads_t.isna() | (leads_t < LO - TOL)).sum()),
                         l_med=l_med, l_opt=l_opt))
    W = pd.concat(parts, ignore_index=True)
    return W, pd.DataFrame(refs), n_chutes, n_communes


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoints", default="results/checkpoints")
    ap.add_argument("--suffixe", default="_refr5s_restcon", help="suffixe des fichiers par vidéo (pareto.py)")
    ap.add_argument("--prevision", default=PREV_DIR, help="dossier des quand_*.csv (prevision_tests.py)")
    ap.add_argument("--budget", type=float, default=5.0)
    a = ap.parse_args()

    print(f"=== Contrôle « règle ancrée sur l'alarme » : budget {a.budget:g} FA/h, seuil choisi sur les 3 autres "
          f"découpages ; fenêtres après l'alarme, {LO:.0f} à {HI:.0f} ms restants")
    print("    Règle : temps restant = avance de référence − temps écoulé depuis l'alarme (référence apprise sur les "
          "autres découpages : médiane, ou optimisée).")
    lignes, fen = [], []
    for nom, modele, fichier in MODELES:
        f = Path(a.prevision) / fichier
        TE = charge_par_video(a.checkpoints, modele, a.suffixe)
        if not f.exists() or len(TE) != 4:
            raison = f"{f} absent" if not f.exists() else f"{len(TE)} découpage(s) sur 4 dans {a.checkpoints}"
            print(f"\n[!] {nom} : {raison}, capteur sauté")
            continue
        P = pd.read_csv(f)
        W, R, n_chutes, n_communes = analyse(nom, P, TE, a.budget)
        tranche = P[(P.restant_ms >= LO - TOL) & (P.restant_ms < HI - TOL)]
        print(f"\n--- {nom}")
        print(f"    chutes : {n_chutes} (dont {n_communes} dans les fichiers de prévision) | comparées : "
              f"{int(R.comparees.sum())} | ratées ou alarmées moins de 200 ms avant l'impact : "
              f"{int(R.ratees_ou_tardives.sum())} | fenêtres comparées : {len(W)}")
        print("    réglage et avance de référence par découpage (médiane / optimisée) : " + " | ".join(
            f"{x.decoupage} θ={x.seuil:g}{'' if x.sous_budget else ' (budget non tenu)'} {x.l_med:.0f}/{x.l_opt:.0f} ms"
            for x in R.itertuples()))
        meth = [c for c in METHODES if c in W]
        e = {c: mae(W, c) for c in meth}
        print("    erreur absolue moyenne (ms) sur ces fenêtres : " + " | ".join(f"{c} {e[c]:.0f}" for c in meth))
        print(f"    (rappel : état caché sur toute la tranche, alarme ou pas : {mae(tranche, 'état caché'):.0f} ms)")
        for t in sorted(W.decoupage_alarme.unique()):
            g = W[W.decoupage_alarme == t]
            print(f"      découpage {t:15s} n={len(g):5d} : état caché {mae(g, 'état caché'):.0f} | "
                  f"alarme, médiane {mae(g, REF[0]):.0f} | alarme, optimisée {mae(g, REF[1]):.0f} ms")
        print(f"    → {verdict(W, sorted(TE))}" + ("" if nom.startswith("Caméra 1") else "  (règle écrite pour la caméra 1)"))
        for t in ["total"] + sorted(W.decoupage_alarme.unique()):
            g = W if t == "total" else W[W.decoupage_alarme == t]
            lignes.append(dict(capteur=nom, decoupage=t, fenetres=len(g), chutes=g.vid.nunique(),
                               **{c: mae(g, c) for c in METHODES if c in g}))
        fen.append(W.assign(capteur=nom))
    if not lignes:
        raise SystemExit("aucun capteur complet : vérifier --checkpoints, --suffixe et --prevision")
    out = Path(a.prevision)
    pd.DataFrame(lignes).to_csv(out / "controle_alarme.csv", index=False)
    pd.concat(fen, ignore_index=True).to_csv(out / "controle_alarme_fenetres.csv", index=False)
    print(f"\n[i] sorties : {out}/controle_alarme.csv et controle_alarme_fenetres.csv")


if __name__ == "__main__":
    main()
