#!/usr/bin/env python3
"""
tools/prevision_garantie.py — prévision avec garantie, et « quand agir » (§27 des résultats, 20/10/2026).

A. Intervalles à 90 % sur le temps restant avant l'impact, après l'alarme (toutes les fenêtres jusqu'à l'impact).
   Pour chaque sujet testé, les marges sont les quantiles 5 % et 95 % des erreurs (vrai − prévu) des 16 AUTRES
   sujets, par tranche de valeur prévue (0–200, 200–400, 400–600, ≥ 600 ms) : l'intervalle se resserre près de
   l'impact. Mesures : couverture, largeur, et les deux à l'instant de l'alarme.
B. Quand agir, pour un appareil qui a besoin de D ms avant l'impact (D = 150, 250, 350 ms) :
     à l'alarme      : ce que font les systèmes actuels ;
     alarme + délai  : attendre un délai fixe, le plus long qui laisse ≥ 90 % des chutes à temps chez les autres sujets ;
     prévision       : agir dès que (prévision − marge) ≤ D ; la plus petite marge qui laisse ≥ 90 % des chutes à
                       temps chez les autres sujets.
   Seules comptent les chutes où l'alarme laisse au moins D ms (les autres sont perdues pour toutes les règles).
   L'appareil décide à chaque frame (30 Hz). « À point » = à temps, avec au plus 100 ms d'avance en trop.
Prévisions : état caché, cinématique apprise, état + cinématique (results/prevision/tau_caméra_*.csv, §26) ;
règle de l'alarme optimisée (§25). Alarme : réglage du résumé AROB (budget 5 FA/h, seuil choisi sur les 3 autres
découpages), comme tools/controle_alarme.py.

Règles de décision (écrites avant, §27 ; caméra 1) :
  garantie tenue : couverture de l'état caché entre 85 et 95 %, au total et dans chaque découpage ;
  la prévision sert à caler l'action : à D = 250 ms, « prévision : état caché » garde ≥ 85 % des chutes à temps
  et fait ≥ 10 points de plus « à point » que « alarme + délai », au total et dans ≥ 3 découpages sur 4.

Usage (depuis fall-lead-time, venv activé ; CPU, quelques secondes) :
    python3 tools/prevision_garantie.py
Sorties : results/prevision/garantie_intervalles.csv, garantie_quand_agir.csv.
"""

import argparse
import os
SEED = int(os.environ.get("SEED", "42"))          # graine des modèles (variable d'environnement, 42 par défaut)
PREV_DIR = "results/prevision" if SEED == 42 else f"results/prevision_seed{SEED}"
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
for p in (ROOT / "tools", ROOT / "evaluation"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))
import controle_alarme as ca  # noqa: E402  (mêmes réglages d'alarme, même règle de l'alarme)

MS = 1000.0 / 30
TOL = 1e-6
NIVEAU = 0.90
BINS = (0.0, 200.0, 400.0, 600.0, np.inf)
N_MIN_BIN = 30                         # en dessous, la tranche prend les erreurs de toutes les tranches
DS = (150.0, 250.0, 350.0)
A_POINT_MS = 100.0
GRILLE_M = np.arange(-400.0, 1000.0 + 0.5, 5.0)       # marges essayées (ms)
MODELES = [("Caméra 1 (côté)", "2d-cam1-window_mamba_falling-bce", "tau_caméra_1.csv"),
           ("Caméra 2 (face)", "2d-cam2-window_mamba_falling-bce", "tau_caméra_2.csv")]
PREV = ("état caché", "cinématique apprise", "état caché + cinématique", "alarme, optimisée")
PREV_AGIR = PREV[:3]
OUI, NON = "LA PRÉVISION SERT À CALER L'ACTION", "LA PRÉVISION NE CALE PAS MIEUX L'ACTION"


# ── Fenêtres après l'alarme ────────────────────────────────────────────────────────────────────

def fenetres_apres(P, TE, budget):
    """Toutes les fenêtres qui finissent à l'alarme ou après, pour les chutes détectées ; ajoute l'avance de
    l'alarme (avance_ms), le découpage et la règle de l'alarme optimisée (référence apprise sur les autres découpages)."""
    parts = []
    for t in sorted(TE):
        src = pd.concat([TE[u] for u in TE if u != t], ignore_index=True)
        c, _ = ca.choose(src, budget)
        leads_t = ca.au_reglage(TE[t], c).drop_duplicates("vid").set_index("vid").lead_ms.dropna()
        leads_d = ca.au_reglage(src, c).drop_duplicates("vid").set_index("vid").lead_ms
        _, l_opt = ca.references(leads_d, P[P.vid.isin(leads_d.index)])
        Q = P[P.vid.isin(leads_t.index)].copy()
        Q["avance_ms"] = Q.vid.map(leads_t)
        Q = Q[(Q.avance_ms > 0) & (Q.restant_ms <= Q.avance_ms + TOL)]
        Q["alarme, optimisée"] = np.maximum(Q.restant_ms + l_opt - Q.avance_ms, 0.0)
        parts.append(Q.assign(decoupage_alarme=t))
    return pd.concat(parts, ignore_index=True)


# ── A. Intervalles ──────────────────────────────────────────────────────────────────────────────

def tranche_prevue(f):
    return np.clip(np.searchsorted(BINS, f, side="right") - 1, 0, len(BINS) - 2)


def intervalles(W, col):
    """Bornes [bas, haut] pour chaque fenêtre : quantiles des erreurs des AUTRES sujets, par tranche prévue."""
    err = (W.restant_ms - W[col]).to_numpy()
    b = tranche_prevue(W[col].to_numpy())
    S = W.subject.to_numpy()
    lo, hi = np.full(len(W), np.nan), np.full(len(W), np.nan)
    a = (1.0 - NIVEAU) / 2.0
    for s in np.unique(S):
        te, tr = S == s, S != s
        qa = np.quantile(err[tr], [a, 1.0 - a])
        for k in np.unique(b[te]):
            sel = tr & (b == k)
            q = np.quantile(err[sel], [a, 1.0 - a]) if sel.sum() >= N_MIN_BIN else qa
            m = te & (b == k)
            lo[m] = np.maximum(W[col].to_numpy()[m] + q[0], 0.0)
            hi[m] = W[col].to_numpy()[m] + q[1]
    return lo, hi


def resume_intervalles(W, nom):
    lignes = []
    premier = W.groupby("vid").restant_ms.transform("max") == W.restant_ms      # fenêtre de l'alarme
    for col in PREV:
        lo, hi = intervalles(W, col)
        dedans = (W.restant_ms.to_numpy() >= lo - TOL) & (W.restant_ms.to_numpy() <= hi + TOL)
        larg = hi - lo
        par_dec = {t: float(np.mean(dedans[(W.decoupage_alarme == t).to_numpy()])) for t in sorted(W.decoupage_alarme.unique())}
        pa = premier.to_numpy()
        lignes.append(dict(capteur=nom, prevision=col, fenetres=len(W), couverture=float(np.mean(dedans)),
                           largeur_ms=float(np.mean(larg)), couverture_alarme=float(np.mean(dedans[pa])),
                           largeur_alarme_ms=float(np.mean(larg[pa])),
                           bas_alarme_ms=float(np.median(lo[pa])), haut_alarme_ms=float(np.median(hi[pa])),
                           **{f"couverture_{t}": v for t, v in par_dec.items()}))
    return pd.DataFrame(lignes)


# ── B. Quand agir ───────────────────────────────────────────────────────────────────────────────

def chutes(W):
    """Par chute : sujet, découpage, avance de l'alarme, et la suite (temps restant, prévisions) dans l'ordre du temps."""
    out = []
    for vid, g in W.sort_values(["vid", "restant_ms"], ascending=[True, False]).groupby("vid", sort=False):
        out.append(dict(vid=vid, subject=int(g.subject.iloc[0]), decoupage=g.decoupage_alarme.iloc[0],
                        L=float(g.avance_ms.iloc[0]), r=g.restant_ms.to_numpy(),
                        f={c: g[c].to_numpy() for c in PREV_AGIR}))
    return out


def action_prevision(r, f, d, grille):
    """Temps restant au moment d'agir pour chaque marge de la grille (−inf si l'appareil n'agit jamais avant l'impact)."""
    cm = np.minimum.accumulate(f)                                 # agir dès que f − m ≤ d, à la première frame
    ok = cm[None, :] <= (d + grille)[:, None]
    k = np.argmax(ok, axis=1)
    return np.where(ok.any(axis=1), r[k], -np.inf)


def action_delai(L, delai):
    """Temps restant quand un délai fixe (ms) s'est écoulé depuis l'alarme ; l'appareil décide à chaque frame."""
    return L - np.ceil(np.maximum(delai, 0.0) / MS - 1e-9) * MS


def quand_agir(F, d):
    """Pour chaque chute où l'alarme laisse ≥ d ms : temps restant au moment d'agir, pour chaque règle.
    Délai et marges appris sur les AUTRES sujets (≥ 90 % des chutes à temps)."""
    F = [x for x in F if x["L"] >= d - TOL]
    if not F:
        return pd.DataFrame()
    S = np.array([x["subject"] for x in F])
    L = np.array([x["L"] for x in F])
    R = {c: np.array([action_prevision(x["r"], x["f"][c], d, GRILLE_M) for x in F]) for c in PREV_AGIR}
    rows = []
    for i, x in enumerate(F):
        tr = S != x["subject"]
        row = dict(vid=x["vid"], subject=x["subject"], decoupage=x["decoupage"], avance_alarme_ms=x["L"],
                   **{"à l'alarme": x["L"]})
        # alarme + délai : le plus long délai (sur la grille des frames) qui laisse ≥ 90 % des chutes à temps
        delais = np.arange(0.0, 1500.0 + 0.5, MS / 3)
        a_temps = np.array([np.mean(action_delai(L[tr], dl) >= d - TOL) for dl in delais])
        ok = delais[a_temps >= NIVEAU]
        dl = ok.max() if len(ok) else 0.0
        row["alarme + délai"] = float(action_delai(x["L"], dl))
        for c in PREV_AGIR:
            taux = np.mean(R[c][tr] >= d - TOL, axis=0)
            okm = np.where(taux >= NIVEAU)[0]
            j = okm[0] if len(okm) else len(GRILLE_M) - 1
            row[f"prévision : {c}"] = float(R[c][i, j])
        rows.append(row)
    return pd.DataFrame(rows)


def resume_agir(A, d, nom):
    lignes = []
    for pol in [c for c in A.columns if c in ("à l'alarme", "alarme + délai") or c.startswith("prévision")]:
        r = A[pol].to_numpy()
        a_temps = r >= d - TOL
        trop = r - d
        a_point = a_temps & (trop <= A_POINT_MS + TOL)
        jamais = ~np.isfinite(r)                                    # la règle n'agit jamais avant l'impact
        retard = np.isfinite(r) & ~a_temps
        trop_tot = a_temps & ~a_point
        par_dec = {t: float(np.mean(a_point[(A.decoupage == t).to_numpy()])) for t in sorted(A.decoupage.unique())}
        lignes.append(dict(capteur=nom, D_ms=d, regle=pol, chutes=len(A), a_temps=float(np.mean(a_temps)),
                           avance_en_trop_mediane_ms=float(np.median(trop[a_temps])) if a_temps.any() else np.nan,
                           a_point=float(np.mean(a_point)), trop_tot=float(np.mean(trop_tot)),
                           en_retard=float(np.mean(retard)), jamais=float(np.mean(jamais)),
                           **{f"a_point_{t}": v for t, v in par_dec.items()}))
    return pd.DataFrame(lignes)


def verdicts(RI, RA):
    e = RI[RI.prevision == "état caché"].iloc[0]
    cols = [c for c in RI.columns if c.startswith("couverture_") and c != "couverture_alarme"]
    tenue = 0.85 <= e.couverture <= 0.95 and all(0.85 <= e[c] <= 0.95 for c in cols)
    v1 = (f"{'GARANTIE TENUE' if tenue else 'GARANTIE NON TENUE'} : couverture de l'état caché {100 * e.couverture:.0f} % "
          f"(par découpage {', '.join(f'{100 * e[c]:.0f}' for c in cols)} %), largeur moyenne {e.largeur_ms:.0f} ms")
    a = RA[RA.D_ms == 250.0].set_index("regle")
    if "prévision : état caché" not in a.index:
        return v1, "QUAND AGIR : pas de chute utilisable à D = 250 ms"
    p, q = a.loc["prévision : état caché"], a.loc["alarme + délai"]
    cols_p = [c for c in a.columns if c.startswith("a_point_")]
    n_dec = sum(p[c] - q[c] >= 0.10 for c in cols_p)
    sert = p.a_temps >= 0.85 and (p.a_point - q.a_point) >= 0.10 and n_dec >= 3
    titre = OUI if sert else NON
    v2 = (f"{titre} (D = 250 ms) : à temps {100 * p.a_temps:.0f} % ; à point {100 * p.a_point:.0f} % contre "
          f"{100 * q.a_point:.0f} % pour alarme + délai ({n_dec} découpages sur 4 avec ≥ 10 points de plus)")
    return v1, v2


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoints", default="results/checkpoints")
    ap.add_argument("--suffixe", default="_refr5s_restcon")
    ap.add_argument("--prevision", default=PREV_DIR)
    ap.add_argument("--budget", type=float, default=5.0)
    a = ap.parse_args()

    print(f"=== Prévision avec garantie ({100 * NIVEAU:.0f} %) et « quand agir » : marges apprises sur les AUTRES sujets ; "
          "alarme du résumé AROB (5 FA/h, seuil choisi sur les autres découpages)")
    tout_i, tout_a, tout_c = [], [], []
    for nom, modele, fichier in MODELES:
        f = Path(a.prevision) / fichier
        TE = ca.charge_par_video(a.checkpoints, modele, a.suffixe)
        if not f.exists() or len(TE) != 4:
            print(f"\n[!] {nom} : {f.name if not f.exists() else 'fichiers par vidéo'} absent(s), capteur sauté "
                  "(lancer d'abord tools/prevision_tau.py)")
            continue
        W = fenetres_apres(pd.read_csv(f), TE, a.budget)
        RI = resume_intervalles(W, nom)
        F = chutes(W)
        QA = {d: quand_agir(F, d) for d in DS}
        RA = pd.concat([resume_agir(QA[d], d, nom) for d in DS], ignore_index=True)
        tout_c.append(pd.concat([q.assign(capteur=nom, D_ms=d) for d, q in QA.items() if len(q)], ignore_index=True))
        tout_i.append(RI)
        tout_a.append(RA)
        print(f"\n--- {nom} | {W.vid.nunique()} chutes alarmées, {len(W)} fenêtres après l'alarme")
        print("  A. Intervalles à 90 % : couverture | largeur moyenne | à l'alarme : couverture, largeur, intervalle médian")
        for _, x in RI.iterrows():
            print(f"     {x.prevision:26s} {100 * x.couverture:4.0f} % | {x.largeur_ms:4.0f} ms | "
                  f"{100 * x.couverture_alarme:4.0f} %, {x.largeur_alarme_ms:4.0f} ms, entre {x.bas_alarme_ms:.0f} et "
                  f"{x.haut_alarme_ms:.0f} ms")
        print("  B. Quand agir : chutes où l'alarme laisse ≥ D | à temps | avance en trop (médiane) | à point (≤ 100 ms en trop)")
        for d in DS:
            r = RA[RA.D_ms == d]
            if r.empty:
                continue
            print(f"     D = {d:.0f} ms ({int(r.chutes.iloc[0])} chutes)")
            for _, x in r.iterrows():
                print(f"       {x.regle:38s} {100 * x.a_temps:4.0f} % | {x.avance_en_trop_mediane_ms:4.0f} ms | "
                      f"{100 * x.a_point:4.0f} % || issues : bien calée {100 * x.a_point:.0f} % | trop tôt "
                      f"{100 * x.trop_tot:.0f} % | en retard {100 * x.en_retard:.0f} % | jamais {100 * x.jamais:.0f} % "
                      f"(sur {int(x.chutes)} chutes)")
        v1, v2 = verdicts(RI, RA)
        suffixe = "" if nom.startswith("Caméra 1") else "  (règles écrites pour la caméra 1)"
        print(f"  → {v1}{suffixe}\n  → {v2}{suffixe}")
    if not tout_i:
        raise SystemExit("aucun capteur complet : vérifier --prevision (tau_caméra_*.csv) et --checkpoints")
    pd.concat(tout_i, ignore_index=True).to_csv(Path(a.prevision) / "garantie_intervalles.csv", index=False)
    pd.concat(tout_a, ignore_index=True).to_csv(Path(a.prevision) / "garantie_quand_agir.csv", index=False)
    pd.concat(tout_c, ignore_index=True).to_csv(Path(a.prevision) / "garantie_quand_agir_chutes.csv", index=False)
    print(f"\n[i] sorties : {a.prevision}/garantie_intervalles.csv et garantie_quand_agir.csv")


if __name__ == "__main__":
    main()
