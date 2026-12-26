#!/usr/bin/env python3
"""
evaluation/budget_point.py — résultat d'un capteur à un budget de fausses alertes fixé d'avance
(par défaut 5 FA/h), avec un seuil choisi SANS les sujets de test (décision du 16/10/2026).

Pour chaque découpage, on choisit le réglage (parmi ceux évalués par pareto.py) qui protège le plus de
chutes à 200 ms en restant sous le budget, sur des sujets qui ne sont pas ceux du test :
  --choix val     : le sujet de validation du découpage (fichiers *_val_par_video.csv, pareto.py --split val).
                    Un seul sujet ≈ 0,24 h hors chute : 5 FA/h ≈ au plus 1 fausse alerte, choix très bruité ;
  --choix autres  : les sujets de test des 3 AUTRES découpages (≈ 3 h hors chute), jamais ceux du découpage évalué.
Puis on applique ce réglage aux sujets de test du découpage, et on regroupe les 4 découpages.

Usage (depuis fall-lead-time) :
    python3 evaluation/budget_point.py --nom "caméra 1" --budget 5 --choix autres \
        --test_glob "results/checkpoints/upfall_T15_2d-cam1-window_mamba_ramp-mse_test*_seed42_T15_best_refr5s_restcon_par_video.csv"
    (--choix val ajoute --val_glob "..._best_refr5s_restcon_val_par_video.csv")
"""

import argparse
import glob
from pathlib import Path

import numpy as np
import pandas as pd

from pool_folds import ACTIVITY, poisson_ci, summarize

KEYS = ["th_on", "h", "k"]


def tag_of(p):
    return Path(p).name.split("_test")[1].split("_")[0]


def load(pattern):
    files = sorted(glob.glob(pattern))
    if not files:
        raise SystemExit(f"aucun fichier pour {pattern}")
    return {tag_of(p): pd.read_csv(p) for p in files}


def choose(PV, budget):
    rows = []
    for key, R in PV.groupby(KEYS):
        s = summarize(R)
        s.update(dict(zip(KEYS, key)))
        rows.append(s)
    df = pd.DataFrame(rows)
    ok = df[df.fa_per_h <= budget]
    if len(ok):
        return ok.sort_values(["prot_200", "avance_p50", "fa_per_h"], ascending=[False, False, True]).iloc[0], True
    return df.sort_values("fa_per_h").iloc[0], False


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--test_glob", required=True)
    ap.add_argument("--val_glob", default=None)
    ap.add_argument("--choix", default="autres", choices=["autres", "val"])
    ap.add_argument("--budget", type=float, default=5.0)
    ap.add_argument("--nom", default="capteur")
    a = ap.parse_args()
    TE = load(a.test_glob)
    VA = load(a.val_glob) if a.choix == "val" else None
    if a.choix == "val" and set(VA) != set(TE):
        raise SystemExit(f"découpages différents entre test {sorted(TE)} et validation {sorted(VA)}")

    print(f"=== {a.nom} : budget {a.budget:g} FA/h, seuil choisi sur "
          f"{'le sujet de validation' if a.choix == 'val' else 'les autres découpages'} | {len(TE)} découpages")
    print("   découpage | réglage choisi | sur les sujets du choix : FA/h, protégées | sur le test : FA/h, protégées, avance")
    parts = []
    for tag, T in sorted(TE.items()):
        src = VA[tag] if a.choix == "val" else pd.concat([X for t, X in TE.items() if t != tag], ignore_index=True)
        c, under = choose(src, a.budget)
        sel = T[np.isclose(T.th_on, c.th_on) & np.isclose(T.h, c.h) & (T.k == c.k)].assign(decoupage=tag)
        st = summarize(sel)
        parts.append(sel)
        print(f"   {tag:12s} | θ={c.th_on:.2f} h={c.h:.2f} k={int(c.k)}{'' if under else ' (budget jamais atteint)'} | "
              f"{c.fa_per_h:5.1f}, {100 * c.prot_200:3.0f} % | {st['fa_per_h']:5.1f}, {100 * st['prot_200']:3.0f} %, {st['avance_p50']:4.0f} ms")

    P = pd.concat(parts, ignore_index=True)
    s = summarize(P)
    print(f"\n   Regroupé ({P.subject.nunique()} sujets) : {s['fa_per_h']:.1f} FA/h [{s['fa_lo']:.1f} ; {s['fa_hi']:.1f}] | "
          f"protégées à 200 ms {100 * s['prot_200']:.0f} % | hasard {100 * s['hasard_200']:.0f} % | "
          f"avance médiane {s['avance_p50']:.0f} ms (p10 {s['avance_p10']:.0f}) | oublis {100 * s['oubli']:.0f} %")

    print("\n   par type de chute : n | protégées à 200 ms | avance médiane")
    for act in (1, 2, 3, 4, 5):
        f = P[P.fall & (P.activity == act)]
        lead = f.lead_ms.to_numpy()
        fin = np.isfinite(lead)
        print(f"      {ACTIVITY[act]:26s} {len(f):3d} | {100 * np.mean(np.nan_to_num(lead, nan=-1) >= 200):4.0f} % | "
              f"{np.median(lead[fin]) if fin.any() else np.nan:5.0f} ms")
    print("\n   fausses alertes par activité : n | heures | FA/h [IC 95 %]")
    for (act, fl), g in P.groupby(["activity", "fall"]):
        k_, hrs = int(g.n_fa.sum()), g.obs_s.sum() / 3600
        lo, hi = poisson_ci(k_)
        print(f"      {ACTIVITY.get(act, '?'):26s} ({'avant chute' if fl else 'ADL':11s}) {k_:3d} | {hrs:5.2f} h | "
              f"{k_ / hrs if hrs else np.nan:6.1f} [{lo / hrs if hrs else np.nan:5.1f} ; {hi / hrs if hrs else np.nan:6.1f}]")


if __name__ == "__main__":
    main()
