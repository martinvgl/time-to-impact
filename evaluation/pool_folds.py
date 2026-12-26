#!/usr/bin/env python3
"""
evaluation/pool_folds.py — regroupe les 4 découpages (validation croisée par sujet) d'un même capteur.

Chaque sujet est testé une fois, par un modèle qui ne l'a jamais vu. On réunit les résultats
par vidéo de chaque découpage (<checkpoint>_refr5s_par_video.csv, écrits par pareto.py) et on
recalcule, pour chaque réglage de la couche de décision (seuil, hystérésis, durée minimale), la
même chose que pareto.py, mais sur les 17 sujets : fausses alertes par heure (IC de Poisson),
chutes protégées à τ, hasard, avance médiane.

Sortie :
  1. front de Pareto à τ = 200 ms sur les 17 sujets ;
  2. au point de fonctionnement retenu (le moins de fausses alertes avec ≥ 90 % de chutes
     protégées, sinon le plus de chutes protégées) :
     - résultats par type de chute (avance en ms et en fraction de chute),
     - fausses alertes par activité,
     - résultats par découpage (dispersion entre groupes de sujets).

Usage (depuis fall-lead-time) :
    python3 evaluation/pool_folds.py --nom "caméra 2" \
        --glob "results/checkpoints/upfall_T15_2d-cam2-window_mamba_falling-bce_test*_seed42_T15_best_refr5s_par_video.csv"
"""

import argparse
import glob
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import chi2

TAUS_MS = (0, 100, 200, 300, 400)
ACTIVITY = {1: "chute avant (mains)", 2: "chute avant (genoux)", 3: "chute arrière",
            4: "chute latérale", 5: "chute assis (chaise vide)", 6: "marche", 7: "debout",
            8: "assis", 9: "ramasser un objet", 10: "saut", 11: "allongé"}


def poisson_ci(k, alpha=0.05):
    lo = chi2.ppf(alpha / 2, 2 * k) / 2 if k > 0 else 0.0
    hi = chi2.ppf(1 - alpha / 2, 2 * k + 2) / 2
    return lo, hi


def summarize(R):
    f = R[R.fall]
    hours = R.obs_s.sum() / 3600
    k = int(R.n_fa.sum())
    lo, hi = poisson_ci(k)
    lead = f.lead_ms.to_numpy()
    fin = np.isfinite(lead)
    lam = k / (hours * 3600) if hours > 0 else 0.0
    res = {"n_fa": k, "heures": hours, "fa_per_h": k / hours, "fa_lo": lo / hours, "fa_hi": hi / hours,
           "n_chutes": len(f), "oubli": float(np.mean(~fin)),
           "avance_p50": float(np.median(lead[fin])) if fin.any() else np.nan,
           "avance_p10": float(np.percentile(lead[fin], 10)) if fin.any() else np.nan,
           "fraction_p50": float(np.median(lead[fin] / 1000 / f.win_s.to_numpy()[fin])) if fin.any() else np.nan}
    for t in TAUS_MS:
        res[f"prot_{t}"] = float(np.mean(np.nan_to_num(lead, nan=-1) >= t))
        L = np.clip(f.win_s.to_numpy() - t / 1000, 0, None)
        res[f"hasard_{t}"] = float(np.mean(1 - np.exp(-lam * L)))
    return res


def pareto_mask(fa, prot):
    keep = np.ones(len(fa), bool)
    for i in range(len(fa)):
        keep[i] = not ((fa <= fa[i]) & (prot >= prot[i]) & ((fa < fa[i]) | (prot > prot[i]))).any()
    return keep


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--glob", required=True, help="fichiers *_par_video.csv des découpages (entre guillemets)")
    ap.add_argument("--nom", default="capteur")
    ap.add_argument("--out", default=None, help="préfixe des sorties (défaut : results/pool_<nom>)")
    ap.add_argument("--point", default=None,
                    help="réglage imposé 'θ,h,k' (ex. 0.65,0.30,3 pour RESTCON) au lieu de la règle ≥ 90 %%")
    a = ap.parse_args()

    files = sorted(glob.glob(a.glob))
    if not files:
        raise SystemExit(f"aucun fichier pour {a.glob}")
    parts = []
    for p in files:
        d = pd.read_csv(p)
        d["decoupage"] = Path(p).name.split("_test")[1].split("_")[0] if "_test" in Path(p).name else Path(p).stem
        parts.append(d)
    PV = pd.concat(parts, ignore_index=True)
    subj = sorted(PV.subject.unique())
    dup = PV.groupby(["th_on", "h", "k", "vid"]).size().max()
    print(f"=== {a.nom} : {len(files)} découpages ({', '.join(sorted(PV.decoupage.unique()))}) | "
          f"{len(subj)} sujets de test : {[int(x) for x in subj]}")
    if dup > 1:
        print("[!] une même vidéo apparaît dans plusieurs découpages : vérifier les sujets de test")

    rows = []
    for (th, h, k), R in PV.groupby(["th_on", "h", "k"]):
        s = summarize(R)
        s.update(th_on=th, h=h, k=k)
        rows.append(s)
    df = pd.DataFrame(rows)
    R0 = PV[(PV.th_on == df.th_on.iloc[0]) & (PV.h == df.h.iloc[0]) & (PV.k == df.k.iloc[0])]
    print(f"    {int(R0.fall.sum())} chutes, {R0.obs_s.sum() / 3600:.2f} h observées hors chute")

    m = pareto_mask(df.fa_per_h.to_numpy(), df.prot_200.to_numpy())
    F = df[m].sort_values(["fa_per_h", "avance_p50"], ascending=[True, False]).drop_duplicates(["fa_per_h", "prot_200"])
    print("\n1. Front (τ = 200 ms) : FA/h [IC 95 %] | protégées | hasard | avance médiane | fraction de chute | oublis | réglage")
    for _, s in F.iterrows():
        print(f"   {s.fa_per_h:6.1f} [{s.fa_lo:5.1f}, {s.fa_hi:6.1f}] | {s.prot_200:4.2f} | {s.hasard_200:4.2f} | "
              f"{s.avance_p50:5.0f} ms | {s.fraction_p50:4.2f} | {s.oubli:4.2f} | θ={s.th_on:.2f} h={s.h:.2f} k={int(s.k)}")

    if a.point:
        th_, h_, k_ = (float(x) for x in a.point.split(","))
        m_ = np.isclose(df.th_on, th_) & np.isclose(df.h, h_, atol=1e-3) & (df.k == int(k_))
        if not m_.any():
            raise SystemExit(f"réglage {a.point} absent des fichiers")
        op = df[m_].iloc[0]
        print("\n   (réglage imposé, fixé avant les résultats)")
    else:
        ok = F[F.prot_200 >= 0.90]
        op = ok.iloc[0] if len(ok) else F.sort_values("prot_200", ascending=False).iloc[0]
    sel = PV[(PV.th_on == op.th_on) & (PV.h == op.h) & (PV.k == op.k)]
    print(f"\n2. Point de fonctionnement : θ={op.th_on:.2f} h={op.h:.2f} k={int(op.k)} → "
          f"{op.fa_per_h:.1f} FA/h, {100 * op.prot_200:.0f} % protégées à 200 ms, avance médiane {op.avance_p50:.0f} ms")

    print("\n   a) par type de chute : n | protégées à 200 ms | avance médiane | p10 | fraction de chute médiane")
    for act in (1, 2, 3, 4, 5):
        f = sel[sel.fall & (sel.activity == act)]
        lead = f.lead_ms.to_numpy()
        fin = np.isfinite(lead)
        frac = lead[fin] / 1000 / f.win_s.to_numpy()[fin]
        print(f"      {ACTIVITY[act]:26s} {len(f):3d} | {100 * np.mean(np.nan_to_num(lead, nan=-1) >= 200):4.0f} % | "
              f"{np.median(lead[fin]) if fin.any() else np.nan:5.0f} ms | "
              f"{np.percentile(lead[fin], 10) if fin.any() else np.nan:5.0f} ms | "
              f"{np.median(frac) if fin.any() else np.nan:4.2f}")

    print("\n   b) fausses alertes par activité : n | heures | FA/h [IC 95 %]")
    for (act, fl), g in sel.groupby(["activity", "fall"]):
        k_, hrs = int(g.n_fa.sum()), g.obs_s.sum() / 3600
        lo, hi = poisson_ci(k_)
        part = "avant chute" if fl else "ADL"
        print(f"      {ACTIVITY.get(act, '?'):26s} ({part:11s}) {k_:3d} | {hrs:5.2f} h | "
              f"{k_ / hrs if hrs else np.nan:6.1f} [{lo / hrs if hrs else np.nan:5.1f}, {hi / hrs if hrs else np.nan:6.1f}]")

    print("\n   c) par découpage : sujets de test | chutes | protégées à 200 ms | FA/h | avance médiane")
    for dec, g in sel.groupby("decoupage"):
        s = summarize(g)
        print(f"      {dec:12s} | {s['n_chutes']:3d} | {100 * s['prot_200']:4.0f} % | {s['fa_per_h']:6.1f} | {s['avance_p50']:5.0f} ms")

    out = a.out or f"results/pool_{a.nom.replace(' ', '_')}"
    Path(out).parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out + "_tous_reglages.csv", index=False)
    F.to_csv(out + "_front_tau200.csv", index=False)
    print(f"\n[i] sorties : {out}_tous_reglages.csv, {out}_front_tau200.csv")


if __name__ == "__main__":
    main()