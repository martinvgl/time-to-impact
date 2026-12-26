#!/usr/bin/env python3
"""
tools/imu_threshold_detector.py — détecteur à seuils classique sur l'IMU de ceinture calibrée.

Question : l'IMU est-elle limitée par le SIGNAL ou par le MODÈLE ?
Détecteur sans apprentissage, du type de la littérature sur la détection avant impact :
alarme quand l'inclinaison du tronc ≥ θ_incl ET la rotation hors du tronc ≥ θ_rot,
pendant k frames ; période réfractaire 5 s ; mêmes règles que pareto.py (version stricte,
protégée = alarme ≥ 200 ms avant l'impact physique). Grandeurs : flt/imu_calib.py.
θ = 0 revient à n'utiliser qu'un des deux signaux.

Lecture, à taux de fausses alertes égal :
  - le détecteur fait aussi bien ou mieux que le modèle IMU → le modèle n'apporte rien : c'est le signal qui limite ;
  - le modèle fait nettement mieux → le modèle exploite le signal ; s'il reste loin des caméras, c'est le signal.
Comparé au modèle IMU actuel (normes, cible falling, grille avec réfractaire 5 s) : results/pool_imu-Belt-norm_tous_reglages.csv.

Sans GPU, environ une minute.
Usage (depuis fall-lead-time) : python3 tools/imu_threshold_detector.py --data data/upfall_T15
"""

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "evaluation"))
import pareto as P  # noqa: E402
from flt.imu_calib import CALIB_FEATS, calib_features  # noqa: E402

BUDGETS = (2, 5, 10, 20, 50)


def best_under(df, budget):
    ok = df[df.fa_per_h <= budget]
    return ok.sort_values(["prot_200", "avance_p50"], ascending=False).iloc[0] if len(ok) else None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--site", default="Belt")
    ap.add_argument("--modele", default="results/pool_imu-Belt-norm_tous_reglages.csv")
    ap.add_argument("--T", type=int, default=15, help="pour ne garder que les frames où le modèle a une fenêtre")
    a = ap.parse_args()
    d = Path(a.data)
    V = pd.read_csv(d / "videos.csv")
    X = calib_features(np.load(d / "frames_imu.npy"), V, a.site)
    tilt, wp = X[:, CALIB_FEATS.index("tilt")], X[:, CALIB_FEATS.index("w_perp")]

    base = []
    for _, v in V.iterrows():
        o, n = int(v.offset), int(v.n_frames)
        f = np.arange(a.T - 1, n)
        ok = np.isfinite(tilt[o + f]) & np.isfinite(wp[o + f])
        base.append(dict(vid=int(v.vid), f=f[ok], ti=tilt[o + f[ok]], wp=wp[o + f[ok]], subject=int(v.subject),
                         activity=int(v.activity), fall_trial=bool(v.fall), n_frames=n,
                         onset=int(v.onset), impact=int(v.acc_peak)))

    rows = []
    for th_t in (0, 20, 30, 40, 50, 60):
        for th_w in (0, 30, 50, 75, 100, 150, 200):
            if th_t == 0 and th_w == 0:
                continue
            vids = [dict(b, r=((b["ti"] >= th_t) & (b["wp"] >= th_w)).astype(float)) for b in base]
            for k in (1, 3, 5):
                R = P.evaluate(vids, 0.5, 0.0, k, 0.0, 5.0)
                s = P.summarize(R)
                s.update(incl=th_t, rot=th_w, k=k)
                rows.append(s)
    df = pd.DataFrame(rows)
    out = Path("results/seuils_imu_calib.csv")
    out.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out, index=False)
    m = P.pareto_mask(df.fa_per_h.to_numpy(), df.prot_200.to_numpy())
    F = df[m].sort_values("fa_per_h")
    print(f"=== Détecteur à seuils, IMU {a.site} calibrée, 17 sujets, {int(df.n_chutes.iloc[0])} chutes, "
          f"{df.heures.iloc[0]:.2f} h hors chute (strict, réfractaire 5 s)")
    print("\n1. Front (τ = 200 ms) : FA/h [IC 95 %] | protégées | hasard | avance médiane | réglage")
    for _, s in F.iterrows():
        print(f"   {s.fa_per_h:6.1f} [{s.fa_per_h_lo:5.1f}, {s.fa_per_h_hi:6.1f}] | {s.prot_200:4.2f} | {s.hasard_200:4.2f} | "
              f"{s.avance_p50:5.0f} ms | incl ≥ {int(s.incl)}°, rot ≥ {int(s.rot)} °/s, k = {int(s.k)}")

    M = pd.read_csv(a.modele) if Path(a.modele).exists() else None
    print(f"\n2. À taux de fausses alertes égal : chutes protégées à 200 ms (avance médiane)")
    print(f"   {'budget':>8} | {'détecteur à seuils':>22} | {'modèle IMU (normes)':>22}")
    for b in BUDGETS:
        sd = best_under(df, b)
        sm = best_under(M, b) if M is not None else None
        fmt = lambda s: f"{100 * s.prot_200:4.0f} % ({s.avance_p50:4.0f} ms)" if s is not None else "—"
        print(f"   {b:>4} FA/h | {fmt(sd):>22} | {fmt(sm):>22}")
    if M is None:
        print(f"   (fichier du modèle absent : {a.modele})")
    print(f"\n[i] tous les réglages : {out}")


if __name__ == "__main__":
    main()
