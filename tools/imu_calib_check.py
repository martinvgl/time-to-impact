#!/usr/bin/env python3
"""
tools/imu_calib_check.py — la calibration de l'IMU (flt/imu_calib.py) donne-t-elle les mêmes
grandeurs chez tous les sujets, quel que soit le sens de montage du capteur ?

Avant (axes bruts, 14/10/2026) : la gravité debout était sur +y chez 9 sujets et sur −y chez 8 ;
le modèle confondait assis et allongé. Après calibration, on attend chez TOUS les sujets :
  - debout (essais 2 et 3 de l'activité 7, non utilisés pour la calibration) : inclinaison ≈ 0–15°, a_vert ≈ 1 g ;
  - assis (8) : inclinaison faible à moyenne ;
  - allongé (11), fin de l'essai : inclinaison ≈ 70–110° ;
  - chutes (1–5), 1 s après l'impact : inclinaison ≈ 70–110°.
Si un sujet sort du lot (par exemple allongé à 20°), la calibration ne marche pas pour lui.
Colonne « écart essais » (ajoutée le 16/10) : angle maximal entre les verticales mesurées au début de chacun
de ses essais « debout ». Un grand écart veut dire que la ceinture a bougé entre deux essais : une seule
calibration par sujet ne suffit alors pas.

Sans modèle, sans GPU, quelques secondes.
Usage (depuis fall-lead-time) : python3 tools/imu_calib_check.py --data data/upfall_T15 --site Belt
"""

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from flt.imu_calib import CALIB_FEATS, calib_features, calib_segments  # noqa: E402

FPS = 30


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--site", default="Belt")
    a = ap.parse_args()
    d = Path(a.data)
    V = pd.read_csv(d / "videos.csv")
    I = np.load(d / "frames_imu.npy")
    X = calib_features(I, V, a.site)
    tilt, av = X[:, CALIB_FEATS.index("tilt")], X[:, CALIB_FEATS.index("a_vert")]
    seg = calib_segments(V)

    def med(x):
        x = x[np.isfinite(x)]
        return np.median(x) if len(x) else np.nan

    print(f"capteur {a.site} : médiane de l'inclinaison (°) et de a_vert (g) par sujet")
    b = ["Ankle", "RightPocket", "Belt", "Neck", "Wrist"].index(a.site) * 6

    def trial_spread(s):
        us = []
        for _, v in V[(V.subject == s) & (V.activity == 7)].iterrows():
            x = I[int(v.offset):int(v.offset) + min(int(v.n_frames), 2 * FPS), b:b + 3].astype(np.float64)
            x = x[np.isfinite(x).all(1)]
            if len(x):
                m = x.mean(0)
                us.append(m / np.linalg.norm(m))
        ang = [np.degrees(np.arccos(np.clip(np.dot(p, q), -1, 1))) for i, p in enumerate(us) for q in us[i + 1:]]
        return max(ang) if ang else np.nan

    print(f"  {'sujet':>5} | {'calib':>5} | {'écart essais':>12} | {'debout':>14} | {'assis':>6} | {'allongé (fin)':>13} | {'chute, impact+1 s':>17}")
    rows = []
    for s in sorted(V.subject.unique()):
        Vs = V[V.subject == s]
        def frames(vv, lo=0.0, hi=1.0):
            out = []
            for _, v in vv.iterrows():
                o, n = int(v.offset), int(v.n_frames)
                out.append(np.arange(o + int(lo * n), o + int(hi * n)))
            return np.concatenate(out) if out else np.array([], int)
        st = Vs[(Vs.activity == 7) & (Vs.trial > Vs[Vs.activity == 7].trial.min())]
        f_st, f_si = frames(st), frames(Vs[Vs.activity == 8])
        f_ly = frames(Vs[Vs.activity == 11], 0.7, 1.0)
        fa = Vs[(Vs.activity <= 5) & (Vs.acc_peak >= 0)]
        f_fa = np.array([int(v.offset) + int(v.acc_peak) + FPS for _, v in fa.iterrows()
                         if int(v.acc_peak) + FPS < int(v.n_frames)], int)
        r = dict(sujet=s, calib="oui" if s in seg else "NON", ecart=trial_spread(s), debout=med(tilt[f_st]), a_vert=med(av[f_st]),
                 assis=med(tilt[f_si]), allonge=med(tilt[f_ly]), chute=med(tilt[f_fa]))
        rows.append(r)
        print(f"  {s:>5} | {r['calib']:>5} | {r['ecart']:11.0f}° | {r['debout']:5.0f}° {r['a_vert']:5.2f} g | {r['assis']:5.0f}° | "
              f"{r['allonge']:12.0f}° | {r['chute']:16.0f}°")
    R = pd.DataFrame(rows)
    print(f"\n  dispersion entre sujets (min – max) : debout {R.debout.min():.0f}–{R.debout.max():.0f}°, "
          f"allongé {R.allonge.min():.0f}–{R.allonge.max():.0f}°, chute {R.chute.min():.0f}–{R.chute.max():.0f}°")
    bad = R[(R.debout > 20) | (R.allonge < 50) | (R.calib == "NON")]
    print("  sujets hors norme : " + (", ".join(f"S{int(s)}" for s in bad.sujet) if len(bad) else "aucun"))
    print(f"  frames sans grandeur calibrée (IMU manquante ou sujet sans essai debout) : "
          f"{100 * np.mean(~np.isfinite(X).all(1)):.1f} %")


if __name__ == "__main__":
    main()