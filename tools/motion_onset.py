#!/usr/bin/env python3
"""
tools/motion_onset.py — nouveauté 2 rendue solide : le tronc bouge-t-il visiblement AVANT que la ceinture
ne le mesure, quel que soit le seuil de détection du mouvement ? (sans modèle)

Premier constat (16/10/2026, tools/alarm_timing.py, 3 seuils) : le torse vu par la caméra 1 bouge
0,4–0,5 s avant que la rotation de la ceinture dépasse son bruit. Critiques à lever :
  1. le seuil : même critère RELATIF pour tous les signaux (percentile du signal chez des sujets debout
     immobiles, activité 7), balayé de p90 à 2 × p99 ;
  2. deux grandeurs différentes (déplacement contre rotation) : on compare aussi la MÊME grandeur,
     l'inclinaison du tronc, vue par la caméra (vecteur hanches → épaules, dans l'image) et par la
     ceinture calibrée (flt/imu_calib.py) ; les deux sont calibrées sur la même phase debout du sujet.

Début du mouvement d'un signal : en remontant depuis l'impact, première frame après le dernier passage
calme (signal < seuil pendant 3 frames). Sortie par signal et par seuil : début du mouvement par rapport
au début annoté et à l'impact ; puis comparaisons appariées caméra / ceinture, chute par chute
(différence, part des chutes où la ceinture est plus tardive, test de Wilcoxon), et par type de chute.

Limites à écrire : chutes jouées (le haut du corps part en premier ; dans une vraie glissade ce sont
souvent les pieds et le bassin) ; inclinaison caméra = projection dans le plan de l'image (une chute vers
ou loin de la caméra est sous-estimée) ; IMU à ~18 Hz (jusqu'à ~55 ms de retard).

Sans GPU, environ une minute.
Usage (depuis fall-lead-time) : python3 tools/motion_onset.py --data data/upfall_T15
"""

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import wilcoxon

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from flt.imu_calib import CALIB_FEATS, calib_features, camera_tilt  # noqa: E402

FPS = 30
LEVELS = (("p90", 90, 1), ("p95", 95, 1), ("p97,5", 97.5, 1), ("p99", 99, 1), ("p99,5", 99.5, 1), ("2×p99", 99, 2))
PAIRS = (("cam1_incl", "ceinture_incl"), ("cam2_incl", "ceinture_incl"),
         ("cam1_vitesse", "ceinture_rot_perp"), ("cam1_vitesse", "ceinture_rot"))
TYPES = {1: "avant (mains)", 2: "avant (genoux)", 3: "arrière", 4: "latérale", 5: "assis (chaise vide)"}


def torso_speed(K, lag=3):
    K = K.astype(np.float64)
    c = K[:, [1, 2, 7, 8]].mean(1)
    L = np.linalg.norm(K[:, [1, 2]].mean(1) - K[:, [7, 8]].mean(1), axis=1)
    v = np.full(len(K), np.nan)
    v[lag:] = np.linalg.norm(c[lag:] - c[:-lag], axis=1) / L[lag:]
    return v


def motion_onset(w, imp, thr, quiet=3):
    run = 0
    for i in range(imp - 1, -1, -1):
        if np.isfinite(w[i]) and w[i] < thr:
            run += 1
            if run >= quiet:
                return i + quiet
        else:
            run = 0
    return None


def q(x):
    x = np.asarray(x, float)
    x = x[np.isfinite(x)]
    return f"{np.median(x):+.2f} [{np.percentile(x, 25):+.2f} ; {np.percentile(x, 75):+.2f}]" if len(x) else "—"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    a = ap.parse_args()
    d = Path(a.data)
    V = pd.read_csv(d / "videos.csv")
    I = np.load(d / "frames_imu.npy")
    X = calib_features(I, V, "Belt")
    b = 2 * 6                                   # Belt dans l'ordre des sites
    S = {"ceinture_rot": np.linalg.norm(I[:, b + 3:b + 6].astype(np.float64), axis=1),
         "ceinture_rot_perp": X[:, CALIB_FEATS.index("w_perp")].astype(np.float64),
         "ceinture_incl": X[:, CALIB_FEATS.index("tilt")].astype(np.float64)}
    for c in (1, 2):
        p = d / f"frames_2d_cam{c}.npy"
        if p.exists():
            K = np.load(p)
            S[f"cam{c}_vitesse"] = torso_speed(K)
            S[f"cam{c}_incl"] = camera_tilt(K, V)

    stand = np.concatenate([np.arange(int(v.offset), int(v.offset) + int(v.n_frames))
                            for _, v in V[V.activity == 7].iterrows()])
    F = V[(V.onset >= 0) & (V.acc_peak > V.onset)].reset_index(drop=True)
    print(f"=== {len(F)} chutes ; seuils = percentiles du signal chez des sujets debout immobiles (activité 7)")

    on = {}                                      # (signal, niveau) -> début du mouvement − début annoté (s), par chute
    for name, w in S.items():
        ws = w[stand]
        ws = ws[np.isfinite(ws)]
        print(f"\n{name} : début du mouvement − début annoté (s), médiane [p25 ; p75] | impact − début du mouvement | censurées")
        for lab, pc, mult in LEVELS:
            thr = mult * np.percentile(ws, pc)
            res = []
            for _, v in F.iterrows():
                o, imp = int(v.offset), int(v.acc_peak)
                m = motion_onset(w[o:o + imp + 1], imp, thr)
                res.append(np.nan if m is None else (m - int(v.onset)) / FPS)
            res = np.array(res)
            on[(name, lab)] = res
            avail = (F.acc_peak - F.onset).to_numpy() / FPS - res
            print(f"   {lab:>6} (seuil {thr:8.3g}) | {q(res):26s} | {q(avail):26s} | {int(np.isnan(res).sum())}")

    print("\n=== Comparaisons appariées : début ceinture − début caméra (s), même niveau de seuil, chute par chute")
    print("   (> 0 : la ceinture voit le mouvement plus tard que la caméra)")
    for cam, belt in PAIRS:
        if (cam, "p99") not in on:
            continue
        print(f"\n{belt} contre {cam} : médiane [p25 ; p75] | ceinture plus tardive | n | Wilcoxon p")
        for lab, _, _ in LEVELS:
            x = on[(belt, lab)] - on[(cam, lab)]
            x = x[np.isfinite(x)]
            p = wilcoxon(x).pvalue if len(x) > 10 and np.any(x != 0) else np.nan
            print(f"   {lab:>6} | {q(x):26s} | {100 * np.mean(x > 0):4.0f} % | {len(x):3d} | {p:.1e}")

    print("\n=== Par type de chute, inclinaison, seuil p99 : début ceinture − début caméra (s)")
    for cam in ("cam1_incl", "cam2_incl"):
        if (cam, "p99") not in on:
            continue
        x_all = on[("ceinture_incl", "p99")] - on[(cam, "p99")]
        print(f"   {cam} :")
        for t, nm in TYPES.items():
            x = x_all[(F.activity == t).to_numpy()]
            x = x[np.isfinite(x)]
            print(f"      {nm:22s} {q(x):26s} | ceinture plus tardive {100 * np.mean(x > 0) if len(x) else np.nan:4.0f} % | n {len(x)}")


if __name__ == "__main__":
    main()
