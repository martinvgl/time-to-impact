#!/usr/bin/env python3
"""
evaluation/visibility_vs_impact.py — chaque capteur VOIT-IL la chute avant l'impact ? (sans modèle)

But (11/10/2026) : vérifier l'hypothèse qui porte la nouveauté du papier. La vidéo perd-elle le
sujet pendant la descente, juste avant l'impact, et cela dépend-il du point de vue et du sens de
la chute ? C'est ce qui limiterait l'avance d'un détecteur par caméra, quel que soit le modèle.

Pour chaque chute (début de chute et impact physique connus), aligné sur l'impact (pic |a| ceinture) :
  1. part des chutes où la frame est utilisable (aucun joint manquant après maintien causal),
     de −1,5 s à +1 s autour de l'impact, par capteur ;
  2. part de la phase de chute (début de chute → impact) couverte par une fenêtre valide
     (T frames complètes), par capteur et par type de chute (activités 1–5 d'UP-Fall).
Avec --data_sans_rotation (même base construite avec --sans_rotation), l'apport de l'image
tournée est donné à côté.

Usage (depuis fall-lead-time) :
    python3 evaluation/visibility_vs_impact.py --data data/upfall_T15_s1-9 \
        --data_sans_rotation data/upfall_T15_s1-9_sansrot
"""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

FPS = 30
FALLS = {1: "avant (mains)", 2: "avant (genoux)", 3: "arrière", 4: "côté", 5: "chaise vide"}
OFFSETS_S = [-1.5, -1.0, -0.7, -0.5, -0.3, -0.2, -0.1, 0.0, 0.3, 0.6, 1.0]


def load(d):
    d = Path(d)
    meta = json.load(open(d / "meta.json"))
    V = pd.read_csv(d / "videos.csv")
    I = np.isfinite(np.load(d / "frames_imu.npy"))
    belt = [i for i, c in enumerate(meta["channels"]) if c.startswith("Belt_")]
    src = {"imu_tous": I.all(1), "imu_ceinture": I[:, belt].all(1)}
    for c in meta["cameras"]:
        f = np.load(d / f"frames_2d_cam{c}.npy")
        src[f"cam{c}"] = np.isfinite(f.reshape(len(f), -1)).all(1)
    return meta, V, src


def per_fall(meta, V, src):
    T = meta["T"]
    F = V[V.fall & (V.onset >= 0) & (V.acc_peak > V.onset)]
    lo, hi = int(OFFSETS_S[0] * FPS), int(OFFSETS_S[-1] * FPS)
    rows, curves = [], {s: [] for s in src}
    for _, v in F.iterrows():
        o, n, on, pk = int(v.offset), int(v.n_frames), int(v.onset), int(v.acc_peak)
        for s, ok in src.items():
            okv = ok[o:o + n]
            c = np.full(hi - lo + 1, np.nan)
            for j, k in enumerate(range(lo, hi + 1)):
                if 0 <= pk + k < n:
                    c[j] = okv[pk + k]
            curves[s].append(c)
            cs = np.concatenate([[0], np.cumsum(~okv)])
            ends = np.arange(max(on, T - 1), pk)                  # fenêtres finissant pendant la chute
            win = (cs[ends + 1] - cs[ends + 1 - T]) == 0 if len(ends) else np.array([], bool)
            rows.append(dict(vid=v.vid, subject=v.subject, activity=v.activity, source=s,
                             fall_ms=1000 * (pk - on) / FPS,
                             covered=float(win.mean()) if len(win) else np.nan,
                             any_window=bool(win.any()) if len(win) else False))
    return pd.DataFrame(rows), {s: np.array(c) for s, c in curves.items()}, lo


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--data_sans_rotation", default=None)
    a = ap.parse_args()
    meta, V, src = load(a.data)
    R, C, lo = per_fall(meta, V, src)
    R0 = C0 = None
    if a.data_sans_rotation:
        m0, V0, s0 = load(a.data_sans_rotation)
        R0, C0, _ = per_fall(m0, V0, s0)
    n = R.vid.nunique()
    print(f"[i] {n} chutes avec début de chute et impact physique ; fenêtre T = {meta['T']} frames")
    print(f"    durée début de chute → impact : médiane {R.groupby('vid').fall_ms.first().median():.0f} ms")

    print("\n=== 1. Frame utilisable (aucun joint manquant), en % des chutes, autour de l'impact"
          + ("  [sans rotation entre crochets]" if C0 else ""))
    print("  t (s)  " + "".join(f"{s:>16s}" for s in C))
    for t in OFFSETS_S:
        j = int(round(t * FPS)) - lo
        line = f"  {t:+5.1f}  "
        for s in C:
            val = 100 * np.nanmean(C[s][:, j])
            cell = f"{val:5.0f}"
            if C0 is not None and s in C0:
                cell += f" [{100 * np.nanmean(C0[s][:, j]):3.0f}]"
            line += f"{cell:>16s}"
        print(line)

    print("\n=== 2. Part de la phase de chute (début → impact) couverte par une fenêtre valide, en %"
          + ("  [sans rotation]" if R0 is not None else ""))
    print("  type de chute       " + "".join(f"{s:>16s}" for s in C) + "   n")
    for act in [1, 2, 3, 4, 5, None]:
        sub = R if act is None else R[R.activity == act]
        sub0 = None if R0 is None else (R0 if act is None else R0[R0.activity == act])
        name = "toutes" if act is None else FALLS[act]
        line = f"  {name:18s}"
        for s in C:
            val = 100 * sub[sub.source == s].covered.mean()
            cell = f"{val:5.0f}"
            if sub0 is not None:
                cell += f" [{100 * sub0[sub0.source == s].covered.mean():3.0f}]"
            line += f"{cell:>16s}"
        print(line + f"  {sub.vid.nunique():3d}")

    print("\n=== 3. Chutes sans AUCUNE fenêtre valide pendant la phase de chute (le capteur ne peut pas alerter avant l'impact)")
    for s in C:
        x = R[R.source == s]
        print(f"  {s:5s} : {int((~x.any_window).sum())}/{len(x)}")

    out = Path(a.data) / "visibilite_vs_impact.csv"
    R.to_csv(out, index=False)
    print(f"\n[i] détail par chute : {out}")


if __name__ == "__main__":
    main()
