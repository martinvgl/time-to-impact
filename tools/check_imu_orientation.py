#!/usr/bin/env python3
"""
tools/check_imu_orientation.py — le capteur de ceinture est-il orienté pareil chez tous les sujets ?

Hypothèse (14/10/2026) : le modèle IMU ceinture donne r = 1 pendant toute la vidéo « assis » du sujet 2
et r ≈ 0 pendant « allongé », l'inverse de ce qu'il devrait apprendre. Si le capteur n'est pas monté
dans le même sens d'un sujet à l'autre, la direction de la gravité (accélération moyenne au repos)
change de sujet en sujet, et le modèle confond les postures.

Sortie : pour chaque sujet, accélération moyenne de la ceinture (x, y, z) pendant « debout »
(activité 7), « assis » (8) et « allongé » (11), et l'angle entre sa gravité « debout » et celle
du sujet médian. Des angles de plusieurs dizaines de degrés = orientation différente.

Usage : python3 tools/check_imu_orientation.py --data data/upfall_T15 --site Belt
"""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--site", default="Belt")
    a = ap.parse_args()
    d = Path(a.data)
    meta = json.load(open(d / "meta.json"))
    ch = meta["channels"]
    acc = [ch.index(f"{a.site}_acc_{k}") for k in "xyz"]
    I = np.load(d / "frames_imu.npy")[:, acc].astype(np.float64)
    V = pd.read_csv(d / "videos.csv")

    rows = []
    for s in sorted(V.subject.unique()):
        row = {"sujet": s}
        for act, name in ((7, "debout"), (8, "assis"), (11, "allonge")):
            vv = V[(V.subject == s) & (V.activity == act)]
            x = np.concatenate([I[int(v.offset):int(v.offset) + int(v.n_frames)] for _, v in vv.iterrows()]) \
                if len(vv) else np.empty((0, 3))
            x = x[np.isfinite(x).all(1)]
            m = x.mean(0) if len(x) else np.full(3, np.nan)
            row[name] = m
            row[f"|{name}|"] = float(np.linalg.norm(m))
        rows.append(row)

    ref = np.nanmedian(np.stack([r["debout"] for r in rows]), axis=0)
    ref = ref / np.linalg.norm(ref)
    print(f"capteur {a.site} : accélération moyenne (x, y, z) par posture ; angle = écart de la gravité "
          f"« debout » au sujet médian")
    print(f"  {'sujet':>5}  {'debout':>22}  {'assis':>22}  {'allongé':>22}  {'angle':>6}")
    for r in rows:
        g = r["debout"]
        ang = np.degrees(np.arccos(np.clip(np.dot(g / np.linalg.norm(g), ref), -1, 1))) if np.isfinite(g).all() else np.nan
        f = lambda v: "(" + ", ".join(f"{x:5.2f}" for x in v) + ")"
        print(f"  {r['sujet']:>5}  {f(r['debout']):>22}  {f(r['assis']):>22}  {f(r['allonge']):>22}  {ang:5.0f}°")


if __name__ == "__main__":
    main()
