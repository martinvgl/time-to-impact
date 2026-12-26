#!/usr/bin/env python3
"""
tools/plot_risk.py — courbes de risque r(t) des modèles sur quelques vidéos de test (diagnostic).

Lit les prédictions déjà calculées par pareto.py (<checkpoint>_preds_test.npz) : pas de GPU.
Une figure par sujet : une ligne par vidéo (3 chutes, marche, assis, saut, allongé),
une courbe par modèle, avec le début de chute (vert), l'impact physique (rouge) et
le début du tag « au sol » (gris).

Usage (depuis fall-lead-time) :
    python3 tools/plot_risk.py --data data/upfall_T15 --subject 2 \
        --preds results/checkpoints/A_preds_test.npz,results/checkpoints/B_preds_test.npz
"""

import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

FPS = 30
SHOW = [(1, 1, "chute avant (mains)"), (3, 1, "chute arrière"), (5, 1, "chute assis (chaise vide)"),
        (6, 1, "marche"), (8, 1, "assis"), (10, 1, "saut"), (11, 1, "allongé")]


def short(p):
    n = Path(p).name
    for key in ("imu-Belt", "imu-Ankle+Belt+Neck+Wrist", "2d-cam1", "2d-cam2", "imu-all"):
        if key in n:
            tgt = n.split("_mamba_")[1].split("_")[0] if "_mamba_" in n else ""
            return f"{key} ({tgt})"
    return n[:30]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--preds", required=True, help="fichiers *_preds_test.npz séparés par des virgules")
    ap.add_argument("--subject", type=int, default=2)
    ap.add_argument("--out", default="results/figures")
    a = ap.parse_args()
    d = Path(a.data)
    V = pd.read_csv(d / "videos.csv")
    wv, we = np.load(d / "win_video.npy"), np.load(d / "win_end.npy")
    P = [(short(p), np.load(p)) for p in a.preds.split(",")]

    rows = []
    for act, tr, name in SHOW:                     # essai demandé, sinon le premier essai disponible
        m = (V.subject == a.subject) & (V.activity == act)
        if m.any():
            trs = sorted(V[m].trial)
            rows.append((act, tr if tr in trs else trs[0], name))
    if not rows:
        raise SystemExit(f"aucune vidéo du sujet {a.subject} dans {d}")
    fig, axes = plt.subplots(len(rows), 1, figsize=(12, 2.2 * len(rows)), squeeze=False)
    for ax, (act, tr, name) in zip(axes[:, 0], rows):
        v = V[(V.subject == a.subject) & (V.activity == act) & (V.trial == tr)].iloc[0]
        for lab, z in P:
            sel = wv[z["win"]] == v.vid
            f = we[z["win"]][sel]
            o = np.argsort(f)
            ax.plot(f[o] / FPS, z["r"][sel][o], lw=1, label=lab)
        for col, key in (("green", "onset"), ("red", "acc_peak"), ("gray", "fallen")):
            if v[key] >= 0:
                ax.axvline(v[key] / FPS, color=col, ls="--", lw=1)
        ax.set_ylim(-0.05, 1.05)
        ax.set_ylabel("r(t)")
        ax.set_title(f"S{a.subject} A{act} T{tr} — {name}", fontsize=9, loc="left")
    axes[0, 0].legend(fontsize=7, loc="upper left")
    axes[-1, 0].set_xlabel("temps (s) — vert : début de chute, rouge : impact, gris : début « au sol »")
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    p = out / f"risque_S{a.subject}.png"
    fig.tight_layout()
    fig.savefig(p, dpi=110)
    print(f"[i] figure : {p}")


if __name__ == "__main__":
    main()
