#!/usr/bin/env python3
"""
tools/figure_exemples.py — figure 3 du papier AROB : exemples de prévision du temps avant l'impact (22/10/2026, §31).

Caméra 1, graine 42 par défaut (variable SEED comme les autres scripts). Pour trois chutes choisies sans les regarder
(rangs 20 %, 50 % et 80 % de l'erreur moyenne après l'alarme, parmi les chutes avec au moins 8 fenêtres après
l'alarme), trace :
  - le vrai temps restant (diagonale) et le temps prévu par la sonde sur l'état caché, depuis le début de la chute ;
  - l'instant de l'alarme (réglage du résumé : 5 FA/h, seuil choisi sur les autres découpages) ;
  - l'intervalle à 90 % après l'alarme (marges apprises sur les autres sujets, comme tools/prevision_garantie.py).

Usage (depuis fall-lead-time, venv activé) :
    python3 tools/figure_exemples.py
Sorties : results/figures/figure3_exemples.pdf, .png et figure3_chutes.csv
"""

import argparse
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
for p in (ROOT / "tools", ROOT / "evaluation"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))
import controle_alarme as ca  # noqa: E402
import prevision_garantie as ga  # noqa: E402

SEED = int(os.environ.get("SEED", "42"))
PREV_DIR = "results/prevision" if SEED == 42 else f"results/prevision_seed{SEED}"
MODELE = "2d-cam1-window_mamba_falling-bce"
COL = "état caché"
RANGS = (0.2, 0.5, 0.8)
NOMS = ("20th percentile", "50th percentile", "80th percentile")
N_MIN = 8


def choisir(W):
    """Chutes classées par erreur moyenne après l'alarme ; renvoie celles aux rangs RANGS."""
    e = (W[COL] - W.restant_ms).abs()
    g = W.assign(e=e).groupby("vid").agg(subject=("subject", "first"), n=("e", "size"), mae=("e", "mean"),
                                        avance_ms=("avance_ms", "first"))
    g = g[g.n >= N_MIN].sort_values(["mae", "n"]).reset_index()
    if len(g) < 3:
        raise SystemExit(f"[!] seulement {len(g)} chute(s) avec au moins {N_MIN} fenêtres après l'alarme")
    idx = [int(round(r * (len(g) - 1))) for r in RANGS]
    return g.iloc[idx].assign(exemple=list(NOMS)).reset_index(drop=True)


def tracer(P, W, C, out):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.size": 7, "font.family": "serif"})
    fig, axes = plt.subplots(1, 3, figsize=(3.45, 1.85), sharey=True)
    for ax, c in zip(axes, C.itertuples()):
        f = P[P.vid == c.vid].sort_values("restant_ms", ascending=False)
        w = W[W.vid == c.vid].sort_values("restant_ms", ascending=False)
        t = -f.restant_ms.to_numpy()
        ax.plot(t, f.restant_ms, color="0.5", lw=0.8, ls="--", label="true")
        ax.plot(t, f[COL], color="black", lw=1.0, label="forecast")
        ax.fill_between(-w.restant_ms.to_numpy(), w.lo, w.hi, color="tab:blue", alpha=0.25, lw=0, label="90% interval")
        ax.axvline(-c.avance_ms, color="tab:orange", lw=0.9, label="alarm")
        ax.set_title(f"{c.exemple}\nMAE {c.mae:.0f} ms", fontsize=6.5)
        ax.set_xlim(min(t.min(), -c.avance_ms) - 30, 0)
        ax.set_ylim(0, max(1100.0, float(f.restant_ms.max()), float(np.nanmax(w.hi)) if len(w) else 0.0) + 50)
        ax.tick_params(labelsize=6)
    axes[0].set_ylabel("remaining (ms)")
    axes[1].set_xlabel("time relative to impact (ms)")
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=4, fontsize=5.5, frameon=False)
    fig.tight_layout(pad=0.3, w_pad=0.4, rect=(0, 0.08, 1, 1))
    out.mkdir(parents=True, exist_ok=True)
    fig.savefig(out / "figure3_exemples.pdf")
    fig.savefig(out / "figure3_exemples.png", dpi=200)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoints", default="results/checkpoints")
    ap.add_argument("--suffixe", default="_refr5s_restcon")
    ap.add_argument("--prevision", default=PREV_DIR)
    ap.add_argument("--budget", type=float, default=5.0)
    ap.add_argument("--out", default="results/figures")
    a = ap.parse_args()
    ca.SEED = SEED
    f = Path(a.prevision) / "tau_caméra_1.csv"
    TE = ca.charge_par_video(a.checkpoints, MODELE, a.suffixe)
    if not f.exists() or len(TE) != 4:
        raise SystemExit(f"[!] {f} absent ou fichiers par vidéo incomplets ({len(TE)} découpage(s) sur 4)")
    P = pd.read_csv(f)
    W = ga.fenetres_apres(P, TE, a.budget)
    W["lo"], W["hi"] = ga.intervalles(W, COL)
    C = choisir(W)
    dedans = []
    for c in C.itertuples():
        w = W[W.vid == c.vid]
        dedans.append(float(np.mean((w.restant_ms >= w.lo - 1e-6) & (w.restant_ms <= w.hi + 1e-6))))
    C["dans_intervalle"] = dedans
    out = Path(a.out)
    tracer(P, W, C, out)
    C.to_csv(out / "figure3_chutes.csv", index=False)
    print(f"=== Figure 3 (caméra 1, graine {SEED}) : chutes aux rangs 20 / 50 / 80 % de l'erreur après l'alarme "
          f"(parmi {W.groupby('vid').size().ge(N_MIN).sum()} chutes avec ≥ {N_MIN} fenêtres)")
    for c in C.itertuples():
        print(f"    {c.exemple:24s} vidéo {c.vid} (sujet {c.subject}) | fenêtres {c.n} | erreur moyenne {c.mae:.0f} ms | "
              f"alarme {c.avance_ms:.0f} ms avant l'impact | impact dans l'intervalle : {100 * c.dans_intervalle:.0f} %")
    print(f"[i] sorties : {out}/figure3_exemples.pdf, .png, figure3_chutes.csv")


if __name__ == "__main__":
    main()