#!/usr/bin/env python3
"""
tools/check_ramp_timing.py — audit : pourquoi la rampe échoue-t-elle, et la référence d'impact est-elle juste ?

Deux vérifications, sans GPU (lit les prédictions déjà calculées *_preds_test.npz des 4 découpages) :

A. Cible et sorties alignées sur l'impact (pic |a| de la ceinture) : pour chaque chute, la cible rampe
   (frame_risk.npy, celle qui a servi à l'entraînement) et la sortie r(t) de chaque modèle, de −1,2 s à
   +1,5 s autour de l'impact. Médiane [p25 ; p75] sur les chutes. Puis l'instant où r dépasse 0,65 pour la
   première fois, par rapport à l'impact. Et r pendant la fin de l'ADL « allongé ».
   Hypothèse à vérifier : la cible rampe vaut ≈ 0,5 à l'impact (elle monte jusqu'au tag « au sol », 0,9 s
   plus tard), donc un modèle qui la suit ne dépasse 0,65 qu'après l'impact.

B. L'impact est-il au bon endroit ? Estimation indépendante, par la caméra : arrivée au sol = premier instant
   après le début de chute où le centre du torse a fait 90 % de sa descente (hauteur avant la chute →
   hauteur une fois au sol). Comparée au pic |a| (notre impact) et au tag « au sol ».
   Si l'arrivée au sol vue par la caméra tombe près du pic |a|, la référence d'impact est bonne.
   Si elle tombe près du tag « au sol », c'est le pic |a| qui est trop tôt, et toute l'évaluation est biaisée.

Usage (depuis fall-lead-time) :
    python3 tools/check_ramp_timing.py --data data/upfall_T15 \
      --modeles "rampe cam1=results/checkpoints/upfall_T15_2d-cam1-window_mamba_ramp-mse_test*_seed42_T15_best_preds_test.npz" \
      --modeles "falling cam1=results/checkpoints/upfall_T15_2d-cam1-window_mamba_falling-bce_test*_seed42_T15_best_preds_test.npz"
"""

import argparse
import glob
from pathlib import Path

import numpy as np
import pandas as pd

FPS = 30
OFFS = np.arange(-36, 46, 3)          # −1,2 s à +1,5 s


def q(x):
    x = np.asarray(x, float)
    x = x[np.isfinite(x)]
    return f"{np.median(x):5.2f} [{np.percentile(x, 25):4.2f};{np.percentile(x, 75):4.2f}]" if len(x) else "      —        "


def qs(x):
    x = np.asarray(x, float)
    x = x[np.isfinite(x)]
    return f"{np.median(x):+.2f} s [{np.percentile(x, 25):+.2f} ; {np.percentile(x, 75):+.2f}] (n = {len(x)})" if len(x) else "—"


FOLD = {}


def ramp_impact_target(V, n_total):
    """Cible ramp_impact (flt/data.py, 17/10) : 0 → 1 du début de chute à l'impact, NaN ensuite."""
    t = np.zeros(n_total, np.float32)
    for _, v in V[V.onset >= 0].iterrows():
        o, on, pk, n = int(v.offset), int(v.onset), int(v.acc_peak), int(v.n_frames)
        if pk > on:
            t[o + on:o + pk + 1] = np.linspace(0.0, 1.0, pk - on + 1)
            t[o + pk + 1:o + n] = np.nan
        else:
            t[o + on:o + n] = np.nan
    return t


def video_signals(V, wv, we, pattern):
    """r par vidéo et par frame (NaN là où aucune fenêtre ne finit), à partir des prédictions de test des découpages."""
    out = {}
    for p in sorted(glob.glob(pattern)):
        tag = Path(p).name.split("_test")[1].split("_")[0]
        z = np.load(p)
        win, r = z["win"], z["r"]
        vv, ee = wv[win], we[win]
        for vid in np.unique(vv):
            a = np.full(int(V.loc[vid, "n_frames"]), np.nan)
            m = vv == vid
            a[ee[m]] = r[m]
            out[int(vid)] = a
            FOLD[int(vid)] = tag
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--modeles", action="append", default=[], help="'nom=motif des *_preds_test.npz' (répétable)")
    ap.add_argument("--cible", default="ramp", choices=["ramp", "ramp_impact"], help="cible affichée en première colonne")
    ap.add_argument("--seuils", default="0.65", help="seuils dont on donne le premier passage, ex. 0.4,0.65")
    ap.add_argument("--seulement_B", action="store_true", help="seulement la partie B (référence d'impact, sans prédictions)")
    ap.add_argument("--out", default="results/impact_reference.csv", help="décalage par chute (partie B)")
    a = ap.parse_args()
    d = Path(a.data)
    V = pd.read_csv(d / "videos.csv").set_index("vid", drop=False)
    risk = np.load(d / "frame_risk.npy")
    if a.cible == "ramp_impact":
        risk = ramp_impact_target(V, len(risk))
    wv, we = np.load(d / "win_video.npy"), np.load(d / "win_end.npy")
    F = V[(V.onset >= 0) & (V.acc_peak > V.onset) & (V.fallen > V.onset)]
    print(f"=== {len(F)} chutes avec début, pic |a| et tag « au sol »")
    print(f"    début → pic |a| : {qs((F.acc_peak - F.onset) / FPS)}")
    print(f"    pic |a| → « au sol » : {qs((F.fallen - F.acc_peak) / FPS)}")

    M = {}
    for spec in a.modeles:
        name, pat = spec.split("=", 1)
        M[name] = video_signals(V, wv, we, pat)
        if not M[name]:
            print(f"[!] aucun fichier pour {name} : {pat}")

    if a.seulement_B:
        partie_B(d, F, a.out)
        return

    # ── A. cible et sorties alignées sur l'impact ──
    names = [f"cible {a.cible}"] + list(M)
    print("\nA. Médiane [p25 ; p75] sur les chutes, alignée sur l'impact (pic |a|)")
    print("   t − impact | " + " | ".join(f"{n:>18s}" for n in names))
    for dt in OFFS:
        cols = []
        tgt = []
        for _, v in F.iterrows():
            i = int(v.acc_peak) + dt
            tgt.append(risk[int(v.offset) + i] if 0 <= i < int(v.n_frames) else np.nan)
        cols.append(q(tgt))
        for n in M:
            vals = []
            for _, v in F.iterrows():
                s = M[n].get(int(v.vid))
                i = int(v.acc_peak) + dt
                vals.append(s[i] if s is not None and 0 <= i < len(s) else np.nan)
            cols.append(q(vals))
        print(f"   {dt / FPS:+6.1f} s   | " + " | ".join(f"{c:>18s}" for c in cols))

    for thr in [float(x) for x in a.seuils.split(",")]:
      print(f"\n   Premier passage de r au-dessus de {thr} (à partir de 1 s avant le début de chute), par rapport à l'impact :")
      for n in M:
        t = []
        for _, v in F.iterrows():
            s = M[n].get(int(v.vid))
            if s is None:
                continue
            lo = max(0, int(v.onset) - FPS)
            idx = np.where(s[lo:] >= thr)[0]
            t.append((lo + idx[0] - int(v.acc_peak)) / FPS if len(idx) else np.nan)
        t = np.array(t)
        print(f"      {n:18s} {qs(t)} ; jamais : {int(np.isnan(t).sum())} ; avant l'impact − 200 ms : "
              f"{100 * np.mean(t[np.isfinite(t)] <= -0.2):.0f} %")

    print("\n   Échelle de sortie par découpage : r médian 200 ms avant l'impact (chutes) | r médian, fin de l'ADL « allongé »")
    for n in M:
        for tag in sorted(set(FOLD[v] for v in M[n])):
            pre = [M[n][int(v.vid)][int(v.acc_peak) - 6] for _, v in F.iterrows()
                   if FOLD.get(int(v.vid)) == tag and int(v.vid) in M[n] and int(v.acc_peak) >= 6]
            ly = [np.nanmedian(M[n][int(v.vid)][int(0.7 * len(M[n][int(v.vid)])):]) for _, v in V[V.activity == 11].iterrows()
                  if FOLD.get(int(v.vid)) == tag and int(v.vid) in M[n]]
            print(f"      {n:18s} {tag:14s} {q(pre)} | {q(ly)}")

    print("\n   r pendant la fin (30 %) de l'ADL « allongé » :")
    L = V[V.activity == 11]
    for n in M:
        vals = []
        for _, v in L.iterrows():
            s = M[n].get(int(v.vid))
            if s is not None:
                k = len(s)
                vals.append(np.nanmedian(s[int(0.7 * k):]) if np.isfinite(s[int(0.7 * k):]).any() else np.nan)
        print(f"      {n:18s} {q(vals)}")

    partie_B(d, F, a.out)


def partie_B(d, F, out):
    """B. Arrivée au sol vue par la caméra contre le pic |a| ; dispersion chute par chute (§32)."""
    lignes = []
    print("\nB. Arrivée au sol vue par la caméra (centre du torse à 90 % de sa descente), par rapport au pic |a| et au tag « au sol »")
    for c in (1, 2):
        p = d / f"frames_2d_cam{c}.npy"
        if not p.exists():
            continue
        K = np.load(p).astype(np.float64)
        y = K[:, [1, 2, 7, 8], 1].mean(1)          # y image : grand = bas
        arr, desc = [], []
        for _, v in F.iterrows():
            o, on, fa = int(v.offset), int(v.onset), int(v.fallen)
            y0 = np.nanmedian(y[o + max(0, on - 10):o + on + 1])
            y1 = np.nanmedian(y[o + fa:o + min(int(v.n_frames), fa + 15)])
            if not (np.isfinite(y0) and np.isfinite(y1)) or y1 - y0 < 20:     # descente < 20 px : non mesurable
                arr.append(np.nan)
                continue
            seg = y[o + on:o + min(int(v.n_frames), fa + 15)]
            k = np.where(seg >= y0 + 0.9 * (y1 - y0))[0]
            arr.append(on + k[0] if len(k) else np.nan)
            desc.append(y1 - y0)
        arr = np.array(arr, float)
        print(f"   caméra {c} (descente médiane {np.median(desc):.0f} px, {int(np.isfinite(arr).sum())} chutes mesurables) :")
        print(f"      arrivée au sol − pic |a|      : {qs((arr - F.acc_peak.to_numpy()) / FPS)}")
        print(f"      « au sol » (tag) − arrivée    : {qs((F.fallen.to_numpy() - arr) / FPS)}")
        print(f"      arrivée au sol − début annoté : {qs((arr - F.onset.to_numpy()) / FPS)}")
        dt = (arr - F.acc_peak.to_numpy()) / FPS
        f = dt[np.isfinite(dt)]
        if len(f):
            print(f"      dispersion (arrivée − pic) : p10 {np.percentile(f, 10):+.2f} s | p90 {np.percentile(f, 90):+.2f} s | "
                  f"|écart| ≤ 70 ms : {100 * np.mean(np.abs(f) <= 0.070 + 1e-9):.0f} % | ≤ 100 ms : "
                  f"{100 * np.mean(np.abs(f) <= 0.100 + 1e-9):.0f} % | ≤ 200 ms : {100 * np.mean(np.abs(f) <= 0.200 + 1e-9):.0f} %")
        lignes.append(pd.DataFrame(dict(camera=c, vid=F.vid.to_numpy(), subject=F.subject.to_numpy(),
                                        arrivee_moins_pic_s=dt)))
    if lignes:
        Path(out).parent.mkdir(parents=True, exist_ok=True)
        pd.concat(lignes, ignore_index=True).to_csv(out, index=False)
        print(f"[i] décalage par chute : {out}")


if __name__ == "__main__":
    main()