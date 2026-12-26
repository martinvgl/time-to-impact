#!/usr/bin/env python3
"""
tools/alarm_timing.py — QUAND tombent les alarmes dans les vidéos de chute, et qui sont les sujets difficiles ?

Constat (16/10/2026, validation croisée) : pour les caméras, plus de la moitié des « fausses alertes »
sont dans les vidéos de chute, AVANT le début de chute annoté (caméra 1 : 39 sur 49). Avec la période
réfractaire de 5 s, une alarme un peu trop tôt bloque l'alarme pendant la chute : la chute compte
alors comme manquée. Hypothèse : beaucoup d'« oublis » sont des alarmes juste avant le début annoté
(annotation manuelle, à l'œil, sur des images à 18 Hz), pas des chutes ratées.

Pour un réglage (θ, h, k, réfractaire), sur les prédictions de test des 4 découpages :
  1. première alarme de chaque vidéo de chute, par rapport au début de chute annoté et à l'impact ;
  2. bilan par sujet (chutes protégées à 200 ms, fausses alertes en ADL), pour trouver les sujets difficiles ;
  3–5. vérification sans modèle : le corps bouge-t-il déjà (|ω| de la ceinture, vitesse du torse vue par
     chaque caméra) quand l'alarme « trop tôt » tombe ?
     Si oui, le début annoté (manuel, à l'œil) est en retard sur le vrai début du mouvement.

Usage (depuis fall-lead-time) :
    python3 tools/alarm_timing.py --data data/upfall_T15 --nom "caméra 2" --th 0.95 --h 0.0 --k 5 \
        --preds "results/checkpoints/upfall_T15_2d-cam2-window_mamba_falling-bce_test*_seed42_T15_best_preds_test.npz"
"""

import argparse
import glob
import json
from pathlib import Path

import numpy as np
import pandas as pd

FPS = 30
BINS = [(-99, -1.0, "plus de 1 s avant le début"), (-1.0, -0.5, "1 à 0,5 s avant le début"),
        (-0.5, -0.2, "0,5 à 0,2 s avant le début"), (-0.2, 0.0, "moins de 0,2 s avant le début")]


def alarm_onsets(r, frames, th_on, h, k, alpha=1.0):           # même logique que evaluation/pareto.py
    th_off = th_on - h                                          # alpha < 1 : lissage EMA (contrôleur RESTCON, 11/11)
    on, run, starts, prev, acc = False, 0, [], None, None
    for v, f in zip(r, frames):
        if prev is not None and f != prev + 1:
            on, run, acc = False, 0, None
        prev = f
        if alpha < 1.0:
            acc = v if acc is None else alpha * v + (1.0 - alpha) * acc
            v = acc
        if on:
            if v < th_off:
                on, run = False, 0
        else:
            run = run + 1 if v >= th_on else 0
            if run >= k:
                on = True
                starts.append(int(f))
    return starts


def refractory(starts, n):
    out = []
    for s in starts:
        if not out or s >= out[-1] + n:
            out.append(s)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--preds", required=True, help="fichiers *_preds_test.npz des découpages (entre guillemets)")
    ap.add_argument("--nom", default="capteur")
    ap.add_argument("--th", type=float, required=True)
    ap.add_argument("--h", type=float, default=0.0)
    ap.add_argument("--k", type=int, default=5)
    ap.add_argument("--refractory_s", type=float, default=5.0)
    ap.add_argument("--restcon", action="store_true",
                    help="contrôleur RESTCON comme pareto.py --controller restcon : EMA 0,3, k = 3, h = θ × (1 − 0,35/0,65)")
    a = ap.parse_args()
    d = Path(a.data)
    V = pd.read_csv(d / "videos.csv").set_index("vid")
    wv, we = np.load(d / "win_video.npy"), np.load(d / "win_end.npy")
    refr = int(round(a.refractory_s * FPS))
    alpha = 1.0
    if a.restcon:
        a.h, a.k, alpha = round(a.th * (1 - 0.35 / 0.65), 4), 3, 0.3

    rows = []
    for p in sorted(glob.glob(a.preds)):
        tag = Path(p).name.split("_test")[1].split("_")[0]
        subs = [int(x) for x in tag.split("-")]
        z = np.load(p)
        win, r = z["win"], z["r"]
        vv = wv[win]
        for vid in V.index[V.subject.isin(subs)]:
            sel = vv == vid
            f = we[win][sel]
            o = np.argsort(f)
            starts = refractory(alarm_onsets(r[sel][o], f[o], a.th, a.h, a.k, alpha), refr)
            v = V.loc[vid]
            if v.onset >= 0 and v.acc_peak <= v.onset:
                continue                                   # exclues comme dans pareto.py
            if v.onset < 0 and bool(v.fall):
                continue                                   # essai de chute sans tag : exclu
            fall = v.onset >= 0
            row = dict(vid=vid, subject=int(v.subject), activity=int(v.activity), fall=fall,
                       n_alarms=len(starts), dur_s=v.n_frames / FPS)
            if fall:
                on, imp = int(v.onset), int(v.acc_peak)
                first = starts[0] if starts else None
                det = [s for s in starts if on <= s < imp]           # règle de pareto.py (pre_s = 0)
                row.update(first=first if first is not None else -1, on=on, imp=imp,
                           offset=int(v.offset), first_vs_onset_s=(first - on) / FPS if first is not None else np.nan,
                           first_vs_impact_s=(first - imp) / FPS if first is not None else np.nan,
                           protected=bool(det) and (imp - det[0]) * 1000 / FPS >= 200,
                           any_in_fall=bool(det),
                           n_pre=sum(1 for s in starts if s < on),
                           pre_onset_s=on / FPS)
            rows.append(row)
    R = pd.DataFrame(rows)
    R["fall"] = R.fall.astype(bool)
    F = R[R.fall].copy()
    for c in ("protected", "any_in_fall"):
        F[c] = F[c].astype(bool)
    print(f"=== {a.nom} | θ={a.th} h={a.h} k={a.k} EMA {alpha:g} réfractaire {a.refractory_s:g} s | "
          f"{len(F)} chutes, {R.subject.nunique()} sujets")

    print("\n1. Première alarme des vidéos de chute, par rapport au début de chute annoté :")
    x = F.first_vs_onset_s
    for lo, hi, name in BINS:
        n = int(((x >= lo) & (x < hi)).sum())
        print(f"   {name:34s} {n:4d}  ({100 * n / len(F):4.1f} %)")
    after = F[x >= 0]
    y = after.first_vs_impact_s
    print(f"   {'après le début, ≥ 200 ms avant impact':34s} {int((y <= -0.2).sum()):4d}  ({100 * (y <= -0.2).sum() / len(F):4.1f} %)")
    print(f"   {'après le début, < 200 ms avant impact':34s} {int(((y > -0.2) & (y < 0)).sum()):4d}  ({100 * ((y > -0.2) & (y < 0)).sum() / len(F):4.1f} %)")
    print(f"   {'après l impact':34s} {int((y >= 0).sum()):4d}  ({100 * (y >= 0).sum() / len(F):4.1f} %)")
    print(f"   {'aucune alarme':34s} {int(x.isna().sum()):4d}  ({100 * x.isna().sum() / len(F):4.1f} %)")
    print(f"\n   protégées à 200 ms (comme pareto.py) : {int(F.protected.sum())}/{len(F)} ({100 * F.protected.mean():.1f} %)")
    early = F[x < 0]
    if len(early):
        print(f"   chutes avec alarme avant le début : {len(early)} ({int(early.n_pre.sum())} alarmes) ; "
              f"parmi elles, aucune alarme pendant la chute : {int((~early.any_in_fall).sum())}, "
              f"protégées quand même : {int(early.protected.sum())}")
        print(f"   non protégées : {int((~F.protected).sum())}, dont alarme avant le début sans alarme pendant la chute : "
              f"{int((~early.any_in_fall).sum())}")
        print(f"   pré-début disponible dans ces vidéos : médiane {early.pre_onset_s.median():.2f} s "
              f"(toutes les chutes : {F.pre_onset_s.median():.2f} s)")
        print("   par type de chute : " + ", ".join(f"A{int(k_)} {int(n)}" for k_, n in early.activity.value_counts().sort_index().items()))

    print("\n2. Par sujet : chutes | protégées à 200 ms | alarme avant le début | sans alarme | FA en ADL | heures ADL | FA/h ADL")
    A = R[~R.fall]
    for s in sorted(R.subject.unique()):
        f, adl = F[F.subject == s], A[A.subject == s]
        hrs = adl.dur_s.sum() / 3600
        print(f"   S{s:<3d} {len(f):3d} | {100 * f.protected.mean():4.0f} % | {int((f.first_vs_onset_s < 0).sum()):3d} | "
              f"{int(f.first_vs_onset_s.isna().sum()):3d} | {int(adl.n_alarms.sum()):3d} | {hrs:4.2f} | "
              f"{adl.n_alarms.sum() / hrs if hrs else np.nan:5.1f}")

    onset_check("3. Mouvement mesuré par l'IMU ceinture, |ω| (sans modèle)", imu_signal(d), V, F, "unités du CSV")
    for cam in (1, 2):
        if (d / f"frames_2d_cam{cam}.npy").exists():
            onset_check(f"{3 + cam}. Mouvement mesuré par la caméra {cam}, vitesse du torse (keypoints, sans modèle)",
                        cam_signal(d, cam), V, F, "longueurs de torse par 0,1 s")


def motion_onset(w, imp, thr, quiet=3):
    """Début du mouvement mesuré, sans modèle : en remontant depuis l'impact, première frame après
    le dernier passage calme (|ω| < thr pendant `quiet` frames). None si jamais calme (censuré)."""
    run = 0
    for i in range(imp - 1, -1, -1):
        if np.isfinite(w[i]) and w[i] < thr:
            run += 1
            if run >= quiet:
                return i + quiet
        else:
            run = 0
    return None


def imu_signal(d, site="Belt"):
    """|ω| du capteur (norme : insensible au sens de montage)."""
    ch = json.load(open(d / "meta.json"))["channels"]
    I = np.load(d / "frames_imu.npy")
    return np.linalg.norm(I[:, [ch.index(f"{site}_gyr_{k}") for k in "xyz"]].astype(np.float64), axis=1)


def cam_signal(d, cam, lag=3):
    """Vitesse du centre du torse (épaules + hanches) sur 0,1 s, en longueurs de torse :
    insensible à la distance à la caméra. Keypoints bruts, sans modèle."""
    K = np.load(d / f"frames_2d_cam{cam}.npy").astype(np.float64)
    c = K[:, [1, 2, 7, 8]].mean(1)
    L = np.linalg.norm(K[:, [1, 2]].mean(1) - K[:, [7, 8]].mean(1), axis=1)
    v = np.full(len(K), np.nan)
    v[lag:] = np.linalg.norm(c[lag:] - c[:-lag], axis=1) / L[lag:]
    return v                                      # (les premières frames de chaque vidéo voient la fin de la précédente : sans effet, on ne remonte pas si loin)


def onset_check(title, w, V, F, unit):
    """Le corps bouge-t-il déjà quand l'alarme « trop tôt » tombe ? Début du mouvement mesuré
    (sans modèle) comparé au début annoté et à l'alarme."""
    from scipy.stats import mannwhitneyu
    stand = np.concatenate([w[int(v.offset):int(v.offset) + int(v.n_frames)] for _, v in V[V.activity == 7].iterrows()])
    stand = stand[np.isfinite(stand)]
    p95, p99 = np.percentile(stand, [95, 99])
    print(f"\n{title} : debout immobile p95 {p95:.3g}, p99 {p99:.3g} ({unit})")
    early = (F.first_vs_onset_s < 0).to_numpy()
    print("   seuil | début du mouvement − début annoté, médiane [p25, p75] (s) : chutes à alarme avant le début | autres "
          "| test (Mann-Whitney) | alarmes avant le début tombées APRÈS le début du mouvement | censurées")
    for thr in (p95, p99, 2 * p99):
        dm, after, cens = [], [], 0
        for _, f in F.iterrows():
            o_, imp_ = int(f["offset"]), int(f["imp"])
            m = motion_onset(w[o_:o_ + imp_ + 1], imp_, thr)
            if m is None:
                cens += 1
                dm.append(np.nan)
                continue
            dm.append((m - f["on"]) / FPS)
            if f["first_vs_onset_s"] < 0:
                after.append(int(f["first"]) >= m)
        dm = np.array(dm)
        q = lambda x: f"{np.nanmedian(x):+.2f} [{np.nanpercentile(x, 25):+.2f}, {np.nanpercentile(x, 75):+.2f}]" \
            if np.isfinite(x).any() else "-"
        a_, b_ = dm[early], dm[~early]
        a_, b_ = a_[np.isfinite(a_)], b_[np.isfinite(b_)]
        pv = mannwhitneyu(a_, b_).pvalue if len(a_) and len(b_) else np.nan
        print(f"   {thr:6.3g} | {q(dm[early]):24s} | {q(dm[~early]):24s} | p = {pv:.3f} | "
              f"{sum(after)}/{len(after)} | {cens}")


if __name__ == "__main__":
    main()