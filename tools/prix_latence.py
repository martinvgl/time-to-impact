#!/usr/bin/env python3
"""
tools/prix_latence.py — « prix de la latence » (20/10/2026, papier AROB, nouveauté « la caméra déclenche
la protection portée »).

Question : pour un appareil qui a besoin de D ms entre l'alarme du modèle et l'impact (latence de la chaîne
caméra + radio + déploiement de l'appareil), quelle part des chutes reste protégée, pour chaque capteur ?
Une chute est protégée à D si sa première alarme pendant la chute arrive au moins D ms avant l'impact
(D = 200 ms redonne le critère du chapitre 2).

Même protocole que evaluation/budget_point.py : budget de fausses alertes (5 FA/h par défaut), réglage de
chaque découpage choisi sur les 3 AUTRES découpages, jamais sur le test. Deux variantes :
  fixe  : le réglage choisi pour 200 ms (celui du résumé AROB, choix identique à budget_point.py),
          gardé pour tous les D : un seul système, regardé pour des appareils plus ou moins lents ;
  par_D : pour chaque D, le réglage qui protège le plus à D sur les autres découpages, sous le budget :
          ce que ferait un concepteur qui connaît le D de son appareil (variante de la figure).

Entrée : les fichiers *_refr5s_restcon_par_video.csv écrits par evaluation/pareto.py (corrigé le 20/10).
Aucune inférence, CPU seulement, quelques secondes.
Sorties : results/prix_latence.csv, results/prix_latence.png, et un tableau dans le terminal.

Usage (depuis fall-lead-time, venv activé) :
    python3 tools/prix_latence.py
"""

import argparse
import glob
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import beta

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "evaluation"))
from budget_point import choose as choose_200  # noqa: E402  (même choix que le résumé AROB)

KEYS = ["th_on", "h", "k"]
MODELES = [("Caméra 1 (côté)", "2d-cam1-window_mamba_falling-bce", "#2a78d6", "-"),
           ("Caméra 2 (face)", "2d-cam2-window_mamba_falling-bce", "#eb6834", "-"),
           ("IMU ceinture calibrée", "imu-Belt-calib_mamba_falling-bce", "#1baf7a", "--"),
           ("IMU ceinture, normes", "imu-Belt-norm_mamba_falling-bce", "#eda100", "--")]
D_TABLE = (0, 100, 200, 300, 400, 500, 600)


def tag_of(p):
    return Path(p).name.split("_test")[1].split("_")[0]


def charge(ck, modele, suf):
    files = sorted(glob.glob(f"{ck}/upfall_T15_{modele}_test*_seed42_T15_best{suf}_par_video.csv"))
    return {tag_of(p): pd.read_csv(p) for p in files}


def resume_reglages(PV):
    """Par réglage : avances des chutes (NaN → −1 : pas d'alarme pendant la chute), fausses alertes, heures."""
    out = {}
    for key, R in PV.groupby(KEYS):
        f = R[R.fall]
        out[key] = dict(lead=np.nan_to_num(f.lead_ms.to_numpy(float), nan=-1.0),
                        n_fa=int(R.n_fa.sum()), heures=R.obs_s.sum() / 3600)
    return out


def choisir_a_D(src, budget, d):
    """Réglage qui protège le plus à d sous le budget (départage : avance médiane, puis FA/h) ;
    si aucun réglage ne tient le budget, le moins de fausses alertes (comme budget_point.py)."""
    rows = []
    for key, s in src.items():
        lead = s["lead"]
        det = lead[lead >= 0]
        rows.append((key, float(np.mean(lead >= d - 1e-6)) if len(lead) else 0.0,
                     float(np.median(det)) if len(det) else -1.0, s["n_fa"] / s["heures"]))
    ok = [r for r in rows if r[3] <= budget]
    if ok:
        return sorted(ok, key=lambda r: (-r[1], -r[2], r[3]))[0][0]
    return sorted(rows, key=lambda r: r[3])[0][0]


def fusion(parts):
    """Additionne les résumés de plusieurs découpages, réglage par réglage."""
    out = {}
    for P in parts:
        for key, s in P.items():
            o = out.setdefault(key, dict(lead=[], n_fa=0, heures=0.0))
            o["lead"].append(s["lead"])
            o["n_fa"] += s["n_fa"]
            o["heures"] += s["heures"]
    for o in out.values():
        o["lead"] = np.concatenate(o["lead"])
    return out


def ic_proportion(k, n, a=0.05):
    """Intervalle de Clopper-Pearson à 95 %."""
    lo = beta.ppf(a / 2, k, n - k + 1) if k > 0 else 0.0
    hi = beta.ppf(1 - a / 2, k + 1, n - k) if k < n else 1.0
    return lo, hi


def courbe(TE, budget, Ds):
    tags = sorted(TE)
    S = {t: resume_reglages(TE[t]) for t in tags}
    autres = {t: fusion([S[u] for u in tags if u != t]) for t in tags}
    fixe = {}
    for t in tags:                                  # réglage de 200 ms, exactement celui de budget_point.py
        src = pd.concat([TE[u] for u in tags if u != t], ignore_index=True)
        c, _ = choose_200(src, budget)
        fixe[t] = next(key for key in S[t] if np.isclose(key[0], c.th_on) and np.isclose(key[1], c.h) and key[2] == c.k)
    rows = []
    for d in Ds:
        for variante in ("fixe", "par_D"):
            k_tot = n_tot = fa_tot = 0
            h_tot = 0.0
            regl = []
            for t in tags:
                key = fixe[t] if variante == "fixe" else choisir_a_D(autres[t], budget, d)
                s = S[t][key]
                k_tot += int(np.sum(s["lead"] >= d - 1e-6))
                n_tot += len(s["lead"])
                fa_tot += s["n_fa"]
                h_tot += s["heures"]
                regl.append(f"{key[0]:g}")
            lo, hi = ic_proportion(k_tot, n_tot)
            rows.append(dict(variante=variante, D_ms=d, protegees=k_tot / n_tot, n_protegees=k_tot, n_chutes=n_tot,
                             ic_bas=lo, ic_haut=hi, fa_per_h_test=fa_tot / h_tot, seuils="/".join(regl)))
    return pd.DataFrame(rows)


def figure(res, out_png, budget):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    ink, ink2, grid, surface = "#0b0b0b", "#52514e", "#e6e5e1", "#ffffff"
    fig, ax = plt.subplots(figsize=(6.4, 4.0), dpi=200)
    fig.patch.set_facecolor(surface)
    ax.set_facecolor(surface)
    pts = []
    for nom, _, couleur, style in MODELES:
        r = res[(res.capteur == nom) & (res.variante == "par_D")].sort_values("D_ms")
        if r.empty:
            continue
        ax.fill_between(r.D_ms, 100 * r.ic_bas, 100 * r.ic_haut, color=couleur, alpha=0.12, linewidth=0)
        ax.plot(r.D_ms, 100 * r.protegees, style, color=couleur, linewidth=2, solid_capstyle="round", label=nom)
        y200 = 100 * r.set_index("D_ms").protegees.get(200, np.nan)
        if np.isfinite(y200):                      # point de lecture du papier : D = 200 ms
            ax.plot([200], [y200], "o", color=couleur, markersize=6, markeredgecolor=surface,
                    markeredgewidth=1.5, zorder=3)
            pts.append([y200, f"{y200:.0f} %"])
    # valeurs à D = 200 ms (texte en encre neutre), écartées si elles se chevauchent
    pts.sort()
    for i in range(1, len(pts)):
        pts[i][0] = max(pts[i][0], pts[i - 1][0] + 5)
    for y, txt in pts:
        ax.annotate(txt, xy=(200, y), xytext=(7, 0), textcoords="offset points", va="center",
                    fontsize=7.5, color=ink)
    ax.axvline(200, color=ink2, linewidth=0.8, linestyle=":", zorder=0)
    ax.text(193, 50, "critère du chapitre 2 (200 ms)", rotation=90, ha="right", va="center",
            fontsize=7, color=ink2)
    ax.set_xlim(0, res.D_ms.max())
    ax.set_ylim(0, 100)
    ax.set_xlabel("Temps nécessaire entre l'alarme et l'impact, D (ms)", fontsize=8.5, color=ink)
    ax.set_ylabel("Chutes encore protégées (%)", fontsize=8.5, color=ink)
    ax.set_title(f"Prix de la latence, budget {budget:g} FA/h (seuil choisi sur les autres sujets)",
                 fontsize=9, color=ink, loc="left")
    ax.grid(True, color=grid, linewidth=0.6)
    ax.set_axisbelow(True)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(grid)
    ax.tick_params(colors=ink2, labelsize=7.5)
    ax.legend(fontsize=7.5, frameon=False, loc="upper right")
    fig.tight_layout()
    fig.savefig(out_png, facecolor=surface)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoints", default="results/checkpoints")
    ap.add_argument("--suffixe", default="_refr5s_restcon", help="suffixe des fichiers par vidéo (pareto.py)")
    ap.add_argument("--budget", type=float, default=5.0)
    ap.add_argument("--d_max", type=int, default=800)
    ap.add_argument("--pas", type=int, default=10)
    ap.add_argument("--out", default="results/prix_latence")
    a = ap.parse_args()

    Ds = list(range(0, a.d_max + 1, a.pas))
    parts = []
    for nom, modele, _, _ in MODELES:
        TE = charge(a.checkpoints, modele, a.suffixe)
        if len(TE) != 4:
            print(f"[!] {nom} : {len(TE)} découpage(s) trouvé(s) au lieu de 4, capteur sauté")
            continue
        r = courbe(TE, a.budget, Ds)
        r.insert(0, "capteur", nom)
        parts.append(r)
    if not parts:
        raise SystemExit("aucun capteur complet : vérifier --checkpoints et --suffixe")
    res = pd.concat(parts, ignore_index=True)
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    res.to_csv(a.out + ".csv", index=False)

    n = int(res.n_chutes.iloc[0])
    print(f"=== Prix de la latence : budget {a.budget:g} FA/h, seuil de chaque découpage choisi sur les 3 autres | {n} chutes")
    print("    Chutes protégées (%) quand l'appareil a besoin de D ms entre l'alarme et l'impact.")
    for variante, titre in (("fixe", "réglage choisi pour 200 ms, gardé pour tous les D"),
                            ("par_D", "réglage choisi pour chaque D")):
        print(f"\n--- {variante} : {titre}")
        print("    " + f"{'capteur':24s}" + "".join(f"{f'D={d}':>9s}" for d in D_TABLE))
        for nom, *_ in MODELES:
            r = res[(res.capteur == nom) & (res.variante == variante)].set_index("D_ms")
            if r.empty:
                continue
            print("    " + f"{nom:24s}" + "".join(f"{100 * r.protegees[d]:8.0f}%" for d in D_TABLE))
        print("    FA/h sur le test : " + " | ".join(
            f"{nom.split(' (')[0]} {res[(res.capteur == nom) & (res.variante == variante)].fa_per_h_test.min():.1f}–"
            f"{res[(res.capteur == nom) & (res.variante == variante)].fa_per_h_test.max():.1f}"
            for nom, *_ in MODELES if not res[res.capteur == nom].empty))

    cam = res[(res.capteur == MODELES[0][0]) & (res.variante == "par_D")].set_index("D_ms").protegees
    imu = res[(res.capteur == MODELES[2][0]) & (res.variante == "par_D")].set_index("D_ms").protegees
    if len(cam) and len(imu):
        print("\n    Rapport caméra 1 / IMU calibrée (par_D) : " + " | ".join(
            f"D={d} : {cam[d] / imu[d]:.1f}×" if imu[d] > 0 else f"D={d} : IMU 0 %" for d in (200, 300, 400)))
    figure(res, a.out + ".png", a.budget)
    print(f"\n[i] sorties : {a.out}.csv, {a.out}.png")


if __name__ == "__main__":
    main()
