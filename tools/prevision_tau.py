#!/usr/bin/env python3
"""
tools/prevision_tau.py — le « quand » est-il plus que la physique de la chute ? (§26 des résultats, 20/10/2026)

Compare la prévision du temps restant avant l'impact par l'état caché (test 1, tools/prevision_tests.py) à des
références physiques calculées sur la pose, de façon causale :
  τ1                  : hauteur du bassin / vitesse de descente (« temps avant contact » de Lee, 1976) ;
  τ2                  : temps pour atteindre le sol avec la vitesse ET l'accélération actuelles ;
  cinématique apprise : ridge sur 8 grandeurs (hauteur, vitesse, accélération, angle du tronc, vitesse angulaire,
                        τ1, τ2, τ de l'angle) ; le point de contact (le bassin ne touche pas le sol) est appris sur
                        d'autres sujets : c'est la référence physique la plus forte ;
puis l'état caché, et l'état caché + cinématique (l'état gagne-t-il à recevoir la hauteur absolue ?).
Sondes en plus : l'état caché code-t-il la hauteur et la vitesse de descente ? (R², un sujet à la fois).

Grandeurs physiques, sur les keypoints en pixels de la même caméra (base flt.data.Pool), avec les seules frames
passées : sol et échelle sur la première seconde valide AVANT le début de chute (sujet debout) : sol = bas des
chevilles, échelle = longueur du tronc ; hauteur = (sol − bassin) / échelle ; vitesse : droite sur les 7 dernières
frames (233 ms) ; hauteur actuelle et accélération : parabole sur les 9 dernières (300 ms).
Le modèle ne voit pas la hauteur absolue (normalisation « window ») : la référence a une information qu'il n'a pas.
Caméras seulement (l'IMU n'a pas de pose).

Mêmes fenêtres (fin entre le début annoté et l'impact) et même validation que le test 1 : pour chaque découpage,
sonde apprise sur les autres sujets de test, un sujet à la fois, α par validation interne. Après l'alarme : mêmes
fenêtres que tools/controle_alarme.py (si les fichiers par vidéo de pareto.py sont là).

Règle de décision (écrite avant, §26 ; caméra 1, tranche 200–600 ms restants) :
  PLUS QUE LA PHYSIQUE   : l'état caché bat la meilleure référence physique (τ1, τ2 ou cinématique apprise)
                           de ≥ 15 %, au total et dans ≥ 3 découpages sur 4 ;
  LA PHYSIQUE FAIT MIEUX : la meilleure référence physique bat l'état caché de ≥ 15 %, au total et ≥ 3 sur 4 ;
  COMME LA PHYSIQUE      : sinon.
  En plus : si « état caché + cinématique » bat l'état caché de ≥ 15 %, la hauteur absolue manque au modèle.

Coût : CPU, quelques minutes (états cachés relus dans results/prevision/, base chargée une fois, pas de GPU).
Usage (depuis fall-lead-time, venv activé) :
    python3 tools/prevision_tau.py
Sorties : results/prevision/tau_caméra_<n>.csv (par fenêtre) et resume_tau.csv.
"""

import argparse
import os
SEED = int(os.environ.get("SEED", "42"))          # graine des modèles (variable d'environnement, 42 par défaut)
PREV_DIR = "results/prevision" if SEED == 42 else f"results/prevision_seed{SEED}"
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
for p in (ROOT, ROOT / "tools", ROOT / "evaluation"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))
import prevision_tests as pt  # noqa: E402  (mêmes fenêtres, mêmes sondes, même cache d'états cachés)

FPS = pt.FPS
MS = pt.MS
CAP_MS = 1500.0                             # au-delà, « pas de contact prévu »
K_V, K_A = 7, 9                             # frames pour la vitesse (233 ms) et la parabole (300 ms)
N_REF = 30                                  # frames debout pour le sol et l'échelle (1 s)
L_SH, R_SH, L_HIP, R_HIP, L_ANK, R_ANK = 1, 2, 7, 8, 11, 12      # 13 joints de RESTCON (flt/risk.KEEP_IDXS)
V_MIN, A_MIN, W_MIN = 0.05, 0.05, 5.0       # longueurs de tronc/s, longueurs de tronc/s², degrés/s
MODELES = [("Caméra 1 (côté)", "2d-cam1-window_mamba_falling-bce", 1),
           ("Caméra 2 (face)", "2d-cam2-window_mamba_falling-bce", 2)]
NOMS_K = ["hauteur", "vitesse", "accélération", "angle", "vitesse angulaire", "τ1 (ms)", "τ2 (ms)", "τ angle (ms)"]
PHYS = ("τ1", "τ2", "cinématique apprise")
COLS = ("état caché",) + PHYS + ("état caché + cinématique", "constante")
COURTS = ("état caché", "τ1", "τ2", "cinématique", "état+cinémat.", "constante")     # en-têtes du tableau
BANDES = ((0, 200), (200, 400), (400, 600), (600, 10_000))


# ── 1. Grandeurs physiques (causales) ──────────────────────────────────────────────────────────

def moyenne2(p, q):
    """Milieu de deux points (…, 2), en gardant celui qui est vu si l'autre manque."""
    fp, fq = np.isfinite(p), np.isfinite(q)
    s = np.where(fp, p, 0.0) + np.where(fq, q, 0.0)
    n = fp.astype(float) + fq.astype(float)
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(n > 0, s / np.maximum(n, 1.0), np.nan)


def angle_tronc(sh, hp):
    """Angle du tronc (bassin → épaules) par rapport à la verticale de l'image, en degrés : 0 debout, 90 couché."""
    vec = sh - hp
    return np.degrees(np.arctan2(np.abs(vec[..., 0]), -vec[..., 1]))


def reperes(k, off, n_avant):
    """Sol (y en pixels, bas des chevilles) et longueur du tronc (pixels), sur les N_REF premières frames valides
    AVANT le début de chute (sujet debout). Causal : rien après le début de chute."""
    seg = k[off:off + max(int(n_avant), 0)]
    if not len(seg):
        return np.nan, np.nan
    sh, hp = moyenne2(seg[:, L_SH], seg[:, R_SH]), moyenne2(seg[:, L_HIP], seg[:, R_HIP])
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        ank = np.fmax(seg[:, L_ANK, 1], seg[:, R_ANK, 1])
    ok = np.isfinite(sh).all(1) & np.isfinite(hp).all(1) & np.isfinite(ank)
    idx = np.where(ok)[0][:N_REF]
    if len(idx) < 5:
        return np.nan, np.nan
    tronc = float(np.median(np.linalg.norm(sh[idx] - hp[idx], axis=1)))
    return float(np.median(ank[idx])), (tronc if tronc > 1.0 else np.nan)


def ajuste(t, y, deg):
    ok = np.isfinite(y)
    if ok.sum() < deg + 2:
        return None
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return np.polyfit(t[ok], y[ok], deg)            # puissance la plus haute d'abord


def cinematique(k, off, e, sol, tronc):
    """Les 8 grandeurs à la frame e (locale) de la vidéo qui commence à off, avec les frames ≤ e seulement."""
    out = np.full(8, np.nan)
    if not (np.isfinite(sol) and np.isfinite(tronc)):
        return out
    g = off + int(e)
    idx = np.arange(max(off, g - K_A + 1), g + 1)
    seg = k[idx]
    t = (idx - g) / FPS
    sh, hp = moyenne2(seg[:, L_SH], seg[:, R_SH]), moyenne2(seg[:, L_HIP], seg[:, R_HIP])
    h = (sol - hp[:, 1]) / tronc
    ang = angle_tronc(sh, hp)
    cv, cq, cw = ajuste(t[-K_V:], h[-K_V:], 1), ajuste(t, h, 2), ajuste(t[-K_V:], ang[-K_V:], 1)
    if cv is None or cq is None:
        return out
    h0, v, a, v2 = cq[2], -cv[0], -2.0 * cq[0], -cq[1]          # descente et accélération vers le bas > 0
    tau1 = 0.0 if h0 <= 0 else (CAP_MS if v <= V_MIN else min(h0 / v * 1000.0, CAP_MS))
    if h0 <= 0:
        tau2 = 0.0
    elif a > A_MIN:
        tau2 = min((-v2 + np.sqrt(max(v2 * v2 + 2.0 * a * h0, 0.0))) / a * 1000.0, CAP_MS)
    else:
        tau2 = CAP_MS if v2 <= V_MIN else min(h0 / v2 * 1000.0, CAP_MS)
    if cw is None:
        ang0 = w = taua = np.nan
    else:
        w, ang0 = cw[0], cw[1]
        taua = 0.0 if ang0 >= 90.0 else (CAP_MS if w <= W_MIN else min((90.0 - ang0) / w * 1000.0, CAP_MS))
    out[:] = [h0, v, a, ang0, w, tau1, tau2, taua]
    return out


# ── 2. Sondes (mêmes que le test 1) ─────────────────────────────────────────────────────────────

def sonde(X, y, S, positif=True):
    """Ridge apprise sur les autres sujets, un sujet à la fois, α par validation interne (pt.choisir_alpha) ;
    valeurs manquantes remplacées par la médiane d'apprentissage."""
    pred = np.full(len(y), np.nan)
    for s in np.unique(S):
        te, tr = S == s, S != s
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            med = np.nanmedian(X[tr], axis=0)
        med = np.where(np.isfinite(med), med, 0.0)
        Xtr, Xte = np.where(np.isfinite(X[tr]), X[tr], med), np.where(np.isfinite(X[te]), X[te], med)
        a = pt.choisir_alpha(Xtr, y[tr], S[tr], pt.neg_mae)
        p = pt.ridge_predict(pt.ridge_fit(Xtr, y[tr], a), Xte)
        pred[te] = np.maximum(p, 0.0) if positif else p
    return pred


def r2_sonde(H, z, S):
    ok = np.isfinite(z)
    if ok.sum() < 20 or len(np.unique(S[ok])) < 2:
        return np.nan
    p = sonde(H[ok], z[ok], S[ok], positif=False)
    return float(1.0 - np.sum((z[ok] - p) ** 2) / np.sum((z[ok] - z[ok].mean()) ** 2))


def test_tau(D, k, V):
    """D : états cachés d'un découpage (cache de prevision_tests.py) ; k : keypoints (F, 13, 2) de la caméra ;
    V : vidéos de la base (offset, onset). Fenêtres de la chute : fin entre le début annoté et l'impact (exclu)."""
    m = D["end"] >= D["onset"]
    vid, end, S = D["vid"][m].astype(int), D["end"][m].astype(int), D["subject"][m]
    y = (D["peak"][m] - D["end"][m]) * MS
    off, on = V.offset.to_numpy(), V.onset.to_numpy()
    rep = {v: reperes(k, int(off[v]), int(on[v])) for v in np.unique(vid)}
    K = np.array([cinematique(k, int(off[v]), e, *rep[v]) for v, e in zip(vid, end)]).reshape(-1, 8)
    H = D["H"][m]
    const = np.full(len(y), np.nan)
    for s in np.unique(S):
        const[S == s] = y[S != s].mean()
    pred = {"constante": const,
            "τ1": np.where(np.isfinite(K[:, 5]), K[:, 5], const),
            "τ2": np.where(np.isfinite(K[:, 6]), K[:, 6], const),
            "cinématique apprise": sonde(K, y, S),
            "état caché": sonde(H, y, S),
            "état caché + cinématique": sonde(np.hstack([H, K]), y, S)}
    r2 = {"hauteur": r2_sonde(H, K[:, 0], S), "vitesse": r2_sonde(H, K[:, 1], S)}
    P = pd.DataFrame(dict(subject=S, vid=vid, restant_ms=y, **pred))
    for j, c in enumerate(NOMS_K):
        P[c] = K[:, j]
    return P, r2, float(np.mean(np.isfinite(K).all(1))) if len(K) else np.nan


# ── 3. Résumés et verdict ──────────────────────────────────────────────────────────────────────

def mae(g, c):
    return float(np.mean(np.abs(g[c] - g.restant_ms))) if len(g) else np.nan


def tranche(P, lo=200.0, hi=600.0):
    return P[(P.restant_ms >= lo - 1e-6) & (P.restant_ms < hi - 1e-6)]


def meilleure_physique(g):
    e = {c: mae(g, c) for c in PHYS}
    c = min(e, key=lambda x: e[x] if np.isfinite(e[x]) else np.inf)
    return c, e[c]


def verdict_tau(P):
    b = tranche(P)
    c_tot, e_phys = meilleure_physique(b)
    e_h = mae(b, "état caché")
    plus = moins = 0
    for _, g in b.groupby("decoupage"):
        _, ep = meilleure_physique(g)
        eh = mae(g, "état caché")
        plus += int(eh <= 0.85 * ep)
        moins += int(ep <= 0.85 * eh)
    if e_h <= 0.85 * e_phys and plus >= 3:
        v = (f"PLUS QUE LA PHYSIQUE : l'état caché ({e_h:.0f} ms) bat la meilleure référence physique "
             f"({c_tot}, {e_phys:.0f} ms) de {100 * (1 - e_h / e_phys):.0f} %, dans {plus} découpages sur 4")
    elif e_phys <= 0.85 * e_h and moins >= 3:
        v = (f"LA PHYSIQUE FAIT MIEUX : {c_tot} ({e_phys:.0f} ms) bat l'état caché ({e_h:.0f} ms) de "
             f"{100 * (1 - e_phys / e_h):.0f} %, dans {moins} découpages sur 4")
    else:
        v = (f"COMME LA PHYSIQUE : état caché {e_h:.0f} ms, meilleure référence physique {c_tot} {e_phys:.0f} ms "
             f"(écart < 15 % au total, ou trop peu de découpages : {plus} pour l'état caché, {moins} pour la physique)")
    e_hk = mae(b, "état caché + cinématique")
    gain = 1.0 - e_hk / e_h
    v2 = (f"la hauteur absolue manque au modèle : état caché + cinématique {e_hk:.0f} ms ({100 * gain:.0f} % de mieux)"
          if gain >= 0.15 else f"la cinématique ajoute peu à l'état caché : {e_hk:.0f} ms ({100 * gain:+.0f} %)")
    return v, v2


def apres_alarme(P, ck_dir, modele, suf, budget):
    """Mêmes fenêtres que tools/controle_alarme.py : après l'alarme, 200–600 ms restants. None si fichiers absents."""
    import controle_alarme as ca
    TE = ca.charge_par_video(ck_dir, modele, suf)
    if len(TE) != 4:
        return None
    parts = []
    for t in sorted(TE):
        src = pd.concat([TE[u] for u in TE if u != t], ignore_index=True)
        c, _ = ca.choose(src, budget)
        leads = ca.au_reglage(TE[t], c).drop_duplicates("vid").set_index("vid").lead_ms
        parts.append(ca.fenetres_apres_alarme(P[P.vid.isin(leads.index)], leads))
    return pd.concat(parts, ignore_index=True)


# ── 4. Programme ───────────────────────────────────────────────────────────────────────────────

def base(ckpt, pools):
    """La base (keypoints en pixels) du checkpoint, chargée une seule fois (sans le modèle, sans GPU)."""
    import torch
    from flt.data import Pool
    d = torch.load(ckpt, map_location="cpu", weights_only=False)["data_dir"]
    if d not in pools:
        pools[d] = Pool(d)
    return pools[d]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoints", default="results/checkpoints")
    ap.add_argument("--out", default=PREV_DIR, help="cache des états cachés (prevision_tests.py) et sorties")
    ap.add_argument("--suffixe", default="_refr5s_restcon", help="fichiers par vidéo de pareto.py (après l'alarme)")
    ap.add_argument("--budget", type=float, default=5.0)
    a = ap.parse_args()

    pools, lignes = {}, []
    print("=== τ : le « quand » est-il plus que la physique de la chute ? Sondes apprises sur les autres sujets du "
          "découpage, un sujet à la fois ; erreur absolue moyenne (ms) sur le temps restant avant l'impact")
    for nom, modele, cam in MODELES:
        parts, r2s, couv = [], [], []
        for tag in pt.TAGS:
            D = pt.donnees(modele, tag, a.checkpoints, a.out, pools, "cpu")
            if D is None:
                continue
            pool = base(Path(a.checkpoints) / f"upfall_T15_{modele}_{tag}_seed{SEED}_T15_best.pth", pools)
            P, r2, c = test_tau(D, pool.frames_2d[cam], pool.videos)
            parts.append(P.assign(decoupage=tag))
            r2s.append(r2)
            couv.append(c)
        if len(parts) < 4:
            print(f"\n[!] {nom} : {len(parts)} découpage(s) sur 4, capteur sauté")
            continue
        P = pd.concat(parts, ignore_index=True)
        P.to_csv(Path(a.out) / f"tau_{nom.split(' ')[0].lower()}_{nom.split(' ')[1]}.csv", index=False)
        print(f"\n--- {nom} | grandeurs physiques calculables : {100 * np.mean(couv):.0f} % des fenêtres")
        print("    " + f"{'tranche':26s}{'n':>6s}" + "".join(f"{c:>15s}" for c in COURTS))
        blocs = [(f"{lo}–{hi if hi < 10_000 else '…'} ms", tranche(P, lo, hi)) for lo, hi in BANDES]
        blocs += [("200–600 ms (décision)", tranche(P)), ("toute la chute", P)]
        W = apres_alarme(P, a.checkpoints, modele, a.suffixe, a.budget)
        if W is not None:
            blocs.append(("après l'alarme, 200–600", W))
        for lab, g in blocs:
            print("    " + f"{lab:26s}{len(g):6d}" + "".join(f"{mae(g, c):15.0f}" for c in COLS))
            lignes.append(dict(capteur=nom, tranche=lab, n=len(g), **{c: mae(g, c) for c in COLS}))
        if W is None:
            print("    (fichiers par vidéo de pareto.py absents : ligne « après l'alarme » non calculée)")
        v, v2 = verdict_tau(P)
        print(f"    → {v}" + ("" if nom.startswith("Caméra 1") else "  (règle écrite pour la caméra 1)"))
        print(f"    → {v2}")
        for tag, g in tranche(P).groupby("decoupage", sort=False):
            c, ep = meilleure_physique(g)
            print(f"      découpage {tag[4:]:15s} 200–600 ms : état caché {mae(g, 'état caché'):.0f} | "
                  f"meilleure physique {ep:.0f} ({c}) | τ1 {mae(g, 'τ1'):.0f} | τ2 {mae(g, 'τ2'):.0f} | "
                  f"état + cinématique {mae(g, 'état caché + cinématique'):.0f} ms")
        print("    l'état caché code-t-il la physique ? R² (moyenne des découpages) : hauteur "
              f"{np.nanmean([r['hauteur'] for r in r2s]):.2f} | vitesse de descente {np.nanmean([r['vitesse'] for r in r2s]):.2f}")
        lignes.append(dict(capteur=nom, tranche="R² hauteur", n=len(P), **{"état caché": np.nanmean([r["hauteur"] for r in r2s])}))
        lignes.append(dict(capteur=nom, tranche="R² vitesse", n=len(P), **{"état caché": np.nanmean([r["vitesse"] for r in r2s])}))
    if not lignes:
        raise SystemExit("aucun capteur complet : vérifier --checkpoints et le cache de --out")
    pd.DataFrame(lignes).to_csv(Path(a.out) / "resume_tau.csv", index=False)
    print(f"\n[i] sorties : {a.out}/resume_tau.csv et les fichiers tau_*.csv (par fenêtre)")


if __name__ == "__main__":
    main()
