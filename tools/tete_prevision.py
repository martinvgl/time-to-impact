#!/usr/bin/env python3
"""
tools/tete_prevision.py — tête de prévision sur le modèle gelé (§28 des résultats, 20/10/2026).

Le temps restant avant l'impact est appris, non plus sur 3–4 sujets (la sonde des §24–27), mais sur les 13 sujets
d'entraînement et de validation de chaque découpage, avec la hauteur et la vitesse (§26) en plus. Le modèle d'alarme
est gelé : il ne change pas. Têtes ridge (α par validation interne, un sujet d'entraînement à la fois) :
    tête : état caché ; tête : cinématique ; tête : état + cinématique.
Évaluation sur les sujets de test du découpage (jamais vus par le modèle ni par la tête), mêmes fenêtres que les
tests précédents (fin entre le début annoté et l'impact), contre la sonde « sonde : état caché » (§24, recalculée ici
à l'identique). Puis intervalles à 90 % et « quand agir », comme au §27.
Diagnostic du décalage : erreur de la tête sur les sujets d'entraînement (validation croisée par sujet) contre
erreur sur les sujets de test. Si la seconde est bien plus grande, les états des sujets nouveaux diffèrent.

Règles de décision (écrites avant, §28 ; caméra 1, tranche 200–600 ms) :
  PRÉVISION ENTRAÎNÉE RETENUE : la meilleure tête bat la sonde de ≥ 10 %, au total et dans ≥ 3 découpages sur 4 ;
  LA SONDE RESTE LA RÉFÉRENCE : sinon.
  En plus : « tête : état + cinématique » contre « tête : état caché » (la hauteur et la vitesse aident-elles de ≥ 10 % ?).

Coût : GPU quelques minutes (inférence des fenêtres de chute des sujets d'entraînement, une fois, mise en cache dans
results/prevision/*_etats_app.npz), puis CPU quelques minutes.
Usage (depuis fall-lead-time, venv activé) :
    python3 tools/tete_prevision.py
Sorties (results/prevision/) : tete_caméra_<n>.csv (par fenêtre), resume_tete.csv, tete_intervalles.csv,
tete_quand_agir.csv.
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
import prevision_tests as pt  # noqa: E402  (fenêtres, sondes, cache des états de test)
import prevision_tau as tau  # noqa: E402  (cinématique, base)
import prevision_garantie as ga  # noqa: E402  (intervalles, quand agir)
import controle_alarme as ca  # noqa: E402  (réglages de l'alarme)

MODELES = [("Caméra 1 (côté)", "2d-cam1-window_mamba_falling-bce", 1),
           ("Caméra 2 (face)", "2d-cam2-window_mamba_falling-bce", 2)]
SONDE = "sonde : état caché"
TETES = ("tête : état caché", "tête : cinématique", "tête : état + cinématique")
COLS = (SONDE,) + TETES + ("constante",)
COURTS = ("sonde", "tête : état", "tête : cinémat.", "tête : état+cin.", "constante")
BANDES = ((0, 200), (200, 400), (400, 600), (600, 10_000))


# ── 1. États cachés des sujets d'entraînement (inférence, en cache) ─────────────────────────────

def etats_apprentissage(modele, tag, ck_dir, out_dir, pools, device, charge=None, predict=None):
    """États cachés des fenêtres de chute des sujets d'entraînement et de validation du découpage (inférence
    seulement), de PRE frames avant le début annoté jusqu'à l'impact ; mis en cache (*_etats_app.npz)."""
    ckpt = Path(ck_dir) / f"upfall_T15_{modele}_{tag}_seed{SEED}_T15_best.pth"
    if not ckpt.exists():
        return None
    out = Path(out_dir) / f"{ckpt.stem}_etats_app.npz"
    key = f"{ckpt.resolve()}|{ckpt.stat().st_mtime_ns}|PRE{pt.PRE}|app"
    if out.exists():
        z = np.load(out, allow_pickle=False)
        if str(z["key"]) == key:
            return {k: z[k] for k in z.files if k != "key"}
    if predict is None:
        from flt.infer import predict
    ck, pool, split, spec, model = (charge or pt.charge)(ckpt, pools)
    win = pt.fenetres_chute(pool, np.concatenate([split["train"], split["validation"]]))
    _, H = predict(model, pool, win, spec, device, hidden=True)
    V = pool.videos
    vid = pool.win_video[win]
    D = dict(win=win, vid=vid, end=pool.win_end[win], subject=V.subject.to_numpy()[vid],
             activity=V.activity.to_numpy()[vid], onset=V.onset.to_numpy()[vid], peak=V.acc_peak.to_numpy()[vid],
             H=np.asarray(H, np.float32))
    out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out, key=np.array(key), **D)
    print(f"[i] états cachés des sujets d'entraînement extraits : {out.name} ({len(win)} fenêtres)")
    return D


# ── 2. Têtes ─────────────────────────────────────────────────────────────────────────────────────

def fenetres(D, k, V):
    """Fenêtres de chute (fin ≥ début annoté) : sujet, vidéo, temps restant, état caché, cinématique (§26)."""
    m = D["end"] >= D["onset"]
    vid, end = D["vid"][m].astype(int), D["end"][m].astype(int)
    off, on = V.offset.to_numpy(), V.onset.to_numpy()
    rep = {v: tau.reperes(k, int(off[v]), int(on[v])) for v in np.unique(vid)}
    K = np.array([tau.cinematique(k, int(off[v]), e, *rep[v]) for v, e in zip(vid, end)]).reshape(-1, 8)
    return dict(S=D["subject"][m], vid=vid, y=(D["peak"][m] - D["end"][m]) * pt.MS, H=D["H"][m], K=K)


def impute(Xtr, *Xs):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        med = np.nanmedian(Xtr, axis=0)
    med = np.where(np.isfinite(med), med, 0.0)
    return [np.where(np.isfinite(X), X, med) for X in (Xtr,) + Xs]


def tete(Xtr, ytr, Str, Xte):
    """Ridge apprise sur les sujets d'entraînement ; α par validation interne, un sujet d'entraînement à la fois.
    Renvoie aussi l'erreur en validation croisée par sujet sur l'entraînement (diagnostic du décalage)."""
    Xtr, Xte = impute(Xtr, Xte)
    a = pt.choisir_alpha(Xtr, ytr, Str, pt.neg_mae)
    cv = np.full(len(ytr), np.nan)
    for s in np.unique(Str):
        te = Str == s
        cv[te] = np.maximum(pt.ridge_predict(pt.ridge_fit(Xtr[~te], ytr[~te], a), Xtr[te]), 0.0)
    pred = np.maximum(pt.ridge_predict(pt.ridge_fit(Xtr, ytr, a), Xte), 0.0)
    return pred, cv


def analyse_decoupage(D_app, D_test, k, V, tag):
    A, T = fenetres(D_app, k, V), fenetres(D_test, k, V)
    if set(np.unique(A["S"])) & set(np.unique(T["S"])):
        raise SystemExit(f"[!] découpage {tag} : des sujets de test sont dans l'entraînement de la tête")
    pred, diag = {}, {}
    for nom, (Xa, Xt) in {"tête : état caché": (A["H"], T["H"]), "tête : cinématique": (A["K"], T["K"]),
                          "tête : état + cinématique": (np.hstack([A["H"], A["K"]]), np.hstack([T["H"], T["K"]]))}.items():
        pred[nom], cv = tete(Xa, A["y"], A["S"], Xt)
        b = (A["y"] >= 200 - 1e-6) & (A["y"] < 600 - 1e-6)
        diag[nom] = float(np.mean(np.abs(cv[b] - A["y"][b])))
    pred[SONDE] = tau.sonde(T["H"], T["y"], T["S"])                    # la sonde des §24–27, à l'identique
    const = np.full(len(T["y"]), np.nan)
    for s in np.unique(T["S"]):
        const[T["S"] == s] = T["y"][T["S"] != s].mean()
    pred["constante"] = const
    P = pd.DataFrame(dict(subject=T["S"], vid=T["vid"], restant_ms=T["y"], **pred)).assign(decoupage=tag)
    return P, diag, len(np.unique(A["S"]))


# ── 3. Résumés et verdict ───────────────────────────────────────────────────────────────────────

mae, tranche = tau.mae, tau.tranche


def verdict_tete(P):
    b = tranche(P)
    e_s = mae(b, SONDE)
    best = min(TETES, key=lambda c: mae(b, c))
    e_b = mae(b, best)
    n_ok = sum(int(mae(g, best) <= 0.90 * mae(g, SONDE)) for _, g in b.groupby("decoupage"))
    if e_b <= 0.90 * e_s and n_ok >= 3:
        v = (f"PRÉVISION ENTRAÎNÉE RETENUE : {best} ({e_b:.0f} ms) bat la sonde ({e_s:.0f} ms) de "
             f"{100 * (1 - e_b / e_s):.0f} %, dans {n_ok} découpages sur 4")
    else:
        v = (f"LA SONDE RESTE LA RÉFÉRENCE : meilleure tête {best} {e_b:.0f} ms contre sonde {e_s:.0f} ms "
             f"({100 * (1 - e_b / e_s):+.0f} %, {n_ok} découpage(s) sur 4 avec ≥ 10 %)")
    e_h, e_hk = mae(b, "tête : état caché"), mae(b, "tête : état + cinématique")
    g = 1.0 - e_hk / e_h
    v2 = (f"la hauteur et la vitesse aident : tête état + cinématique {e_hk:.0f} ms contre tête état {e_h:.0f} ms "
          f"({100 * g:.0f} % de mieux)" if g >= 0.10 else
          f"la hauteur et la vitesse aident peu : {e_hk:.0f} contre {e_h:.0f} ms ({100 * g:+.0f} %)")
    return v, v2, best


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoints", default="results/checkpoints")
    ap.add_argument("--out", default=PREV_DIR)
    ap.add_argument("--suffixe", default="_refr5s_restcon")
    ap.add_argument("--budget", type=float, default=5.0)
    a = ap.parse_args()

    import torch
    device = "cuda" if torch.cuda.is_available() else "cpu"
    pools, lignes, tout_i, tout_a = {}, [], [], []
    print("=== Tête de prévision sur le modèle gelé : apprise sur les sujets d'entraînement du découpage, testée sur ses "
          "sujets de test ; erreur absolue moyenne (ms) sur le temps restant avant l'impact")
    for nom, modele, cam in MODELES:
        parts, diags, n_app = [], [], []
        for tag in pt.TAGS:
            D_test = pt.donnees(modele, tag, a.checkpoints, a.out, pools, device)
            D_app = etats_apprentissage(modele, tag, a.checkpoints, a.out, pools, device)
            if D_test is None or D_app is None:
                continue
            pool = tau.base(Path(a.checkpoints) / f"upfall_T15_{modele}_{tag}_seed{SEED}_T15_best.pth", pools)
            P, diag, n = analyse_decoupage(D_app, D_test, pool.frames_2d[cam], pool.videos, tag)
            parts.append(P)
            diags.append(diag)
            n_app.append(n)
        if len(parts) < 4:
            print(f"\n[!] {nom} : {len(parts)} découpage(s) sur 4, capteur sauté")
            continue
        P = pd.concat(parts, ignore_index=True)
        P.to_csv(Path(a.out) / f"tete_{nom.split(' ')[0].lower()}_{nom.split(' ')[1]}.csv", index=False)
        print(f"\n--- {nom} | tête apprise sur {min(n_app)}–{max(n_app)} sujets par découpage (sonde : 3–4)")
        print("    " + f"{'tranche':26s}{'n':>6s}" + "".join(f"{c:>17s}" for c in COURTS))
        blocs = [(f"{lo}–{hi if hi < 10_000 else '…'} ms", tranche(P, lo, hi)) for lo, hi in BANDES]
        blocs += [("200–600 ms (décision)", tranche(P)), ("toute la chute", P)]
        TE = ca.charge_par_video(a.checkpoints, modele, a.suffixe)
        W = None
        if len(TE) == 4:
            W = tau.apres_alarme(P, a.checkpoints, modele, a.suffixe, a.budget)
            blocs.append(("après l'alarme, 200–600", W))
        for lab, g in blocs:
            print("    " + f"{lab:26s}{len(g):6d}" + "".join(f"{mae(g, c):17.0f}" for c in COLS))
            lignes.append(dict(capteur=nom, tranche=lab, n=len(g), **{c: mae(g, c) for c in COLS}))
        v, v2, best = verdict_tete(P)
        suffixe = "" if nom.startswith("Caméra 1") else "  (règle écrite pour la caméra 1)"
        print(f"    → {v}{suffixe}\n    → {v2}")
        for tag, g in tranche(P).groupby("decoupage", sort=False):
            print(f"      découpage {tag[4:]:15s} 200–600 ms : sonde {mae(g, SONDE):.0f} | "
                  + " | ".join(f"{c} {mae(g, c):.0f}" for c in TETES) + " ms")
        print("    décalage (200–600 ms) : erreur de la tête sur les sujets d'entraînement (validation croisée) → sur "
              "les sujets de test : " + " | ".join(
                  f"{c.split(': ')[1]} {np.mean([d[c] for d in diags]):.0f} → {mae(tranche(P), c):.0f} ms" for c in TETES))
        if W is None:
            print("    (fichiers par vidéo de pareto.py absents : après l'alarme, intervalles et « quand agir » non calculés)")
            continue
        # intervalles à 90 % et « quand agir », comme au §27, avec la sonde et les têtes
        ga.PREV = (SONDE, "tête : état caché", "tête : état + cinématique", "alarme, optimisée")
        ga.PREV_AGIR = ga.PREV[:3]
        Wa = ga.fenetres_apres(P, TE, a.budget)
        RI = ga.resume_intervalles(Wa, nom)
        F = ga.chutes(Wa)
        RA = pd.concat([ga.resume_agir(ga.quand_agir(F, d), d, nom) for d in ga.DS], ignore_index=True)
        tout_i.append(RI)
        tout_a.append(RA)
        print("    intervalles à 90 % (après l'alarme) : couverture | largeur | largeur à l'alarme")
        for _, x in RI.iterrows():
            print(f"      {x.prevision:28s} {100 * x.couverture:4.0f} % | {x.largeur_ms:4.0f} ms | {x.largeur_alarme_ms:4.0f} ms")
        r = RA[RA.D_ms == 250.0]
        print(f"    quand agir, D = 250 ms ({int(r.chutes.iloc[0]) if len(r) else 0} chutes) : à temps | avance en trop | à point")
        for _, x in r.iterrows():
            print(f"      {x.regle:38s} {100 * x.a_temps:4.0f} % | {x.avance_en_trop_mediane_ms:4.0f} ms | {100 * x.a_point:4.0f} %")
    if not lignes:
        raise SystemExit("aucun capteur complet : vérifier --checkpoints et le cache de --out")
    out = Path(a.out)
    pd.DataFrame(lignes).to_csv(out / "resume_tete.csv", index=False)
    if tout_i:
        pd.concat(tout_i, ignore_index=True).to_csv(out / "tete_intervalles.csv", index=False)
        pd.concat(tout_a, ignore_index=True).to_csv(out / "tete_quand_agir.csv", index=False)
    print(f"\n[i] sorties : {out}/resume_tete.csv, tete_intervalles.csv, tete_quand_agir.csv et tete_*.csv (par fenêtre)")


if __name__ == "__main__":
    main()
