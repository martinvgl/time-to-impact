#!/usr/bin/env python3
"""
tools/prevision_tests.py — les deux tests décisifs du papier AROB « de l'estimation à la prévision » (20/10/2026).

Question : une fois la chute commencée, l'état caché du modèle de risque (DGNN/MLP + Mamba, entraîné sur
`falling`, le même que dans les résultats du chapitre 2) permet-il de prévoir QUAND le corps touchera le sol,
et DANS QUEL SENS ? Impact = pic |a| de la ceinture (vérifié sur la vidéo à ±0,07 s).

  --test quand : temps restant avant l'impact, sur les fenêtres de la chute (fin entre le début annoté et l'impact).
                 Sondes ridge : état caché seul ; état caché + temps écoulé depuis le début annoté ; entrée brute
                 de la fenêtre. Références : règle triviale « durée moyenne − temps écoulé » (elle utilise le début
                 annoté, ce qui l'avantage), et constante (temps restant moyen).
  --test sens  : type de chute (5 types d'UP-Fall) et sens (avant : 1, 2 ; arrière : 3, 5 ; côté : 4),
                 à 600, 500, 400, 300, 200 et 100 ms avant l'impact. Classifieur ridge appris sur les fenêtres de
                 la chute. Contrôle de la mise en place : le même classifieur appris sur les fenêtres AVANT le début
                 de la chute, évalué 300 ms avant le début : s'il devine déjà le type, c'est la mise en place qui parle.

Validation (aucune fuite entre sujets) : pour chaque découpage, le modèle n'a jamais vu ses sujets de test ; la
sonde est apprise sur les AUTRES sujets de test du découpage et évaluée sur le sujet restant (un sujet à la fois),
α choisi par validation croisée interne sur les sujets d'apprentissage seulement. Les 17 sujets sont regroupés.

Coût : extraction des états cachés au premier lancement (GPU, quelques minutes, mise en cache dans
results/prevision/), puis CPU. Aucun entraînement de réseau.

Usage (depuis fall-lead-time, venv activé) :
    python3 tools/prevision_tests.py --test quand
    python3 tools/prevision_tests.py --test sens
"""

import argparse
import os
SEED = int(os.environ.get("SEED", "42"))          # graine des modèles (variable d'environnement, 42 par défaut)
PREV_DIR = "results/prevision" if SEED == 42 else f"results/prevision_seed{SEED}"
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

FPS = 30
MS = 1000.0 / FPS
PRE = 15                                   # frames extraites avant le début annoté (500 ms), pour le contrôle
CTRL = 9                                   # contrôle de mise en place : fenêtre qui finit 300 ms avant le début
DELTAS_MS = (600, 500, 400, 300, 200, 100)
BINS_MS = ((0, 200), (200, 400), (400, 600), (600, 10_000))
ALPHAS = np.logspace(-2, 4, 13)
MODELES = [("Caméra 1 (côté)", "2d-cam1-window_mamba_falling-bce"),
           ("Caméra 2 (face)", "2d-cam2-window_mamba_falling-bce"),
           ("IMU ceinture calibrée", "imu-Belt-calib_mamba_falling-bce")]
TAGS = ["test2-4-15-16", "test1-5-9-13", "test3-6-10-14", "test7-8-11-12-17"]
TYPES = {1: "avant (mains)", 2: "avant (genoux)", 3: "arrière", 4: "côté", 5: "assis (chaise vide)"}
SENS = {1: 0, 2: 0, 3: 1, 4: 2, 5: 1}      # 0 avant, 1 arrière, 2 côté
SENS_NOMS = ("avant", "arrière", "côté")


# ── 1. Extraction des états cachés (GPU), mise en cache ───────────────────────────────────────

def charge(ckpt, pools):
    """Comme flt.infer.load_run, mais la base n'est chargée qu'une fois pour tous les checkpoints."""
    import torch
    from flt.data import Pool
    from flt.model import build_model
    ck = torch.load(ckpt, map_location="cpu", weights_only=False)
    d = ck["data_dir"]
    if d not in pools:
        pools[d] = Pool(d)
    pool = pools[d]
    if pool.T != ck["T"]:
        raise ValueError(f"T du checkpoint ({ck['T']}) ≠ T de la base ({pool.T})")
    spec = ck["spec"]
    split = pool.restrict(pool.split_indices(ck["test_subjects"], ck["val_subjects"]),
                          spec["modality"], spec.get("camera", 1), spec.get("sites", "all"))
    model = build_model(ck["modality"], ck["n_channels"], ck["use_velocity"])
    model.load_state_dict(ck["model_state_dict"])
    return ck, pool, split, spec, model


def fenetres_chute(pool, win):
    """Fenêtres de test des vidéos de chute, de PRE frames avant le début annoté jusqu'à l'impact (exclu)."""
    V = pool.videos
    vid = pool.win_video[win]
    end = pool.win_end[win]
    on = V.onset.to_numpy()[vid]
    pk = V.acc_peak.to_numpy()[vid]
    keep = (on >= 0) & (pk > on) & (end >= on - PRE) & (end < pk)
    return win[keep]


def extraire(ck, pool, split, spec, model, device, predict):
    win = fenetres_chute(pool, split["test"])
    R, H = predict(model, pool, win, spec, device, hidden=True)
    raw = np.nan_to_num(pool.X(win, spec).reshape(len(win), -1).astype(np.float32))
    V = pool.videos
    vid = pool.win_video[win]
    return dict(win=win, vid=vid, end=pool.win_end[win], subject=V.subject.to_numpy()[vid],
                activity=V.activity.to_numpy()[vid], onset=V.onset.to_numpy()[vid],
                peak=V.acc_peak.to_numpy()[vid], H=np.asarray(H, np.float32), R=np.asarray(R, np.float32), raw=raw)


def donnees(modele, tag, ck_dir, out_dir, pools, device):
    ckpt = Path(ck_dir) / f"upfall_T15_{modele}_{tag}_seed{SEED}_T15_best.pth"
    if not ckpt.exists():
        return None
    out = Path(out_dir) / f"{ckpt.stem}_etats.npz"
    key = f"{ckpt.resolve()}|{ckpt.stat().st_mtime_ns}|PRE{PRE}"
    if out.exists():
        z = np.load(out, allow_pickle=False)
        if str(z["key"]) == key:
            return {k: z[k] for k in z.files if k != "key"}
    from flt.infer import predict
    ck, pool, split, spec, model = charge(ckpt, pools)
    D = extraire(ck, pool, split, spec, model, device, predict)
    out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out, key=np.array(key), **D)
    print(f"[i] états cachés extraits : {out.name} ({len(D['win'])} fenêtres, dimension {D['H'].shape[1]})")
    return D


# ── 2. Sondes ridge (forme fermée), validation un sujet à la fois ─────────────────────────────

def ridge_fit(X, Y, alpha):
    mu, sd = X.mean(0), X.std(0) + 1e-6
    Xs = (X - mu) / sd
    ym = Y.mean(0)
    d = Xs.shape[1]
    w = np.linalg.solve(Xs.T @ Xs + alpha * np.eye(d), Xs.T @ (Y - ym))
    return mu, sd, w, ym


def ridge_predict(m, X):
    mu, sd, w, ym = m
    return ((X - mu) / sd) @ w + ym


def un_contre_tous(y, k):
    Y = -np.ones((len(y), k))
    Y[np.arange(len(y)), y] = 1.0
    return Y


def choisir_alpha(X, Y, groupes, score):
    """α choisi par validation croisée interne, un sujet d'apprentissage à la fois."""
    ug = np.unique(groupes)
    if len(ug) < 2:
        return 1.0
    best, best_a = -np.inf, 1.0
    for a in ALPHAS:
        sc = []
        for g in ug:
            te = groupes == g
            if te.sum() == 0 or (~te).sum() < 5:
                continue
            sc.append(score(Y[te], ridge_predict(ridge_fit(X[~te], Y[~te], a), X[te])))
        if sc and np.mean(sc) > best:
            best, best_a = np.mean(sc), a
    return best_a


def neg_mae(y, p):
    return -float(np.mean(np.abs(np.ravel(y) - np.ravel(p))))


def acc_onehot(Y, P):
    return float(np.mean(np.argmax(Y, 1) == np.argmax(P, 1)))


# ── 3. Test « quand » ──────────────────────────────────────────────────────────────────────────

def test_quand(D):
    """Prédictions par fenêtre de la chute (fin ≥ début annoté), chaque sujet prédit par une sonde
    apprise sur les autres sujets de test du même découpage."""
    m = D["end"] >= D["onset"]
    y = (D["peak"][m] - D["end"][m]) * MS
    ecoule = ((D["end"][m] - D["onset"][m]) * MS)[:, None]
    duree = (D["peak"][m] - D["onset"][m]) * MS
    S = D["subject"][m]
    feats = {"état caché": D["H"][m], "état caché + temps écoulé": np.hstack([D["H"][m], ecoule]),
             "entrée brute": D["raw"][m]}
    act = D["activity"][m]
    pred = {k: np.full(len(y), np.nan) for k in list(feats) + ["règle triviale", "règle par type", "constante",
                                                            "règle médiane", "constante médiane"]}
    for s in np.unique(S):
        te, tr = S == s, S != s
        vids = np.unique(D["vid"][m][tr])                                   # durée moyenne par chute, pas par fenêtre
        d_moy = np.mean([duree[tr & (D["vid"][m] == v)][0] for v in vids])
        pred["règle triviale"][te] = np.maximum(d_moy - ecoule[te, 0], 0.0)
        # contrôle ajouté le 20/10 après le test « sens » : durée moyenne du VRAI type de chute (le mieux que la seule
        # reconnaissance du type, possible dès la mise en place, puisse donner)
        d_type = {a: np.mean([duree[tr & (D["vid"][m] == v)][0] for v in np.unique(D["vid"][m][tr & (act == a)])])
                  for a in np.unique(act[tr])}
        pred["règle par type"][te] = np.maximum(np.array([d_type.get(a, d_moy) for a in act[te]]) - ecoule[te, 0], 0.0)
        pred["constante"][te] = y[tr].mean()
        # point 5 de la relecture (22/10) : la médiane minimise l'erreur absolue (mêmes sujets d'apprentissage)
        d_med = np.median([duree[tr & (D["vid"][m] == v)][0] for v in vids])
        pred["règle médiane"][te] = np.maximum(d_med - ecoule[te, 0], 0.0)
        pred["constante médiane"][te] = np.median(y[tr])
        for k, X in feats.items():
            a = choisir_alpha(X[tr], y[tr], S[tr], neg_mae)
            pred[k][te] = np.maximum(ridge_predict(ridge_fit(X[tr], y[tr], a), X[te]), 0.0)
    return pd.DataFrame(dict(subject=S, vid=D["vid"][m], restant_ms=y, **pred))


def resume_quand(P, nom):
    cols = ["état caché", "état caché + temps écoulé", "entrée brute", "règle triviale", "règle par type", "constante",
            "règle médiane", "constante médiane"]
    rows = []
    for lo, hi in BINS_MS:
        b = P[(P.restant_ms >= lo) & (P.restant_ms < hi)]
        if len(b):
            rows.append(dict(capteur=nom, tranche=f"{lo}–{hi if hi < 10_000 else '…'} ms", n=len(b),
                             **{c: float(np.mean(np.abs(b[c] - b.restant_ms))) for c in cols}))
    b = P[(P.restant_ms >= 200) & (P.restant_ms < 600)]
    rows.append(dict(capteur=nom, tranche="200–600 ms (décision)", n=len(b),
                     **{c: float(np.mean(np.abs(b[c] - b.restant_ms))) for c in cols}))
    return pd.DataFrame(rows)


def verdict_quand(P, decoupage_de):
    """Retenu (fort) : l'état caché seul bat de ≥ 15 % (MAE, 200–600 ms) la règle triviale ET la constante, au total
    et dans ≥ 3 découpages sur 4. La constante est exigée aussi : dans une tranche de temps restant, une prédiction
    presque constante proche du milieu de la tranche peut sembler bonne sans rien savoir du temps (vu en test local).
    Retenu (faible) : seul « état caché + temps écoulé » le fait. Sinon : non retenu."""
    b = P[(P.restant_ms >= 200) & (P.restant_ms < 600)].copy()
    b["dec"] = b.subject.map(decoupage_de)

    def bat(g, col):
        e = np.mean(np.abs(g[col] - g.restant_ms))
        return e <= 0.85 * min(np.mean(np.abs(g["règle triviale"] - g.restant_ms)),
                               np.mean(np.abs(g["constante"] - g.restant_ms)))

    def ok(col):
        n = sum(bat(g, col) for _, g in b.groupby("dec"))
        return bool(bat(b, col)) and n >= 3, int(n)
    fort, n1 = ok("état caché")
    faible, n2 = ok("état caché + temps écoulé")
    if fort:
        return f"RETENU (fort) : l'état caché seul bat la règle et la constante de ≥ 15 % ({n1} découpages sur 4)"
    if faible:
        return f"RETENU (faible) : seulement avec le temps écoulé ({n2} découpages sur 4)"
    return f"NON RETENU (état caché seul : {n1} découpages sur 4 ; avec temps écoulé : {n2})"


def verdict_controle_type(P, decoupage_de):
    """Contrôle ajouté le 20/10 (règle écrite avant le calcul) : le « quand » reste retenu si l'état caché seul bat
    de ≥ 15 % (MAE, 200–600 ms) la règle PAR TYPE (vrai type), au total et dans ≥ 3 découpages sur 4.
    Sinon, son gain vient surtout de la reconnaissance du type de chute (possible dès la mise en place)."""
    b = P[(P.restant_ms >= 200) & (P.restant_ms < 600)].copy()
    b["dec"] = b.subject.map(decoupage_de)

    def bat(g):
        return np.mean(np.abs(g["état caché"] - g.restant_ms)) <= 0.85 * np.mean(np.abs(g["règle par type"] - g.restant_ms))
    n = int(sum(bat(g) for _, g in b.groupby("dec")))
    e = np.mean(np.abs(b["état caché"] - b.restant_ms))
    r = np.mean(np.abs(b["règle par type"] - b.restant_ms))
    if bat(b) and n >= 3:
        return f"CONTRÔLE PASSÉ : état caché {e:.0f} ms contre règle par type {r:.0f} ms ({n} découpages sur 4)"
    return f"CONTRÔLE ÉCHOUÉ : état caché {e:.0f} ms contre règle par type {r:.0f} ms ({n} découpages sur 4)"


# ── 4. Test « sens » ───────────────────────────────────────────────────────────────────────────

def classe(D):
    return np.array([int(a) - 1 for a in D["activity"]])           # 0..4


def test_sens(D, feats_nom="H"):
    """Précision par Δ (fenêtre qui finit Δ ms avant l'impact, dans la chute) et contrôle de mise en place."""
    X = D[feats_nom]
    y = classe(D)
    S = D["subject"]
    dedans = D["end"] >= D["onset"]
    avant = D["end"] < D["onset"]
    rows = []
    for s in np.unique(S):
        tr, te = S != s, S == s
        # classifieur « pendant la chute »
        Ytr = un_contre_tous(y[tr & dedans], 5)
        a = choisir_alpha(X[tr & dedans], Ytr, S[tr & dedans], acc_onehot)
        mod = ridge_fit(X[tr & dedans], Ytr, a)
        for dms in DELTAS_MS:
            df = int(round(dms / MS))
            sel = te & dedans & (D["end"] == D["peak"] - df)
            if sel.any():
                p = np.argmax(ridge_predict(mod, X[sel]), 1)
                rows += [dict(subject=s, vid=v, moment=f"−{dms} ms", vrai=t, predit=q) for v, t, q in zip(D["vid"][sel], y[sel], p)]
        # contrôle : classifieur appris AVANT le début, évalué 300 ms avant le début
        if (tr & avant).sum() >= 10:
            Ytr = un_contre_tous(y[tr & avant], 5)
            a = choisir_alpha(X[tr & avant], Ytr, S[tr & avant], acc_onehot)
            mod = ridge_fit(X[tr & avant], Ytr, a)
            sel = te & (D["end"] == D["onset"] - CTRL)
            if sel.any():
                p = np.argmax(ridge_predict(mod, X[sel]), 1)
                rows += [dict(subject=s, vid=v, moment="contrôle (−300 ms avant le début)", vrai=t, predit=q)
                         for v, t, q in zip(D["vid"][sel], y[sel], p)]
    return pd.DataFrame(rows)


def scores(R):
    sens_v = np.array([SENS[t + 1] for t in R.vrai])
    sens_p = np.array([SENS[t + 1] for t in R.predit])
    rec = [np.mean(R.predit[R.vrai == c] == c) for c in range(5) if (R.vrai == c).any()]
    rec3 = [np.mean(sens_p[sens_v == c] == c) for c in range(3) if (sens_v == c).any()]
    return dict(n=len(R), type_pct=100 * float(np.mean(R.vrai == R.predit)), type_equilibre_pct=100 * float(np.mean(rec)),
                sens_pct=100 * float(np.mean(sens_v == sens_p)), sens_equilibre_pct=100 * float(np.mean(rec3)))


def verdict_sens(R, decoupage_de):
    """Retenu : à −400 ms, type ≥ 50 % ET ≥ 20 points au-dessus du contrôle de mise en place, au total et dans
    ≥ 3 découpages sur 4 (avec un avertissement si le contrôle dépasse déjà 40 %).
    Raccourci probable : le contrôle atteint 40 % et l'écart de 20 points n'est pas là. Sinon : non retenu."""
    R = R.assign(dec=R.subject.map(decoupage_de))
    m4, c = R[R.moment == "−400 ms"], R[R.moment.str.startswith("contrôle")]
    if m4.empty:
        return "NON ÉVALUABLE (aucune fenêtre à −400 ms)"
    a4 = 100 * np.mean(m4.vrai == m4.predit)
    ac = 100 * np.mean(c.vrai == c.predit) if len(c) else np.nan
    n_ok = 0
    for d, g in m4.groupby("dec"):
        gc = c[c.dec == d]
        acc_c = 100 * np.mean(gc.vrai == gc.predit) if len(gc) else 0.0
        n_ok += int(100 * np.mean(g.vrai == g.predit) >= max(50.0, acc_c + 20.0))
    if a4 >= 50 and (not np.isfinite(ac) or a4 >= ac + 20) and n_ok >= 3:
        alerte = f" ; attention, la mise en place donne déjà {ac:.0f} %" if np.isfinite(ac) and ac >= 40 else ""
        return f"RETENU : {a4:.0f} % à −400 ms contre {ac:.0f} % au contrôle ({n_ok} découpages sur 4){alerte}"
    if np.isfinite(ac) and ac >= 40:
        return f"RACCOURCI PROBABLE : le contrôle de mise en place atteint déjà {ac:.0f} % (−400 ms : {a4:.0f} %)"
    return f"NON RETENU : {a4:.0f} % à −400 ms, contrôle {ac:.0f} % ({n_ok} découpages sur 4)"


# ── 5. Programme ───────────────────────────────────────────────────────────────────────────────

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--test", required=True, choices=["quand", "sens"])
    ap.add_argument("--checkpoints", default="results/checkpoints")
    ap.add_argument("--out", default=PREV_DIR)
    a = ap.parse_args()

    import torch
    device = "cuda" if torch.cuda.is_available() else "cpu"
    pools, tous = {}, []
    for nom, modele in MODELES:
        parts, dec = [], {}
        for tag in TAGS:
            D = donnees(modele, tag, a.checkpoints, a.out, pools, device)
            if D is None:
                continue
            for s in np.unique(D["subject"]):
                dec[int(s)] = tag
            parts.append((tag, D))
        if len(parts) < 4:
            print(f"[!] {nom} : {len(parts)} découpage(s) sur 4, capteur sauté")
            continue
        tous.append((nom, parts, dec))
    if not tous:
        raise SystemExit("aucun capteur complet : vérifier --checkpoints")

    n_chutes = len(np.unique(np.concatenate([D["vid"] for _, D in tous[0][1]])))
    print(f"\n=== Test « {a.test} » : sonde apprise sur les autres sujets du découpage, un sujet à la fois | "
          f"{n_chutes} chutes ({tous[0][0]})")
    sorties = []
    for nom, parts, dec in tous:
        if a.test == "quand":
            P = pd.concat([test_quand(D).assign(decoupage=tag) for tag, D in parts], ignore_index=True)
            P.to_csv(Path(a.out) / f"quand_{nom.split(' ')[0].lower()}_{nom.split(' ')[1]}.csv", index=False)
            r = resume_quand(P, nom)
            sorties.append(r)
            print(f"\n--- {nom} : erreur absolue moyenne (ms) sur le temps restant avant l'impact")
            print("    " + f"{'tranche':24s}{'n':>6s}" + "".join(f"{c:>14s}" for c in
                  ["état caché", "+ écoulé", "entrée brute", "règle", "règle/type", "constante", "règle méd.", "const. méd."]))
            for _, x in r.iterrows():
                print("    " + f"{x.tranche:24s}{int(x.n):6d}" + "".join(f"{x[c]:14.0f}" for c in
                      ["état caché", "état caché + temps écoulé", "entrée brute", "règle triviale", "règle par type",
                       "constante", "règle médiane", "constante médiane"]))
            print(f"    → {verdict_quand(P, dec)}")
            print(f"    → {verdict_controle_type(P, dec)}")
            tout = {c: float(np.mean(np.abs(P[c] - P.restant_ms))) for c in ("état caché", "constante", "constante médiane",
                                                                          "règle triviale", "règle médiane")}
            print("    références médianes (point 5) : toute la chute : " + " | ".join(f"{c} {v:.0f}" for c, v in tout.items()) + " ms")
            b = P[(P.restant_ms >= 200) & (P.restant_ms < 600)]
            for tag, g in b.groupby("decoupage", sort=False):
                e = {c: float(np.mean(np.abs(g[c] - g.restant_ms)))
                     for c in ("état caché", "règle triviale", "règle par type", "constante")}
                print(f"      découpage {tag[4:]:15s} 200–600 ms : état caché {e['état caché']:.0f} | "
                      f"règle {e['règle triviale']:.0f} | règle par type {e['règle par type']:.0f} | "
                      f"constante {e['constante']:.0f} ms")
        else:
            for fn, lab in (("H", "état caché"), ("raw", "entrée brute")):
                R = pd.concat([test_sens(D, fn).assign(decoupage=tag) for tag, D in parts], ignore_index=True)
                R.to_csv(Path(a.out) / f"sens_{lab.split(' ')[0]}_{nom.split(' ')[0].lower()}_{nom.split(' ')[1]}.csv",
                         index=False)
                print(f"\n--- {nom}, {lab} : précision du type (5 types, hasard 20 %) et du sens (3 sens, équilibré : hasard 33 %)")
                print("    " + f"{'moment':36s}{'n':>5s}{'type':>8s}{'type éq.':>10s}{'sens':>8s}{'sens éq.':>10s}")
                for mo in [f"−{d} ms" for d in DELTAS_MS] + ["contrôle (−300 ms avant le début)"]:
                    g = R[R.moment == mo]
                    if len(g):
                        s = scores(g)
                        sorties.append(dict(capteur=nom, sonde=lab, moment=mo, **s))
                        print("    " + f"{mo:36s}{s['n']:5d}{s['type_pct']:7.0f}%{s['type_equilibre_pct']:9.0f}%"
                              f"{s['sens_pct']:7.0f}%{s['sens_equilibre_pct']:9.0f}%")
                if fn == "H":
                    print(f"    → {verdict_sens(R, dec)}")
                    for tag, g in R.groupby("decoupage", sort=False):
                        g4, gc = g[g.moment == "−400 ms"], g[g.moment.str.startswith("contrôle")]
                        a4 = 100 * np.mean(g4.vrai == g4.predit) if len(g4) else float("nan")
                        ac = 100 * np.mean(gc.vrai == gc.predit) if len(gc) else float("nan")
                        print(f"      découpage {tag[4:]:15s} type à −400 ms {a4:.0f} % | contrôle {ac:.0f} %")
    res = pd.concat(sorties, ignore_index=True) if a.test == "quand" else pd.DataFrame(sorties)
    res.to_csv(Path(a.out) / f"resume_{a.test}.csv", index=False)
    print(f"\n[i] sorties : {a.out}/resume_{a.test}.csv et les prédictions par fenêtre")


if __name__ == "__main__":
    main()
