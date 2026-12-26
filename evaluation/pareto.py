#!/usr/bin/env python3
"""
evaluation/pareto.py
---------------------------------
Front de Pareto avance / fausses alertes d'un estimateur de risque continu r(t),
sur les sujets de test du checkpoint.

1. Inférence causale : r au frame e = sortie au dernier pas de la fenêtre qui
   finit en e. Cache : <checkpoint>_preds_test.npz (recalculé si le checkpoint,
   la base ou le découpage changent).
2. Couche de décision balayée : alarme quand r ≥ θ_on pendant k frames
   (anti-rebond) ; retombe quand r < θ_on − h (hystérésis). Une alarme = un
   passage off → on. Un trou de frames (fenêtres invalides) réinitialise l'état.
3. Pour chaque réglage (θ_on, h, k) :
   - chute = vidéo dont le début de chute est taggé (onset ≥ 0) ;
     impact = --impact (défaut acc_peak : pic de |a| de la ceinture) ;
     détection = 1re alarme dans [onset − pre_s, impact[ ; avance = impact − alarme ;
     alarmes avant onset − pre_s = fausses alertes ; pre_s = 0 par défaut (14/10/2026) :
     une alarme avant le début de la chute n'est pas une détection ;
     « hasard » = part des chutes qu'un détecteur tirant ses alarmes au hasard, au même
     nombre de fausses alertes par heure, « protégerait » quand même (repère à dépasser) ;
   - vidéo sans chute : toute alarme est une fausse alerte ;
   - fausses alertes / h sur la durée observée hors chute, IC de Poisson exact 95 % ;
   - « protégées à τ » = part des chutes détectées avec avance ≥ τ ms.
4. Front de Pareto par τ : réglages non dominés (fausses alertes/h ↓, protégées ↑).

--controller restcon (16/10/2026) : couche de décision de RESTCON (evaluation/decision_layer.py
de fall-risk-mamba), sans période réfractaire : lissage EMA α = 0,3, alarme ON après 3 frames
≥ seuil haut, OFF dès que r lissé < seuil bas. Point de fonctionnement = 0,65 / 0,35, fixé avant
le chapitre 2. Front : on balaie le seuil haut, le seuil bas garde le même rapport (0,35/0,65),
pour que l'alarme ne reste jamais bloquée (une bande fixe de 0,3 la bloquerait sous 0,3).

Sorties (à côté du checkpoint) :
  _pareto_all.csv           tous les réglages
  _pareto_front_tau{τ}.csv  fronts
  _fa_par_activite.csv      fausses alertes par activité, réglages du front τ = 200 ms
  _par_video.csv            avance / fausses alertes par vidéo et par réglage
                            (profils d'erreur pour le chapitre 3)

Usage :
    python3 evaluation/pareto.py --checkpoint results/checkpoints/<nom>_best.pth
"""

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from scipy.stats import chi2

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from flt.infer import file_key, load_run, predict  # noqa: E402

FPS = 30
TAUS_MS = (0, 100, 200, 300, 400)
ACTIVITY = {1: "chute avant (mains)", 2: "chute avant (genoux)", 3: "chute arrière",
            4: "chute latérale", 5: "chute assis (chaise vide)", 6: "marche", 7: "debout",   # UP-Fall, Sensors 2019, tab. 5
            8: "assis", 9: "ramasser un objet", 10: "saut", 11: "allongé"}


# ── 1. Inférence ─────────────────────────────────────────────────────────────

def get_predictions(a):
    """Prédictions sur les sujets de test (défaut) ou de validation (--split val), en cache."""
    stem = Path(a.checkpoint).with_suffix("")
    part = getattr(a, "split", "test")
    cache = Path(str(stem) + f"_preds_{part}.npz")
    ck, pool, split, spec, model = load_run(a.checkpoint, a.allow_fallback)
    win = split["validation" if part == "val" else "test"]
    key = file_key(a.checkpoint, pool, win)
    if cache.exists():
        P = np.load(cache, allow_pickle=False)
        if str(P["key"]) == key:
            print(f"[i] prédictions relues : {cache}")
            return ck, pool, win, P["r"]
        print("[i] cache obsolète (checkpoint, base ou découpage changé) : recalcul")
    device = "cuda" if torch.cuda.is_available() else "cpu"
    r = predict(model, pool, win, spec, device)
    np.savez(cache, r=r, win=win, key=np.array(key))
    print(f"[i] prédictions sauvées : {cache}")
    return ck, pool, win, r


def per_video(pool, win, r, impact_col, test_subjects):
    """TOUTES les vidéos des sujets de test, y compris celles où la source de l'estimateur
    ne voit jamais rien : il ne peut alors pas alerter (chute manquée, pas de fausse alerte)."""
    V = pool.videos
    wv = pool.win_video[win]
    out = []
    for v in V.index[V.subject.isin(test_subjects)]:
        sel = wv == v
        f = pool.win_end[win][sel]
        o = np.argsort(f)
        row = V.loc[v]
        out.append(dict(vid=int(v), r=r[sel][o], f=f[o], subject=int(row.subject),
                        activity=int(row.activity), fall_trial=bool(row.fall), n_frames=int(row.n_frames),
                        onset=int(row.onset), impact=int(row[impact_col])))
    return out


# ── 2. Couche de décision ────────────────────────────────────────────────────

LEAD_SLOPE_FRAMES = 3


def alarm_onsets(r, frames, th_on, h, k, alpha=1.0, lead=0.0):
    """alpha < 1 : lissage EMA causal (comme decision_layer.py de RESTCON), réinitialisé à chaque trou.
    lead > 0 (en frames, 19/10/2026) : compensation d'avance de phase ; la décision porte sur
    r_lissé + pente × lead, la pente étant mesurée sur les LEAD_SLOPE_FRAMES dernières frames (causal).
    Sur une rampe, l'EMA et l'anti-rebond retardent l'alarme d'un temps connu ; regarder où va r
    (et pas seulement où il est) compense ce retard. Sans effet sur un signal plat."""
    th_off = th_on - h
    on, run, starts, prev, acc = False, 0, [], None, None
    hist = []
    for v, f in zip(r, frames):
        if prev is not None and f != prev + 1:
            on, run, acc, hist = False, 0, None, []
        prev = f
        if alpha < 1.0:
            acc = v if acc is None else alpha * v + (1.0 - alpha) * acc
            v = acc
        if lead > 0:
            hist.append(v)
            if len(hist) > LEAD_SLOPE_FRAMES + 1:
                hist.pop(0)
            if len(hist) > 1:
                v = v + (hist[-1] - hist[0]) / (len(hist) - 1) * lead
        if on:
            if v < th_off:
                on, run = False, 0
        else:
            run = run + 1 if v >= th_on else 0
            if run >= k:
                on = True
                starts.append(int(f))
    return starts


def classify(V):
    """'chute', 'adl', ou raison d'exclusion."""
    if V["onset"] >= 0:
        return "chute" if V["impact"] > V["onset"] else "excl_chute_sans_impact"
    return "excl_essai_de_chute_sans_tag" if V["fall_trial"] else "adl"


def refractory(starts, n):
    """Après une alarme, les nouvelles alarmes des n frames suivantes sont ignorées
    (un actionneur déclenché ne se redéclenche pas aussitôt)."""
    out = []
    for s in starts:
        if not out or s >= out[-1] + n:
            out.append(s)
    return out


def evaluate(videos, th_on, h, k, pre_s, refr_s=0.0, alpha=1.0, lead=0.0):
    """lead = avance de phase de la couche de décision (frames), identique pour toutes les vidéos.
    Correctif du 20/10/2026 : l'avance MESURÉE s'appelle `avance`. Avant, elle s'appelait aussi `lead`
    et écrasait l'avance de phase : après chaque chute détectée, la vidéo suivante était évaluée avec
    une « avance de phase » de plusieurs centaines de frames, même avec --lead_ms 0. Touchait tout
    pareto.py lancé entre le 19/10 (08:04 UTC) et ce correctif (V1, V2 et les évaluations du 20/10)."""
    rows = []
    for V in videos:
        kind = classify(V)
        if kind.startswith("excl"):
            continue
        starts = alarm_onsets(V["r"], V["f"], th_on, h, k, alpha, lead)
        if refr_s > 0:
            starts = refractory(starts, int(round(refr_s * FPS)))
        if kind == "chute":
            lo = V["onset"] - int(round(pre_s * FPS))
            det = [s for s in starts if lo <= s < V["impact"]]
            fa = sum(1 for s in starts if s < lo)
            obs = max(0, min(lo, V["n_frames"])) / FPS   # temps observé : la vidéo, pas seulement les fenêtres valides
            avance = (V["impact"] - det[0]) * 1000 / FPS if det else np.nan
            win_s = (V["impact"] - max(lo, 0)) / FPS
        else:
            fa, obs, avance, win_s = len(starts), V["n_frames"] / FPS, np.nan, np.nan
        rows.append(dict(vid=V["vid"], subject=V["subject"], activity=V["activity"],
                         fall=kind == "chute", lead_ms=avance, n_fa=fa, obs_s=obs, win_s=win_s,
                         max_lead_ms=(V["impact"] - V["f"][0]) * 1000 / FPS if (kind == "chute" and len(V["f"])) else np.nan,
                         fenetres=len(V["f"])))
    return pd.DataFrame(rows)


def poisson_ci(k, alpha=0.05):
    lo = chi2.ppf(alpha / 2, 2 * k) / 2 if k > 0 else 0.0
    hi = chi2.ppf(1 - alpha / 2, 2 * k + 2) / 2
    return lo, hi


def summarize(R, taus=TAUS_MS):
    f = R[R.fall]
    hours = R.obs_s.sum() / 3600
    k = int(R.n_fa.sum())
    lo, hi = poisson_ci(k)
    lead = f.lead_ms.to_numpy()
    fin = np.isfinite(lead)
    res = {"n_fa": k, "heures": hours,
           "fa_per_h": k / hours if hours > 0 else np.nan,
           "fa_per_h_lo": lo / hours if hours > 0 else np.nan,
           "fa_per_h_hi": hi / hours if hours > 0 else np.nan,
           "n_chutes": len(f), "oubli": float(np.mean(~fin)) if len(f) else np.nan,
           "avance_p50": float(np.median(lead[fin])) if fin.any() else np.nan,
           "avance_p10": float(np.percentile(lead[fin], 10)) if fin.any() else np.nan}
    lam = k / (hours * 3600) if hours > 0 else 0.0           # fausses alertes par seconde
    for t in taus:
        res[f"prot_{t}"] = float(np.mean(np.nan_to_num(lead, nan=-1) >= t)) if len(f) else np.nan
        L = np.clip(f.win_s.to_numpy() - t / 1000, 0, None)
        res[f"hasard_{t}"] = float(np.mean(1 - np.exp(-lam * L))) if len(f) else np.nan
    return res


def pareto_mask(fa, prot):
    keep = np.ones(len(fa), bool)
    for i in range(len(fa)):
        dom = (fa <= fa[i]) & (prot >= prot[i]) & ((fa < fa[i]) | (prot > prot[i]))
        keep[i] = not dom.any()
    return keep


def default_grid():
    # 16/10/2026 : seuils 0,97–0,99 et k = 8, 12 ajoutés (les caméras étaient au bord de la grille)
    ths = np.concatenate([np.round(np.arange(0.05, 0.96, 0.05), 2), [0.97, 0.98, 0.99]])
    return [(t, h, k, 1.0) for t in ths for h in (0.0, 0.1, 0.2) for k in (1, 3, 5, 8, 12) if t - h > 0]


RESTCON = dict(high=0.65, low=0.35, k=3, alpha=0.3)      # fall-risk-mamba/evaluation/decision_layer.py


def restcon_grid(alpha=None, k=None):
    """Même famille que RESTCON : EMA 0,3, 3 frames, seuil bas = seuil haut × 0,35/0,65."""
    # 0,995 et 0,999 ajoutés le 16/10 : l'IMU n'atteignait pas 5 FA/h dans 2 découpages sur 4
    ths = np.concatenate([np.round(np.arange(0.05, 0.96, 0.05), 2), [0.97, 0.98, 0.99, 0.995, 0.999]])
    ratio = RESTCON["low"] / RESTCON["high"]
    k = RESTCON["k"] if k is None else k
    alpha = RESTCON["alpha"] if alpha is None else alpha
    return [(float(t), round(float(t) * (1 - ratio), 4), k, alpha) for t in ths]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--impact", default="acc_peak", choices=["acc_peak", "fallen", "fall_end"],
                    help="acc_peak = pic de |a| (impact physique) ; fallen = début du tag 11")
    ap.add_argument("--pre_s", type=float, default=0.0,
                    help="alarmes acceptées à partir de onset − pre_s (s) dans les vidéos de chute")
    ap.add_argument("--refractory_s", type=float, default=0.0,
                    help="après une alarme, ignore les nouvelles alarmes pendant ce temps (s)")
    ap.add_argument("--controller", default="grid", choices=["grid", "restcon"],
                    help="grid = balayage θ, h, k ; restcon = couche de décision de RESTCON (EMA 0,3 ; 0,65 / 0,35 ; 3 frames)")
    ap.add_argument("--split", default="test", choices=["test", "val"],
                    help="val : sujets de validation du checkpoint (pour choisir un seuil sans toucher au test)")
    ap.add_argument("--alpha", type=float, default=None, help="restcon : lissage EMA (défaut 0,3 comme RESTCON ; 1 = aucun)")
    ap.add_argument("--debounce", type=int, default=None, help="restcon : frames consécutives (défaut 3 comme RESTCON)")
    ap.add_argument("--lead_ms", type=float, default=0.0, help="restcon : compensation d'avance de phase (ms), 0 = aucune")
    ap.add_argument("--allow_fallback", action="store_true", help=argparse.SUPPRESS)
    a = ap.parse_args()

    ck, pool, win, r = get_predictions(a)
    stem = str(Path(a.checkpoint).with_suffix(""))
    if a.impact != "acc_peak":                       # sorties séparées pour comparer les références d'impact
        stem += f"_impact-{a.impact}"
    if a.pre_s != 0:
        stem += f"_pre{a.pre_s:g}s"
    if a.refractory_s > 0:
        stem += f"_refr{a.refractory_s:g}s"
    if a.controller == "restcon":
        stem += "_restcon"
        if a.alpha is not None or a.debounce is not None or a.lead_ms > 0:
            stem += f"_a{a.alpha if a.alpha is not None else RESTCON['alpha']:g}_k{a.debounce if a.debounce is not None else RESTCON['k']}_lead{a.lead_ms:g}"
    subjects = ck["test_subjects"]
    if a.split == "val":
        stem += "_val"
        subjects = ck["val_subjects"]
    videos = per_video(pool, win, r, a.impact, subjects)
    kinds = pd.Series([classify(V) for V in videos]).value_counts()
    print(f"sujets évalués ({a.split}) {subjects} | vidéos : {len(videos)} | "
          + " | ".join(f"{k} {v}" for k, v in kinds.items()))

    grid = restcon_grid(a.alpha, a.debounce) if a.controller == "restcon" else default_grid()
    lead = a.lead_ms * FPS / 1000.0
    rows, per_vid = [], []
    for th, h, k, al in grid:
        R = evaluate(videos, th, h, k, a.pre_s, a.refractory_s, al, lead)
        s = summarize(R)
        s.update(th_on=th, h=h, k=k, alpha=al)
        rows.append(s)
        per_vid.append(R.assign(th_on=th, h=h, k=k, alpha=al))
    df = pd.DataFrame(rows)
    PV = pd.concat(per_vid, ignore_index=True)
    df.to_csv(stem + "_pareto_all.csv", index=False)
    PV.to_csv(stem + "_par_video.csv", index=False)

    fronts = {}
    for t in TAUS_MS:
        m = pareto_mask(df.fa_per_h.to_numpy(), df[f"prot_{t}"].to_numpy())
        f = df[m].sort_values(["fa_per_h", "avance_p50"], ascending=[True, False])
        fronts[t] = f.drop_duplicates(["fa_per_h", f"prot_{t}"])   # ex aequo : la plus grande avance médiane
        fronts[t].to_csv(stem + f"_pareto_front_tau{t}.csv", index=False)

    # fausses alertes par activité, pour les réglages du front τ = 200 ms
    act = []
    for _, s in fronts[200].iterrows():
        sel = PV[(PV.th_on == s.th_on) & (PV.h == s.h) & (PV.k == s.k)]
        for (ac, fl), g in sel.groupby(["activity", "fall"]):
            k_, hrs = int(g.n_fa.sum()), g.obs_s.sum() / 3600
            lo, hi = poisson_ci(k_)
            act.append(dict(th_on=s.th_on, h=s.h, k=s.k, activity=ac, nom=ACTIVITY.get(ac, "?"),
                            partie="avant chute" if fl else "ADL", n_fa=k_, heures=hrs,
                            fa_per_h=k_ / hrs if hrs else np.nan,
                            ic_bas=lo / hrs if hrs else np.nan, ic_haut=hi / hrs if hrs else np.nan))
    pd.DataFrame(act).to_csv(stem + "_fa_par_activite.csv", index=False)

    # censure : avance maximale possible (impact − 1re fenêtre valide)
    f0 = PV[(PV.th_on == grid[0][0]) & (PV.h == grid[0][1]) & (PV.k == grid[0][2]) & PV.fall]
    print(f"heures observées hors chute : {df.heures.iloc[0]:.2f} h "
          "(peu d'heures → IC larges, voir fa_per_h_lo / fa_per_h_hi)")
    print("chutes où l'avance τ est impossible (1re fenêtre valide trop tardive) : "
          + ", ".join(f"τ={t} ms {100 * np.mean(f0.max_lead_ms.fillna(-1) < t):.0f} %" for t in TAUS_MS))
    print(f"chutes où la source ne fournit aucune fenêtre valide (comptées manquées) : "
          f"{int((f0.fenetres == 0).sum())} / {len(f0)}")

    print(f"\nFront (τ = 200 ms, impact = {a.impact}, pre_s = {a.pre_s:g} s, réfractaire = {a.refractory_s:g} s) : FA/h [IC 95 %] | protégées | hasard | avance médiane | oublis | réglage")
    for _, s in fronts[200].iterrows():
        print(f"  {s.fa_per_h:6.1f} [{s.fa_per_h_lo:5.1f}, {s.fa_per_h_hi:6.1f}] | {s.prot_200:4.2f} | {s.hasard_200:4.2f} | "
              f"{s.avance_p50:5.0f} ms | {s.oubli:4.2f} | θ={s.th_on:.2f} h={s.h:.2f} k={int(s.k)}")
    if a.controller == "restcon":
        p = df[np.isclose(df.th_on, RESTCON["high"])].iloc[0]
        print(f"\nPoint RESTCON (ON ≥ 0,65 ; OFF < 0,35 ; EMA 0,3 ; 3 frames) : {p.fa_per_h:.1f} FA/h "
              f"[{p.fa_per_h_lo:.1f}, {p.fa_per_h_hi:.1f}] | protégées à 200 ms {p.prot_200:.2f} | hasard {p.hasard_200:.2f} | "
              f"avance médiane {p.avance_p50:.0f} ms | oublis {p.oubli:.2f}")
    print(f"\n[i] sorties : {stem}_pareto_all.csv, _pareto_front_tau*.csv, _fa_par_activite.csv, _par_video.csv")


if __name__ == "__main__":
    main()