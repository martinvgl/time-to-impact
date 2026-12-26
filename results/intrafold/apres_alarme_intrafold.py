#!/usr/bin/env python3
"""
results/intrafold/apres_alarme_intrafold.py — analyses « après l'alarme » avec tous les réglages faits à l'intérieur
du fold (03/12/2026). CPU seulement : aucun entraînement, aucune inférence, torch n'est
pas importé. Aucun fichier existant n'est modifié ; toutes les sorties vont dans results/intrafold/ (suffixe _intrafold).

Pour chaque sujet s du fold f, tout est réglé avec M_f seul, sur les AUTRES sujets de test de f :
  seuil c_{f,-s}         : budget_point.choose sur les vidéos des autres sujets de test de f (budget 5 FA/h) ;
                           les fenêtres « après l'alarme » de s utilisent ce seuil ;
  compte à rebours       : controle_alarme.references (médiane, optimisé) sur les avances et fenêtres des autres
                           sujets de test de f, au seuil c_{f,-s} ;
  intervalles à 90 %     : quantiles 5 / 95 % des résidus des autres sujets de test de f (leurs fenêtres après
                           l'alarme au seuil c_{f,-s}), par classe de valeur prédite, repli sur toutes les classes si
                           une classe a < 30 fenêtres (comme prevision_garantie.intervalles) ;
                           sonde : ridge de chaque voisin s' réapprise sans s (leave-two-out), α par LOSO interne ;
                           tête : prédictions existantes (tete_caméra_<n>.csv), déjà propres ;
  délai et marge (D=250) : réglés sur les chutes des autres sujets de test de f (≥ 90 % à temps), même règle.
Aucun autre paramètre ne change.

Contrôle préalable : les anciens chiffres sont d'abord reproduits avec le code d'origine sur les mêmes fichiers, et
les fonctions réécrites ici (intervalles, quand agir) sont rejouées en « mode ancien » pour vérifier qu'elles redonnent
exactement le code d'origine.

Entrées (lecture seule) : results/checkpoints/*_refr5s_restcon_par_video.csv ; <prevision>/*_etats.npz ;
<prevision>/quand_caméra_<n>.csv ; <prevision>/tete_caméra_<n>.csv ; anciens résumés (controle_alarme.csv,
resume_tete.csv, tete_intervalles.csv, tete_quand_agir.csv, bootstrap_ic.csv, resume_graines.csv) ; logs (alarme).
Usage (depuis fall-lead-time, venv activé) :
    python3 results/intrafold/apres_alarme_intrafold.py 2>&1 | tee results/intrafold/execution_intrafold.log
"""

import os
os.environ["CUDA_VISIBLE_DEVICES"] = ""          # CPU seulement, quoi qu'il arrive

import re
import sys
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

T0, C0 = time.time(), time.process_time()
ROOT = Path(__file__).resolve().parents[2]
for p in (ROOT, ROOT / "tools", ROOT / "evaluation"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))
os.chdir(ROOT)
import prevision_tests as pt  # noqa: E402
import controle_alarme as ca  # noqa: E402
import prevision_garantie as ga  # noqa: E402
import bootstrap_ic as bo  # noqa: E402
from budget_point import choose  # noqa: E402
from pool_folds import summarize  # noqa: E402

assert "torch" not in sys.modules, "torch ne doit pas être importé (CPU, aucune inférence)"

OUT = ROOT / "results" / "intrafold"
CK = ROOT / "results" / "checkpoints"
SUF = "_refr5s_restcon"
BUDGET, D_MS, TOL = 5.0, 250.0, 1e-6
SONDE = "sonde : état caché"
TETES = ("tête : état caché", "tête : état + cinématique")
PREV_I = (SONDE,) + TETES
RUNS = [(1, 42), (1, 43), (1, 44), (2, 42)]
LOGS_ALARME = {(1, 42): ("logs/cv_eval_restcon_falling_corrige.txt", 66),
               (2, 42): ("logs/cv_eval_restcon_falling_corrige.txt", 136),
               (1, 43): ("logs/chaine_seed43.txt", 56),
               (1, 44): ("logs/chaine_seed44.txt", 55)}
# position des comparaisons « après l'alarme » dans l'ordre de tools/bootstrap_ic.py (13 par caméra) et de
# tools/graines_resume.py (tirages rejoués à l'identique : même graine 0, même nombre de tirages avant)
POS_BOOT = {"constante médiane": 7, "alarme, optimisée": 11}
N_COMP_CAM = 13


def prev_dir(seed):
    return ROOT / ("results/prevision" if seed == 42 else f"results/prevision_seed{seed}")


def modele(cam):
    return f"2d-cam{cam}-window_mamba_falling-bce"


def nom(cam):
    return "Caméra 1 (côté)" if cam == 1 else "Caméra 2 (face)"


def lab(cam, seed):
    return f"caméra {cam}, graine {seed}"


def manque(f):
    raise SystemExit(f"[!] cache ou fichier manquant : {f} — arrêt, rien n'est recalculé")


# ── 1. Chargement (caches existants seulement) ─────────────────────────────────────────────────

def charge(cam, seed):
    TE, Dz = {}, {}
    for tag in pt.TAGS:
        f = CK / f"upfall_T15_{modele(cam)}_{tag}_seed{seed}_T15_best{SUF}_par_video.csv"
        if not f.exists():
            manque(f)
        TE[tag[4:]] = pd.read_csv(f)
        ck = CK / f"upfall_T15_{modele(cam)}_{tag}_seed{seed}_T15_best.pth"
        z = prev_dir(seed) / f"{ck.stem}_etats.npz"
        if not z.exists():
            manque(z)
        if not ck.exists():
            manque(ck)
        Z = np.load(z, allow_pickle=False)
        key = f"{ck.resolve()}|{ck.stat().st_mtime_ns}|PRE{pt.PRE}"
        if str(Z["key"]) != key:
            raise SystemExit(f"[!] cache {z} obsolète (clé différente du checkpoint) — arrêt")
        Dz[tag[4:]] = {k: Z[k] for k in Z.files if k != "key"}
    fichiers = {}
    for k in ("quand", "tete"):
        f = prev_dir(seed) / f"{k}_caméra_{cam}.csv"
        if not f.exists():
            manque(f)
        fichiers[k] = pd.read_csv(f)
    return TE, Dz, fichiers["quand"], fichiers["tete"]


def cle(P):
    return [f"{v}|{r:.3f}" for v, r in zip(P.vid.astype(int), P.restant_ms.to_numpy(float))]


# ── 2. Sondes : LOSO (contrôle) et leave-two-out ───────────────────────────────────────────────

def ridge_sonde(X, y, S, tr, te):
    """Exactement prevision_tau.sonde pour un sujet : imputation par la médiane d'apprentissage, α par LOSO interne."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        med = np.nanmedian(X[tr], axis=0)
    med = np.where(np.isfinite(med), med, 0.0)
    Xtr = np.where(np.isfinite(X[tr]), X[tr], med)
    Xte = np.where(np.isfinite(X[te]), X[te], med)
    a = pt.choisir_alpha(Xtr, y[tr], S[tr], pt.neg_mae)
    return np.maximum(pt.ridge_predict(pt.ridge_fit(Xtr, y[tr], a), Xte), 0.0), a


def sondes_fold(Dz):
    m = Dz["end"] >= Dz["onset"]
    H, S = Dz["H"][m], Dz["subject"][m]
    y = (Dz["peak"][m] - Dz["end"][m]) * pt.MS
    subs = np.unique(S)
    loso = np.full(len(y), np.nan)
    cols, alphas = {}, []
    for s in subs:
        te = S == s
        loso[te], _ = ridge_sonde(H, y, S, ~te, te)
        p = np.full(len(y), np.nan)
        for s2 in subs:
            if s2 == s:
                continue
            te2, tr2 = S == s2, (S != s) & (S != s2)
            p[te2], a2 = ridge_sonde(H, y, S, tr2, te2)
            alphas.append(dict(sans=int(s), voisin=int(s2), alpha=float(a2), sujets_apprentissage=int(len(np.unique(S[tr2]))),
                               fenetres_apprentissage=int(tr2.sum())))
        cols[f"l2o_sans_{int(s)}"] = p
    F = pd.DataFrame(dict(vid=Dz["vid"][m].astype(int), restant_ms=y, subject=S.astype(int), sonde_loso=loso, **cols))
    return F, alphas


def attache_sondes(Pt, Dz):
    """Ajoute à tete_caméra_<n>.csv la sonde recalculée (LOSO, contrôle) et les sondes leave-two-out."""
    parts, ctrl, alph = [], [], []
    for t in sorted(Dz):
        F, a = sondes_fold(Dz[t])
        alph += [dict(decoupage=t, **x) for x in a]
        g = Pt[Pt.decoupage == "test" + t].copy()
        if len(g) != len(F) or cle(g) != cle(F):
            raise SystemExit(f"[!] fenêtres de tete_*.csv et du cache d'états différentes ({t}) — arrêt")
        for c in F.columns:
            if c == "sonde_loso" or c.startswith("l2o_sans_"):
                g[c] = F[c].to_numpy()
        ctrl.append(float(np.max(np.abs(g["sonde_loso"] - g[SONDE]))))
        parts.append(g)
    return pd.concat(parts, ignore_index=True), max(ctrl), pd.DataFrame(alph)


# ── 3. Fonctions « par sujet, sur un pool » (réécriture de prevision_garantie, contrôlée en mode ancien) ──

def intervalles_pool(f_te, f_tr, r_tr):
    """prevision_garantie.intervalles pour un sujet : quantiles des erreurs du pool, par classe de valeur prédite,
    repli sur toutes les classes si la classe a moins de N_MIN_BIN fenêtres."""
    f_te, f_tr = np.asarray(f_te, float), np.asarray(f_tr, float)
    err = np.asarray(r_tr, float) - f_tr
    lo, hi = np.full(len(f_te), np.nan), np.full(len(f_te), np.nan)
    ev = []
    if not len(f_te):
        return lo, hi, ev
    if not len(err):
        return lo, hi, [dict(classe=-1, n_classe=0, n_pool=0, repli=True, pool_vide=True, fenetres_test=len(f_te))]
    a = (1.0 - ga.NIVEAU) / 2.0
    qa = np.quantile(err, [a, 1.0 - a])
    b_te, b_tr = ga.tranche_prevue(f_te), ga.tranche_prevue(f_tr)
    for k in np.unique(b_te):
        sel = b_tr == k
        n = int(sel.sum())
        repli = n < ga.N_MIN_BIN
        q = qa if repli else np.quantile(err[sel], [a, 1.0 - a])
        m = b_te == k
        lo[m] = np.maximum(f_te[m] + q[0], 0.0)
        hi[m] = f_te[m] + q[1]
        ev.append(dict(classe=int(k), n_classe=n, n_pool=int(len(err)), repli=bool(repli), pool_vide=False,
                       fenetres_test=int(m.sum())))
    return lo, hi, ev


def chutes_de(Q, cols, dec_col):
    out = []
    for vid, g in Q.sort_values(["vid", "restant_ms"], ascending=[True, False]).groupby("vid", sort=False):
        out.append(dict(vid=int(vid), subject=int(g.subject.iloc[0]), decoupage=g[dec_col].iloc[0],
                        L=float(g.avance_ms.iloc[0]), r=g.restant_ms.to_numpy(),
                        f={c: g[c].to_numpy() for c in cols}))
    return out


def agir_pool(F_te, F_tr, d, cols):
    """prevision_garantie.quand_agir pour les chutes d'un sujet ; délai et marges réglés sur les chutes F_tr."""
    F_te = [x for x in F_te if x["L"] >= d - TOL]
    F_tr = [x for x in F_tr if x["L"] >= d - TOL]
    info = dict(chutes_test=len(F_te), chutes_reglage=len(F_tr))
    L_tr = np.array([x["L"] for x in F_tr])
    delais = np.arange(0.0, 1500.0 + 0.5, ga.MS / 3)
    if len(F_tr):
        a_temps = np.array([np.mean(ga.action_delai(L_tr, dl) >= d - TOL) for dl in delais])
        ok = delais[a_temps >= ga.NIVEAU]
    else:
        ok = np.array([])
    dl = float(ok.max()) if len(ok) else 0.0
    info["delai_ms"] = dl
    info["delai_sans_reglage"] = not len(ok)
    J = {}
    for c in cols:
        if len(F_tr):
            R = np.array([ga.action_prevision(x["r"], x["f"][c], d, ga.GRILLE_M) for x in F_tr])
            okm = np.where(np.mean(R >= d - TOL, axis=0) >= ga.NIVEAU)[0]
        else:
            okm = np.array([], int)
        J[c] = int(okm[0]) if len(okm) else len(ga.GRILLE_M) - 1
        info[f"marge_ms[{c}]"] = float(ga.GRILLE_M[J[c]])
        info[f"marge_hors_grille[{c}]"] = not len(okm)
    rows = []
    for x in F_te:
        row = dict(vid=x["vid"], subject=x["subject"], decoupage=x["decoupage"], avance_alarme_ms=x["L"],
                   **{"à l'alarme": x["L"], "alarme + délai": float(ga.action_delai(x["L"], dl))})
        for c in cols:
            row[f"prévision : {c}"] = float(ga.action_prevision(x["r"], x["f"][c], d, ga.GRILLE_M)[J[c]])
        rows.append(row)
    return rows, info


def couverture(W, lo, hi):
    r = W.restant_ms.to_numpy()
    dedans = (r >= lo - TOL) & (r <= hi + TOL)
    return float(np.mean(dedans)), float(np.mean(hi - lo))


def boot(P, a, b, n_avant, k=17):
    """bootstrap_ic.ecart avec le même flux aléatoire que l'outil d'origine : graine 0, n_avant tirages (5000 × k)
    consommés par les comparaisons qui précèdent."""
    rng = np.random.default_rng(0)
    for _ in range(n_avant):
        rng.integers(0, k, (bo.B, k))
    return bo.ecart(P, a, b, rng)


# ── 4. Ancien protocole, reproduit avec le code d'origine ──────────────────────────────────────

def ancien(cam, seed, TE, Pq, Pt):
    R = {}
    # alarme : budget_point (seuil choisi sur les 3 autres découpages)
    parts, seuils = [], []
    for t, T in sorted(TE.items()):
        c, _ = choose(pd.concat([X for u, X in TE.items() if u != t], ignore_index=True), BUDGET)
        seuils.append(float(c.th_on))
        parts.append(T[np.isclose(T.th_on, c.th_on) & np.isclose(T.h, c.h) & (T.k == c.k)])
    R["alarme"] = summarize(pd.concat(parts, ignore_index=True))
    R["seuils"] = seuils
    # contrôle de l'alarme (controle_alarme.analyse) + têtes sur les mêmes fenêtres
    W, _, _, _ = ca.analyse(nom(cam), Pq, TE, BUDGET)
    T_ = Pt.assign(_k=cle(Pt)).set_index("_k")[list(TETES)]
    W = W.assign(_k=cle(W)).join(T_, on="_k")
    R["W_ctl"] = W
    # intervalles et quand agir (tete_prevision → prevision_garantie)
    ga.PREV = PREV_I + ("alarme, optimisée",)
    ga.PREV_AGIR = PREV_I
    Wa = ga.fenetres_apres(Pt, TE, BUDGET)
    R["RI"] = ga.resume_intervalles(Wa, nom(cam))
    A = ga.quand_agir(ga.chutes(Wa), D_MS)
    R["RA"] = ga.resume_agir(A, D_MS, nom(cam))
    # contrôle des fonctions réécrites, en mode ancien (pool = les 16 autres sujets, tous folds)
    S = Wa.subject.to_numpy()
    cov = {}
    for col in PREV_I:
        lo, hi = np.full(len(Wa), np.nan), np.full(len(Wa), np.nan)
        for s in np.unique(S):
            te, tr = S == s, S != s
            lo[te], hi[te], _ = intervalles_pool(Wa[col].to_numpy()[te], Wa[col].to_numpy()[tr],
                                                 Wa.restant_ms.to_numpy()[tr])
        cov[col] = couverture(Wa, lo, hi)
    F = chutes_de(Wa, PREV_I, "decoupage_alarme")
    rows = []
    for s in sorted({x["subject"] for x in F}):
        r, _ = agir_pool([x for x in F if x["subject"] == s], [x for x in F if x["subject"] != s], D_MS, PREV_I)
        rows += r
    RA2 = ga.resume_agir(pd.DataFrame(rows), D_MS, nom(cam))
    ecarts = [abs(cov[c][0] - R["RI"].set_index("prevision").couverture[c]) for c in PREV_I]
    ecarts += [abs(cov[c][1] - R["RI"].set_index("prevision").largeur_ms[c]) for c in PREV_I]
    for m in ("a_point", "trop_tot", "en_retard", "jamais", "a_temps"):
        ecarts += list(np.abs(RA2.set_index("regle")[m] - R["RA"].set_index("regle")[m]).to_numpy())
    R["reecriture_max_ecart"] = float(np.nanmax(ecarts))
    return R


# ── 5. Nouveau protocole : tout à l'intérieur du fold ──────────────────────────────────────────

def intrafold(cam, seed, TE, Pq, Pt):
    regl, ev_int, alarme_parts, Wctl, Wint, agir = [], [], [], [], [], []
    for t in sorted(TE):
        T = TE[t]
        Ptf = Pt[Pt.decoupage == "test" + t]
        for s in sorted(T.subject.unique()):
            s = int(s)
            nb = T[T.subject != s]
            c, sous_budget = choose(nb, BUDGET)
            at_c = T[np.isclose(T.th_on, c.th_on) & np.isclose(T.h, c.h) & (T.k == c.k)]
            alarme_parts.append(at_c[at_c.subject == s].assign(decoupage=t))
            s_nb = summarize(at_c[at_c.subject != s])
            ch = ca.au_reglage(T, c).drop_duplicates("vid").set_index("vid")
            L, subj = ch.lead_ms, ch.subject
            L_s, L_nb = L[subj == s], L[subj != s]
            # compte à rebours
            l_med, l_opt = ca.references(L_nb, Pq[Pq.vid.isin(L_nb.index)])
            W_nb = ca.fenetres_apres_alarme(Pq[Pq.vid.isin(L_nb.index)], L_nb)
            W = ca.fenetres_apres_alarme(Pq[Pq.vid.isin(L_s.index)], L_s)
            W = W.assign(**{"alarme, médiane": np.maximum(W.restant_ms + l_med - W.avance_ms, 0.0),
                            "alarme, optimisée": np.maximum(W.restant_ms + l_opt - W.avance_ms, 0.0)},
                         decoupage_alarme=t)
            Wctl.append(W)
            # fenêtres après l'alarme (toutes, chutes détectées), au seuil c_{f,-s}
            Ld = L.dropna()
            Q = Ptf[Ptf.vid.isin(Ld.index)].copy()
            Q["avance_ms"] = Q.vid.map(Ld)
            Q = Q[(Q.avance_ms > 0) & (Q.restant_ms <= Q.avance_ms + TOL)].assign(decoupage_alarme=t)
            Qs = Q[Q.subject == s].copy()
            Qn = Q[Q.subject != s].copy()
            Qn[SONDE] = Qn[f"l2o_sans_{s}"]                   # sonde de chaque voisin réapprise sans s
            if Qn[SONDE].isna().any():
                raise SystemExit(f"[!] sonde leave-two-out manquante ({t}, sans {s}) — arrêt")
            for col in PREV_I:
                lo, hi, ev = intervalles_pool(Qs[col], Qn[col], Qn.restant_ms)
                Qs[f"bas[{col}]"], Qs[f"haut[{col}]"] = lo, hi
                ev_int += [dict(capteur=nom(cam), graine=seed, decoupage=t, sujet=s, prevision=col, **e) for e in ev]
            Wint.append(Qs)
            # quand agir
            rows, info = agir_pool(chutes_de(Qs, PREV_I, "decoupage_alarme"), chutes_de(Qn, PREV_I, "decoupage_alarme"),
                                   D_MS, PREV_I)
            agir += rows
            regl.append(dict(capteur=nom(cam), graine=seed, decoupage=t, sujet=s,
                             seuil=float(c.th_on), h=float(c.h), k=int(c.k), budget_tenu=bool(sous_budget),
                             voisins=int(nb.subject.nunique()), videos_reglage=int(nb.vid.nunique()),
                             chutes_reglage=int(s_nb["n_chutes"]), heures_reglage=float(s_nb["heures"]),
                             fa_reglage=int(s_nb["n_fa"]), fa_h_reglage=float(s_nb["fa_per_h"]),
                             car_chutes_detectees=int(L_nb.notna().sum()), car_fenetres=int(len(W_nb)),
                             car_l_med_ms=l_med, car_l_opt_ms=l_opt,
                             car_repli_l_opt_sur_mediane=bool(len(W_nb) == 0),
                             int_fenetres_pool=int(len(Qn)), int_chutes_pool=int(Qn.vid.nunique()),
                             int_fenetres_sujet=int(len(Qs)),
                             ctl_fenetres_sujet=int(len(W)), ctl_chutes_sujet=int(W.vid.nunique()),
                             agir_chutes_reglage=info["chutes_reglage"], agir_chutes_sujet=info["chutes_test"],
                             agir_delai_ms=info["delai_ms"], agir_delai_sans_reglage=info["delai_sans_reglage"],
                             **{k: v for k, v in info.items() if k.startswith("marge")}))
    R = dict(regl=pd.DataFrame(regl), ev=pd.DataFrame(ev_int))
    R["alarme"] = summarize(pd.concat(alarme_parts, ignore_index=True))
    R["W_ctl"] = pd.concat(Wctl, ignore_index=True)
    T_ = Pt.assign(_k=cle(Pt)).set_index("_k")[list(TETES)]
    R["W_ctl"] = R["W_ctl"].assign(_k=cle(R["W_ctl"])).join(T_, on="_k")
    Wi = pd.concat(Wint, ignore_index=True)
    R["W_int"] = Wi
    R["cov"] = {c: couverture(Wi, Wi[f"bas[{c}]"].to_numpy(), Wi[f"haut[{c}]"].to_numpy()) for c in PREV_I}
    A = pd.DataFrame(agir)
    R["A"] = A
    R["RA"] = ga.resume_agir(A, D_MS, nom(cam))
    return R


# ── 6. Anciens chiffres depuis les fichiers ────────────────────────────────────────────────────

def log_alarme(cam, seed):
    f, ligne = LOGS_ALARME[(cam, seed)]
    txt = (ROOT / f).read_text().splitlines()[ligne - 1]
    m = re.search(r"Regroupé.*?: ([\d.]+) FA/h.*?protégées à 200 ms (\d+) %.*?avance médiane (\d+) ms", txt)
    if not m:
        raise SystemExit(f"[!] ligne {f}:{ligne} illisible")
    return dict(fa=float(m.group(1)), prot=float(m.group(2)), avance=float(m.group(3)), src=f"{f}:{ligne}")


def fichiers_anciens(cam, seed):
    d = prev_dir(seed)
    rel = lambda x: str(x.relative_to(ROOT))  # noqa: E731
    out = {}
    C = pd.read_csv(d / "controle_alarme.csv")
    out["ctl"] = (C[(C.capteur == nom(cam)) & (C.decoupage == "total")].iloc[0], rel(d / "controle_alarme.csv"))
    Tt = pd.read_csv(d / "resume_tete.csv")
    out["tete"] = (Tt[(Tt.capteur == nom(cam)) & Tt.tranche.str.startswith("après")].iloc[0], rel(d / "resume_tete.csv"))
    I = pd.read_csv(d / "tete_intervalles.csv")
    out["int"] = (I[I.capteur == nom(cam)].set_index("prevision"), rel(d / "tete_intervalles.csv"))
    A = pd.read_csv(d / "tete_quand_agir.csv")
    out["agir"] = (A[(A.capteur == nom(cam)) & (A.D_ms == D_MS)].set_index("regle"), rel(d / "tete_quand_agir.csv"))
    B = pd.read_csv(d / "bootstrap_ic.csv")
    out["boot"] = (B[(B.capteur == nom(cam)) & (B.tranche == "après l'alarme")].set_index("contre"),
                   rel(d / "bootstrap_ic.csv"))
    out["fen_ctl"] = (pd.read_csv(d / "controle_alarme_fenetres.csv"), rel(d / "controle_alarme_fenetres.csv"))
    return out


# ── 7. Programme ───────────────────────────────────────────────────────────────────────────────

def main():
    OUT.mkdir(parents=True, exist_ok=True)
    REC, VAL, REGL, EV, ALPH = [], [], [], [], []
    W_new_c1, W_old_c1 = [], []
    temps = {}

    def rec(run, bloc, item, mesure, anc, src, nouv, unite, reproduit=None, n_anc=None, n_nouv=None):
        REC.append(dict(run=run, bloc=bloc, item=item, mesure=mesure, ancien=anc, source_ancien=src, nouveau=nouv,
                        unite=unite, ancien_reproduit=reproduit, n_ancien=n_anc, n_nouveau=n_nouv))

    def val(run, quoi, fichier, reproduit, tol):
        ok = (fichier is None or reproduit is None or
              (np.isfinite(fichier) and np.isfinite(reproduit) and abs(fichier - reproduit) <= tol))
        VAL.append(dict(run=run, quoi=quoi, fichier=fichier, reproduit=reproduit, tolerance=tol, identique=bool(ok)))

    for cam, seed in RUNS:
        t0 = time.time()
        run = lab(cam, seed)
        print(f"\n=== {run}")
        TE, Dz, Pq, Pt = charge(cam, seed)
        Pt, ecart_sonde, alph = attache_sondes(Pt, Dz)
        ALPH.append(alph.assign(capteur=nom(cam), graine=seed))
        print(f"    sonde recalculée (LOSO) contre tete_caméra_{cam}.csv : écart max {ecart_sonde:.2e} ms")
        val(run, "sonde LOSO recalculée = colonne « sonde : état caché » (écart max, ms)", 0.0, ecart_sonde, 1e-3)
        # la sonde du fichier quand_* (utilisée par controle_alarme) est-elle la même ?
        q = Pq.assign(_k=cle(Pq)).set_index("_k")["état caché"]
        e_q = float(np.nanmax(np.abs(Pt.assign(_k=cle(Pt)).set_index("_k")[SONDE] - q.reindex(cle(Pt)).to_numpy())))
        val(run, "sonde de quand_*.csv = sonde de tete_*.csv (écart max, ms)", 0.0, e_q, 1e-3)

        O = ancien(cam, seed, TE, Pq, Pt)
        N = intrafold(cam, seed, TE, Pq, Pt)
        F = fichiers_anciens(cam, seed)
        REGL.append(N["regl"])
        EV.append(N["ev"])
        val(run, "fonctions réécrites (intervalles, quand agir) en mode ancien = code d'origine (écart max)",
            0.0, O["reecriture_max_ecart"], 1e-9)

        # alarme
        lg = log_alarme(cam, seed)
        for m, k, u, tol in (("à temps (protégées à 200 ms)", "prot_200", "%", 0.5), ("FA/h réalisées", "fa_per_h", "FA/h", 0.05),
                             ("avance médiane", "avance_p50", "ms", 0.5)):
            vf = {"prot_200": lg["prot"], "fa_per_h": lg["fa"], "avance_p50": lg["avance"]}[k]
            vo = 100 * O["alarme"][k] if k == "prot_200" else O["alarme"][k]
            vn = 100 * N["alarme"][k] if k == "prot_200" else N["alarme"][k]
            rec(run, "alarme", "alarme", m, vf, lg["src"], vn, u, reproduit=vo,
                n_anc=O["alarme"]["n_chutes"], n_nouv=N["alarme"]["n_chutes"])
            val(run, f"alarme : {m} (log arrondi)", vf, vo, tol)
        # MAE après l'alarme
        ctl, src_ctl = F["ctl"]
        tete, src_tete = F["tete"]
        Wn, Wo = N["W_ctl"], O["W_ctl"]
        for c in ("constante médiane", "alarme, médiane", "alarme, optimisée"):
            rec(run, "mae", c, "MAE après l'alarme, 200–600 ms", float(ctl[c]), src_ctl, ca.mae(Wn, c), "ms",
                reproduit=ca.mae(Wo, c), n_anc=int(ctl.fenetres), n_nouv=len(Wn))
            val(run, f"MAE {c}", float(ctl[c]), ca.mae(Wo, c), 1e-6)
        rec(run, "mae", SONDE, "MAE après l'alarme, 200–600 ms", float(ctl["état caché"]), src_ctl, ca.mae(Wn, "état caché"),
            "ms", reproduit=ca.mae(Wo, "état caché"), n_anc=int(ctl.fenetres), n_nouv=len(Wn))
        val(run, "MAE sonde", float(ctl["état caché"]), ca.mae(Wo, "état caché"), 1e-6)
        for c in TETES:
            rec(run, "mae", c, "MAE après l'alarme, 200–600 ms", float(tete[c]), src_tete, ca.mae(Wn, c), "ms",
                reproduit=ca.mae(Wo, c), n_anc=int(tete.n), n_nouv=len(Wn))
            val(run, f"MAE {c}", float(tete[c]), ca.mae(Wo, c), 1e-6)
        rec(run, "comptes", "fenêtres (200–600 ms après l'alarme)", "n", float(ctl.fenetres), src_ctl, float(len(Wn)), "n",
            reproduit=float(len(Wo)))
        rec(run, "comptes", "chutes comparées (200–600 ms après l'alarme)", "n", float(ctl.chutes), src_ctl,
            float(Wn.vid.nunique()), "n", reproduit=float(Wo.vid.nunique()))
        # bootstrap (même flux aléatoire que bootstrap_ic.py)
        base = 0 if cam == 1 else N_COMP_CAM
        Bf, src_b = F["boot"]
        Wold_file, src_fen = F["fen_ctl"]
        Wold_file = Wold_file[Wold_file.capteur == nom(cam)]
        for contre, pos in POS_BOOT.items():
            rn = boot(Wn, "état caché", contre, base + pos)
            ro = boot(Wold_file, "état caché", contre, base + pos)
            if seed in (43, 44) and contre == "alarme, optimisée" and contre in Bf.index:
                r7 = boot(Wold_file, "état caché", contre, 7)      # ancienne liste : cette comparaison était au rang 7
                val(run, "bootstrap sonde contre alarme, optimisée, rejoué au rang 7 de l'ancienne liste (borne basse)",
                    float(Bf.loc[contre].ecart_bas), r7["ecart_bas"], 1e-6)
            if contre in Bf.index:
                bf = Bf.loc[contre]
                anc, src = (float(bf.ecart), float(bf.ecart_bas), float(bf.ecart_haut)), src_b
                val(run, f"bootstrap sonde contre {contre} (écart, bornes)", float(bf.ecart_bas), ro["ecart_bas"], 1e-6)
            else:
                anc, src = (ro["ecart"], ro["ecart_bas"], ro["ecart_haut"]), f"absent de {src_b} → recalculé depuis {src_fen} (†)"
            rec(run, "boot", f"sonde contre {contre}", "écart MAE (ms) [IC 95 %]", anc, src,
                (rn["ecart"], rn["ecart_bas"], rn["ecart_haut"]), "ms", reproduit=(ro["ecart"], ro["ecart_bas"], ro["ecart_haut"]))
        # intervalles
        If, src_i = F["int"]
        for c in PREV_I:
            co, lo_ = O["RI"].set_index("prevision").loc[c, ["couverture", "largeur_ms"]]
            rec(run, "int", c, "couverture", 100 * float(If.loc[c].couverture), src_i, 100 * N["cov"][c][0], "%",
                reproduit=100 * co, n_anc=int(If.loc[c].fenetres), n_nouv=len(N["W_int"]))
            rec(run, "int", c, "largeur moyenne", float(If.loc[c].largeur_ms), src_i, N["cov"][c][1], "ms", reproduit=lo_)
            val(run, f"intervalles {c} couverture", float(If.loc[c].couverture), co, 1e-9)
            val(run, f"intervalles {c} largeur", float(If.loc[c].largeur_ms), lo_, 1e-6)
        # quand agir
        Af, src_a = F["agir"]
        RAo, RAn = O["RA"].set_index("regle"), N["RA"].set_index("regle")
        for r in RAn.index:
            for m, lib in (("a_point", "bien synchronisée"), ("trop_tot", "trop tôt"), ("en_retard", "en retard"),
                           ("jamais", "aucune action"), ("a_temps", "à temps")):
                if m in Af.columns:
                    anc, src = 100 * float(Af.loc[r, m]), src_a
                    val(run, f"quand agir {r} {m}", float(Af.loc[r, m]), float(RAo.loc[r, m]), 1e-9)
                else:
                    anc, src = 100 * float(RAo.loc[r, m]), f"absent de {src_a} → code d'origine rejoué (†)"
                rec(run, "agir", r, lib, anc, src, 100 * float(RAn.loc[r, m]), "%", reproduit=100 * float(RAo.loc[r, m]),
                    n_anc=int(Af.loc[r, "chutes"]), n_nouv=int(RAn.loc[r, "chutes"]))
            val(run, f"quand agir {r} chutes", float(Af.loc[r, "chutes"]), float(RAo.loc[r, "chutes"]), 0)
        # seuils
        rec(run, "seuils", "seuils", "étendue", O["seuils"], "code d'origine (choix sur les 3 autres folds)",
            sorted(N["regl"].seuil.unique()), "θ")
        # sorties par fenêtre / chute
        N["W_ctl"].drop(columns="_k").assign(capteur=nom(cam), graine=seed).to_csv(
            OUT / f"fenetres_controle_{cam}_{seed}_intrafold.csv", index=False)
        keep = ["subject", "vid", "restant_ms", "avance_ms", "decoupage_alarme"] + list(PREV_I) + \
            [f"{b}[{c}]" for c in PREV_I for b in ("bas", "haut")]
        N["W_int"][keep].assign(capteur=nom(cam), graine=seed).to_csv(
            OUT / f"fenetres_intervalles_{cam}_{seed}_intrafold.csv", index=False)
        N["A"].assign(capteur=nom(cam), graine=seed).to_csv(OUT / f"quand_agir_chutes_{cam}_{seed}_intrafold.csv", index=False)
        if cam == 1:
            W_new_c1.append(N["W_ctl"].assign(graine=seed))
            W_old_c1.append(Wold_file.assign(graine=seed))
        temps[run] = time.time() - t0
        print(f"    terminé en {temps[run]:.1f} s")

    # bootstrap sur les 3 graines ensemble (procédure de graines_resume.py)
    G = pd.read_csv(ROOT / "results/prevision_graines/resume_graines.csv")
    G = G[G.tranche == "après l'alarme"].set_index("contre")
    Wn3, Wo3 = pd.concat(W_new_c1, ignore_index=True), pd.concat(W_old_c1, ignore_index=True)
    for contre, pos in POS_BOOT.items():
        rn, ro = boot(Wn3, "état caché", contre, pos), boot(Wo3, "état caché", contre, pos)
        g = G.loc[contre]
        rec("caméra 1, 3 graines", "boot", f"sonde contre {contre}", "écart MAE (ms) [IC 95 %]",
            (float(g.ecart), float(g.ecart_bas), float(g.ecart_haut)), "results/prevision_graines/resume_graines.csv",
            (rn["ecart"], rn["ecart_bas"], rn["ecart_haut"]), "ms", reproduit=(ro["ecart"], ro["ecart_bas"], ro["ecart_haut"]))
        val("caméra 1, 3 graines", f"bootstrap 3 graines sonde contre {contre} (borne basse)", float(g.ecart_bas),
            ro["ecart_bas"], 1e-6)

    R = pd.DataFrame(REC)
    V = pd.DataFrame(VAL)
    RG = pd.concat(REGL, ignore_index=True)
    E = pd.concat(EV, ignore_index=True)
    pd.concat(ALPH, ignore_index=True).to_csv(OUT / "alphas_leave_two_out_intrafold.csv", index=False)
    RG.to_csv(OUT / "reglages_intrafold.csv", index=False)
    E.to_csv(OUT / "intervalles_classes_intrafold.csv", index=False)
    V.to_csv(OUT / "validation_intrafold.csv", index=False)
    R.assign(ancien=R.ancien.astype(str), nouveau=R.nouveau.astype(str),
             ancien_reproduit=R.ancien_reproduit.astype(str)).to_csv(OUT / "resume_intrafold.csv", index=False)
    duree, cpu = time.time() - T0, time.process_time() - C0
    ecrit_md(R, V, RG, E, temps, duree, cpu)
    print(f"\n[i] validation : {int(V.identique.sum())}/{len(V)} contrôles identiques")
    print(f"[i] temps réel total {duree:.1f} s, temps CPU {cpu:.1f} s ; sorties dans {OUT}")


# ── 8. Rendu Markdown ──────────────────────────────────────────────────────────────────────────

def f_(v, u, signe=False):
    if v is None or (isinstance(v, float) and not np.isfinite(v)):
        return "—"
    d = 1 if u in ("%", "FA/h") else 0
    s = f"{v:+.{d}f}" if signe else f"{v:.{d}f}"
    return s.replace(".", ",").replace("-", "−")


def ecrit_md(R, V, RG, E, temps, duree, cpu):
    runs_c1 = [lab(1, s) for s in (42, 43, 44)]
    L = []
    w = L.append
    w("# Analyses « après l'alarme » avec tous les réglages faits à l'intérieur du fold\n")
    w("Calcul du 03/12/2026, CPU seulement, aucun modèle réentraîné ni réévalué. "
      "Script : `results/intrafold/apres_alarme_intrafold.py`. Pour chaque sujet s du fold f, le seuil, le compte à "
      "rebours, les intervalles, le délai et la marge sont réglés avec M_f seul, sur les autres sujets de test de f. "
      "Paramètres inchangés : 5 FA/h, D = 250 ms, quantiles 5/95 %, 90 % à temps, grilles, classes de valeur prédite.\n")
    w("Lecture : « ancien » = chiffre du fichier existant (chemin indiqué) ; « nouveau » = protocole intra-fold ; "
      "écart = nouveau − ancien (points pour les pourcentages). † = chiffre absent du fichier ancien, recalculé avec "
      "le code d'origine sur les mêmes entrées (voir la section Contrôles). Les sondes et têtes ne sont pas réapprises "
      "pour le sujet évalué : seules changent la provenance des réglages et donc l'ensemble des fenêtres après l'alarme.\n")

    def ecart_txt(r):
        a = r.ancien
        if r.bloc == "alarme" and r.ancien_reproduit is not None:
            a = r.ancien_reproduit                      # le log est arrondi : écart calculé sur la valeur exacte
        return f_(r.nouveau - a, r.unite, signe=True)

    # 1. alarme
    w("## 1. Alarme au budget de 5 FA/h\n")
    w("Ancien : logs de budget_point (arrondis) ; la valeur exacte reproduite avec le code d'origine sur les fichiers "
      "par vidéo actuels est entre parenthèses, l'écart est calculé sur elle.\n")
    w("| Capteur, graine | Mesure | Ancien (source) | Nouveau | Écart |")
    w("|---|---|---|---|---|")
    A = R[R.bloc == "alarme"]
    for run in [lab(1, 42), lab(1, 43), lab(1, 44), lab(2, 42)]:
        for _, r in A[A.run == run].iterrows():
            w(f"| {run} | {r.mesure} | {f_(r.ancien, r.unite)} ({f_(r.ancien_reproduit, r.unite)}) `{r.source_ancien}` | "
              f"{f_(r.nouveau, r.unite)} | {ecart_txt(r)} |")
    for m in A.mesure.unique():
        a = A[(A.mesure == m) & A.run.isin(runs_c1)]
        u = a.unite.iloc[0]
        w(f"| caméra 1, moyenne 3 graines | {m} | {f_(a.ancien_reproduit.astype(float).mean(), u)} | "
          f"{f_(a.nouveau.astype(float).mean(), u)} | {f_(a.nouveau.astype(float).mean() - a.ancien_reproduit.astype(float).mean(), u, True)} |")
    w("")

    # 2. MAE
    w("## 2. MAE après l'alarme (200–600 ms restants)\n")
    w("| Capteur, graine | Prédicteur | Ancien | Nouveau | Écart | Fenêtres (ancien → nouveau) | Source ancien |")
    w("|---|---|---|---|---|---|---|")
    M = R[R.bloc == "mae"]
    noms = {"constante médiane": "constante médiane", "alarme, médiane": "compte à rebours médian",
            "alarme, optimisée": "compte à rebours optimisé", SONDE: "sonde", TETES[0]: "tête : état caché",
            TETES[1]: "tête : état + cinématique"}
    for run in [lab(1, 42), lab(1, 43), lab(1, 44), lab(2, 42)]:
        for _, r in M[M.run == run].iterrows():
            w(f"| {run} | {noms[r['item']]} | {f_(r.ancien, 'ms')} | {f_(r.nouveau, 'ms')} | {f_(r.nouveau - r.ancien, 'ms', True)} | "
              f"{int(r.n_ancien)} → {int(r.n_nouveau)} | `{r.source_ancien}` |")
    for it in M.item.unique():
        a = M[(M.item == it) & M.run.isin(runs_c1)]
        w(f"| caméra 1, moyenne 3 graines | {noms[it]} | {f_(a.ancien.mean(), 'ms')} | {f_(a.nouveau.mean(), 'ms')} | "
          f"{f_(a.nouveau.mean() - a.ancien.mean(), 'ms', True)} | | |")
    C = R[R.bloc == "comptes"]
    w("\nChutes comparées (ancien → nouveau) : " + " ; ".join(
        f"{r.run} {int(r.ancien)} → {int(r.nouveau)}" for _, r in C[C.item.str.startswith("chutes")].iterrows()) + ".\n")

    # 3. bootstrap
    w("## 3. Bootstrap par sujet, après l'alarme (5 000 tirages, écart de MAE = autre − sonde, ms, IC 95 %)\n")
    w("Même procédure que `tools/bootstrap_ic.py` (par graine) et `tools/graines_resume.py` (3 graines ensemble), "
      "avec le même flux aléatoire (graine 0, mêmes tirages consommés avant).\n")
    w("| Capteur, graine | Comparaison | Ancien | Nouveau | Écart (point) | Source ancien |")
    w("|---|---|---|---|---|---|")
    B = R[R.bloc == "boot"]
    t3 = lambda x: f"{f_(x[0], 'ms', True)} [{f_(x[1], 'ms', True)} ; {f_(x[2], 'ms', True)}]"  # noqa: E731
    for _, r in B.iterrows():
        w(f"| {r.run} | {r['item']} | {t3(r.ancien)} | {t3(r.nouveau)} | {f_(r.nouveau[0] - r.ancien[0], 'ms', True)} | "
          f"`{r.source_ancien}` |")
    w("\nNote : pour les graines 43 et 44, la ligne « contre compte à rebours optimisé » des anciens bootstrap_ic.csv a "
      "été tirée avec une version antérieure de la liste des comparaisons (autre position dans le flux aléatoire) ; "
      "le nouveau chiffre suit la liste actuelle. Le chiffre ancien reproduit avec la liste actuelle est dans "
      "resume_intrafold.csv (colonne ancien_reproduit).\n")

    # 4. intervalles
    w("## 4. Intervalles à 90 % après l'alarme (toutes les fenêtres jusqu'à l'impact)\n")
    w("| Capteur, graine | Prévision | Couverture ancien | nouveau | écart | Largeur ancien (ms) | nouveau | écart | Fenêtres (ancien → nouveau) |")
    w("|---|---|---|---|---|---|---|---|---|")
    I = R[R.bloc == "int"]
    for run in [lab(1, 42), lab(1, 43), lab(1, 44), lab(2, 42), "moy"]:
        for c in PREV_I:
            if run == "moy":
                a = I[I.run.isin(runs_c1) & (I.item == c)]
                cv, lg = a[a.mesure == "couverture"], a[a.mesure == "largeur moyenne"]
                w(f"| caméra 1, moyenne 3 graines | {c} | {f_(cv.ancien.mean(), '%')} | {f_(cv.nouveau.mean(), '%')} | "
                  f"{f_(cv.nouveau.mean() - cv.ancien.mean(), '%', True)} | {f_(lg.ancien.mean(), 'ms')} | "
                  f"{f_(lg.nouveau.mean(), 'ms')} | {f_(lg.nouveau.mean() - lg.ancien.mean(), 'ms', True)} | |")
                continue
            a = I[(I.run == run) & (I.item == c)]
            cv, lg = a[a.mesure == "couverture"].iloc[0], a[a.mesure == "largeur moyenne"].iloc[0]
            w(f"| {run} | {c} | {f_(cv.ancien, '%')} | {f_(cv.nouveau, '%')} | {f_(cv.nouveau - cv.ancien, '%', True)} | "
              f"{f_(lg.ancien, 'ms')} | {f_(lg.nouveau, 'ms')} | {f_(lg.nouveau - lg.ancien, 'ms', True)} | "
              f"{int(cv.n_ancien)} → {int(cv.n_nouveau)} |")
    w(f"\nSource ancien : `results/prevision*/tete_intervalles.csv` (graine 42 : `results/prevision/`, autres : "
      "`results/prevision_seed<N>/`).\n")

    # 5. quand agir
    w("## 5. Action simulée, D = 250 ms\n")
    w("Cellule : ancien → nouveau (écart, points). « Aucune action » = la règle n'agit jamais avant l'impact. "
      "Source ancien : `results/prevision*/tete_quand_agir.csv` pour « à temps » et « bien synchronisée » ; "
      "« trop tôt », « en retard », « aucune » n'existent pas dans ce fichier (†, code d'origine rejoué, voir Contrôles).\n")
    Q = R[R.bloc == "agir"]
    for run in [lab(1, 42), lab(1, 43), lab(1, 44), lab(2, 42), "moy"]:
        g = Q[Q.run.isin(runs_c1)] if run == "moy" else Q[Q.run == run]
        titre = "caméra 1, moyenne 3 graines" if run == "moy" else run
        w(f"\n**{titre}**\n")
        w("| Règle | Chutes (ancien → nouveau) | Bien synchronisée | Trop tôt | En retard | Aucune action | À temps |")
        w("|---|---|---|---|---|---|---|")
        for rg in g.item.unique():
            x = g[g.item == rg]
            cells = []
            for m in ("bien synchronisée", "trop tôt", "en retard", "aucune action", "à temps"):
                y = x[x.mesure == m]
                a_, n_ = y.ancien.astype(float).mean(), y.nouveau.astype(float).mean()
                dag = "†" if y.source_ancien.str.contains("†").any() else ""
                cells.append(f"{f_(a_, '%')}{dag} → {f_(n_, '%')} ({f_(n_ - a_, '%', True)})")
            y = x[x.mesure == "à temps"]
            ch = f"{y.n_ancien.astype(float).mean():.0f} → {y.n_nouveau.astype(float).mean():.0f}"
            w(f"| {rg} | {ch} | " + " | ".join(cells) + " |")
    w("")

    # 6. R²
    w("## 6. R² des sondes (hauteur du bassin, vitesse de descente)\n")
    w("Aucun réglage n'y intervient : sondes apprises sur les autres sujets de test du même fold, sans alarme ni seuil "
      "(`tools/prevision_tau.py:167-172`, `194`). Rien ne change ; non recalculé.\n")

    # 7. réglages
    w("## 7. Données utilisées par réglage (par sujet évalué)\n")
    w("Chaque cellule : [min ; médiane ; max] sur les 17 sujets évalués de la série ; plusieurs quantités séparées par « / ».\n")
    w("| Capteur, graine | Seuil : vidéos / chutes / heures hors chute des voisins | Compte à rebours : chutes détectées / fenêtres | "
      "Intervalles : fenêtres / chutes du pool | Action : chutes de réglage (L ≥ 250 ms) |")
    w("|---|---|---|---|---|")
    mmm = lambda s, d=0: f"[{s.min():.{d}f} ; {s.median():.{d}f} ; {s.max():.{d}f}]".replace(".", ",")  # noqa: E731
    for (cap, gr), g in RG.groupby(["capteur", "graine"], sort=False):
        w(f"| {cap}, graine {gr} | {mmm(g.videos_reglage)} / {mmm(g.chutes_reglage)} / {mmm(g.heures_reglage, 2)} | "
          f"{mmm(g.car_chutes_detectees)} / {mmm(g.car_fenetres)} | {mmm(g.int_fenetres_pool)} / {mmm(g.int_chutes_pool)} | "
          f"{mmm(g.agir_chutes_reglage)} |")
    w("\n**Seuils c_{f,−s} obtenus** (ancien : un seuil par fold, choisi sur les 3 autres folds)\n")
    w("| Capteur, graine | Ancien (4 folds) | Nouveau : étendue | Nouveau : répartition (θ : nombre de sujets) |")
    w("|---|---|---|---|")
    S_ = R[R.bloc == "seuils"].set_index("run")
    for (cap, gr), g in RG.groupby(["capteur", "graine"], sort=False):
        run = lab(1 if cap.startswith("Caméra 1") else 2, gr)
        rep = ", ".join(f"{k:g} : {v}" for k, v in g.seuil.value_counts().sort_index().items())
        anc = ", ".join(f"{x:g}" for x in S_.loc[run].ancien)
        w(f"| {run} | {anc} | {g.seuil.min():g} – {g.seuil.max():g} | {rep} |".replace(".", ","))
    w("")

    # 8. cas dégénérés
    w("## 8. Cas dégénérés\n")
    nb = RG[~RG.budget_tenu]
    w(f"- **Budget de 5 FA/h impossible à tenir sur les voisins** (choose retombe sur le réglage au moins de FA) : "
      f"{len(nb)} sujet(s) sur {len(RG)}" + (" — " + "; ".join(
          f"{r.capteur} g{r.graine} fold {r.decoupage} sujet {r.sujet} (θ = {r.seuil:g}, {r.fa_h_reglage:.1f} FA/h chez les voisins)"
          for r in nb.itertuples()) if len(nb) else "") + ".")
    z = RG[RG.fa_reglage == 0]
    w(f"- Réglages choisis avec **0 fausse alerte chez les voisins** : {len(z)} sujet(s) sur {len(RG)}.")
    c0 = RG[RG.car_chutes_detectees == 0]
    c1 = RG[RG.car_repli_l_opt_sur_mediane]
    w(f"- Compte à rebours : voisins sans aucune chute détectée : {len(c0)} ; l_opt remplacé par la médiane faute de "
      f"fenêtre : {len(c1)}.")
    tot = E[~E.pool_vide]
    rp = tot[tot.repli]
    w(f"- **Intervalles, repli sur toutes les classes (classe < 30 fenêtres)** : {len(rp)} déclenchement(s) sur "
      f"{len(tot)} (sujet × prévision × classe), touchant {int(rp.fenetres_test.sum())} fenêtres × prévisions évaluées sur "
      f"{int(tot.fenetres_test.sum())} (toutes séries). Par prévision : " + "; ".join(
          f"{p} {int(g.repli.sum())}/{len(g)}" for p, g in tot.groupby("prevision", sort=False)) + ".")
    w("  Par série : " + "; ".join(f"{c} g{gr} {int(g.repli.sum())}/{len(g)}" for (c, gr), g in tot.groupby(
        ["capteur", "graine"], sort=False)) + ".")
    w(f"  Quantiles 5/95 % calculés sur peu de fenêtres : taille du pool (toutes classes) min {int(RG.int_fenetres_pool.min())}, "
      f"médiane {RG.int_fenetres_pool.median():.0f} ; classes utilisées sans repli : min {int(tot[~tot.repli].n_classe.min()) if (~tot.repli).any() else 0} fenêtres. "
      f"Avec 30 fenêtres, le quantile 5 % repose sur 1 à 2 fenêtres de chaque côté.")
    pv = E[E.pool_vide]
    w(f"- Pool d'intervalles vide (aucune fenêtre chez les voisins) : {len(pv)}.")
    hg = [c for c in RG.columns if c.startswith("marge_hors_grille")]
    nhg = int(RG[hg].to_numpy().sum())
    w(f"- Action simulée : marge sans aucune valeur de la grille atteignant 90 % chez les voisins : {nhg} "
      f"(sujet × prévision) ; délai sans réglage possible : {int(RG.agir_delai_sans_reglage.sum())} ; "
      f"chutes de réglage min {int(RG.agir_chutes_reglage.min())}.")
    for k, lib in (("ctl_chutes_sujet", "comparaison MAE après l'alarme (chute alarmée ≥ 200 ms avant l'impact)"),
                   ("int_fenetres_sujet", "intervalles (chute détectée)"),
                   ("agir_chutes_sujet", "action simulée (alarme ≥ 250 ms avant l'impact)")):
        s0 = RG[RG[k] == 0]
        w(f"- Sujets **sans aucune chute retenue** pour {lib} : {len(s0)}" + (" — " + ", ".join(
            f"{r.capteur} g{r.graine} sujet {r.sujet}" for r in s0.itertuples()) if len(s0) else "") + ".")
    w("")

    # 9. contrôles
    w("## 9. Contrôles\n")
    w(f"{int(V.identique.sum())} contrôles identiques sur {len(V)} (détail : `results/intrafold/validation_intrafold.csv`). "
      "Ils vérifient : sonde LOSO recalculée = colonne existante ; code d'origine rejoué sur les fichiers actuels = "
      "anciens fichiers (MAE, intervalles, action, bootstrap, alarme à l'arrondi des logs) ; fonctions réécrites ici "
      "en mode ancien = code d'origine.\n")
    w("Les deux seuls contrôles non identiques (graines 43 et 44, bootstrap « contre compte à rebours optimisé ») "
      "viennent de la position dans le flux aléatoire : rejoués au rang 7 (liste des comparaisons de l'époque), ils "
      "redonnent exactement les fichiers (contrôles « rejoué au rang 7 » ci-dessus, identiques). Les données et la "
      "procédure sont les mêmes.\n")
    bad = V[~V.identique]
    if len(bad):
        w("Contrôles NON identiques :\n")
        w("| Série | Contrôle | Fichier | Reproduit |")
        w("|---|---|---|---|")
        for r in bad.itertuples():
            w(f"| {r.run} | {r.quoi} | {r.fichier} | {r.reproduit} |")
        w("")

    # 10. temps
    w("## 10. Temps de calcul réel\n")
    w(f"Total {duree:.0f} s de temps réel ({cpu:.0f} s de temps CPU, numpy multi-cœur), CPU seulement, "
      "GPU non utilisée (CUDA_VISIBLE_DEVICES vide, torch non importé). Par série : " + "; ".join(
          f"{k} {v:.0f} s" for k, v in temps.items()) + ".\n")
    w("## Fichiers\n")
    for f in ("reglages_intrafold.csv : un réglage par sujet évalué (seuil, données utilisées, l_med, l_opt, délai, marges)",
              "intervalles_classes_intrafold.csv : taille des classes et replis, par sujet, prévision et classe",
              "alphas_leave_two_out_intrafold.csv : α des sondes leave-two-out",
              "fenetres_controle_<cam>_<graine>_intrafold.csv : fenêtres 200–600 ms après l'alarme et prédictions",
              "fenetres_intervalles_<cam>_<graine>_intrafold.csv : fenêtres après l'alarme et bornes des intervalles",
              "quand_agir_chutes_<cam>_<graine>_intrafold.csv : temps restant au moment d'agir, par chute et par règle",
              "resume_intrafold.csv : tous les chiffres (ancien, ancien reproduit, nouveau)",
              "validation_intrafold.csv : contrôles", "execution_intrafold.log : sortie du script"):
        w(f"- `results/intrafold/{f.split(' : ')[0]}` : {f.split(' : ')[1]}")
    (OUT / "RESUME_intrafold.md").write_text("\n".join(L) + "\n")


if __name__ == "__main__":
    main()
