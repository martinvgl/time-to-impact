#!/usr/bin/env python3
"""
results/intrafold/chiffres_papier_intrafold.py — tous les chiffres du papier ICAROB qui dépendent d'un réglage,
ancien protocole (réglages sur les autres folds) → protocole intra-fold (réglages sur les autres sujets de test du
même fold, avec M_f seul). 06/12/2026. CPU seulement, aucun entraînement ni inférence, torch non importé.
Aucun fichier existant n'est modifié : sorties dans results/intrafold/ (suffixe _intrafold).

Reprend les fonctions de apres_alarme_intrafold.py (même dossier) et ajoute :
  - les sondes « cinématique apprise » et « état caché + cinématique » (tau_caméra_<n>.csv) en leave-two-out,
    nécessaires à l'action simulée du tableau 3 (pipeline prevision_garantie) ;
  - l'alarme de tous les capteurs et backbones (fichiers par vidéo), les bootstraps côté − face / ceinture
    (procédure de bootstrap_ic.py) et Mamba − LSTM / Transformer (procédure de compare_backbones.py) ;
  - les intervalles par fold, le tableau 3, la figure 3.
Chaque ancien chiffre est d'abord reproduit avec le code d'origine et comparé au fichier cité (validation).

Usage (depuis fall-lead-time, venv activé) :
    python3 results/intrafold/chiffres_papier_intrafold.py 2>&1 | tee results/intrafold/execution_chiffres_intrafold.log
"""

import os
os.environ["CUDA_VISIBLE_DEVICES"] = ""
os.environ.setdefault("MPLBACKEND", "Agg")

import importlib.util
import re
import shutil
import sys
import tempfile
import time
from pathlib import Path

import numpy as np
import pandas as pd

T0, C0 = time.time(), time.process_time()
HERE = Path(__file__).resolve().parent
_spec = importlib.util.spec_from_file_location("apres_alarme_intrafold", HERE / "apres_alarme_intrafold.py")
AI = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(AI)                     # chemins, modules d'origine (pt, ca, ga, bo, choose, summarize)
ROOT, CK, SUF, BUDGET, D_MS, TOL = AI.ROOT, AI.CK, AI.SUF, AI.BUDGET, AI.D_MS, AI.TOL
pt, ca, ga, bo, choose, summarize = AI.pt, AI.ca, AI.ga, AI.bo, AI.choose, AI.summarize
import prevision_tau as tau  # noqa: E402
_spec2 = importlib.util.spec_from_file_location("figure_exemples", ROOT / "tools" / "figure_exemples.py")
FE = importlib.util.module_from_spec(_spec2)
_spec2.loader.exec_module(FE)
assert "torch" not in sys.modules

OUT = HERE
SONDE = "état caché"
PRED_S = ("état caché", "cinématique apprise", "état caché + cinématique")     # sondes apprises dans le fold
TETE_E, TETE_EC = "tête : état caché", "tête : état + cinématique"
INT_COLS = (SONDE, TETE_E, TETE_EC)
REGLES = ("à l'alarme", "alarme + délai", "prévision : état caché", "prévision : cinématique apprise",
          "prévision : état caché + cinématique")
NOMS_REGLES = {"à l'alarme": "à l'alarme", "alarme + délai": "alarme + délai fixe", "prévision : état caché": "sonde",
               "prévision : cinématique apprise": "cinématique apprise",
               "prévision : état caché + cinématique": "sonde + cinématique"}
CATS = (("a_point", "bien synchronisée"), ("trop_tot", "trop tôt"), ("en_retard", "en retard"),
        ("jamais", "aucune action"), ("a_temps", "à temps"))
SEEDS_C1 = (42, 43, 44)
RUNS = [(1, 42), (1, 43), (1, 44), (2, 42)]
CAPTEURS = {"côté": "2d-cam1-window_mamba_falling-bce", "face": "2d-cam2-window_mamba_falling-bce",
            "ceinture": "imu-Belt-calib_mamba_falling-bce"}
BB_DEFAUT = ("mamba", "lstm", "transformer")
BB_REGLE = ("mamba", "lstm-lr0.001-do0.1", "transformer-lr0.0003-do0.1")
VAL = []


def rel(p):
    return str(Path(p).resolve().relative_to(ROOT))


def val(quoi, fichier, reproduit, tol):
    ok = (np.isfinite(fichier) and np.isfinite(reproduit) and abs(fichier - reproduit) <= tol)
    VAL.append(dict(quoi=quoi, fichier=fichier, reproduit=reproduit, tolerance=tol, identique=bool(ok)))


def manque(f):
    raise SystemExit(f"[!] cache ou fichier manquant : {f} — arrêt")


def ligne_csv(path, masque):
    """Numéro de ligne (1 = en-tête) de la première ligne du CSV qui vérifie le masque."""
    X = pd.read_csv(path)
    i = np.where(masque(X).to_numpy())[0]
    if not len(i):
        raise SystemExit(f"[!] ligne introuvable dans {path}")
    return X.iloc[i[0]], f"{rel(path)}:{i[0] + 2}"


def ligne_log(path, motif, apres=0):
    L = (ROOT / path).read_text().splitlines()
    for n, x in enumerate(L, 1):
        if n > apres and re.search(motif, x):
            return x, f"{path}:{n}"
    raise SystemExit(f"[!] motif {motif!r} introuvable dans {path}")


def ligne_de(fichier, motif):
    for n, x in enumerate(Path(fichier).read_text().splitlines(), 1):
        if motif in x:
            return n
    return -1


# ── 1. Alarme : sélections ancienne et intra-fold ─────────────────────────────────────────────

def par_video(modele, seed):
    TE = {}
    for tag in pt.TAGS:
        f = CK / f"upfall_T15_{modele}_{tag}_seed{seed}_T15_best{SUF}_par_video.csv"
        if not f.exists():
            return None, f
        TE[tag[4:]] = pd.read_csv(f)
    return TE, None


def au(T, c):
    return T[np.isclose(T.th_on, c.th_on) & np.isclose(T.h, c.h) & (T.k == c.k)]


def sel_ancien(TE):
    parts, th = [], []
    for t, T in sorted(TE.items()):
        c, _ = choose(pd.concat([X for u, X in TE.items() if u != t], ignore_index=True), BUDGET)
        parts.append(au(T, c).assign(decoupage=t))
        th.append(float(c.th_on))
    return pd.concat(parts, ignore_index=True), th


def sel_intra(TE):
    parts, info = [], []
    for t, T in sorted(TE.items()):
        for s in sorted(T.subject.unique()):
            c, ok = choose(T[T.subject != s], BUDGET)                 # c_{f,-s} : vidéos des autres sujets de test de f
            parts.append(au(T, c)[lambda X: X.subject == s].assign(decoupage=t))
            info.append(dict(decoupage=t, sujet=int(s), seuil=float(c.th_on), budget_tenu=bool(ok)))
    return pd.concat(parts, ignore_index=True), pd.DataFrame(info)


def stats_alarme(S):
    r = summarize(S)
    return dict(prot=100 * r["prot_200"], fa=r["fa_per_h"], avance=r["avance_p50"], chutes=r["n_chutes"])


def protegees(S):
    X = S[ca.est_chute(S)].drop_duplicates("vid")
    return pd.DataFrame(dict(subject=X.subject.to_numpy(), prot=(X.lead_ms.fillna(-1) >= 200 - TOL).astype(int).to_numpy()),
                        index=X.vid.to_numpy())


def boot_sujets(A, B, n_avant, k=17):
    rng = np.random.default_rng(0)
    for _ in range(n_avant):
        rng.integers(0, k, (bo.B, k))
    return bo.ecart_sujets(A, B, rng), bo.mcnemar(A, B)


def compare_bb(BUD, BB, SEEDS):
    """tools/compare_backbones.py, partie 2 (budget) et 3 (par sujet), à l'identique, sur des sélections données."""
    SUBJ = sorted(BUD[BB[0], SEEDS[0]].subject.unique())

    def subj_tables(R):
        f = R[R.fall]
        prot = f.assign(p=(f.lead_ms.fillna(-1) >= 200)).groupby("subject").p.agg(["sum", "count"])
        fa = R.groupby("subject")[["n_fa", "obs_s"]].sum()
        return prot, fa
    TB = {k: subj_tables(v) for k, v in BUD.items()}

    def stat(w, b):
        return np.mean([(TB[b, s][0]["sum"].reindex(SUBJ).values @ w) / (TB[b, s][0]["count"].reindex(SUBJ).values @ w)
                        for s in SEEDS])

    def fa(w, b):
        return np.mean([(TB[b, s][1].n_fa.reindex(SUBJ).values @ w) / (TB[b, s][1].obs_s.reindex(SUBJ).values @ w) * 3600
                        for s in SEEDS])
    rng = np.random.default_rng(0)
    W = np.stack([np.bincount(rng.integers(0, len(SUBJ), len(SUBJ)), minlength=len(SUBJ)) for _ in range(5000)]).astype(float)
    one = np.ones(len(SUBJ))
    out = {}
    for x in BB[1:]:
        ds = np.array([100 * (stat(w, BB[0]) - stat(w, x)) for w in W])
        lo, hi = np.percentile(ds, [2.5, 97.5])
        v = [np.mean([TB[b, s][0].loc[sj, "sum"] / TB[b, s][0].loc[sj, "count"] for s in SEEDS]) for b in (BB[0], x)
             for sj in SUBJ]
        v = np.array(v).reshape(2, -1)
        d = v[0] - v[1]
        out[x] = dict(ref=100 * stat(one, BB[0]), autre=100 * stat(one, x), ecart=100 * (stat(one, BB[0]) - stat(one, x)),
                      bas=lo, haut=hi, fa_ref=fa(one, BB[0]), fa_autre=fa(one, x),
                      mieux=int(np.sum(d > 1e-9)), egal=int(np.sum(np.abs(d) <= 1e-9)), moins=int(np.sum(d < -1e-9)))
    return out


# ── 2. Sondes leave-two-out sur état caché, cinématique, état + cinématique ───────────────────

def charge_prev(cam, seed):
    TE, Dz, Pq, Pt = AI.charge(cam, seed)
    f = AI.prev_dir(seed) / f"tau_caméra_{cam}.csv"
    if not f.exists():
        manque(f)
    Pk = pd.read_csv(f)
    if AI.cle(Pk) != AI.cle(Pt):
        raise SystemExit(f"[!] fenêtres de {f.name} et de tete_caméra_{cam}.csv différentes — arrêt")
    U = Pk.copy()
    for c in (TETE_E, TETE_EC):
        U[c] = Pt[c].to_numpy()
    return TE, Dz, Pq, U


def l2o(U, Dz):
    """Pour chaque fold : sondes LOSO (contrôle contre le fichier) et leave-two-out (voisin s' appris sans A ni s')."""
    parts, ctrl = [], {c: 0.0 for c in PRED_S}
    for t in sorted(Dz):
        g = U[U.decoupage == "test" + t].copy()
        D = Dz[t]
        m = D["end"] >= D["onset"]
        y = (D["peak"][m] - D["end"][m]) * pt.MS
        S = D["subject"][m]
        if not np.allclose(y, g.restant_ms.to_numpy()) or not np.array_equal(S, g.subject.to_numpy()):
            raise SystemExit(f"[!] ordre des fenêtres différent entre le cache d'états et tau_*.csv ({t}) — arrêt")
        K = g[tau.NOMS_K].to_numpy(float)
        X = {"état caché": D["H"][m], "cinématique apprise": K, "état caché + cinématique": np.hstack([D["H"][m], K])}
        subs = np.unique(S)
        for col in PRED_S:
            loso = np.full(len(y), np.nan)
            for A in subs:
                te = S == A
                loso[te], _ = AI.ridge_sonde(X[col], y, S, ~te, te)
                p = np.full(len(y), np.nan)
                for s2 in subs:
                    if s2 != A:
                        te2, tr2 = S == s2, (S != A) & (S != s2)       # sans A ni s' ; α par LOSO sur S[tr2]
                        p[te2], _ = AI.ridge_sonde(X[col], y, S, tr2, te2)
                g[f"l2o[{col}]_sans_{int(A)}"] = p
            ctrl[col] = max(ctrl[col], float(np.max(np.abs(loso - g[col].to_numpy()))))
        parts.append(g)
    return pd.concat(parts, ignore_index=True), ctrl


# ── 3. Protocole intra-fold complet pour une série (caméra, graine) ────────────────────────────

def intra(TE, Pq, U):
    Wctl, QA_all, agir, regl = [], [], [], []
    for t in sorted(TE):
        T = TE[t]
        Uf = U[U.decoupage == "test" + t]
        for A in sorted(T.subject.unique()):
            A = int(A)
            c, ok = choose(T[T.subject != A], BUDGET)                                   # seuil c_{f,-A}
            ch = ca.au_reglage(T, c).drop_duplicates("vid").set_index("vid")
            L, subj = ch.lead_ms, ch.subject
            L_A, L_nb = L[subj == A], L[subj != A]
            l_med, l_opt = ca.references(L_nb, Pq[Pq.vid.isin(L_nb.index)])             # compte à rebours sans A
            W = ca.fenetres_apres_alarme(Pq[Pq.vid.isin(L_A.index)], L_A)
            Wctl.append(W.assign(**{"alarme, médiane": np.maximum(W.restant_ms + l_med - W.avance_ms, 0.0),
                                    "alarme, optimisée": np.maximum(W.restant_ms + l_opt - W.avance_ms, 0.0)},
                                 decoupage_alarme=t))
            Ld = L.dropna()                                                              # alarmes au seuil c_{f,-A}
            Q = Uf[Uf.vid.isin(Ld.index)].copy()
            Q["avance_ms"] = Q.vid.map(Ld)
            Q = Q[(Q.avance_ms > 0) & (Q.restant_ms <= Q.avance_ms + TOL)].assign(decoupage_alarme=t)
            QA, QN = Q[Q.subject == A].copy(), Q[Q.subject != A].copy()
            for col in PRED_S:                                                           # voisins : sondes sans A
                QN[col] = QN[f"l2o[{col}]_sans_{A}"]
                if QN[col].isna().any():
                    raise SystemExit(f"[!] sonde leave-two-out manquante ({col}, {t}, sans {A})")
            for col in INT_COLS:
                lo, hi, ev = AI.intervalles_pool(QA[col], QN[col], QN.restant_ms)
                QA[f"bas[{col}]"], QA[f"haut[{col}]"] = lo, hi
            QA_all.append(QA)
            rows, info = AI.agir_pool(AI.chutes_de(QA, PRED_S, "decoupage_alarme"),
                                      AI.chutes_de(QN, PRED_S, "decoupage_alarme"), D_MS, PRED_S)
            agir += rows
            regl.append(dict(decoupage=t, sujet=A, seuil=float(c.th_on), budget_tenu=bool(ok),
                             chutes_reglage_agir=info["chutes_reglage"],
                             **{k: v for k, v in info.items() if k.startswith("marge")}))
    W = pd.concat(Wctl, ignore_index=True)
    W = W.assign(_k=AI.cle(W)).join(U.assign(_k=AI.cle(U)).set_index("_k")[[TETE_EC]], on="_k").drop(columns="_k")
    Q = pd.concat(QA_all, ignore_index=True)
    A_ = pd.DataFrame(agir)
    return dict(W=W, Q=Q, A=A_, RA=ga.resume_agir(A_, D_MS, "x").set_index("regle"), regl=pd.DataFrame(regl))


def couv(Q, col, masque=None):
    m = np.ones(len(Q), bool) if masque is None else masque
    r = Q.restant_ms.to_numpy()[m]
    lo, hi = Q[f"bas[{col}]"].to_numpy()[m], Q[f"haut[{col}]"].to_numpy()[m]
    return 100 * float(np.mean((r >= lo - TOL) & (r <= hi + TOL))), float(np.mean(hi - lo))


def ancien_garantie(TE, U):
    """prevision_garantie (Tableau 3, intervalles de la sonde) et tete_prevision (intervalles de la tête), code d'origine."""
    ga.PREV = PRED_S + ("alarme, optimisée",)
    ga.PREV_AGIR = PRED_S
    Wa = ga.fenetres_apres(U, TE, BUDGET)
    RI = ga.resume_intervalles(Wa, "x").set_index("prevision")
    RA = ga.resume_agir(ga.quand_agir(ga.chutes(Wa), D_MS), D_MS, "x").set_index("regle")
    ga.PREV = (SONDE, TETE_E, TETE_EC, "alarme, optimisée")
    RIt = ga.resume_intervalles(ga.fenetres_apres(U, TE, BUDGET), "x").set_index("prevision")
    Wa = Wa.copy()
    Wa["lo"], Wa["hi"] = ga.intervalles(Wa, SONDE)
    return dict(Wa=Wa, RI=RI, RIt=RIt, RA=RA)


# ── 4. Programme ───────────────────────────────────────────────────────────────────────────────

def main():
    REC = []          # (bloc, ligne, colonne ancien, nouveau, source)

    def rec(bloc, item, serie, ancien, nouveau, source, unite, note=""):
        REC.append(dict(bloc=bloc, item=item, serie=serie, ancien=ancien, nouveau=nouveau, source=source, unite=unite,
                        note=note))

    # ── Alarme : tous capteurs et backbones ──
    print("=== alarme")
    SEL_O, SEL_N, TH = {}, {}, {}
    manquants = []
    for nomc, modele in CAPTEURS.items():
        for s in (SEEDS_C1 if nomc == "côté" else (42,)):
            TE, f = par_video(modele, s)
            if TE is None:
                manquants.append(rel(f))
                continue
            SEL_O[nomc, s], th_o = sel_ancien(TE)
            SEL_N[nomc, s], TH[nomc, s] = sel_intra(TE)
    for b in sorted(set(BB_DEFAUT[1:] + BB_REGLE[1:])):
        for s in SEEDS_C1:
            TE, f = par_video(f"2d-cam1-window_{b}_falling-bce", s)
            if TE is None:
                manquants.append(rel(f))
                continue
            SEL_O[b, s], _ = sel_ancien(TE)
            SEL_N[b, s], TH[b, s] = sel_intra(TE)
    for s in SEEDS_C1:
        SEL_O["mamba", s], SEL_N["mamba", s] = SEL_O["côté", s], SEL_N["côté", s]

    logs = {("côté", 42): ("logs/cv_eval_restcon_falling_corrige.txt", r"budget 5 FA/h.*2d-cam1|2d-cam1-window_mamba_falling-bce : budget"),
            ("face", 42): ("logs/cv_eval_restcon_falling_corrige.txt", r"2d-cam2-window_mamba_falling-bce : budget"),
            ("ceinture", 42): ("logs/cv_eval_restcon_falling_corrige.txt", r"imu-Belt-calib_mamba_falling-bce : budget"),
            ("côté", 43): ("logs/chaine_seed43.txt", r"2d-cam1-window_mamba_falling-bce : budget"),
            ("côté", 44): ("logs/chaine_seed44.txt", r"2d-cam1-window_mamba_falling-bce : budget")}
    for (nomc, s), (f, motif) in logs.items():
        _, src0 = ligne_log(f, motif)
        txt, src = ligne_log(f, r"Regroupé", apres=int(src0.split(":")[1]))
        m = re.search(r": ([\d.]+) FA/h.*?protégées à 200 ms (\d+) %.*?avance médiane (\d+) ms", txt)
        o, n = stats_alarme(SEL_O[nomc, s]), stats_alarme(SEL_N[nomc, s])
        for k, u, lg in (("prot", "%", float(m.group(2))), ("fa", "FA/h", float(m.group(1))), ("avance", "ms", float(m.group(3)))):
            val(f"alarme {nomc} g{s} {k} (log arrondi)", lg, o[k], 0.5 if k != "fa" else 0.05)
            rec("alarme", {"prot": "alarmes à temps (≥ 200 ms)", "fa": "FA/h observées (cible 5)",
                           "avance": "avance médiane"}[k], f"{nomc}, graine {s}", o[k], n[k], f"{src} (log : {lg:g})", u)
        rec("alarme", "chutes évaluées", f"{nomc}, graine {s}", o["chutes"], n["chutes"], src, "n")
    # backbones
    _, src2 = ligne_log("logs/compare_backbones.txt", r"^   mamba ")
    for b, motif, lf in (("lstm", r"^   lstm ", "logs/compare_backbones.txt"),
                         ("transformer", r"^   transformer ", "logs/compare_backbones.txt"),
                         ("lstm-lr0.001-do0.1", r"^   lstm-lr0.001-do0.1 ", "logs/run_tuned_seeds.txt"),
                         ("transformer-lr0.0003-do0.1", r"^   transformer-lr0.0003-do0.1 ", "logs/run_tuned_seeds.txt")):
        txt, src = ligne_log(lf, motif)
        vals = re.findall(r"(\d+)% \(([\d.]+) FA/h\)", txt)
        seeds = SEEDS_C1 if lf.endswith("compare_backbones.txt") else (43, 44)
        for s, (p, fa) in zip(seeds, vals):
            if (b, s) not in SEL_O:
                continue
            o, n = stats_alarme(SEL_O[b, s]), stats_alarme(SEL_N[b, s])
            val(f"alarme {b} g{s} prot (log arrondi)", float(p), o["prot"], 0.5)
            val(f"alarme {b} g{s} FA/h (log arrondi)", float(fa), o["fa"], 0.05)
            rec("backbone", "alarmes à temps (≥ 200 ms)", f"{b}, graine {s}", o["prot"], n["prot"], f"{src} (log : {p} %)", "%")
            rec("backbone", "FA/h observées (cible 5)", f"{b}, graine {s}", o["fa"], n["fa"], f"{src} (log : {fa})", "FA/h")
    # bootstraps Mamba − LSTM / Transformer (compare_backbones.py)
    for BB, seeds, lf, l1 in ((BB_DEFAUT, SEEDS_C1, "logs/compare_backbones.txt", r"Mamba − "),
                              (BB_REGLE, (43, 44), "logs/run_tuned_seeds.txt", r"mamba − ")):
        if any((b, s) not in SEL_O for b in BB for s in seeds):
            continue
        Ro = compare_bb({(b, s): SEL_O[b, s] for b in BB for s in seeds}, BB, seeds)
        Rn = compare_bb({(b, s): SEL_N[b, s] for b in BB for s in seeds}, BB, seeds)
        for x in BB[1:]:
            txt, src = ligne_log(lf, l1 + re.escape(x))
            m = re.search(r"= ([+-][\d.]+) \[([+-][\d.]+) ; ([+-][\d.]+)\]", txt)
            val(f"bootstrap mamba − {x} (borne basse, log arrondi)", float(m.group(2)), Ro[x]["bas"], 0.05)
            txtm, srcm = ligne_log(lf, r"mieux que " + ("LSTM" if "lstm" in x else "Transformer"))
            gs = "graines " + ",".join(map(str, seeds))
            rec("bb_boot", f"Mamba − {x}, alarmes à temps (points) [IC 95 %]", gs,
                (Ro[x]["ecart"], Ro[x]["bas"], Ro[x]["haut"]), (Rn[x]["ecart"], Rn[x]["bas"], Rn[x]["haut"]), src, "pts")
            rec("bb_boot", f"Mamba mieux que {x} (sujets ; égal ; moins bien)", gs,
                (Ro[x]["mieux"], Ro[x]["egal"], Ro[x]["moins"]), (Rn[x]["mieux"], Rn[x]["egal"], Rn[x]["moins"]), srcm, "n")
    # côté − face, côté − ceinture (bootstrap_ic.py : ecart_sujets, flux aléatoire après les 26 comparaisons de MAE)
    P1o, P1n = protegees(SEL_O["côté", 42]), protegees(SEL_N["côté", 42])
    for pos, (autre, lab_f) in enumerate((("face", "Caméra 2 (face)"), ("ceinture", "IMU ceinture calibrée"))):
        Pbo, Pbn = protegees(SEL_O[autre, 42]), protegees(SEL_N[autre, 42])
        (eo, mo), (en, mn) = boot_sujets(P1o, Pbo, 2 * AI.N_COMP_CAM + pos), boot_sujets(P1n, Pbn, 2 * AI.N_COMP_CAM + pos)
        old, src = ligne_csv(ROOT / "results/prevision/mcnemar_alarme.csv", lambda X: X.contre == lab_f)
        val(f"côté − {autre} : borne basse", float(old.sujets_ecart_bas), eo["ecart_bas"], 1e-9)
        val(f"côté − {autre} : McNemar p", float(old.p), mo["p"], 1e-12)
        rec("capteurs", f"côté − {autre}, alarmes à temps (points) [IC 95 %]", "graine 42",
            (100 * eo["ecart"], 100 * eo["ecart_bas"], 100 * eo["ecart_haut"]),
            (100 * en["ecart"], 100 * en["ecart_bas"], 100 * en["ecart_haut"]), src, "pts")
        rec("capteurs", f"côté mieux que {autre} (sujets ; égal ; moins bien)", "graine 42",
            (eo["sujets_mieux"], eo["sujets_egal"], eo["sujets_moins"]),
            (en["sujets_mieux"], en["sujets_egal"], en["sujets_moins"]), src, "n")
        rec("capteurs", f"côté contre {autre} : McNemar exact p", "graine 42", mo["p"], mn["p"], src, "p")

    # ── Prévision : caméra 1 (42, 43, 44) et caméra 2 (42) ──
    W3n, W3o, figure = [], [], None
    for cam, seed in RUNS:
        t0 = time.time()
        serie = f"{'côté' if cam == 1 else 'face'}, graine {seed}"
        print(f"=== {serie}")
        TE, Dz, Pq, U = charge_prev(cam, seed)
        U, ctrl = l2o(U, Dz)
        for c, e in ctrl.items():
            val(f"{serie} : sonde LOSO recalculée = {c} du fichier (écart max, ms)", 0.0, e, 1e-6)
        N = intra(TE, Pq, U)
        O = ancien_garantie(TE, U)
        d = AI.prev_dir(seed)
        # validation : code d'origine rejoué = anciens fichiers
        GI, GA = pd.read_csv(d / "garantie_intervalles.csv"), pd.read_csv(d / "garantie_quand_agir.csv")
        GI, GA = GI[GI.capteur == AI.nom(cam)].set_index("prevision"), GA[(GA.capteur == AI.nom(cam)) & (GA.D_ms == D_MS)].set_index("regle")
        for c in PRED_S:
            val(f"{serie} : couverture {c} (garantie_intervalles)", float(GI.loc[c].couverture), float(O["RI"].loc[c].couverture), 1e-9)
        for r in REGLES:
            for m, _ in CATS:
                val(f"{serie} : {r} {m} (garantie_quand_agir)", float(GA.loc[r, m]), float(O["RA"].loc[r, m]), 1e-9)
        # Table 1 (après l'alarme, 200–600 ms)
        Wn = N["W"]
        for item, col, fichier, filtre, colf in (
                ("constante médiane", "constante médiane", "controle_alarme.csv", lambda X: (X.capteur == AI.nom(cam)) & (X.decoupage == "total"), "constante médiane"),
                ("compte à rebours médian", "alarme, médiane", "controle_alarme.csv", lambda X: (X.capteur == AI.nom(cam)) & (X.decoupage == "total"), "alarme, médiane"),
                ("compte à rebours optimisé", "alarme, optimisée", "controle_alarme.csv", lambda X: (X.capteur == AI.nom(cam)) & (X.decoupage == "total"), "alarme, optimisée"),
                ("sonde", "état caché", "controle_alarme.csv", lambda X: (X.capteur == AI.nom(cam)) & (X.decoupage == "total"), "état caché"),
                ("tête état + cinématique", TETE_EC, "resume_tete.csv", lambda X: (X.capteur == AI.nom(cam)) & X.tranche.str.startswith("après"), TETE_EC)):
            old, src = ligne_csv(d / fichier, filtre)
            rec("table1", item, serie, float(old[colf]), ca.mae(Wn, col), src, "ms")
        old, src = ligne_csv(d / "controle_alarme.csv", lambda X: (X.capteur == AI.nom(cam)) & (X.decoupage == "total"))
        rec("table1", "fenêtres (chutes)", serie, (int(old.fenetres), int(old.chutes)), (len(Wn), Wn.vid.nunique()), src, "n")
        # par fold : la sonde bat-elle le compte à rebours optimisé ?
        for t in sorted(TE):
            old, src = ligne_csv(d / "controle_alarme.csv", lambda X: (X.capteur == AI.nom(cam)) & (X.decoupage == t))
            g = Wn[Wn.decoupage_alarme == t]
            rec("folds", t, serie, (float(old["état caché"]), float(old["alarme, optimisée"])),
                (ca.mae(g, "état caché"), ca.mae(g, "alarme, optimisée")), src, "ms")
        # Table 2 (bootstrap après l'alarme, procédure bootstrap_ic.py)
        B = pd.read_csv(d / "bootstrap_ic.csv")
        Wold = pd.read_csv(d / "controle_alarme_fenetres.csv")
        Wold = Wold[Wold.capteur == AI.nom(cam)]
        base = 0 if cam == 1 else AI.N_COMP_CAM
        for contre, pos in AI.POS_BOOT.items():
            rn = AI.boot(Wn, "état caché", contre, base + pos)
            m_ = (B.capteur == AI.nom(cam)) & (B.tranche == "après l'alarme") & (B.contre == contre)
            if m_.any():
                old, src = ligne_csv(d / "bootstrap_ic.csv", lambda X: (X.capteur == AI.nom(cam)) & (X.tranche == "après l'alarme") & (X.contre == contre))
                o = (float(old.ecart), float(old.ecart_bas), float(old.ecart_haut))
                note = "flux aléatoire de l'ancienne liste (rang 7)" if seed in (43, 44) else ""
            else:
                ro = AI.boot(Wold, "état caché", contre, base + pos)
                o, src, note = (ro["ecart"], ro["ecart_bas"], ro["ecart_haut"]), f"absent de {rel(d / 'bootstrap_ic.csv')} → recalculé depuis {rel(d / 'controle_alarme_fenetres.csv')}", "†"
            rec("table2", f"sonde contre {'constante médiane' if contre == 'constante médiane' else 'compte à rebours optimisé'}",
                serie, o, (rn["ecart"], rn["ecart_bas"], rn["ecart_haut"]), src, "ms", note)
        if cam == 1:
            W3n.append(Wn.assign(graine=seed))
            W3o.append(Wold.assign(graine=seed))
        # intervalles : sonde (garantie_intervalles) et têtes (tete_intervalles)
        TI = pd.read_csv(d / "tete_intervalles.csv")
        Qn = N["Q"]
        folds = sorted(TE)
        for col, fich, cle_f in ((SONDE, "garantie_intervalles.csv", SONDE), (TETE_E, "tete_intervalles.csv", TETE_E),
                                 (TETE_EC, "tete_intervalles.csv", TETE_EC)):
            old, src = ligne_csv(d / fich, lambda X: (X.capteur == AI.nom(cam)) & (X.prevision == cle_f))
            cn, ln = couv(Qn, col)
            pf_o = [100 * float(old[f"couverture_{t}"]) for t in folds]
            pf_n = [couv(Qn, col, (Qn.decoupage_alarme == t).to_numpy())[0] for t in folds]
            nom_p = {SONDE: "sonde", TETE_E: "tête état caché", TETE_EC: "tête état + cinématique"}[col]
            rec("int", f"{nom_p} : couverture", serie, 100 * float(old.couverture), cn, src, "%")
            rec("int", f"{nom_p} : couverture min–max par fold", serie, (min(pf_o), max(pf_o)), (min(pf_n), max(pf_n)), src, "%")
            rec("int", f"{nom_p} : largeur moyenne", serie, float(old.largeur_ms), ln, src, "ms")
            rec("int_brut", nom_p, serie, None, (Qn.restant_ms.to_numpy(), Qn[f"bas[{col}]"].to_numpy(),
                                                 Qn[f"haut[{col}]"].to_numpy()), "", "")
        _, src = ligne_log("logs/prevision_garantie.txt" if seed == 42 else f"logs/chaine_seed{seed}.txt",
                           re.escape(f"--- {AI.nom(cam)} |") + r".*chutes alarmées")
        txt = _
        val(f"{serie} : chutes alarmées (log)", float(re.search(r"\| (\d+) chutes alarmées", txt).group(1)),
            float(O["Wa"].vid.nunique()), 0)
        rec("apres", "chutes avec des fenêtres après l'alarme", serie, O["Wa"].vid.nunique(), Qn.vid.nunique(), src, "n")
        rec("apres", "fenêtres après l'alarme", serie, len(O["Wa"]), len(Qn), src, "n")
        # Table 3
        for r in REGLES:
            row, src = ligne_csv(d / "garantie_quand_agir.csv",
                                 lambda X: (X.capteur == AI.nom(cam)) & (X.D_ms == D_MS) & (X.regle == r))
            for m, lib in CATS:
                rec("table3", f"{NOMS_REGLES[r]} — {lib}", serie, 100 * float(row[m]), 100 * float(N["RA"].loc[r, m]), src, "%")
            rec("table3_n", "chutes retenues", serie, int(row.chutes), int(N["RA"].loc[r, "chutes"]), src, "n")
        N["regl"].assign(serie=serie).to_csv(OUT / f"reglages_papier_{cam}_{seed}_intrafold.csv", index=False)
        N["A"].to_csv(OUT / f"quand_agir_5regles_{cam}_{seed}_intrafold.csv", index=False)
        # figure 3 (côté, graine 42)
        if (cam, seed) == (1, 42):
            Wf = N["Q"].rename(columns={f"bas[{SONDE}]": "lo", f"haut[{SONDE}]": "hi"})
            C_old = FE.choisir(O["Wa"])
            old_csv = pd.read_csv(ROOT / "results/figures/figure3_chutes.csv")
            val("figure 3 : chutes retenues (ancien, code d'origine = figure3_chutes.csv)", 0.0,
                float(np.sum(C_old.vid.to_numpy() != old_csv.vid.to_numpy())), 0)
            C = FE.choisir(Wf)
            C["dans_intervalle"] = [float(np.mean((Wf[Wf.vid == v].restant_ms >= Wf[Wf.vid == v].lo - TOL)
                                                  & (Wf[Wf.vid == v].restant_ms <= Wf[Wf.vid == v].hi + TOL))) for v in C.vid]
            with tempfile.TemporaryDirectory() as tmp:
                FE.tracer(U, Wf, C, Path(tmp))
                shutil.copy(Path(tmp) / "figure3_exemples.png", OUT / "figure3_exemples_intrafold.png")
                shutil.copy(Path(tmp) / "figure3_exemples.pdf", OUT / "figure3_exemples_intrafold.pdf")
            C.to_csv(OUT / "figure3_chutes_intrafold.csv", index=False)
            figure = (old_csv, C, int(Wf.groupby("vid").size().ge(FE.N_MIN).sum()),
                      int(O["Wa"].groupby("vid").size().ge(FE.N_MIN).sum()))
        print(f"    {time.time() - t0:.1f} s")

    # bootstrap 3 graines ensemble (graines_resume.py)
    Wn3, Wo3 = pd.concat(W3n, ignore_index=True), pd.concat(W3o, ignore_index=True)
    for contre, pos in AI.POS_BOOT.items():
        rn = AI.boot(Wn3, "état caché", contre, pos)
        old, src = ligne_csv(ROOT / "results/prevision_graines/resume_graines.csv",
                             lambda X: (X.tranche == "après l'alarme") & (X.contre == contre))
        rec("table2", f"sonde contre {'constante médiane' if contre == 'constante médiane' else 'compte à rebours optimisé'}",
            "côté, 3 graines ensemble", (float(old.ecart), float(old.ecart_bas), float(old.ecart_haut)),
            (rn["ecart"], rn["ecart_bas"], rn["ecart_haut"]), src, "ms")

    R = pd.DataFrame(REC)
    V = pd.DataFrame(VAL)
    V.to_csv(OUT / "validation_chiffres_intrafold.csv", index=False)
    R[R.bloc != "int_brut"].assign(ancien=lambda X: X.ancien.astype(str), nouveau=lambda X: X.nouveau.astype(str)).to_csv(
        OUT / "chiffres_papier_intrafold.csv", index=False)
    pd.concat([v.assign(capteur=k[0], graine=k[1]) for k, v in TH.items()], ignore_index=True).to_csv(
        OUT / "seuils_papier_intrafold.csv", index=False)
    ecrit_md(R, V, TH, manquants, figure, time.time() - T0, time.process_time() - C0)
    print(f"[i] validation {int(V.identique.sum())}/{len(V)} ; temps réel {time.time() - T0:.1f} s")


# ── 5. Rendu ───────────────────────────────────────────────────────────────────────────────────

def f_(v, u, signe=False):
    if v is None or (isinstance(v, (float, np.floating)) and not np.isfinite(v)):
        return "—"
    d = {"%": 1, "FA/h": 1, "pts": 1, "p": 2, "n": 0, "ms": 0}.get(u, 1)
    if u == "p":
        s = f"{v:.2g}" if v >= 1e-3 else f"{v:.1e}"
    else:
        s = f"{v:+.{d}f}" if signe else f"{v:.{d}f}"
    return s.replace(".", ",").replace("-", "−")


def ic(x, u):
    return f"{f_(x[0], u, True)} [{f_(x[1], u, True)} ; {f_(x[2], u, True)}]"


def msd(vals, u):
    v = np.asarray(vals, float)
    return f"{f_(v.mean(), u)} ± {f_(v.std(ddof=1), u)}"


def ecrit_md(R, V, TH, manquants, figure, duree, cpu):
    L = []
    w = L.append
    S1 = HERE / "apres_alarme_intrafold.py"
    S2 = Path(__file__).resolve()
    TP = ROOT / "tools" / "tete_prevision.py"
    l_ = lambda f, m: f"{rel(f)}:{ligne_de(f, m)}"  # noqa: E731
    w("# Chiffres du papier ICAROB : ancien réglage (autres folds) → réglage intra-fold\n")
    w("Calcul du 06/12/2026, CPU seulement, aucun modèle réentraîné ni réévalué (`results/intrafold/chiffres_papier_intrafold.py`, "
      "qui reprend `results/intrafold/apres_alarme_intrafold.py`). Ancien = chiffre du fichier cité ; nouveau = réglage fait, pour "
      "chaque sujet A du fold f, avec M_f seul sur les autres sujets de test de f. Paramètres inchangés (5 FA/h, D = 250 ms, "
      "quantiles 5/95 %, 90 % à temps, grilles, classes). Moyenne ± écart-type : sur les 3 graines (écart-type d'échantillon, n − 1).\n")

    # ── Point 1
    w("## Point 1 : rien de ce qui calibre A n'est ajusté avec A\n")
    w("Vérifié dans le code exécuté. Rappel : M_f n'a vu aucun sujet de test de f (ni en entraînement ni en validation : "
      "les sujets de validation 11, 7, 12, 3 sont dans le test d'autres folds).\n")
    w("| Réglage appliqué à A | Ce qui sert à le régler | Ajusté avec A ? | Code |")
    w("|---|---|---|---|")
    w(f"| Seuil c_{{f,−A}} | vidéos des autres sujets de test de f, sorties de M_f | non | `{l_(S1, 'c, sous_budget = choose(nb, BUDGET)')}` (nb : ligne précédente) ; `{l_(S2, 'c, ok = choose(T[T.subject != A], BUDGET)')}` |")
    w(f"| Compte à rebours (médiane, optimisé) | avances L_nb des voisins au seuil c_{{f,−A}} et leurs temps restants vrais | non | `{l_(S1, 'L_s, L_nb = L[subj == s], L[subj != s]')}`, `{l_(S1, 'l_med, l_opt = ca.references(L_nb')}` |")
    w(f"| Fenêtres « après l'alarme » des voisins | alarmes des voisins au même seuil c_{{f,−A}} (choisi sans A) | non | `{l_(S1, 'Ld = L.dropna()')}`–`{ligne_de(S1, 'Qn = Q[Q.subject != s].copy()')}` ; `{l_(S2, 'Ld = L.dropna()')}` |")
    w(f"| Résidus des intervalles, sonde | sonde de chaque voisin s′ réapprise sur fold \\ {{A, s′}} ; α choisi par LOSO sur ces seuls sujets ; imputation par leur médiane | non | `{l_(S1, 'te2, tr2 = S == s2, (S != s) & (S != s2)')}`, `{l_(S1, 'a = pt.choisir_alpha(Xtr, y[tr], S[tr], pt.neg_mae)')}`, `{l_(S1, 'Qn[SONDE] = Qn[f')}` |")
    w(f"| Résidus des intervalles, tête | tête des voisins = ridge apprise sur les 12–13 sujets d'entraînement et de validation de M_f (aucun sujet de test de f), α par LOSO sur ces sujets | non | `{l_(TP, 'win = pt.fenetres_chute(pool, np.concatenate')}`, `{l_(TP, 'a = pt.choisir_alpha(Xtr, ytr, Str, pt.neg_mae)')}`, `{l_(TP, 'if set(np.unique(A[')}` |")
    w(f"| Délai et marge (action simulée), sonde et têtes | chutes des voisins au seuil c_{{f,−A}}, trajectoires des sondes leave-two-out / des têtes ci-dessus | non | `{l_(S1, 'rows, info = agir_pool(chutes_de(Qs')}` |")
    w(f"| Délai et marge, cinématique apprise et sonde + cinématique (tableau 3) | mêmes chutes ; ces deux ridges sont, comme la sonde, apprises sur les sujets de test du fold : réapprises ici en leave-two-out (sans A ni s′) | non | `{l_(S2, 'te2, tr2 = S == s2, (S != A) & (S != s2)')}`, `{l_(S2, 'QN[col] = QN[f')}` |")
    w("")
    w("Aucun point ne dépendait de A dans `apres_alarme_intrafold.py` : rien n'y a été corrigé ni relancé. Les deux prédicteurs du tableau 3 "
      "qu'il ne traitait pas (cinématique apprise, sonde + cinématique) sont traités ici de la même façon. Contrôle : les sondes LOSO "
      "recalculées redonnent les colonnes des fichiers (voir Contrôles).\n")
    w("Hors du périmètre « réglage après entraînement », restent fondés sur les autres folds : le choix des hyperparamètres des "
      "LSTM/Transformer « réglés » (`tools/tune_select.py`, graine 42, réutilisé pour 43 et 44) ; non modifié ici.\n")
    if manquants:
        w("**Caches manquants** : " + ", ".join(f"`{m}`" for m in manquants) + ".\n")

    def table(bloc, series=None, avec_ecart=True):
        X = R[R.bloc == bloc]
        w("| Chiffre | Série | Ancien | Nouveau |" + (" Écart |" if avec_ecart else "") + " Source ancien |")
        w("|---|---|---|---|" + ("---|" if avec_ecart else "") + "---|")
        for r in X.itertuples():
            if isinstance(r.ancien, tuple) and len(r.ancien) == 3 and r.unite in ("ms", "pts"):
                a, n, e = ic(r.ancien, r.unite), ic(r.nouveau, r.unite), f_(r.nouveau[0] - r.ancien[0], r.unite, True)
            elif isinstance(r.ancien, tuple):
                a, n, e = " ; ".join(f_(x, r.unite) for x in r.ancien), " ; ".join(f_(x, r.unite) for x in r.nouveau), ""
            else:
                a, n, e = f_(r.ancien, r.unite), f_(r.nouveau, r.unite), f_(r.nouveau - r.ancien, r.unite, True) if r.unite != "p" else ""
            note = f" {r.note}" if r.note else ""
            w(f"| {r.item} | {r.serie} | {a}{note} | {n} |" + (f" {e} |" if avec_ecart else "") + f" `{r.source}` |")
        w("")

    def moy(bloc, items):
        X = R[(R.bloc == bloc) & R.serie.str.startswith("côté, graine")]
        w("| Chiffre | Ancien (moyenne ± é.-t., 3 graines) | Nouveau (moyenne ± é.-t.) |")
        w("|---|---|---|")
        for it in items:
            x = X[X["item"] == it]
            if len(x) == 3:
                w(f"| {it} | {msd(x.ancien.astype(float), x.unite.iloc[0])} | {msd(x.nouveau.astype(float), x.unite.iloc[0])} |")
        w("")

    w("## Alarme (budget 5 FA/h)\n")
    w("Ancien : valeur exacte reproduite avec le code d'origine sur les fichiers par vidéo ; la valeur arrondie du log cité est entre parenthèses dans la source.\n")
    table("alarme")
    w("**Caméra de côté, moyenne des 3 graines**\n")
    moy("alarme", ["alarmes à temps (≥ 200 ms)", "FA/h observées (cible 5)", "avance médiane"])
    w("**Seuils c_{f,−A} (intra-fold)** : étendue par série — " + " ; ".join(
        f"{k[0]} g{k[1]} {v.seuil.min():g}–{v.seuil.max():g} (budget non tenu chez les voisins : {int((~v.budget_tenu).sum())}/{len(v)})"
        for k, v in TH.items()) + ". Détail : `results/intrafold/seuils_papier_intrafold.csv`.\n")
    w("### Côté − face et côté − ceinture (graine 42 ; bootstrap par sujet apparié, 5 000 tirages, procédure de `tools/bootstrap_ic.py`)\n")
    table("capteurs")
    w("### LSTM et Transformer\n")
    w("Deux jeux existent : réglages par défaut (`logs/compare_backbones.txt`, graines 42–44) et réglages choisis par `tune_select` "
      "(`logs/run_tuned_seeds.txt`, graines 43–44). Les deux sont donnés.\n")
    table("backbone")
    w("Bootstrap (procédure de `tools/compare_backbones.py` : poids par sujet, moyenne des graines, 5 000 tirages) :\n")
    table("bb_boot")

    w("## Chutes avec des fenêtres après l'alarme\n")
    table("apres")

    w("## Tableau 1 — après l'alarme, 200–600 ms restants (MAE, ms)\n")
    table("table1")
    w("**Caméra de côté, moyenne ± écart-type des 3 graines**\n")
    moy("table1", ["constante médiane", "compte à rebours médian", "compte à rebours optimisé", "sonde", "tête état + cinématique"])
    w("**La sonde bat-elle le compte à rebours optimisé dans chaque fold ?** (MAE sonde / compte à rebours optimisé, ms ; "
      "« < » = sonde plus basse ; « ≥ 15 % » = règle de `tools/controle_alarme.py`)\n")
    w("| Série | Fold | Ancien | Nouveau | Source ancien |")
    w("|---|---|---|---|---|")
    X = R[R.bloc == "folds"]
    for r in X.itertuples():
        def lab(p):
            return (f"{f_(p[0], 'ms')} / {f_(p[1], 'ms')} ({'<' if p[0] < p[1] else '≥'}"
                    f"{', ≥ 15 %' if p[0] <= 0.85 * p[1] else ''})")
        w(f"| {r.serie} | {r.item} | {lab(r.ancien)} | {lab(r.nouveau)} | `{r.source}` |")
    n_o = int(sum(r.ancien[0] < r.ancien[1] for r in X.itertuples()))
    n_n = int(sum(r.nouveau[0] < r.nouveau[1] for r in X.itertuples()))
    w(f"\nSonde plus basse que le compte à rebours optimisé : ancien {n_o}/{len(X)} (série × fold), nouveau {n_n}/{len(X)}.\n")

    w("## Tableau 2 — comparaisons après l'alarme (écart de MAE = autre − sonde, ms, IC 95 %, bootstrap par sujet, 5 000 tirages)\n")
    w("Même flux aléatoire que `tools/bootstrap_ic.py` (par graine) et `tools/graines_resume.py` (3 graines ensemble). † : absent de l'ancien fichier, recalculé avec le code d'origine.\n")
    table("table2")

    w("## Intervalles à 90 % après l'alarme (toutes les fenêtres jusqu'à l'impact)\n")
    table("int")
    w("**Couverture globale (toutes les fenêtres des 3 graines, côté) et moyenne ± écart-type**\n")
    w("| Prévision | Nouveau : couverture globale | Nouveau : couverture, moyenne ± é.-t. | Ancien : moyenne ± é.-t. | Nouveau : largeur, moyenne ± é.-t. | Ancien : largeur |")
    w("|---|---|---|---|---|---|")
    B = R[(R.bloc == "int_brut") & R.serie.str.startswith("côté")]
    I = R[(R.bloc == "int") & R.serie.str.startswith("côté")]
    for nom_p in ("sonde", "tête état caché", "tête état + cinématique"):
        b = B[B["item"] == nom_p]
        r_ = np.concatenate([x[0] for x in b.nouveau])
        lo = np.concatenate([x[1] for x in b.nouveau])
        hi = np.concatenate([x[2] for x in b.nouveau])
        g = 100 * np.mean((r_ >= lo - TOL) & (r_ <= hi + TOL))
        c, l__ = I[I["item"] == f"{nom_p} : couverture"], I[I["item"] == f"{nom_p} : largeur moyenne"]
        w(f"| {nom_p} | {f_(g, '%')} | {msd(c.nouveau.astype(float), '%')} | {msd(c.ancien.astype(float), '%')} | "
          f"{msd(l__.nouveau.astype(float), 'ms')} | {msd(l__.ancien.astype(float), 'ms')} |")
    w("")

    w("## Tableau 3 — action simulée, D = 250 ms\n")
    w("**Chutes retenues (alarme ≥ 250 ms avant l'impact)**\n")
    N3 = R[(R.bloc == "table3_n")].drop_duplicates("serie")
    w("| Série | Ancien | Nouveau | Source ancien |")
    w("|---|---|---|---|")
    for r in N3.itertuples():
        w(f"| {r.serie} | {r.ancien} | {r.nouveau} | `{r.source}` |")
    w("\n**Caméra de côté, moyenne des 3 graines (%)** — cellule : ancien → nouveau\n")
    T3 = R[R.bloc == "table3"]
    w("| Règle | " + " | ".join(lib for _, lib in CATS) + " |")
    w("|---|" + "---|" * len(CATS))
    for r in REGLES:
        cells = []
        for _, lib in CATS:
            x = T3[(T3["item"] == f"{NOMS_REGLES[r]} — {lib}") & T3.serie.str.startswith("côté, graine")]
            cells.append(f"{f_(x.ancien.astype(float).mean(), '%')} → {f_(x.nouveau.astype(float).mean(), '%')}")
        w(f"| {NOMS_REGLES[r]} | " + " | ".join(cells) + " |")
    w("\n**Sonde : étendue entre graines (min–max, %)**\n")
    w("| Catégorie | Ancien | Nouveau |")
    w("|---|---|---|")
    for _, lib in CATS:
        x = T3[(T3["item"] == f"sonde — {lib}") & T3.serie.str.startswith("côté, graine")]
        a, n = x.ancien.astype(float), x.nouveau.astype(float)
        w(f"| {lib} | {f_(a.min(), '%')}–{f_(a.max(), '%')} | {f_(n.min(), '%')}–{f_(n.max(), '%')} |")
    w("\n**Détail par série (%)**\n")
    table("table3")

    w("## Figure 3 (côté, graine 42)\n")
    if figure is not None:
        old, C, n_new, n_old = figure
        w(f"Même règle : parmi les chutes avec au moins {FE.N_MIN} fenêtres après l'alarme ({n_old} chutes avant, {n_new} maintenant), "
          "celles aux rangs 20 / 50 / 80 % de la MAE de la sonde après l'alarme ; part des fenêtres après l'alarme dont le temps restant vrai "
          "est dans l'intervalle à 90 %.\n")
        w("| Exemple | Ancien : vidéo (sujet), fenêtres, MAE, dans l'intervalle | Nouveau : vidéo (sujet), fenêtres, MAE, dans l'intervalle |")
        w("|---|---|---|")
        for (_, o), (_, n) in zip(old.iterrows(), C.iterrows()):
            w(f"| {o.exemple} | {int(o.vid)} ({int(o.subject)}), {int(o.n)}, {f_(o.mae, 'ms')} ms, {f_(100 * o.dans_intervalle, '%')} % | "
              f"{int(n.vid)} ({int(n.subject)}), {int(n.n)}, {f_(n.mae, 'ms')} ms, {f_(100 * n.dans_intervalle, '%')} % |")
        w("\nAncien : `results/figures/figure3_chutes.csv:2-4`. Nouvelle figure : `results/intrafold/figure3_exemples_intrafold.png` "
          "(et `.pdf`), tracée par `tools/figure_exemples.tracer` (même style) ; chutes : `results/intrafold/figure3_chutes_intrafold.csv`.\n")

    w("## Contrôles\n")
    w(f"{int(V.identique.sum())} contrôles identiques sur {len(V)} (`results/intrafold/validation_chiffres_intrafold.csv`) : code d'origine "
      "rejoué sur les fichiers actuels = anciens fichiers et logs (arrondis) ; sondes LOSO recalculées = colonnes des fichiers.\n")
    bad = V[~V.identique]
    if len(bad):
        w("| Contrôle non identique | Fichier | Reproduit |")
        w("|---|---|---|")
        for r in bad.itertuples():
            w(f"| {r.quoi} | {r.fichier} | {r.reproduit} |")
        w("")
    w(f"## Temps de calcul\n\n{duree:.0f} s de temps réel ({cpu:.0f} s de temps CPU), CPU seulement, GPU non utilisée.\n")
    (OUT / "CHIFFRES_PAPIER_intrafold.md").write_text("\n".join(L) + "\n")


if __name__ == "__main__":
    main()
