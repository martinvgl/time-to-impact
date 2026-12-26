"""
tools/tune_select.py (11/11/2026) — choix du réglage de chaque backbone SANS regarder les sujets testés.

Candidats par backbone : le réglage par défaut (entraînements du 10/11) et ceux de tools/run_tune_cam1.sh.
Pour chaque découpage f : chaque candidat est jugé sur les 3 AUTRES découpages (seuil choisi sur ces mêmes
3 découpages pour 5 FA/h, budget_point.choose), et on garde celui qui y protège le plus de chutes à 200 ms.
Puis, sur f, ce candidat est évalué comme d'habitude (seuil choisi sur les 3 autres découpages).
Même règle que pour le seuil : les sujets de f ne servent jamais au choix. Graine 42.

Usage (depuis fall-lead-time) : python3 tools/tune_select.py [dossier des checkpoints]
"""
import glob, sys
from pathlib import Path
import numpy as np, pandas as pd
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'evaluation'))
import budget_point as BP
from pool_folds import summarize

D = sys.argv[1] if len(sys.argv) > 1 else 'results/checkpoints'
BUDGET = 5.0
CAND = {'mamba': ['mamba', 'mamba-lr0.0003-do0.1', 'mamba-lr0.0003-do0.3', 'mamba-lr0.001-do0.3'],
        'lstm': ['lstm', 'lstm-lr0.0003-do0.1', 'lstm-lr0.0003-do0.3', 'lstm-lr0.001-do0.1', 'lstm-lr0.001-do0.3'],
        'transformer': ['transformer', 'transformer-lr0.0003-do0.1', 'transformer-lr0.0003-do0.3',
                        'transformer-lr0.001-do0.3']}

def load(name):
    files = sorted(glob.glob(f'{D}/upfall_T15_2d-cam1-window_{name}_falling-bce_test*_seed42_T15_best_refr5s_restcon_par_video.csv'))
    tags = [BP.tag_of(p) for p in files]
    if len(files) != 4 or len(set(tags)) != 4:
        print(f'[!] {name} : {len(files)} fichiers sur 4, candidat ignoré'); return None
    return {t: pd.read_csv(p) for t, p in zip(tags, files)}

def at_budget(TE, tag):
    """protégées sur le découpage tag, seuil choisi sur les 3 autres"""
    src = pd.concat([X for t, X in TE.items() if t != tag], ignore_index=True)
    c, _ = BP.choose(src, BUDGET)
    T = TE[tag]
    return T[np.isclose(T.th_on, c.th_on) & np.isclose(T.h, c.h) & (T.k == c.k)]

def score_on(TE, tags):
    """protégées sur un ensemble de découpages, seuil choisi sur ce même ensemble (sans le découpage évalué)"""
    src = pd.concat([TE[t] for t in tags], ignore_index=True)
    c, under = BP.choose(src, BUDGET)
    return c.prot_200 if under else 0.0

for b, names in CAND.items():
    C = {n: load(n) for n in names}
    C = {n: v for n, v in C.items() if v is not None}
    tags = sorted(next(iter(C.values())))
    print(f'\n=== {b} : {len(C)} candidats')
    print('   protégées au budget, découpage par découpage (seuil choisi sur les autres découpages) :')
    for n, TE in C.items():
        P = pd.concat([at_budget(TE, t) for t in tags]); s = summarize(P)
        print(f'      {n:28s} {100*s["prot_200"]:5.1f} %  ({s["fa_per_h"]:.1f} FA/h)   [optimiste : choisir ce réglage sur le test]')
    parts = []
    for t in tags:
        others = [u for u in tags if u != t]
        sc = {n: score_on(TE, others) for n, TE in C.items()}
        best = max(sc, key=sc.get)
        parts.append(at_budget(C[best], t))
        print(f'   découpage {t:13s} réglage choisi sur les autres : {best:28s} (protégées sur les autres {100*sc[best]:.1f} %)')
    s = summarize(pd.concat(parts))
    print(f'   >>> {b}, réglage choisi sans le test : {100*s["prot_200"]:.1f} % protégées, {s["fa_per_h"]:.1f} FA/h, '
          f'avance médiane {s["avance_p50"]:.0f} ms')
