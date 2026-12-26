"""tools/compare_backbones.py (10/11/2026)
Comparaison des backbones au budget de 5 FA/h : choix du seuil comme budget_point.py (autres découpages),
puis bootstrap par sujet apparié (mêmes chutes), 3 graines ensemble. Et front à seuil commun (choisi sur le test,
recalculé dans chaque tirage)."""
import glob, sys
from pathlib import Path
import numpy as np, pandas as pd
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'evaluation'))
import budget_point as BP
from pool_folds import summarize
import argparse
_ap = argparse.ArgumentParser()
_ap.add_argument('dossier', nargs='?', default='results/checkpoints')
_ap.add_argument('--names', default='mamba,lstm,transformer', help='3 noms de backbone (réglage compris), le 1er = référence')
_ap.add_argument('--seeds', default='42,43,44')
_A = _ap.parse_args()
D = _A.dossier
# Usage (depuis fall-lead-time) : python3 tools/compare_backbones.py 2>&1 | tee logs/compare_backbones.txt
BB, SEEDS, BUDGET = tuple(_A.names.split(',')), tuple(int(s) for s in _A.seeds.split(',')), 5.0
KEYS = ['th_on', 'h', 'k']

def load(b, s):
    # Correctif du 10/11 : le motif doit fixer la caméra 1. Avec '*window_...', les fichiers Mamba caméra 2
    # (graine 42) tombaient aussi dans le motif et remplaçaient ceux de la caméra 1 (même découpage).
    files = sorted(glob.glob(f'{D}/upfall_T15_2d-cam1-window_{b}_falling-bce_test*_seed{s}_T15_best_refr5s_restcon_par_video.csv'))
    tags = [BP.tag_of(p) for p in files]
    if len(files) != 4 or len(set(tags)) != 4:
        raise SystemExit(f'{b} graine {s} : {len(files)} fichiers trouvés, 4 attendus (un par découpage) : {files}')
    return {t: pd.read_csv(p) for t, p in zip(tags, files)}

ALL, BUD, CH = {}, {}, []
for b in BB:
    for s in SEEDS:
        TE = load(b, s); assert len(TE) == 4
        ALL[b, s] = pd.concat([X.assign(decoupage=t) for t, X in TE.items()], ignore_index=True)
        parts = []
        for tag, T in sorted(TE.items()):
            src = pd.concat([X for t, X in TE.items() if t != tag], ignore_index=True)
            c, under = BP.choose(src, BUDGET)
            CH.append(dict(bb=b, seed=s, decoupage=tag, th=c.th_on, fa_choix=c.fa_per_h, prot_choix=c.prot_200, under=under))
            parts.append(T[np.isclose(T.th_on, c.th_on) & np.isclose(T.h, c.h) & (T.k == c.k)])
        BUD[b, s] = pd.concat(parts, ignore_index=True)

print('1. Contrôle : protégées au budget (doit redonner le log du 10/11)')
for b in BB:
    print(f'   {b:12s}', ' '.join(f"{100*summarize(BUD[b,s])['prot_200']:.0f}% ({summarize(BUD[b,s])['fa_per_h']:.1f} FA/h)" for s in SEEDS))
C = pd.DataFrame(CH)
print('\n   seuils choisis (valeur exacte) :')
for b in BB:
    print(f'   {b:12s}', ' | '.join(','.join(f'{t:g}' for t in C[(C.bb==b)&(C.seed==s)].th) for s in SEEDS))

# tables par sujet : chutes (protégée ?) et heures / FA
def subj_tables(R):
    f = R[R.fall]
    prot = f.assign(p=(f.lead_ms.fillna(-1) >= 200)).groupby('subject').p.agg(['sum', 'count'])
    fa = R.groupby('subject')[['n_fa', 'obs_s']].sum()
    return prot, fa
SUBJ = sorted(ALL[BB[0], SEEDS[0]].subject.unique())

def stat_budget(w, b):
    """protégées (pondérées par sujets tirés w), moyenne des 3 graines"""
    out = []
    for s in SEEDS:
        prot, fa = TB[b, s]
        out.append((prot['sum'].reindex(SUBJ).values @ w) / (prot['count'].reindex(SUBJ).values @ w))
    return np.mean(out)
def fa_budget(w, b):
    out = []
    for s in SEEDS:
        prot, fa = TB[b, s]
        out.append((fa.n_fa.reindex(SUBJ).values @ w) / (fa.obs_s.reindex(SUBJ).values @ w) * 3600)
    return np.mean(out)
TB = {k: subj_tables(v) for k, v in BUD.items()}

# front à seuil commun : par réglage, comptes par sujet
FR = {}
for (b, s), R in ALL.items():
    g = R.assign(p=(R.fall & (R.lead_ms.fillna(-1) >= 200)), c=R.fall)
    A = g.groupby(KEYS + ['subject'])[['p', 'c', 'n_fa', 'obs_s']].sum()
    sets = sorted(set(k[:3] for k in A.index))
    FR[b, s] = np.stack([A.loc[st].reindex(SUBJ).values for st in sets])   # (réglages, sujets, 4)
def stat_front(w, b):
    out = []
    for s in SEEDS:
        M = np.einsum("rsc,s->rc", FR[b, s], w)   # (réglages, 4)
        prot, fah = M[:, 0] / M[:, 1], M[:, 2] / M[:, 3] * 3600
        ok = fah <= BUDGET
        out.append(prot[ok].max() if ok.any() else 0.0)
    return np.mean(out)

rng = np.random.default_rng(0)
NB = 5000
W = np.stack([np.bincount(rng.integers(0, len(SUBJ), len(SUBJ)), minlength=len(SUBJ)) for _ in range(NB)]).astype(float)
one = np.ones(len(SUBJ))
print(f'\n2. Bootstrap par sujet ({len(SUBJ)} sujets, {NB} tirages, chaque sujet garde ses chutes et ses 3 graines), en points')
for name, fn in (('budget 5 FA/h, seuil choisi sur les autres découpages', stat_budget),
                 ('front, seuil commun choisi sur le test (optimiste, même règle pour tous)', stat_front)):
    print(f'   {name}')
    for x in BB[1:]:
        d0 = 100 * (fn(one, BB[0]) - fn(one, x))
        ds = np.array([100 * (fn(w, BB[0]) - fn(w, x)) for w in W])
        lo, hi = np.percentile(ds, [2.5, 97.5])
        print(f'      {BB[0]} − {x:11s}: {100*fn(one,BB[0]):.1f} − {100*fn(one,x):.1f} = {d0:+.1f} [{lo:+.1f} ; {hi:+.1f}]  '
              f'{"SOLIDE" if lo > 0 or hi < 0 else "PAS SOLIDE"}  (P(écart ≤ 0) = {np.mean(ds <= 0):.3f})')
print('   FA/h au budget (moyenne des graines) :', ', '.join(f'{b} {fa_budget(one,b):.1f}' for b in BB))
for x in BB[1:]:
    ds = np.array([fa_budget(w, BB[0]) - fa_budget(w, x) for w in W])
    print(f'      FA/h {BB[0]} − {x}: {fa_budget(one,BB[0])-fa_budget(one,x):+.1f} [{np.percentile(ds,2.5):+.1f} ; {np.percentile(ds,97.5):+.1f}]')

print('\n3. Par sujet, au budget (protégées, moyenne des 3 graines) : Mamba / LSTM / Transformer')
rows = []
for sj in SUBJ:
    v = [np.mean([TB[b, s][0].loc[sj, 'sum'] / TB[b, s][0].loc[sj, 'count'] for s in SEEDS]) for b in BB]
    n = TB[BB[0], SEEDS[0]][0].loc[sj, 'count']
    rows.append((sj, n, *v))
for sj, n, m, l, t in rows:
    print(f'   S{sj:<3d} ({n:2d} chutes) {100*m:5.0f} {100*l:5.0f} {100*t:5.0f}')
R = np.array([r[2:] for r in rows])
for j, x in ((1, 'LSTM'), (2, 'Transformer')):
    d = R[:, 0] - R[:, j]
    print(f'   {BB[0]} mieux que {x} chez {np.sum(d > 1e-9)} sujets, égal {np.sum(np.abs(d) <= 1e-9)}, moins bien {np.sum(d < -1e-9)}')

if BB == ('mamba', 'lstm', 'transformer') and 43 in SEEDS:
    print('\n4. Bord de grille : sur les sujets du choix, réglages autour du seuil choisi (transformer g43, découpage 2-4-15-16)')
    TE = load('transformer', 43)
    src = pd.concat([X for t, X in TE.items() if t != '2-4-15-16'], ignore_index=True)
    for th, g in src.groupby('th_on'):
        if th >= 0.9:
            s_ = summarize(g); print(f'   θ={th:g}: {s_["fa_per_h"]:.1f} FA/h, {100*s_["prot_200"]:.0f} %')
    print('   même chose, Mamba g43 :')
    TE = load('mamba', 43)
    src = pd.concat([X for t, X in TE.items() if t != '2-4-15-16'], ignore_index=True)
    for th, g in src.groupby('th_on'):
        if th >= 0.9:
            s_ = summarize(g); print(f'   θ={th:g}: {s_["fa_per_h"]:.1f} FA/h, {100*s_["prot_200"]:.0f} %')