"""
flt/subject.py — choix du sujet parmi les détections YOLO d'une vidéo UP-Fall (10/10/2026)
-----------------------------------------------------------------------------------------
Entrée : <stem>_all.npz de extract_upfall_keypoints.py (jusqu'à 4 personnes par image,
triées par aire de boîte décroissante) : kpts (n,P,13,2), box (n,P,4) xyxy, conf (n,P).

Deux autres personnes que le sujet apparaissent (vérifié sur images le 09/10) :
  - caméra 1 : des passants DERRIÈRE LA VITRE, au fond. Leurs pieds sont au niveau du
    couloir, bien au-dessus du sol de la salle. Sujet 1 (10/10) : bas des boîtes des passants
    entre 200 et 340 px, du sujet entre 400 et 480 px, rien entre 340 et 400.
    Règle : boîte dont le bas est au-dessus de GLASS_Y2[1] = 370 px → exclue.
    La caméra 2 voit aussi le fond (passants derrière la vitre à gauche, gens assis aux bureaux) :
    même règle avec GLASS_Y2[2] = 250 px. Sujets 1–9 : fond entre 100 et 220 px, sujet choisi
    presque toujours sous 260 px (33 images sur 150 000 au-dessus).
  - caméra 2 : l'OPÉRATEUR, assis à droite près de la caméra, immobile.
    Règle : on cherche dans la vidéo une boîte immobile dans la zone droite
    (centre x > OPERATOR_CX), présente sur au moins la moitié des images ;
    toute boîte qui la recouvre (IoU ≥ OPERATOR_IOU) est exclue.
Sujet allongé raté (10/10/2026) : vu d'en haut par la caméra 2, la tête vers la caméra, le sujet au
sol est à l'envers dans l'image et YOLO ne le détecte pas (S6A4/A5 : 72–85 % des images). Sur l'image
tournée de 180°, il est retrouvé (non vu : 1–11 % au lieu de 59–84 %, test tools/check_lying.py).
L'extraction sauve donc aussi les détections de l'image tournée (<stem>_r180.npz, ramenées dans
l'image d'origine). Elles ne servent QUE sur les images où aucune boîte normale ne reste après
exclusion ; une boîte tournée qui chevauche l'opérateur (> 30 % de sa surface) est exclue, car
l'opérateur à l'envers donne parfois une fausse détection partielle.
Puis suivi : parmi les boîtes restantes, celle dont le centre est le plus proche du sujet
de l'image précédente (s'il a été vu il y a ≤ TRACK_GAP images et à ≤ MAX_JUMP px),
sinon la plus grande. Aucune boîte restante → sujet non vu (NaN), jamais un remplaçant.
"""

import numpy as np

GLASS_Y2 = {1: 370.0, 2: 250.0}   # bas de boîte (px, image 640×480) au-dessus → derrière la vitre
OPERATOR_CX = 480.0   # caméra 2 : zone droite où l'opérateur est assis
OPERATOR_IOU = 0.5
OPERATOR_MIN_FRAC = 0.5
OPERATOR_FAR_Y2 = 230.0  # pour CHERCHER l'opérateur, on ignore seulement le fond lointain (bas < 230 px) :
                         # assis jambes repliées, le bas de sa boîte descend à 244 px (S9A7T1)
ROT_CONF = 0.25      # confiance minimale d'une détection de l'image tournée
ROT_OP_OVERLAP = 0.3
TRACK_GAP = 9         # images (≈ 0,5 s à 18 fps)
MAX_JUMP = 120.0      # px entre deux images suivies


def iou(b, t):
    """IoU entre des boîtes b (...,4) et une boîte t (4,)."""
    x0 = np.maximum(b[..., 0], t[0]); y0 = np.maximum(b[..., 1], t[1])
    x1 = np.minimum(b[..., 2], t[2]); y1 = np.minimum(b[..., 3], t[3])
    inter = np.clip(x1 - x0, 0, None) * np.clip(y1 - y0, 0, None)
    a = (b[..., 2] - b[..., 0]) * (b[..., 3] - b[..., 1])
    at = (t[2] - t[0]) * (t[3] - t[1])
    return inter / np.maximum(a + at - inter, 1e-6)


def inside(b, t):
    """Part de la surface de chaque boîte b (...,4) contenue dans la boîte t (4,)."""
    x0 = np.maximum(b[..., 0], t[0]); y0 = np.maximum(b[..., 1], t[1])
    x1 = np.minimum(b[..., 2], t[2]); y1 = np.minimum(b[..., 3], t[3])
    inter = np.clip(x1 - x0, 0, None) * np.clip(y1 - y0, 0, None)
    return inter / np.maximum((b[..., 2] - b[..., 0]) * (b[..., 3] - b[..., 1]), 1e-6)


def operator_box(box, far):
    """Boîte immobile de la zone droite présente sur ≥ OPERATOR_MIN_FRAC des images, ou None.
    Les boîtes du fond (far) sont ignorées : sinon une personne assise derrière l'opérateur
    fausse la médiane (S9A1T3)."""
    n = len(box)
    box = np.where(far[..., None], np.nan, box)
    cx = (box[..., 0] + box[..., 2]) / 2
    right = np.isfinite(cx) & (cx > OPERATOR_CX)
    if right.sum() < OPERATOR_MIN_FRAC * n:
        return None
    t = np.median(box[right], axis=0)
    for _ in range(3):                                  # se recentre sur la boîte immobile
        near = np.isfinite(box[..., 0]) & (np.nan_to_num(iou(box, t)) >= OPERATOR_IOU)
        if not near.any():
            return None
        t = np.median(box[near], axis=0)
    near = np.isfinite(box[..., 0]) & (np.nan_to_num(iou(box, t)) >= OPERATOR_IOU)
    return t if near.any(1).mean() >= OPERATOR_MIN_FRAC else None


def choose_subject(all_, cam, r180=None):
    """Renvoie keypoints du sujet (n,13,2) (NaN si non vu), indice choisi (n,) (−1 si aucun),
    masque des boîtes exclues (n,P) et un petit bilan. r180 : détections de l'image tournée
    (même format), utilisées seulement là où aucune boîte normale ne reste.
    info["B"], info["K"] : détections réellement utilisées (normales ou tournées), info["rot"] :
    images où ce sont les tournées."""
    K, B = all_["kpts"].astype(np.float32), all_["box"].astype(np.float32)
    n, P = B.shape[:2]
    present = np.isfinite(B[..., 0])
    far = present & (B[..., 3] < GLASS_Y2[cam])
    op = operator_box(B, present & (B[..., 3] < OPERATOR_FAR_Y2)) if cam == 2 else None
    excl = far.copy()
    if op is not None:
        excl |= present & (np.nan_to_num(iou(B, op)) >= OPERATOR_IOU)
    cand = present & ~excl

    rot = np.zeros(n, bool)
    if r180 is not None and len(r180["box"]) == n:
        Kr, Br = r180["kpts"].astype(np.float32), r180["box"].astype(np.float32)
        okr = np.isfinite(Br[..., 0]) & (np.nan_to_num(r180["conf"]) >= ROT_CONF)
        Br = np.where(okr[..., None], Br, np.nan)
        Kr = np.where(okr[..., None, None], Kr, np.nan)
        rot = ~cand.any(1) & okr.any(1)
        K, B = K.copy(), B.copy()
        K[rot], B[rot] = Kr[rot], Br[rot]
        present = np.isfinite(B[..., 0])
        excl = present & (B[..., 3] < GLASS_Y2[cam])
        if op is not None:
            excl |= present & (np.nan_to_num(iou(B, op)) >= OPERATOR_IOU)
            excl |= present & rot[:, None] & (np.nan_to_num(inside(B, op)) > ROT_OP_OVERLAP)
        cand = present & ~excl
    ctr = np.stack([(B[..., 0] + B[..., 2]) / 2, (B[..., 1] + B[..., 3]) / 2], -1)

    sel = np.full(n, -1, int)
    last_i, last_c = -10 ** 9, None
    for i in range(n):
        j = np.where(cand[i])[0]
        if not len(j):
            continue
        pick = j[0]                                     # plus grande boîte restante (tri par aire)
        if last_c is not None and i - last_i <= TRACK_GAP:
            d = np.linalg.norm(ctr[i, j] - last_c, axis=1)
            if d.min() <= MAX_JUMP:
                pick = j[np.argmin(d)]
        sel[i] = pick
        last_i, last_c = i, ctr[i, pick]

    k = np.full((n, K.shape[2], 2), np.nan, np.float32)
    ok = sel >= 0
    k[ok] = K[np.where(ok)[0], sel[ok]]
    info = dict(
        operateur=None if op is None else [round(float(x)) for x in op],
        images_avec_personne_exclue=int(excl.any(1).sum()),
        images_seulement_exclues=int((present.any(1) & ~cand.any(1)).sum()),
        images_sujet_pas_plus_grande=int((ok & (sel != 0)).sum()),
        sujet_non_vu=float((~ok).mean()),
        images_sujet_par_rotation=int((ok & rot).sum()),
        B=B, K=K, rot=rot,
    )
    return k, sel, excl, info
