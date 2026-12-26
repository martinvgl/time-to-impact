#!/usr/bin/env python3
"""
preprocessing/extract_upfall_keypoints.py
-----------------------------------------
Extrait les keypoints des zips d'images UP-Fall (téléchargés à part, avec le
téléchargeur officiel : Downloader_pydrive.py --what images), exactement comme
RESTCON (extract_keypoints.py) : mêmes 13 joints, NaN si personne.

Choix de la personne (09/10/2026) : RESTCON gardait la PREMIÈRE personne détectée. Sur
UP-Fall, d'autres personnes passent au fond, derrière la vitre ; quand le sujet est coupé
au bord du cadre, la première détection peut être le passant. On garde donc la personne
dont la boîte est la plus grande (le sujet, au premier plan), dans <stem>_kpts.npy.
Toutes les détections (jusqu'à 4 par image : keypoints, boîtes, confiances) sont aussi
sauvées dans <stem>_all.npz. C'est le builder qui choisit le sujet parmi elles :
la « plus grande boîte » échoue (opérateur assis près de la caméra 2, passants
derrière la vitre de la caméra 1 quand le sujet est hors champ). Modèle : YOLO26x-pose par défaut (09/10/2026). Le nano de RESTCON
ratait la personne sur 74 % des images de la caméra 1 (S1A2T1) alors qu'elle était
visible ; le x la détecte sur 100 %.

Garde-fou : le modèle utilisé est noté dans <out>/_modele.txt ; le script refuse de
mélanger des keypoints de deux modèles dans le même dossier.

Image tournée de 180° (10/10/2026) : vu d'en haut (caméra 2), le sujet allongé tête vers la caméra
est à l'envers dans l'image et YOLO ne le détecte pas (S6A4/A5 : 72–85 % des images). Sur l'image
tournée, il est retrouvé. YOLO est donc aussi passé sur l'image tournée (conf 0,10, la confiance est
sauvée), détections ramenées dans l'image d'origine : <stem>_r180.npz (même format que _all.npz).
Le builder ne s'en sert que là où aucune détection normale ne convient (flt/subject.py).
Pour gagner du temps, le passage tourné n'est fait QUE sur ces images-là (sujet non trouvé par
flt/subject.py dans le passage normal) ; ailleurs, _r180.npz contient des NaN.
Si _all.npz existe déjà, seul le passage tourné est fait (sujets 1–9 extraits avant ce changement).

En plus de RESTCON : les noms des images (= horodatages) sont sauvés dans
<stem>_names.npy, pour placer chaque image sur l'horloge réelle.

Reprise : une vidéo déjà extraite est sautée. --delete_zips supprime chaque zip
après extraction réussie (pour libérer le disque).

Usage (depuis fall-lead-time, dans l'environnement où ultralytics est installé) :
    python3 preprocessing/extract_upfall_keypoints.py --zips_dir ~/datasets/UP-Fall \
        --cameras 1,2 --subjects 1-17 --delete_zips
"""

import argparse
import sys
import zipfile
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from flt.risk import KEEP_IDXS  # noqa: E402
from flt.subject import choose_subject  # noqa: E402

EXT = (".png", ".jpg", ".jpeg")


def parse_list(s):
    out = []
    for part in str(s).split(","):
        if "-" in part:
            a, b = part.split("-")
            out += list(range(int(a), int(b) + 1))
        elif part.strip():
            out.append(int(part))
    return out


def stem(s, a, t, cam):
    return f"Subject{s}_Activity{a}_Trial{t}_Subject{s}Activity{a}Trial{t}Camera{cam}"


P_MAX = 4   # détections gardées par image (sujet + opérateur + passants)


def back180(pts, W, H):
    """Points de l'image tournée de 180° → image d'origine."""
    return np.stack([W - 1 - pts[..., 0], H - 1 - pts[..., 1]], -1)


def detect(model, img, rot180, conf):
    """Détections d'une image (jusqu'à P_MAX, plus grande boîte d'abord), dans l'image d'origine."""
    H, W = img.shape[:2]
    res = model(cv2.rotate(img, cv2.ROTATE_180) if rot180 else img, conf=conf, verbose=False)[0]
    k = np.full((P_MAX, 17, 2), np.nan, np.float32)
    b = np.full((P_MAX, 4), np.nan, np.float32)
    c = np.full(P_MAX, np.nan, np.float32)
    if res.keypoints is not None and len(res.keypoints) and res.boxes is not None and len(res.boxes):
        kx = res.keypoints.xy.cpu().numpy().astype(np.float32)
        bx = res.boxes.xyxy.cpu().numpy().astype(np.float32)
        cf = res.boxes.conf.cpu().numpy().astype(np.float32)
        if rot180:
            zero = (kx == 0).all(-1)
            kx = back180(kx, W, H)
            kx[zero] = 0                                # joint non vu : reste à (0, 0)
            c0, c1 = back180(bx[:, 2:], W, H), back180(bx[:, :2], W, H)
            bx = np.concatenate([c0, c1], 1)
        area = (bx[:, 2] - bx[:, 0]) * (bx[:, 3] - bx[:, 1])
        o = np.argsort(-area)[:P_MAX]                  # plus grande boîte d'abord
        k[:len(o)], b[:len(o)], c[:len(o)] = kx[o], bx[o], cf[o]
    return k, b, c


def pack(L):
    return dict(kpts=np.stack([x[0] for x in L])[:, :, KEEP_IDXS, :],
                box=np.stack([x[1] for x in L]), conf=np.stack([x[2] for x in L]))


def read(zf, entry):
    return cv2.imdecode(np.frombuffer(zf.read(entry), np.uint8), cv2.IMREAD_COLOR)


def extract_zip(model, zpath, cam, alld=None, names_done=None):
    """Passage normal (si alld est None) sur toutes les images, puis passage tourné sur les images
    où flt/subject.py ne trouve pas le sujet. Renvoie noms, alld, rotd (ou None, None, None)."""
    with zipfile.ZipFile(str(zpath)) as zf:
        entries = sorted(n for n in zf.namelist() if n.lower().endswith(EXT))
        if alld is None:
            N, kept = [], []
            for e in entries:
                img = read(zf, e)
                if img is None:
                    continue
                N.append(detect(model, img, False, 0.25))
                kept.append(Path(e).name)
            if not kept:
                return None, None, None
            names, alld = np.array(kept), pack(N)
        else:
            names = names_done
        _, sel, _, _ = choose_subject(alld, cam)
        todo = set(np.where(sel < 0)[0].tolist())
        by_name = {Path(e).name: e for e in entries}
        empty = (np.full((P_MAX, 17, 2), np.nan, np.float32), np.full((P_MAX, 4), np.nan, np.float32),
                 np.full(P_MAX, np.nan, np.float32))
        R = []
        for i, nm in enumerate(names):
            img = read(zf, by_name[str(nm)]) if i in todo and str(nm) in by_name else None
            R.append(detect(model, img, True, 0.10) if img is not None else empty)
    return names, alld, pack(R)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--zips_dir", type=Path, default=Path("~/datasets/UP-Fall"))
    ap.add_argument("--cameras", default="1,2")
    ap.add_argument("--subjects", default="1-17")
    ap.add_argument("--out", type=Path, default=Path("data/raw/upfall_keypoints"))
    ap.add_argument("--yolo", default=None,
                    help="poids YOLO (défaut : weights/yolo26x-pose.pt du projet, sinon téléchargé par ultralytics)")
    ap.add_argument("--delete_zips", action="store_true")
    a = ap.parse_args()

    zdir = a.zips_dir.expanduser().resolve()
    out = a.out.expanduser().resolve()
    out.mkdir(parents=True, exist_ok=True)
    w_local = ROOT / "weights" / "yolo26x-pose.pt"
    weights = a.yolo or (str(w_local) if w_local.exists() else "yolo26x-pose.pt")
    tag, sig = out / "_modele.txt", f"{Path(weights).name} | toutes détections (4 max)"
    if tag.exists() and tag.read_text().strip() != sig:
        raise SystemExit(f"{out} contient des keypoints « {tag.read_text().strip()} », pas « {sig} » : "
                         "videz le dossier ou changez --out.")
    if not tag.exists() and any(out.glob("*_kpts.npy")):
        raise SystemExit(f"{out} contient des keypoints d'un réglage inconnu : videz le dossier ou changez --out.")
    tag.write_text(sig)
    from ultralytics import YOLO
    model = YOLO(weights)
    print(f"[i] YOLO : {weights} | zips : {zdir} | sortie : {out}")

    n_new = n_skip = n_missing = 0
    for s in parse_list(a.subjects):
        for act in range(1, 12):
            for tr in (1, 2, 3):
                for c in parse_list(a.cameras):
                    name = stem(s, act, tr, c)
                    z = zdir / f"Subject{s}" / f"Activity{act}" / f"Trial{tr}" / f"Subject{s}Activity{act}Trial{tr}Camera{c}.zip"
                    need_n = not (out / f"{name}_all.npz").exists()
                    need_r = not (out / f"{name}_r180.npz").exists()
                    if not need_n and not need_r:
                        n_skip += 1
                        if a.delete_zips and z.exists():
                            z.unlink()
                        continue
                    if not z.exists():
                        n_missing += 1
                        continue
                    try:
                        if need_n:
                            names, alld, rotd = extract_zip(model, z, c)
                        else:
                            old_names = np.load(out / f"{name}_names.npy", allow_pickle=True)
                            names, alld, rotd = extract_zip(model, z, c, dict(np.load(out / f"{name}_all.npz")), old_names)
                    except zipfile.BadZipFile:
                        print(f"  {name} : zip illisible (à retélécharger)")
                        continue
                    if names is None:
                        print(f"  {name} : aucune image")
                        continue
                    if need_n:
                        np.save(out / f"{name}_kpts.npy", alld["kpts"][:, 0])
                        np.save(out / f"{name}_names.npy", names)
                        np.savez_compressed(out / f"{name}_all.npz", **alld)
                    np.savez_compressed(out / f"{name}_r180.npz", **rotd)
                    n_new += 1
                    msg = f"  {name} : {len(names)} images"
                    if need_n:
                        msg += (f", personne non détectée {100 * np.isnan(alld['box'][:, 0, 0]).mean():.1f} %, "
                                f"plusieurs personnes sur {int(np.isfinite(alld['conf'][:, 1]).sum())} images")
                    n_rot = int(np.isfinite(rotd["box"][:, 0, 0]).sum())
                    msg += f" | image tournée : {n_rot} images avec une détection"
                    print(msg, flush=True)
                    if a.delete_zips:
                        z.unlink()
    print(f"[i] vidéos traitées {n_new} | déjà faites {n_skip} | zips absents {n_missing}")


if __name__ == "__main__":
    main()
