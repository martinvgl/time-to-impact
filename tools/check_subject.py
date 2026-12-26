#!/usr/bin/env python3
"""
tools/check_subject.py — vérifie le choix du sujet (flt/subject.py) AVANT de supprimer les zips.

1. Chiffres (sans images) sur tous les *_all.npz des sujets demandés :
   - histogramme du bas des boîtes (px), par caméra. Le seuil GLASS_Y2 doit tomber dans un creux
     entre les passants derrière la vitre (haut) et le sujet dans la salle (bas) ;
   - caméra 2 : vidéos où l'opérateur est trouvé, et sa boîte ;
   - vidéos où le sujet n'est presque jamais vu après le choix.
2. Images (lues dans les zips) : <out>/*.jpg, 8 images par vidéo.
   Vert = sujet choisi (avec squelette), rouge = personne exclue, jaune = autre personne non choisie.

Usage (depuis fall-lead-time) :
    python3 tools/check_subject.py --zips_dir ~/datasets/UP-Fall --subjects 1-9
"""

import argparse
import re
import sys
import zipfile
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from flt.subject import GLASS_Y2, choose_subject  # noqa: E402

STEM_RE = re.compile(r"^Subject(\d+)_Activity(\d+)_Trial(\d+)_.*Camera(\d)_all\.npz$")
EDGES = [(0, 1), (0, 2), (1, 2), (1, 3), (3, 5), (2, 4), (4, 6), (1, 7), (2, 8), (7, 8),
         (7, 9), (9, 11), (8, 10), (10, 12)]
FIXED = [(2, 6, 1, 2), (4, 2, 1, 1), (7, 1, 2, 1)]   # S2A6T1 cam2, S4A2T1 cam1, S7A1T2 cam1


def parse_list(s):
    out = []
    for part in str(s).split(","):
        if "-" in part:
            a, b = part.split("-")
            out += list(range(int(a), int(b) + 1))
        elif part.strip():
            out.append(int(part))
    return out


def draw(img, B, K, sel, excl):
    for p in range(B.shape[0]):
        if not np.isfinite(B[p, 0]):
            continue
        col = (0, 200, 0) if p == sel else (0, 0, 255) if excl[p] else (0, 220, 255)
        x0, y0, x1, y1 = [int(v) for v in B[p]]
        cv2.rectangle(img, (x0, y0), (x1, y1), col, 3 if p == sel else 2)
        if p == sel:
            for a, b in EDGES:
                pa, pb = K[p, a], K[p, b]
                if np.isfinite(pa).all() and np.isfinite(pb).all() and pa.any() and pb.any():
                    cv2.line(img, tuple(int(v) for v in pa), tuple(int(v) for v in pb), (0, 255, 0), 2)
    return img


def mosaic(zpath, names, all_, sel, excl, frames, title, rot=None):
    with zipfile.ZipFile(str(zpath)) as zf:
        entries = {Path(n).name: n for n in zf.namelist()}
        tiles = []
        for i in frames:
            raw = zf.read(entries[str(names[i])])
            img = cv2.imdecode(np.frombuffer(raw, np.uint8), cv2.IMREAD_COLOR)
            img = draw(img, all_["box"][i], all_["kpts"][i], sel[i], excl[i])
            lab = f"{title} image {i}" + (" (tournee)" if rot is not None and rot[i] else "")
            cv2.rectangle(img, (0, 0), (12 + 15 * len(lab), 38), (0, 0, 0), -1)
            cv2.putText(img, lab, (8, 27), 0, 0.8, (255, 255, 255), 2)
            tiles.append(cv2.resize(img, (480, 360)))
    while len(tiles) % 4:
        tiles.append(np.zeros_like(tiles[0]))
    return np.vstack([np.hstack(tiles[r:r + 4]) for r in range(0, len(tiles), 4)])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--zips_dir", type=Path, required=True)
    ap.add_argument("--kpts_dir", type=Path, default=Path("data/raw/upfall_keypoints"))
    ap.add_argument("--subjects", default="1-9")
    ap.add_argument("--out", type=Path, default=Path("verif_sujet"))
    ap.add_argument("--show", default="",
                    help="vidéos à dessiner à la place du choix automatique, ex. S6A5T2c2,S9A1T3c2")
    a = ap.parse_args()
    kdir, zdir, out = a.kpts_dir.expanduser(), a.zips_dir.expanduser(), a.out.expanduser()
    out.mkdir(parents=True, exist_ok=True)
    subs = set(parse_list(a.subjects))

    R = {}
    y2 = {1: [], 2: []}
    y2s = {1: [], 2: []}      # bas de boîte du sujet choisi
    for f in sorted(kdir.glob("*_all.npz")):
        m = STEM_RE.match(f.name)
        if not m or int(m.group(1)) not in subs:
            continue
        s, act, tr, cam = (int(x) for x in m.groups())
        all_ = dict(np.load(f))
        rf = Path(str(f).replace("_all.npz", "_r180.npz"))
        r180 = dict(np.load(rf)) if rf.exists() else None
        k, sel, excl, info = choose_subject(all_, cam, r180)
        used = dict(box=info["B"], kpts=info["K"])               # détections utilisées (normales ou tournées)
        R[(s, act, tr, cam)] = dict(f=f, all=used, sel=sel, excl=excl, info=info, r180=r180 is not None)
        b = used["box"][..., 3]
        y2[cam].append(b[np.isfinite(b)])
        ok = sel >= 0
        y2s[cam].append(b[np.where(ok)[0], sel[ok]])
    print(f"[i] {len(R)} vidéos lues (sujets {a.subjects})")
    miss = [f"S{s}A{x}T{t} cam{c}" for s in sorted(subs) for x in range(1, 12) for t in (1, 2, 3)
            for c in (1, 2) if (s, x, t, c) not in R]
    print(f"[i] vidéos absentes ({len(miss)}) : " + ", ".join(miss[:40]))
    for cam in (1, 2):
        n4 = sum(int(np.isfinite(r["all"]["box"][:, -1, 0]).sum()) for k, r in R.items() if k[3] == cam)
        nt = sum(len(r["sel"]) for k, r in R.items() if k[3] == cam)
        print(f"[i] caméra {cam} : images avec 4 détections (le maximum gardé) : {n4}/{nt}")
        nr = sum(r["r180"] for k, r in R.items() if k[3] == cam)
        nrot = sum(r["info"]["images_sujet_par_rotation"] for k, r in R.items() if k[3] == cam)
        print(f"[i] caméra {cam} : vidéos avec image tournée {nr} ; images où le sujet vient de l'image tournée : {nrot}")

    # ── 1. Chiffres ──
    for cam in (1, 2):
        if not y2[cam]:
            continue
        h, e = np.histogram(np.concatenate(y2[cam]), bins=np.arange(0, 500, 20))
        hs, _ = np.histogram(np.concatenate(y2s[cam]), bins=e)
        print(f"\n=== caméra {cam} : bas des boîtes (px) ; seuil vitre = {GLASS_Y2[cam]:.0f}")
        print(f"  {'px':>7s}   toutes  sujet choisi")
        for c, cs, lo in zip(h, hs, e[:-1]):
            mark = "  <-- seuil" if lo <= GLASS_Y2[cam] < lo + 20 else ""
            print(f"  {lo:3.0f}–{lo + 20:3.0f} : {c:7d} {cs:7d} {'#' * int(50 * c / max(h.max(), 1))}{mark}")
    for cam in (1, 2):
        V = {k: r for k, r in R.items() if k[3] == cam}
        if not V:
            continue
        print(f"\n=== caméra {cam} : {len(V)} vidéos")
        if cam == 2:
            ops = [r["info"]["operateur"] for r in V.values() if r["info"]["operateur"] is not None]
            no_op = [k for k, r in V.items() if r["info"]["operateur"] is None]
            print(f"  opérateur trouvé dans {len(ops)} vidéos ; boîte médiane {np.median(ops, 0).round().tolist() if ops else '-'}")
            print(f"  sans opérateur ({len(no_op)}) : " + ", ".join(f"S{s}A{x}T{t}" for s, x, t, _ in no_op[:30]))
        tot = sum(len(r["sel"]) for r in V.values())
        ex = sum(r["info"]["images_avec_personne_exclue"] for r in V.values())
        only = sum(r["info"]["images_seulement_exclues"] for r in V.values())
        sw = sum(r["info"]["images_sujet_pas_plus_grande"] for r in V.values())
        print(f"  images avec une personne exclue : {ex}/{tot} ; seule une personne exclue vue : {only} ; "
              f"sujet ≠ plus grande boîte : {sw}")
        bad = sorted(V.items(), key=lambda kv: -kv[1]["info"]["sujet_non_vu"])[:8]
        print("  sujet le moins vu : " + ", ".join(
            f"S{s}A{x}T{t} {100 * r['info']['sujet_non_vu']:.0f} %" for (s, x, t, _), r in bad))

    # ── 2. Images ──
    pick = [k for k in FIXED if k in R]
    if a.show:
        pick = []
        for v in a.show.split(","):
            m = re.match(r"S(\d+)A(\d+)T(\d+)c(\d)$", v.strip())
            if m and tuple(int(x) for x in m.groups()) in R:
                pick.append(tuple(int(x) for x in m.groups()))
            else:
                print(f"  {v} : vidéo inconnue, sautée")
    for cam in (1, 2) if not a.show else ():
        V = [(k, r) for k, r in R.items() if k[3] == cam and k not in pick]
        V.sort(key=lambda kv: -(kv[1]["info"]["images_seulement_exclues"] + kv[1]["info"]["images_sujet_pas_plus_grande"]))
        pick += [k for k, _ in V[:3]]
    print(f"\n=== images dans {out.resolve()}")
    for key in pick:
        s, act, tr, cam = key
        r = R[key]
        z = zdir / f"Subject{s}" / f"Activity{act}" / f"Trial{tr}" / f"Subject{s}Activity{act}Trial{tr}Camera{cam}.zip"
        nf = Path(str(r["f"]).replace("_all.npz", "_names.npy"))
        if not z.exists() or not nf.exists():
            print(f"  S{s}A{act}T{tr} caméra {cam} : zip ou noms absents, sauté")
            continue
        n = len(r["sel"])
        pres = np.isfinite(r["all"]["box"][..., 0])
        only = pres.any(1) & ~(pres & ~r["excl"]).any(1)                 # seule une personne exclue vue
        hard = np.where(only | (r["sel"] > 0))[0]                         # images où le choix a compté
        if not len(hard):
            hard = np.where(r["excl"].any(1))[0]
        fr = np.unique(np.concatenate([np.linspace(0, n - 1, 4).astype(int),
                                       hard[np.linspace(0, len(hard) - 1, 4).astype(int)] if len(hard) else []]).astype(int))
        title = f"S{s}A{act}T{tr} cam{cam}"
        img = mosaic(z, np.load(nf, allow_pickle=True), r["all"], r["sel"], r["excl"], fr, title, r["info"]["rot"])
        p = out / f"S{s}A{act}T{tr}_cam{cam}.jpg"
        cv2.imwrite(str(p), img, [cv2.IMWRITE_JPEG_QUALITY, 85])
        print(f"  {p.name}")


if __name__ == "__main__":
    main()
