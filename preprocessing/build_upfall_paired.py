#!/usr/bin/env python3
"""
preprocessing/build_upfall_paired.py  (v5 : labels natifs, keypoints bruts, choix du sujet, traitement causal)
--------------------------------------------------------------------------------------------
Construit la base appariée 2D (caméra 1 et/ou 2) / IMU d'UP-Fall.

Principes
  - Labels : tag natif d'UP-Fall (dernière colonne du CSV).
      essai de chute (activité 1–5) : tag = n° d'activité → transitoire (0),
                                      tag 11 après la chute → au sol (1), reste → stable (−1)
      ADL (activité 6–11)           : stable (−1)
  - Horloge réelle : horodatage de chaque ligne du CSV.
  - Keypoints : sortie BRUTE de YOLO (extract_upfall_keypoints.py, pixels), pas
    les `keypoints_norm` de RESTCON (centrés sur le torse image par image, ce qui efface
    le déplacement du corps) ni ses `keypoints_clean` (interpolation et rejet d'aberrants
    sur toute la vidéo, donc avec des frames futures). La normalisation (torse ou image) se choisit à
    l'entraînement (flt/data.py).
      * sujet choisi parmi toutes les détections (*_all.npz) par flt/subject.py :
        passants derrière la vitre (caméra 1) et opérateur assis (caméra 2) exclus,
        puis suivi image à image ; si seule une autre personne est vue → sujet non vu ;
      * un joint à (0, 0) = joint non vu par YOLO → manquant ;
      * temps des images : fichier *_names.npy (noms d'images = horodatages) s'il existe,
        sinon ligne k du CSV = image k (exige le même nombre).
  - Rééchantillonnage 30 Hz CAUSAL pour tout (keypoints, IMU, labels) : maintien de la
    dernière valeur connue (≤ t). Une valeur plus vieille que --max_gap_imu (IMU) ou
    --max_gap_2d (par joint) est manquante. Aucune frame future n'entre dans l'entrée,
    sinon l'avance mesurée serait gonflée.
  - Validité PAR SOURCE (IMU, caméra 1, caméra 2) : une fenêtre est valide pour une source
    si cette source est valide sur toute la fenêtre (win_ok.npy, une colonne par source).
    Chaque estimateur s'entraîne sur ses fenêtres valides ; à l'évaluation, là où sa source
    ne voit rien, il ne peut pas alerter (comme en vrai). Ainsi, une chute que la caméra 1
    perd de vue reste dans l'évaluation des autres capteurs, et compte comme manquée pour elle.
  - Un essai est exclu si une caméra ne couvre pas la durée du CSV (à 1 s près).
  - Événements par vidéo (frames 30 Hz) : onset, fall_end, fallen, acc_peak (impact
    physique = pic de |a| de --impact_site entre l'onset et 0,5 s après le début de « au sol »).

Sorties dans --out :
  frames_2d_cam{c}.npy (F,13,2) pixels | frames_imu.npy (F,30)
  frame_label.npy (F,) int8 | frame_risk.npy (F,) float32
  win_start.npy (N,) int64 | win_video.npy (N,) | win_end.npy (N,) | win_y.npy (N,)
  videos.csv | decalage_ancien_pipeline.csv | meta.json

Usage (depuis fall-lead-time) :
    python3 preprocessing/build_upfall_paired.py --cameras 1,2 --T 15 --out data/upfall_T15
    (données : data/raw/upfall_csv/ et data/raw/upfall_keypoints/)
"""

import argparse
import json
import re
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd

FPS = 30
SITES = ["Ankle", "RightPocket", "Belt", "Neck", "Wrist"]
PER_SITE = ["acc_x", "acc_y", "acc_z", "gyr_x", "gyr_y", "gyr_z", "lux"]
IMU_CH = ["acc_x", "acc_y", "acc_z", "gyr_x", "gyr_y", "gyr_z"]
CHANNELS = [f"{s}_{c}" for s in SITES for c in IMU_CH]          # 30 canaux
FALL_ACTIVITIES = {1, 2, 3, 4, 5}
LAYING_TAG = 11
FILE_RE = re.compile(r"^Subject(\d+)Activity(\d+)Trial(\d+)\.csv$", re.I)
TS_RE = re.compile(r"(\d{4}-\d{2}-\d{2})[T_ ](\d{2})[_:\-](\d{2})[_:\-](\d{2}(?:\.\d+)?)")


sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from flt.risk import build_risk_ramp  # noqa: E402  (copie exacte de RESTCON)
from flt.subject import choose_subject  # noqa: E402


# ── Lecture du CSV ───────────────────────────────────────────────────────────

def build_names(n_cols):
    names = ["time"]
    for s in SITES:
        names += [f"{s}_{p}" for p in PER_SITE]
    names += ["brain"] + [f"ir{i}" for i in range(1, 7)]
    names += ["subject", "activity", "trial"]
    names += [f"tag{i}" for i in range(max(0, n_cols - len(names)))]
    return names[:n_cols]


def header_ok(path):
    """En-têtes désalignés : on vérifie que chaque site est à la colonne supposée."""
    with open(path, encoding="utf-8", errors="replace") as f:
        h = f.readline().strip().split(",")
    for i, s in enumerate(SITES):
        j = 1 + i * len(PER_SITE)
        if j >= len(h) or h[j].strip() != f"{s}Accelerometer":
            return False
    return True


def load_csv(path):
    """t (s depuis la 1re ligne), t0 absolu, IMU (n,30), tags (n,), ou None."""
    try:
        df = pd.read_csv(path, skiprows=2, header=None, low_memory=False)
    except pd.errors.EmptyDataError:
        return None
    if df.shape[1] < 1 + len(SITES) * len(PER_SITE) + 1:
        return None
    df.columns = build_names(df.shape[1])
    t = pd.to_datetime(df["time"], errors="coerce")
    if t.isna().any() or len(t) < 2:
        return None
    t0 = t.iloc[0]
    tt = (t - t0).dt.total_seconds().to_numpy()
    v = df[CHANNELS].apply(pd.to_numeric, errors="coerce").to_numpy(float)
    tag = pd.to_numeric(df[df.columns[-1]], errors="coerce").to_numpy()
    return tt, t0, v, tag


def parse_image_times(names, t0):
    """Noms d'images → secondes depuis t0 (début du CSV), ou None si non lisibles."""
    out = []
    for n in names:
        m = TS_RE.search(str(n))
        if not m:
            return None
        ts = pd.Timestamp(f"{m.group(1)}T{m.group(2)}:{m.group(3)}:{m.group(4)}")
        out.append((ts - t0).total_seconds())
    return np.asarray(out)


# ── Labels natifs ────────────────────────────────────────────────────────────

def image_labels(tag, activity):
    lab = np.full(len(tag), -1, dtype=np.int8)
    if activity not in FALL_ACTIVITIES:
        return lab
    is_fall = tag == activity
    lab[is_fall] = 0
    if is_fall.any():
        first = np.argmax(is_fall)
        lab[(np.arange(len(tag)) > first) & (tag == LAYING_TAG)] = 1
    return lab


# ── Rééchantillonnage causal ─────────────────────────────────────────────────

def target_grid(t_end):
    return np.arange(int(np.floor(t_end * FPS + 1e-9)) + 1) / FPS


def zoh(t_src, x, t_dst, max_gap):
    """Maintien causal colonne par colonne : dernière valeur valide à t' ≤ t,
    NaN si t − t' > max_gap ou si aucune valeur avant t."""
    x = x.reshape(len(t_src), -1).astype(float)
    out = np.full((len(t_dst), x.shape[1]), np.nan, dtype=np.float32)
    for c in range(x.shape[1]):
        ok = np.isfinite(x[:, c])
        if not ok.any():
            continue
        ts, xs = t_src[ok], x[ok, c]
        j = np.searchsorted(ts, t_dst + 1e-9, side="right") - 1
        good = j >= 0
        jj = np.clip(j, 0, None)
        good &= (t_dst - ts[jj]) <= max_gap + 1e-9
        out[good, c] = xs[jj[good]]
    return out


def zoh_labels(t_src, lab, t_dst):
    j = np.clip(np.searchsorted(t_src, t_dst + 1e-9, side="right") - 1, 0, len(t_src) - 1)
    return lab[j].astype(np.int8)


def first_span_end(labels, value=0):
    idx = np.where(labels == value)[0]
    if not len(idx):
        return -1
    e = idx[0]
    while e < len(labels) and labels[e] == value:
        e += 1
    return int(e)


# ── Keypoints d'une caméra ───────────────────────────────────────────────────

def load_camera(kdir, s_, act, tr, cam, t_csv, t0, st, use_r180=True):
    """Keypoints bruts du SUJET (n,13,2) avec joints non vus → NaN, et temps des images.
    Le sujet est choisi parmi toutes les détections (<stem>_all.npz) par flt/subject.py :
    passants derrière la vitre (caméra 1) et opérateur assis (caméra 2) exclus."""
    stem = f"Subject{s_}_Activity{act}_Trial{tr}_Subject{s_}Activity{act}Trial{tr}Camera{cam}"
    af = kdir / f"{stem}_all.npz"
    if not af.exists():
        st[f"excl_cam{cam}_sans_keypoints"] += 1
        return None
    rf = kdir / f"{stem}_r180.npz"
    use = use_r180 and rf.exists()
    k, _, _, info = choose_subject(np.load(af), cam, np.load(rf) if use else None)
    st[f"cam{cam}_videos_avec_image_tournee"] += rf.exists()
    st[f"cam{cam}_images_sujet_par_image_tournee"] += info["images_sujet_par_rotation"]
    st[f"cam{cam}_images_avec_personne_exclue"] += info["images_avec_personne_exclue"]
    st[f"cam{cam}_images_seulement_personne_exclue"] += info["images_seulement_exclues"]
    if cam == 2:
        st["cam2_videos_avec_operateur"] += info["operateur"] is not None
    nf = kdir / f"{stem}_names.npy"
    t_img = parse_image_times(np.load(nf, allow_pickle=True), t0) if nf.exists() else None
    if t_img is not None and len(t_img) == len(k):
        st[f"cam{cam}_temps_par_noms_images"] += 1
    elif len(k) == len(t_csv):
        t_img = t_csv
        st[f"cam{cam}_temps_par_lignes_csv"] += 1
    else:
        st[f"excl_cam{cam}_horloge_inconnue"] += 1
        return None
    if np.any(np.diff(t_img) < 0):
        st[f"excl_cam{cam}_temps_non_monotone"] += 1
        return None
    if t_img[0] > 1.0 or t_img[-1] < t_csv[-1] - 1.0:          # ex. S4A1T1 caméra 2 : 0 → 3,2 s sur 9,9 s
        st[f"excl_cam{cam}_couverture_incomplete"] += 1
        return None
    # contrôle : si la caméra a autant d'images que de lignes CSV, écart entre les deux horloges
    dt_csv = float(np.max(np.abs(t_img - t_csv))) * 1000 if (nf.exists() and len(k) == len(t_csv)) else np.nan
    zero = (k == 0).all(-1)                         # joint non vu (YOLO met 0, 0)
    k[zero] = np.nan
    no_person = np.isnan(k).all(axis=(1, 2))
    return dict(k=k, t=t_img, dt_csv=dt_csv, no_person=float(no_person.mean()),
                joint_missing=float(np.isnan(k[..., 0])[~no_person].mean()) if (~no_person).any() else 1.0)


# ── Principal ────────────────────────────────────────────────────────────────

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sensor_dir", type=Path, default=Path("data/raw/upfall_csv"))
    ap.add_argument("--kpts_dir", type=Path, default=Path("data/raw/upfall_keypoints"),
                    help="keypoints BRUTS (extract_upfall_keypoints.py)")
    ap.add_argument("--cameras", default="1", help="'1', '2' ou '1,2'")
    ap.add_argument("--T", type=int, default=15)
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--max_gap_imu", type=float, default=0.25)
    ap.add_argument("--max_gap_2d", type=float, default=0.5,
                    help="âge maximal (s) d'un joint maintenu avant qu'il soit compté manquant")
    ap.add_argument("--max_nan", type=float, default=1.01,
                    help="vidéo exclue si la personne n'est pas détectée sur plus de cette part des images "
                         "(désactivé par défaut : perdre la personne de vue fait partie du résultat)"),
    ap.add_argument("--impact_site", default="Belt", choices=SITES)
    ap.add_argument("--sans_rotation", action="store_true",
                    help="ignore les détections de l'image tournée (_r180.npz), pour mesurer leur apport")
    a = ap.parse_args()
    cams = [int(c) for c in a.cameras.split(",")]
    sensor_dir = a.sensor_dir.expanduser().resolve()
    kdir = a.kpts_dir.expanduser().resolve()
    out = a.out.expanduser().resolve()
    T = a.T
    acc_cols = [CHANNELS.index(f"{a.impact_site}_acc_{k}") for k in "xyz"]

    found = defaultdict(list)
    for p in sensor_dir.rglob("*.csv"):
        m = FILE_RE.match(p.name)
        if m:
            found[tuple(int(x) for x in m.groups())].append(p)
    print(f"[i] {len(found)} essais trouvés sous {sensor_dir}")
    print(f"[i] keypoints bruts : {kdir} | caméras {cams}")

    st = defaultdict(int)
    F2 = {c: [] for c in cams}
    FI, FL, FR = [], [], []
    W_start, W_vid, W_end, W_y, W_ok = [], [], [], [], []
    # validité par source ; l'IMU aussi PAR SITE : un estimateur ceinture ne doit pas perdre une
    # fenêtre parce que le capteur du poignet a un trou (13/10/2026)
    SRC = ["imu"] + [f"imu_{s}" for s in SITES] + [f"cam{c}" for c in cams]
    vrows, shifts = [], []
    offset = 0

    for key in sorted(found):
        s_, act, tr = key
        if len(found[key]) > 1:
            st["excl_csv_en_double"] += 1
            continue
        path = found[key][0]
        if not header_ok(path):
            st["excl_entete_inattendue"] += 1
            continue
        r = load_csv(path)
        if r is None:
            st["excl_csv_vide_ou_illisible"] += 1
            continue
        t, t0, v, tag = r
        if np.any(np.diff(t) < 0):
            st["excl_temps_non_monotone"] += 1
            continue
        lab_img = image_labels(tag, act)
        if act in FALL_ACTIVITIES and not (lab_img == 0).any():
            st["excl_chute_sans_tag_de_chute"] += 1
            continue
        camd = {}
        for c in cams:
            d = load_camera(kdir, s_, act, tr, c, t, t0, st, use_r180=not a.sans_rotation)
            if d is None:
                break
            if d["no_person"] > a.max_nan:
                st[f"excl_cam{c}_trop_peu_de_detections"] += 1
                d = None
                break
            camd[c] = d
        if len(camd) != len(cams):
            continue

        if (lab_img == 0).any():
            i0 = int(np.argmax(lab_img == 0))
            shifts.append(dict(trial=f"S{s_}A{act}T{tr}", activity=act,
                               decalage_ms=1000 * (i0 / 18.0 - t[i0])))
        st["timestamps_csv_dupliques"] += len(t) - len(np.unique(t))

        t_dst = target_grid(t[-1])
        labels = zoh_labels(t, lab_img, t_dst)
        risk = build_risk_ramp(labels).astype(np.float32)
        I = zoh(t, v, t_dst, a.max_gap_imu)
        bad = {"imu": np.isnan(I).any(1)}
        for si, sname in enumerate(SITES):
            bad[f"imu_{sname}"] = np.isnan(I[:, si * len(IMU_CH):(si + 1) * len(IMU_CH)]).any(1)
        K = {}
        for c in cams:
            K[c] = zoh(camd[c]["t"], camd[c]["k"], t_dst, a.max_gap_2d).reshape(len(t_dst), 13, 2)
            bad[f"cam{c}"] = np.isnan(K[c]).reshape(len(t_dst), -1).any(1)

        ends = np.arange(T - 1, len(t_dst))
        okm = np.zeros((len(ends), len(SRC)), bool)
        for j, sname in enumerate(SRC):
            cs = np.concatenate([[0], np.cumsum(bad[sname])])
            okm[:, j] = (cs[ends + 1] - cs[ends + 1 - T]) == 0
            st[f"fenetres_invalides_{sname}"] += int((~okm[:, j]).sum())
        keep = okm.any(1)
        ends, okm = ends[keep], okm[keep]
        if not len(ends):
            st["excl_aucune_fenetre_valide"] += 1
            continue

        on = int(np.argmax(labels == 0)) if (labels == 0).any() else -1
        fallen = int(np.argmax(labels == 1)) if (labels == 1).any() else -1
        fe = first_span_end(labels, 0)
        pk, pk_s = -1, np.nan
        if on >= 0:
            mag = np.sqrt(np.nansum(v[:, acc_cols] ** 2, axis=1))
            t_hi = (fallen / FPS + 0.5) if fallen >= 0 else t[-1]
            w = (t >= on / FPS - 1e-9) & (t <= t_hi) & np.isfinite(v[:, acc_cols]).all(1)
            if w.any():
                pk_s = float(t[w][np.argmax(mag[w])])
                pk = int(min(round(pk_s * FPS), len(t_dst) - 1))

        vid = len(vrows)
        for c in cams:
            F2[c].append(K[c].astype(np.float32))
        FI.append(I)
        FL.append(labels)
        FR.append(risk)
        W_start.append(offset + ends - T + 1)
        W_vid.append(np.full(len(ends), vid, dtype=np.int32))
        W_end.append(ends.astype(np.int32))
        W_y.append(labels[ends])
        W_ok.append(okm)
        row = dict(vid=vid, subject=s_, activity=act, trial=tr, fall=act in FALL_ACTIVITIES,
                   offset=offset, n_frames=len(t_dst), duration_s=float(t[-1]),
                   rate_hz=float((len(t) - 1) / t[-1]), onset=on, fall_end=fe,
                   fallen=fallen, acc_peak=pk, acc_peak_s=pk_s, n_windows=len(ends), first_window_end=int(ends[0]))
        for j, sname in enumerate(SRC):
            e = ends[okm[:, j]]
            row[f"{sname}_n_fenetres"] = len(e)
            # la source voit-elle la chute ? au moins une fenêtre valide finissant entre l'onset et l'impact
            row[f"{sname}_voit_la_chute"] = bool(on >= 0 and pk > on and ((e >= on) & (e < pk)).any()) if on >= 0 else np.nan
        for c in cams:
            row[f"cam{c}_sans_personne"] = camd[c]["no_person"]
            row[f"cam{c}_joints_manquants"] = camd[c]["joint_missing"]
            row[f"cam{c}_ecart_csv_ms"] = camd[c]["dt_csv"]
        vrows.append(row)
        offset += len(t_dst)

    out.mkdir(parents=True, exist_ok=True)
    for c in cams:
        np.save(out / f"frames_2d_cam{c}.npy", np.concatenate(F2[c]).astype(np.float32))
    np.save(out / "frames_imu.npy", np.concatenate(FI).astype(np.float32))
    np.save(out / "frame_label.npy", np.concatenate(FL).astype(np.int8))
    np.save(out / "frame_risk.npy", np.concatenate(FR).astype(np.float32))
    np.save(out / "win_start.npy", np.concatenate(W_start).astype(np.int64))
    np.save(out / "win_video.npy", np.concatenate(W_vid))
    np.save(out / "win_end.npy", np.concatenate(W_end))
    np.save(out / "win_y.npy", np.concatenate(W_y).astype(np.int8))
    np.save(out / "win_ok.npy", np.concatenate(W_ok))
    V = pd.DataFrame(vrows)
    V.to_csv(out / "videos.csv", index=False)
    pd.DataFrame(shifts).to_csv(out / "decalage_ancien_pipeline.csv", index=False)
    meta = dict(T=T, fps=FPS, cameras=cams, win_ok_cols=SRC, channels=CHANNELS, sites=SITES,
                impact_site=a.impact_site, max_gap_imu_s=a.max_gap_imu, max_gap_2d_s=a.max_gap_2d,
                max_nan=a.max_nan, sans_rotation=a.sans_rotation, labels="UP-Fall natifs (dernière colonne CSV)",
                keypoints=str(kdir), resampling="maintien causal (ZOH)", stats=dict(st))
    json.dump(meta, open(out / "meta.json", "w"), indent=2)

    # ── Rapport ──
    ywin = np.concatenate(W_y)
    falls = V[V.fall]
    print(f"\n=== {len(V)} vidéos ({len(falls)} chutes, {len(V) - len(falls)} ADL), "
          f"{V.subject.nunique()} sujets, {len(ywin)} fenêtres "
          f"(stable {(ywin == -1).sum()}, transitoire {(ywin == 0).sum()}, au sol {(ywin == 1).sum()})")
    adl_h = V.loc[~V.fall, "duration_s"].sum() / 3600
    print(f"    durée d'ADL : {adl_h:.2f} h (dont marche : {V.loc[V.activity == 6, 'duration_s'].sum() / 3600:.2f} h)")
    print(f"    cadence réelle : médiane {V.rate_hz.median():.1f} Hz [{V.rate_hz.min():.1f} – {V.rate_hz.max():.1f}]")
    for c in cams:
        print(f"    caméra {c} : personne non détectée {100 * V[f'cam{c}_sans_personne'].mean():.1f} % des images, "
              f"joints manquants {100 * V[f'cam{c}_joints_manquants'].mean():.1f} % (quand la personne est vue)")
        e = V[f"cam{c}_ecart_csv_ms"].dropna()
        if len(e):
            print(f"      noms d'images vs lignes CSV ({len(e)} vidéos de même longueur) : "
                  f"écart max médian {e.median():.0f} ms, pire {e.max():.0f} ms")
    print("\n=== exclusions et contrôles ===")
    for k in sorted(st):
        print(f"  {k:40s} {st[k]}")
    f = falls[(falls.onset >= 0)]
    if len(f):
        ok = f.acc_peak >= 0
        print(f"\n=== chutes avec début de chute taggé : {len(f)} / {len(falls)}")
        print(f"  impact physique trouvé : {int(ok.sum())}")
        g = f[ok & (f.fallen >= 0)]
        print(f"  début de chute → pic |a| ({a.impact_site}) : médiane "
              f"{1000 * ((g.acc_peak - g.onset) / FPS).median():.0f} ms")
        d = 1000 * (g.fallen - g.acc_peak) / FPS
        print(f"  pic |a| → début « au sol » (tag 11)   : médiane {d.median():.0f} ms "
              f"[IQR {d.quantile(.25):.0f}, {d.quantile(.75):.0f}]")
        cens = (f.first_window_end >= f.onset).mean()
        print(f"  chutes sans fenêtre finissant avant le début de chute : {100 * cens:.0f} %")
        for sname in SRC:
            vu = f[f"{sname}_voit_la_chute"].astype(float)
            print(f"  {sname:5s} : voit la chute (fenêtre valide entre début de chute et impact) "
                  f"dans {100 * vu.mean():.0f} % des chutes ({int(vu.sum())}/{len(vu)})")
    if shifts:
        d = pd.DataFrame(shifts).decalage_ms
        print(f"\n[i] ancien pipeline (n/18) au début de chute : décalage médian {d.median():+.0f} ms, "
              f"|.| > 33 ms pour {(d.abs() > 33.3).sum()} chutes sur {len(d)}, max {d.abs().max():.0f} ms")
    print(f"\n[i] sortie : {out}")


if __name__ == "__main__":
    main()
