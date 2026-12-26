"""
flt/imu_calib.py — grandeurs du tronc indépendantes du montage des capteurs (16/10/2026).

Problème : le capteur de ceinture n'est pas monté dans le même sens d'un sujet à l'autre
(gravité sur +y chez certains, −y chez d'autres, jusqu'à 152° d'écart ; tools/check_imu_orientation.py).
Les normes |a|, |ω| corrigent ce piège mais perdent l'inclinaison du tronc.

Calibration (comme au moment où l'on pose le capteur sur la personne) : pour chaque sujet, on prend
l'accélération moyenne des CALIB_S premières secondes de son ADL « debout » (activité 7, premier essai
disponible) ; sa direction u est la verticale du tronc dans le repère du capteur. Aucune donnée de
l'essai évalué n'est utilisée (sauf pour l'ADL « debout » elle-même, dont seules les 2 premières
secondes servent, sans label).

Grandeurs par frame (a en g, ω en °/s, comme dans le CSV) :
  a_vert  = a · u                      accélération le long du tronc (≈ 1 debout)
  a_horiz = |a − (a · u) u|            accélération perpendiculaire au tronc
  tilt    = angle(a, u) en degrés      inclinaison du tronc (≈ 0 debout, ≈ 90 allongé)
  w_axe   = |ω · u|                    rotation autour de l'axe du tronc (se tourner)
  w_perp  = |ω − (ω · u) u|            rotation hors de l'axe du tronc (basculer)
Toutes ne dépendent ni du sens de montage ni de l'orientation du capteur autour du tronc.

Côté caméra (même règle de calibration) : angle du tronc dans l'image (vecteur hanches → épaules)
par rapport à son angle debout du même sujet.
"""

import numpy as np

CALIB_S = 2.0
FPS = 30
STAND = 7
SITES = ["Ankle", "RightPocket", "Belt", "Neck", "Wrist"]
CALIB_FEATS = ("a_vert", "a_horiz", "tilt", "w_axe", "w_perp")


def calib_segments(videos):
    """Pour chaque sujet : (début, fin) en frames de la base des CALIB_S premières secondes
    de son premier essai « debout »."""
    out = {}
    v7 = videos[videos.activity == STAND].sort_values(["subject", "trial"])
    for s, g in v7.groupby("subject"):
        v = g.iloc[0]
        o = int(v.offset)
        out[int(s)] = (o, o + min(int(v.n_frames), int(round(CALIB_S * FPS))))
    return out


def frame_subject(videos, n_frames):
    sub = np.full(n_frames, -1, dtype=np.int32)
    for _, v in videos.iterrows():
        sub[int(v.offset):int(v.offset) + int(v.n_frames)] = int(v.subject)
    return sub


def subject_up(frames_imu, videos, site="Belt"):
    """Direction unitaire u (repère capteur) de l'accélération moyenne debout, par sujet."""
    b = SITES.index(site) * 6
    ups = {}
    for s, (i0, i1) in calib_segments(videos).items():
        a = frames_imu[i0:i1, b:b + 3].astype(np.float64)
        a = a[np.isfinite(a).all(1)]
        if len(a):
            m = a.mean(0)
            ups[s] = m / np.linalg.norm(m)
    return ups


def calib_features(frames_imu, videos, site="Belt"):
    """(F, 5) : a_vert, a_horiz, tilt, w_axe, w_perp ; NaN là où l'IMU manque ou si le sujet n'a pas d'essai debout."""
    b = SITES.index(site) * 6
    a = frames_imu[:, b:b + 3].astype(np.float64)
    w = frames_imu[:, b + 3:b + 6].astype(np.float64)
    sub = frame_subject(videos, len(frames_imu))
    ups = subject_up(frames_imu, videos, site)
    U = np.full((len(frames_imu), 3), np.nan)
    for s, u in ups.items():
        U[sub == s] = u
    av = (a * U).sum(1)
    ah = np.linalg.norm(a - av[:, None] * U, axis=1)
    na = np.linalg.norm(a, axis=1)
    tilt = np.degrees(np.arccos(np.clip(av / np.where(na > 0, na, np.nan), -1, 1)))
    wv = (w * U).sum(1)
    wp = np.linalg.norm(w - wv[:, None] * U, axis=1)
    return np.stack([av, ah, tilt, np.abs(wv), wp], 1).astype(np.float32)


def camera_trunk_angle(K):
    """Angle (°) du vecteur hanches → épaules par rapport à la verticale de l'image (y vers le bas).
    K : (F, 13, 2), NaN si joint manquant. 0 = tronc vertical, 90 = horizontal."""
    sh = K[:, [1, 2]].mean(1)
    hp = K[:, [7, 8]].mean(1)
    d = sh - hp
    return np.degrees(np.arctan2(np.abs(d[:, 0]), -d[:, 1]))


def camera_tilt(K, videos):
    """Écart de l'angle du tronc à son angle debout du même sujet (même calibration que l'IMU)."""
    ang = camera_trunk_angle(K.astype(np.float64))
    sub = frame_subject(videos, len(K))
    out = np.full(len(K), np.nan)
    for s, (i0, i1) in calib_segments(videos).items():
        ref = np.nanmedian(ang[i0:i1]) if np.isfinite(ang[i0:i1]).any() else np.nan
        out[sub == s] = np.abs(ang[sub == s] - ref)
    return out
