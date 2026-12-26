"""
flt/data.py
--------------
Lecture de la base produite par preprocessing/build_upfall_paired.py (stockage
par frames) et construction des fenêtres à la volée.

  - Découpage PAR SUJET. Défaut : test 2, 4, 15, 16 / validation 11 / train = reste.
  - Entrée (« spec ») :
      2D  : caméra 1 (côté) ou 2 (face), keypoints bruts en pixels, normalisés :
              torso : centrés sur le torse image par image (comme RESTCON) ;
              image : position gardée, standardisée (x, y) avec les stats du train ;
      IMU : sites choisis (6 canaux par site), standardisés avec les stats du train,
            présentés en (T, 1, C) à FallDetectionModel.
  - Cibles par frame : ramp (rampe RESTCON), binary (label ≥ 0), binary_fallen (label = 1).
  - Mêmes fenêtres pour tous les estimateurs (filtrage fait par le builder).
"""

import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset

SITES = ["Ankle", "RightPocket", "Belt", "Neck", "Wrist"]
# ramp_impact (17/10/2026) : la rampe de RESTCON monte jusqu'au tag « au sol », qui arrive ~0,9 s APRÈS
# l'impact physique (vérifié par la caméra, tools/check_ramp_timing.py) : à l'impact elle ne vaut que 0,5,
# et elle vaut 1 une fois couché (le modèle apprend « couché = danger »). ramp_impact garde une rampe
# continue mais ancrée sur l'impact physique : 0 avant le début de chute, 0 → 1 du début de chute à
# l'impact (pic |a|), puis frames IGNORÉES dans la perte (NaN) jusqu'à la fin de la vidéo de chute.
TARGETS = ("ramp", "ramp_impact", "binary", "binary_fallen", "falling")
# Entrées IMU (14/10/2026). Le capteur n'est pas monté dans le même sens d'un sujet à l'autre
# (ceinture debout : y ≈ +0,9 g chez certains, −0,9 g chez d'autres ; tools/check_imu_orientation.py).
# « norm » = |a| et |ω| par site, indépendants du sens de montage.
# « calib » (16/10/2026) = grandeurs du tronc après calibration debout par sujet (flt/imu_calib.py) :
#   a_vert, a_horiz, inclinaison, rotation autour du tronc, rotation hors du tronc, par site.
IMU_FEATS = ("raw", "norm", "calib")
# Normalisation des keypoints :
#   image  : position dans l'image gardée (standardisée sur le train) ;
#   torso  : centrage sur le torse image par image (comme RESTCON) : efface position ET descente ;
#   window : centrage sur le torse de la PREMIÈRE frame de la fenêtre (15/10/2026) : efface la position
#            absolue dans la pièce mais garde le déplacement du corps pendant la fenêtre (descente).
#            Sert à tester si le modèle « image » utilise un raccourci de position (lieu des essais de chute).
KPTS_NORMS = ("image", "torso", "window")
DEFAULT_TEST = (2, 4, 15, 16)
DEFAULT_VAL = (11,)
LSHOULDER, RSHOULDER, LHIP, RHIP = 1, 2, 7, 8      # indices après sélection des 13 joints (RESTCON)


def parse_subjects(s):
    if s is None or s == "":
        return ()
    return tuple(sorted(int(x) for x in str(s).split(",") if x.strip()))


def parse_sites(s):
    if s in (None, "", "all"):
        return list(SITES)
    out = list(s) if isinstance(s, (list, tuple)) else [x.strip() for x in s.split(",") if x.strip()]
    bad = [x for x in out if x not in SITES]
    if bad:
        raise ValueError(f"sites inconnus {bad} ; choix : {SITES}")
    return [x for x in SITES if x in out]


def site_columns(sites):
    return [SITES.index(s) * 6 + k for s in sites for k in range(6)]


def imu_inputs(frames_imu, sites, feats="raw"):
    """(F, C) non standardisé : 6 canaux bruts par site, ou |a| et |ω| par site."""
    if feats == "raw":
        return frames_imu[:, site_columns(sites)]
    if feats == "norm":
        out = []
        for s in sites:
            b = SITES.index(s) * 6
            out.append(np.linalg.norm(frames_imu[:, b:b + 3], axis=1))
            out.append(np.linalg.norm(frames_imu[:, b + 3:b + 6], axis=1))
        return np.stack(out, 1).astype(np.float32)
    if feats == "calib":
        raise ValueError("imu_feats calib : utiliser Pool.imu_feature_frames (il faut les vidéos)")
    raise ValueError(f"imu_feats inconnu : {feats} ; choix : {IMU_FEATS}")


def torso_center(k):
    return (k[:, LSHOULDER] + k[:, RSHOULDER] + k[:, LHIP] + k[:, RHIP]) / 4.0


class Pool:
    """Base complète en mémoire (quelques dizaines de Mo pour UP-Fall)."""

    def __init__(self, data_dir):
        d = Path(data_dir).expanduser().resolve()
        self.dir = d
        self.meta = json.load(open(d / "meta.json"))
        self.T = int(self.meta["T"])
        self.cameras = [int(c) for c in self.meta.get("cameras", [1])]
        self.frames_2d = {c: np.load(d / f"frames_2d_cam{c}.npy") for c in self.cameras}
        self.frames_imu = np.load(d / "frames_imu.npy")
        self.label = np.load(d / "frame_label.npy")
        self.risk = np.load(d / "frame_risk.npy")
        self.win_start = np.load(d / "win_start.npy")
        self.win_video = np.load(d / "win_video.npy")
        self.win_end = np.load(d / "win_end.npy")
        self.win_y = np.load(d / "win_y.npy")
        ok_f = d / "win_ok.npy"
        self.win_ok_cols = self.meta.get("win_ok_cols", ["imu"] + [f"cam{c}" for c in self.cameras])
        self.win_ok = np.load(ok_f) if ok_f.exists() else np.ones((len(self.win_y), len(self.win_ok_cols)), bool)
        self.videos = pd.read_csv(d / "videos.csv")
        assert (self.videos.vid.to_numpy() == np.arange(len(self.videos))).all()
        self.win_subject = self.videos.subject.to_numpy()[self.win_video]
        self._cache = {}

    def split_indices(self, test_subjects=DEFAULT_TEST, val_subjects=DEFAULT_VAL):
        test_s, val_s = set(test_subjects), set(val_subjects)
        if test_s & val_s:
            raise ValueError(f"sujets à la fois en test et en validation : {sorted(test_s & val_s)}")
        te = np.isin(self.win_subject, list(test_s))
        va = np.isin(self.win_subject, list(val_s))
        out = {"train": np.where(~(te | va))[0], "validation": np.where(va)[0], "test": np.where(te)[0]}
        for k, v in out.items():
            if not len(v):
                raise ValueError(f"ensemble {k} vide (sujets test {sorted(test_s)}, val {sorted(val_s)})")
        return out

    def source_mask(self, modality, camera=1, sites="all"):
        """Fenêtres valides pour la source de l'estimateur (IMU, sur les sites choisis, ou caméra c)."""
        if modality != "imu":
            return self.win_ok[:, self.win_ok_cols.index(f"cam{int(camera)}")]
        cols = [f"imu_{s}" for s in parse_sites(sites)]
        if all(c in self.win_ok_cols for c in cols):          # base ≥ 13/10/2026 : validité par site
            return self.win_ok[:, [self.win_ok_cols.index(c) for c in cols]].all(1)
        return self.win_ok[:, self.win_ok_cols.index("imu")]  # base plus ancienne : tous les sites

    def restrict(self, split, modality, camera=1, sites="all"):
        m = self.source_mask(modality, camera, sites)
        return {k: v[m[v]] for k, v in split.items()}

    def imu_feature_frames(self, sites, feats):
        """Entrée IMU non standardisée pour toute la base (F, C), mise en cache."""
        key = ("imu", tuple(sites), feats)
        if key not in self._cache:
            if feats == "calib":
                from .imu_calib import calib_features
                x = np.concatenate([calib_features(self.frames_imu, self.videos, s) for s in sites], 1)
            else:
                x = imu_inputs(self.frames_imu, sites, feats)
            self._cache[key] = np.asarray(x, dtype=np.float32)
        return self._cache[key]

    def frame_index(self, win_idx):
        return self.win_start[win_idx][:, None] + np.arange(self.T)[None, :]

    # ── entrées ──

    def make_spec(self, modality, train_win, camera=1, kpts_norm="image", sites="all", imu_feats="raw"):
        """Tout ce qu'il faut pour reconstruire l'entrée ; stats calculées sur les
        frames couvertes par les fenêtres du train, stockées dans le checkpoint."""
        f = np.unique(self.frame_index(train_win))
        if modality == "imu":
            sites = parse_sites(sites)
            x = self.imu_feature_frames(sites, imu_feats)[f].astype(np.float64)
            x = x[np.isfinite(x).all(1)]
            return dict(modality="imu", sites=sites, cols=site_columns(sites), imu_feats=imu_feats,
                        n_channels=x.shape[1], mean=x.mean(0).tolist(), std=(x.std(0) + 1e-8).tolist())
        if camera not in self.cameras:
            raise ValueError(f"caméra {camera} absente de la base (caméras : {self.cameras})")
        if kpts_norm not in KPTS_NORMS:
            raise ValueError(kpts_norm)
        spec = dict(modality="2d", camera=int(camera), kpts_norm=kpts_norm, n_channels=None)
        if kpts_norm == "image":
            x = self.frames_2d[camera][f].reshape(-1, 2).astype(np.float64)
            spec.update(mean=x.mean(0).tolist(), std=(x.std(0) + 1e-8).tolist())
        elif kpts_norm == "window":
            rng = np.random.default_rng(0)
            w = rng.choice(train_win, size=min(20000, len(train_win)), replace=False)
            x = self._window_rel(w, camera).reshape(-1, 2).astype(np.float64)
            spec.update(mean=x.mean(0).tolist(), std=(x.std(0) + 1e-8).tolist())
        return spec

    def _window_rel(self, win_idx, camera):
        """Keypoints de chaque fenêtre moins le centre du torse de sa première frame (W, T, 13, 2)."""
        k = self.frames_2d[camera][self.frame_index(win_idx)]
        c = torso_center(k[:, 0])
        return k - c[:, None, None, :]

    def frame_features(self, spec):
        """Entrée par frame (F, N, C) pour toute la base, mise en cache."""
        key = json.dumps(spec, sort_keys=True)
        if key not in self._cache:
            if spec["modality"] == "imu":
                raw = self.imu_feature_frames(spec["sites"], spec.get("imu_feats", "raw"))
                x = (raw - np.float32(spec["mean"])) / np.float32(spec["std"])
                x = x[:, None, :]
            elif spec["kpts_norm"] == "torso":
                k = self.frames_2d[spec["camera"]]
                x = k - torso_center(k)[:, None, :]
            else:
                x = (self.frames_2d[spec["camera"]] - np.float32(spec["mean"])) / np.float32(spec["std"])
            self._cache[key] = np.ascontiguousarray(x, dtype=np.float32)
        return self._cache[key]

    def X(self, win_idx, spec):
        if spec["modality"] == "2d" and spec["kpts_norm"] == "window":
            x = (self._window_rel(win_idx, spec["camera"]) - np.float32(spec["mean"])) / np.float32(spec["std"])
            return np.ascontiguousarray(x, dtype=np.float32)
        return self.frame_features(spec)[self.frame_index(win_idx)]

    def target_frames(self, target):
        if target == "ramp":
            return self.risk.astype(np.float32)
        if target == "ramp_impact":
            t = np.zeros(len(self.label), np.float32)
            for _, v in self.videos[self.videos.onset >= 0].iterrows():
                o, on, pk, n = int(v.offset), int(v.onset), int(v.acc_peak), int(v.n_frames)
                if pk > on:
                    t[o + on:o + pk + 1] = np.linspace(0.0, 1.0, pk - on + 1, dtype=np.float32)
                    t[o + pk + 1:o + n] = np.nan
                else:                                   # pas d'impact mesuré : tout ignorer après le début
                    t[o + on:o + n] = np.nan
            return t
        if target == "binary":
            return (self.label >= 0).astype(np.float32)
        if target == "binary_fallen":
            return (self.label == 1).astype(np.float32)
        if target == "falling":                      # 1 seulement pendant la chute (tag « en train de tomber »),
            return (self.label == 0).astype(np.float32)  # 0 une fois allongé : l'ADL « allongé » n'est plus visé
        raise ValueError(target)


def spec_name(spec):
    if spec["modality"] == "imu":
        s = spec["sites"]
        name = "imu-" + ("all" if len(s) == len(SITES) else "+".join(s))
        feats = spec.get("imu_feats", "raw")
        return name + ("" if feats == "raw" else f"-{feats}")
    return f"2d-cam{spec['camera']}-{spec['kpts_norm']}"


class WindowDataset(Dataset):
    def __init__(self, pool, win_idx, spec, target="ramp"):
        self.pool, self.idx = pool, np.asarray(win_idx)
        self.window = spec["modality"] == "2d" and spec.get("kpts_norm") == "window"
        if self.window:
            self.raw = pool.frames_2d[spec["camera"]]
            self.mean, self.std = np.float32(spec["mean"]), np.float32(spec["std"])
        else:
            self.src = pool.frame_features(spec)
        self.tgt = pool.target_frames(target)
        self.y = pool.win_y[self.idx]
        self.T = pool.T

    def __len__(self):
        return len(self.idx)

    def __getitem__(self, i):
        s = int(self.pool.win_start[self.idx[i]])
        if self.window:
            k = self.raw[s:s + self.T]
            x = ((k - torso_center(k[:1])[0]) - self.mean) / self.std
            return (torch.from_numpy(np.ascontiguousarray(x, dtype=np.float32)), int(self.y[i]),
                    torch.from_numpy(self.tgt[s:s + self.T].copy()))
        return (torch.from_numpy(self.src[s:s + self.T].copy()), int(self.y[i]),
                torch.from_numpy(self.tgt[s:s + self.T].copy()))