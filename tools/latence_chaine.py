#!/usr/bin/env python3
"""
tools/latence_chaine.py — latence de la chaîne caméra, de l'image à la décision (20/10/2026, papier AROB).

Ce que mesure le script, en direct (batch 1, une image à la fois), sur la machine où il tourne :
  1. YOLO26x-pose sur une image 640×480 (mêmes poids et même seuil de confiance que l'extraction du chapitre 2) ;
  2. le modèle de risque (DGNN + Mamba, checkpoint caméra 1 `falling`) sur une fenêtre de 15 frames,
     ce que le système recalcule à chaque nouvelle image ;
  3. la couche de décision RESTCON (EMA 0,3, anti-rebond, hystérésis) pour une image ;
  4. la chaîne complète, image → décision, mesurée d'un bout à l'autre.
Pas mesuré ici : le choix du sujet et la normalisation de la fenêtre (quelques opérations numpy sur 15 × 13 points,
de l'ordre de la microseconde), la radio vers l'appareil et le temps de déploiement de l'appareil.
La période entre deux images de la caméra (~55 ms à 18 images/s) est déjà comptée dans l'avance mesurée
(maintien causal), il ne faut pas l'ajouter.

Protocole : 30 passes de chauffe, puis 300 passes chronométrées (torch.cuda.synchronize avant et après chaque passe) ;
médiane, p95 et maximum. L'état du GPU (occupation, mémoire) est noté avant et après : la station est partagée,
un GPU occupé par un autre programme rallonge les temps.

Sorties : results/latence_chaine.csv et un tableau dans le terminal.

Usage (depuis fall-lead-time, venv activé ; ~1–2 min de GPU, ~3 Go de mémoire GPU) :
    python3 tools/latence_chaine.py
Options : --nano (YOLO26n-pose de RESTCON, en plus), --n, --warm, --checkpoint.
Correctif du 20/10 : plus d'argument `half` (ultralytics l'annonce obsolète et l'avertissement s'affichait à chaque
image, ce qui rendait la sortie illisible et rallongeait les temps mesurés) ; messages d'ultralytics coupés pendant
les mesures (seules les erreurs restent).
"""

import argparse
import logging
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

CK_DEFAUT = "results/checkpoints/upfall_T15_2d-cam1-window_mamba_falling-bce_test2-4-15-16_seed42_T15_best.pth"


def etat_gpu():
    try:
        out = subprocess.run(["nvidia-smi", "--query-gpu=name,utilization.gpu,memory.used,memory.total",
                              "--format=csv,noheader"], capture_output=True, text=True, timeout=10).stdout.strip()
        return out or "nvidia-smi : pas de réponse"
    except Exception as e:                                # noqa: BLE001
        return f"nvidia-smi indisponible ({e})"


def chrono(f, n, warm, sync):
    for _ in range(warm):
        f()
    t = np.empty(n)
    for i in range(n):
        sync()
        t0 = time.perf_counter()
        f()
        sync()
        t[i] = (time.perf_counter() - t0) * 1000
    return t


class Decision:
    """Couche de décision RESTCON en flux (une image à la fois), même logique que evaluation/pareto.py."""

    def __init__(self, th_on=0.97, h=0.45, k=3, alpha=0.3):
        self.th_on, self.th_off, self.k, self.alpha = th_on, th_on - h, k, alpha
        self.acc, self.run, self.on = None, 0, False

    def step(self, r):
        self.acc = r if self.acc is None else self.alpha * r + (1 - self.alpha) * self.acc
        if self.on:
            if self.acc < self.th_off:
                self.on, self.run = False, 0
            return False
        self.run = self.run + 1 if self.acc >= self.th_on else 0
        if self.run >= self.k:
            self.on = True
            return True
        return False


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", default=CK_DEFAUT)
    ap.add_argument("--yolo", default=None, help="poids YOLO (défaut : weights/yolo26x-pose.pt, sinon téléchargés)")
    ap.add_argument("--n", type=int, default=300)
    ap.add_argument("--warm", type=int, default=30)
    ap.add_argument("--nano", action="store_true", help="mesure aussi YOLO26n-pose (le modèle de RESTCON)")
    ap.add_argument("--out", default="results/latence_chaine.csv")
    ap.add_argument("--essai", action="store_true", help=argparse.SUPPRESS)   # test local, sans GPU ni poids
    a = ap.parse_args()

    if a.essai:
        device = "cpu"
        sync = lambda: None                               # noqa: E731
    else:
        if not torch.cuda.is_available():
            raise SystemExit("pas de GPU visible : ce script mesure la chaîne sur GPU")
        device = "cuda"
        sync = torch.cuda.synchronize
    print(f"[i] machine : {torch.cuda.get_device_name(0) if device == 'cuda' else 'CPU (essai)'} | torch {torch.__version__}")
    print(f"[i] GPU avant : {etat_gpu()}")

    # image d'entrée : 640×480 comme UP-Fall (le temps de calcul de YOLO ne dépend presque pas du contenu)
    if a.essai:
        img = np.random.default_rng(0).integers(0, 255, (480, 640, 3), dtype=np.uint8)
    else:
        import cv2
        try:
            from ultralytics import YOLO
            from ultralytics.utils import ASSETS
        except ImportError:
            raise SystemExit("ultralytics absent de ce venv : l'installer, ou lancer le script là où l'extraction a tourné")
        img = cv2.resize(cv2.imread(str(ASSETS / "bus.jpg")), (640, 480))

    lignes = []

    def note(etape, t):
        lignes.append(dict(etape=etape, mediane_ms=float(np.median(t)), p95_ms=float(np.percentile(t, 95)),
                           max_ms=float(np.max(t)), n=len(t)))
        print(f"    {etape:44s} médiane {np.median(t):7.2f} ms | p95 {np.percentile(t, 95):7.2f} ms | max {np.max(t):7.2f} ms")

    # 1. YOLO
    if a.essai:
        conv = torch.nn.Sequential(torch.nn.Conv2d(3, 8, 3, 2), torch.nn.ReLU(), torch.nn.AdaptiveAvgPool2d(1)).eval()
        yolo_x = lambda: conv(torch.from_numpy(img).permute(2, 0, 1)[None].float())  # noqa: E731
        poids = "essai"
    else:
        w_local = ROOT / "weights" / "yolo26x-pose.pt"
        poids = a.yolo or (str(w_local) if w_local.exists() else "yolo26x-pose.pt")
        yolo = YOLO(poids)
        logging.getLogger("ultralytics").setLevel(logging.ERROR)   # pas de message répété pendant les mesures

        def yolo_x(m=None):
            res = (m or yolo)(img, conf=0.25, verbose=False, device=0)[0]
            return res.keypoints.data.cpu().numpy() if res.keypoints is not None else None
    print(f"[i] YOLO : {poids}")
    print("\n=== Latence par étape (batch 1)")
    with torch.no_grad():
        note("1. YOLO26x-pose (FP32), image 640×480", chrono(yolo_x, a.n, a.warm, sync))
        if a.nano and not a.essai:
            nano = YOLO("yolo26n-pose.pt")
            note("1b. YOLO26n-pose (FP32, modèle de RESTCON)", chrono(lambda: yolo_x(m=nano), a.n, a.warm, sync))

    # 2. modèle de risque, sur une vraie fenêtre de 15 frames du découpage de test
    if a.essai:
        model = torch.nn.Sequential(torch.nn.Flatten(), torch.nn.Linear(15 * 13 * 2, 1)).eval()
        x = torch.zeros(1, 15, 13, 2)
    else:
        from flt.infer import load_run
        ck, pool, split, spec, model = load_run(a.checkpoint)
        x = torch.from_numpy(pool.X(split["test"][:1], spec)).to(device)
        model = model.eval().to(device)
        print(f"[i] modèle : {Path(a.checkpoint).name} | entrée {tuple(x.shape)}")
    with torch.no_grad():
        note("2. modèle de risque (DGNN + Mamba), 1 fenêtre", chrono(lambda: model(x), a.n, a.warm, sync))

    # 3. couche de décision, une image
    dec = Decision()
    rs = np.random.default_rng(1).random(a.n * 20)
    it = iter(np.tile(rs, 2))
    note("3. couche de décision RESTCON, 1 image", chrono(lambda: dec.step(next(it)), a.n, a.warm, lambda: None))

    # 4. chaîne complète, image → décision
    dec2 = Decision()

    def chaine():
        yolo_x()
        r = model(x)
        r = r[0] if isinstance(r, (tuple, list)) else r
        dec2.step(float(r.reshape(-1)[-1]))
    with torch.no_grad():
        tot = chrono(chaine, a.n, a.warm, sync)
    print("\n=== Chaîne complète (image → décision)")
    note("4. chaîne complète, mesurée d'un bout à l'autre", tot)
    print(f"\n[i] GPU après : {etat_gpu()}")

    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(lignes).assign(machine=torch.cuda.get_device_name(0) if device == "cuda" else "cpu-essai",
                                yolo=poids).to_csv(a.out, index=False)
    print(f"[i] sortie : {a.out}")
    print("\nLecture : la caméra doit être lue dans results/prix_latence.csv à D = besoin de l'appareil + "
          f"{np.median(tot):.0f} ms (chaîne) + radio. Une IMU embarquée n'a presque pas cette latence.")


if __name__ == "__main__":
    main()