#!/usr/bin/env python3
"""
training/train_tti.py — même entraînement que training/train.py (cible falling, BCE), avec une perte
auxiliaire sur le temps restant avant l'impact (correctifs 1 et 2, novembre 2026).

Ce qui change par rapport à train.py, et rien d'autre :
  - une tête linéaire (dimension de l'état caché → 1) lit l'état caché à chaque frame et prédit le temps
    restant avant l'impact, en secondes ;
  - cible : (pic |a| de la ceinture − frame) / 30 pour les frames entre le début annoté et l'impact,
    NaN ailleurs (ignorées) ;
  - perte totale = perte de train.py (BCE + lissage) + lambda_tti × L1 sur ces frames ;
  - l'arrêt anticipé suit la perte totale de validation.
Le checkpoint garde le format de train.py : "model_state_dict" ne contient QUE le modèle d'alarme (DGNN + Mamba
+ tête de risque), la tête auxiliaire est à part ("tti_head_state_dict"). Toute la chaîne d'analyse
(pareto.py, prevision_tests.py, tete_prevision.py, ...) le relit donc sans modification. Le nom du fichier est
le même que pour train.py : on le range dans un AUTRE dossier (--checkpoint_dir results/checkpoints_tti) pour ne
jamais écraser les modèles du papier.

La cible utilise l'impact mesuré (ceinture) : c'est une étiquette d'entraînement, comme le début annoté. Le
modèle ne reçoit toujours que la pose 2D ; les sujets de test et de validation ne servent pas à l'entraînement.

Usage (depuis fall-lead-time, venv activé, dans tmux) :
    python3 training/train_tti.py --data_dir data/upfall_T15 --camera 1 --test_subjects 2,4,15,16 \
        --val_subjects 11 --seed 42
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from tqdm import tqdm

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "training"))
from flt.data import Pool, WindowDataset, parse_subjects, spec_name  # noqa: E402
from flt.model import build_model  # noqa: E402
from train import build_weighted_sampler, risk_loss, run_name  # noqa: E402  (training/train.py, inchangé)


def tti_frames(pool):
    """Temps restant avant l'impact (s) par frame : défini du début annoté à l'impact, NaN ailleurs."""
    fps = float(pool.meta.get("fps", 30))
    t = np.full(len(pool.label), np.nan, np.float32)
    n_ok = 0
    for _, v in pool.videos[pool.videos.onset >= 0].iterrows():
        o, on, pk = int(v.offset), int(v.onset), int(v.acc_peak)
        if pk > on:
            t[o + on:o + pk + 1] = (pk - np.arange(on, pk + 1)) / fps
            n_ok += 1
    print(f"  cible tti : {n_ok} chutes avec un impact mesuré, {int(np.isfinite(t).sum())} frames")
    return t


class TTIDataset(torch.utils.data.Dataset):
    """WindowDataset de train.py + cible tti par frame."""

    def __init__(self, pool, win_idx, spec, tti):
        self.base = WindowDataset(pool, win_idx, spec, "falling")
        self.tti, self.pool, self.T = tti, pool, pool.T
        self.y = self.base.y

    def __len__(self):
        return len(self.base)

    def __getitem__(self, i):
        x, y, tgt = self.base[i]
        s = int(self.pool.win_start[self.base.idx[i]])
        return x, y, tgt, torch.from_numpy(self.tti[s:s + self.T].copy())


def run_epoch(model, head, loader, device, lambda_smooth, lambda_tti, optimizer=None):
    train = optimizer is not None
    model.train(train)
    head.train(train)
    tot, tot_b, tot_t, n = 0.0, 0.0, 0.0, 0
    with torch.set_grad_enabled(train):
        for x, _y, tgt, tti in tqdm(loader, desc="train" if train else "val", leave=False):
            x, tgt, tti = x.to(device), tgt.to(device), tti.to(device)
            risk, h = model(x)
            lb = risk_loss(risk, tgt, "bce", lambda_smooth)
            pred = head(h).squeeze(-1)                     # (B, T), secondes
            m = torch.isfinite(tti)
            lt = nn.functional.l1_loss(pred[m], tti[m]) if bool(m.any()) else pred.sum() * 0.0
            l = lb + lambda_tti * lt
            if train:
                optimizer.zero_grad()
                l.backward()
                torch.nn.utils.clip_grad_norm_(list(model.parameters()) + list(head.parameters()), max_norm=1.0)
                optimizer.step()
            tot, tot_b, tot_t, n = tot + l.item(), tot_b + lb.item(), tot_t + lt.item(), n + 1
    n = max(n, 1)
    return tot / n, tot_b / n, tot_t / n


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data_dir", required=True)
    ap.add_argument("--camera", type=int, default=1)
    ap.add_argument("--kpts_norm", default="window")
    ap.add_argument("--test_subjects", required=True)
    ap.add_argument("--val_subjects", required=True)
    ap.add_argument("--epochs", type=int, default=50)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--lambda_smooth", type=float, default=0.1)
    ap.add_argument("--lambda_tti", type=float, default=1.0, help="poids de la perte L1 (s) sur le temps restant")
    ap.add_argument("--batch_size", type=int, default=256)
    ap.add_argument("--num_workers", type=int, default=0)
    ap.add_argument("--checkpoint_dir", default="results/checkpoints_tti")
    a = ap.parse_args()
    if Path(a.checkpoint_dir).resolve() == (ROOT / "results" / "checkpoints").resolve():
        raise SystemExit("[!] --checkpoint_dir ne doit pas être results/checkpoints (modèles du papier)")

    LR, WD, PATIENCE, WARMUP = 1e-3, 1e-4, 15, 3          # identiques à train.py
    device = "cuda" if torch.cuda.is_available() else "cpu"
    ckpt_dir = Path(a.checkpoint_dir).expanduser().resolve()
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(a.seed)
    np.random.seed(a.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(a.seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False

    pool = Pool(a.data_dir)
    test_s, val_s = parse_subjects(a.test_subjects), parse_subjects(a.val_subjects)
    split = pool.restrict(pool.split_indices(test_s, val_s), "2d", a.camera)
    spec = pool.make_spec("2d", split["train"], a.camera, a.kpts_norm)
    tti = tti_frames(pool)
    train_ds, val_ds = TTIDataset(pool, split["train"], spec, tti), TTIDataset(pool, split["validation"], spec, tti)
    print(f"entrée {spec_name(spec)} | cible falling (bce) + tti (L1, λ {a.lambda_tti}) | train {len(train_ds)} | "
          f"val {len(val_ds)} | test sujets {list(test_s)} | device {device} | graine {a.seed}")

    g = torch.Generator().manual_seed(a.seed)
    sampler = build_weighted_sampler(train_ds.y, g)
    train_loader = DataLoader(train_ds, batch_size=a.batch_size, sampler=sampler,
                              num_workers=a.num_workers, pin_memory=device == "cuda")
    val_loader = DataLoader(val_ds, batch_size=a.batch_size, shuffle=False,
                            num_workers=a.num_workers, pin_memory=device == "cuda")

    model = build_model("2d", None, True).to(device)
    with torch.no_grad():                                  # dimension de l'état caché lue sur un lot
        x0 = next(iter(val_loader))[0][:2].to(device)
        dim = model(x0)[1].shape[-1]
    head = nn.Linear(dim, 1).to(device)
    print(f"paramètres : modèle {sum(p.numel() for p in model.parameters()):,} + tête tti {dim + 1}")

    opt = optim.AdamW(list(model.parameters()) + list(head.parameters()), lr=LR, weight_decay=WD)
    sched = optim.lr_scheduler.SequentialLR(
        opt,
        schedulers=[optim.lr_scheduler.LinearLR(opt, start_factor=0.1, end_factor=1.0, total_iters=WARMUP),
                    optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, a.epochs - WARMUP), eta_min=1e-5)],
        milestones=[WARMUP])

    name = run_name(a.data_dir, spec, "falling", "bce", test_s, a.seed, pool.T, False)
    path = ckpt_dir / f"{name}_best.pth"
    best, patience, history = float("inf"), 0, []
    for epoch in range(a.epochs):
        tr = run_epoch(model, head, train_loader, device, a.lambda_smooth, a.lambda_tti, opt)
        va = run_epoch(model, head, val_loader, device, a.lambda_smooth, a.lambda_tti)
        sched.step()
        history.append({"epoch": epoch + 1, "train": tr[0], "val": va[0], "val_bce": va[1], "val_tti_s": va[2]})
        msg = f"époque {epoch + 1:3d} | train {tr[0]:.4f} | val {va[0]:.4f} (bce {va[1]:.4f}, tti {1000 * va[2]:.0f} ms)"
        if va[0] < best:
            best, patience = va[0], 0
            torch.save({"epoch": epoch, "model_state_dict": model.state_dict(),
                        "tti_head_state_dict": head.state_dict(), "lambda_tti": a.lambda_tti,
                        "val_loss": va[0], "spec": spec, "modality": "2d", "n_channels": None,
                        "T": pool.T, "target": "falling", "loss": "bce", "aux": "tti_l1",
                        "test_subjects": list(test_s), "val_subjects": list(val_s),
                        "use_velocity": True, "seed": a.seed, "data_dir": str(pool.dir),
                        "lambda_smooth": a.lambda_smooth, "name": name}, path)
            msg += "  ← meilleur, sauvegardé"
        else:
            patience += 1
            msg += f"  ({patience}/{PATIENCE})"
        print(msg, flush=True)
        if patience >= PATIENCE:
            print(f"arrêt anticipé après {epoch + 1} époques")
            break
    json.dump(history, open(ckpt_dir / f"{name}_history.json", "w"), indent=1)
    print(f"meilleure perte de validation : {best:.4f} → {path}")


if __name__ == "__main__":
    main()
