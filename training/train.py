#!/usr/bin/env python3
"""
training/train.py
------------------------------
Entraîne un estimateur de risque r(t) sur la base UP-Fall appariée (labels natifs),
avec la procédure de RESTCON (fall-risk-mamba/training/train.py) :
  - AdamW lr 1e-3, weight decay 1e-4, batch 256, clip de gradient 1,0 ;
  - warmup linéaire 3 époques puis cosinus jusqu'à 1e-5 ;
  - WeightedRandomSampler inverse à la fréquence du label du dernier frame ;
  - 50 époques max, arrêt anticipé patience 15 sur la perte de validation ;
  - perte : MSE (ou BCE) sur la cible par frame + lambda_smooth * lissage.
Différences, identiques pour toutes les variantes : pas d'augmentation ; encodeur
par frame DGNN (2D) ou MLP (IMU).

Q1 (cible)   : --target ramp | binary | binary_fallen, --loss mse | bce
Q2 (capteur) : --modality 2d --camera 1|2 --kpts_norm image|torso
               --modality imu --sites Belt | Wrist | ... | all
Découpage    : --test_subjects 2,4,15,16 --val_subjects 11 (défaut)
Backbone     : --backbone mamba (défaut) | lstm | transformer (flt/backbones.py, 10/11/2026)
Réglage      : --lr (défaut 1e-3) et --dropout (défaut : valeurs d'origine) ; s'ils sont donnés, le nom du
               backbone dans le checkpoint devient p. ex. lstm-lr0.0003-do0.3 (11/11/2026)

Usage (depuis fall-lead-time) :
    python3 training/train.py --data_dir data/upfall_T15 --modality imu --sites Belt --seed 42
    python3 training/train.py --data_dir data/upfall_T15 --modality 2d --camera 1 --kpts_norm image ...
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, WeightedRandomSampler
from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from flt.data import (DEFAULT_TEST, DEFAULT_VAL, IMU_FEATS, KPTS_NORMS, TARGETS, Pool,  # noqa: E402
                         WindowDataset, parse_subjects, spec_name)
from flt.model import BACKBONES, build_model  # noqa: E402


def risk_loss(risk, target, loss="mse", lambda_smooth=0.1):
    """MSE identique à RESTCON ; BCE sur la sortie (déjà dans [0, 1]) en option."""
    if risk.dim() == 3:
        risk = risk.squeeze(-1)
    m = torch.isfinite(target)                  # cibles NaN (ramp_impact après l'impact) : ignorées
    if not bool(m.all()):
        if not bool(m.any()):
            main = risk.sum() * 0.0
        elif loss == "mse":
            main = nn.functional.mse_loss(risk[m], target[m])
        else:
            main = nn.functional.binary_cross_entropy(risk[m].clamp(1e-6, 1 - 1e-6), target[m])
    elif loss == "mse":
        main = nn.functional.mse_loss(risk, target)
    else:
        main = nn.functional.binary_cross_entropy(risk.clamp(1e-6, 1 - 1e-6), target)
    smooth = ((risk[:, 1:] - risk[:, :-1]) ** 2).mean() if risk.shape[1] > 1 else risk.new_zeros(())
    return main + lambda_smooth * smooth


def build_weighted_sampler(y_last, generator):
    classes, counts = np.unique(y_last, return_counts=True)
    w = {c: 1.0 / n for c, n in zip(classes, counts)}
    sw = torch.from_numpy(np.array([w[c] for c in y_last], dtype=np.float64))
    print("  fenêtres par label du dernier frame :", {int(c): int(n) for c, n in zip(classes, counts)})
    return WeightedRandomSampler(sw, num_samples=len(sw), replacement=True, generator=generator)


def run_epoch(model, loader, device, loss, lambda_smooth, optimizer=None):
    train = optimizer is not None
    model.train(train)
    total, n = 0.0, 0
    with torch.set_grad_enabled(train):
        for x, _y, tgt in tqdm(loader, desc="train" if train else "val", leave=False):
            x, tgt = x.to(device), tgt.to(device)
            risk, _ = model(x)
            l = risk_loss(risk, tgt, loss, lambda_smooth)
            if train:
                optimizer.zero_grad()
                l.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
                optimizer.step()
            total += l.item()
            n += 1
    return total / max(n, 1)


def run_name(data_dir, spec, target, loss, test_s, seed, T, no_velocity, backbone="mamba"):
    name = (f"{Path(data_dir).name}_{spec_name(spec)}_{backbone}_{target}-{loss}"
            f"_test{'-'.join(map(str, test_s))}_seed{seed}_T{T}")
    return name + ("_novelocity" if no_velocity else "")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data_dir", required=True)
    ap.add_argument("--modality", required=True, choices=["2d", "imu"])
    ap.add_argument("--sites", default="all", help="IMU : 'all' ou liste, ex. Belt ou Belt,Wrist")
    ap.add_argument("--imu_feats", default="raw", choices=IMU_FEATS,
                    help="IMU : raw = 6 canaux par site ; norm = |a| et |ω| (indépendant du sens de montage)")
    ap.add_argument("--camera", type=int, default=1, help="2D : 1 (côté) ou 2 (face)")
    ap.add_argument("--kpts_norm", default="image", choices=KPTS_NORMS,
                    help="2D : image (position gardée) ou torso (centré sur le torse, comme RESTCON)")
    ap.add_argument("--target", default="ramp", choices=TARGETS)
    ap.add_argument("--loss", default=None, choices=["mse", "bce"],
                    help="défaut : mse pour ramp, bce pour les cibles binaires")
    ap.add_argument("--test_subjects", default=",".join(map(str, DEFAULT_TEST)))
    ap.add_argument("--val_subjects", default=",".join(map(str, DEFAULT_VAL)))
    ap.add_argument("--epochs", type=int, default=50)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--no_velocity", action="store_true")
    ap.add_argument("--lr", type=float, default=None, help="taux d'apprentissage (défaut 1e-3, comme RESTCON)")
    ap.add_argument("--dropout", type=float, default=None, help="dropout du module temporel et de la tête")
    ap.add_argument("--backbone", default="mamba", choices=BACKBONES,
                    help="module temporel ; mamba = modèle d'avant, noms de fichiers inchangés")
    ap.add_argument("--lambda_smooth", type=float, default=0.1)
    ap.add_argument("--batch_size", type=int, default=256)
    ap.add_argument("--num_workers", type=int, default=0)
    ap.add_argument("--checkpoint_dir", default="results/checkpoints")
    ap.add_argument("--allow_fallback", action="store_true", help=argparse.SUPPRESS)
    a = ap.parse_args()
    loss = a.loss or ("mse" if a.target.startswith("ramp") else "bce")

    LR, WD, PATIENCE, WARMUP = (a.lr if a.lr is not None else 1e-3), 1e-4, 15, 3
    tag = a.backbone
    if a.lr is not None or a.dropout is not None:
        tag += f"-lr{LR:g}-do{a.dropout if a.dropout is not None else 'def'}"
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
    split = pool.restrict(pool.split_indices(test_s, val_s), a.modality, a.camera, a.sites)
    spec = pool.make_spec(a.modality, split["train"], a.camera, a.kpts_norm, a.sites, a.imu_feats)
    train_ds = WindowDataset(pool, split["train"], spec, a.target)
    val_ds = WindowDataset(pool, split["validation"], spec, a.target)
    n_ch = spec["n_channels"]
    print(f"entrée {spec_name(spec)} | cible {a.target} ({loss}) | "
          f"T {pool.T} | train {len(train_ds)} | val {len(val_ds)} | test sujets {list(test_s)} | "
          f"device {device} | graine {a.seed}")

    g = torch.Generator().manual_seed(a.seed)
    sampler = build_weighted_sampler(train_ds.y, g)
    train_loader = DataLoader(train_ds, batch_size=a.batch_size, sampler=sampler,
                              num_workers=a.num_workers, pin_memory=device == "cuda")
    val_loader = DataLoader(val_ds, batch_size=a.batch_size, shuffle=False,
                            num_workers=a.num_workers, pin_memory=device == "cuda")

    use_velocity = not a.no_velocity
    model = build_model(a.modality, n_ch, use_velocity,
                        allow_fallback=a.allow_fallback, backbone=a.backbone, dropout=a.dropout).to(device)
    print(f"backbone {tag} (lr {LR:g}, dropout {a.dropout}) | paramètres : {sum(p.numel() for p in model.parameters() if p.requires_grad):,}")

    opt = optim.AdamW(model.parameters(), lr=LR, weight_decay=WD)
    sched = optim.lr_scheduler.SequentialLR(
        opt,
        schedulers=[optim.lr_scheduler.LinearLR(opt, start_factor=0.1, end_factor=1.0, total_iters=WARMUP),
                    optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, a.epochs - WARMUP), eta_min=1e-5)],
        milestones=[WARMUP])

    name = run_name(a.data_dir, spec, a.target, loss, test_s, a.seed, pool.T, a.no_velocity, tag)
    path = ckpt_dir / f"{name}_best.pth"
    best, patience, history = float("inf"), 0, []
    for epoch in range(a.epochs):
        tr = run_epoch(model, train_loader, device, loss, a.lambda_smooth, opt)
        va = run_epoch(model, val_loader, device, loss, a.lambda_smooth)
        sched.step()
        history.append({"epoch": epoch + 1, "train": tr, "val": va})
        msg = f"époque {epoch + 1:3d} | train {tr:.4f} | val {va:.4f}"
        if va < best:
            best, patience = va, 0
            torch.save({"epoch": epoch, "model_state_dict": model.state_dict(), "val_loss": va,
                        "spec": spec, "modality": a.modality, "n_channels": n_ch,
                        "T": pool.T, "target": a.target, "loss": loss,
                        "test_subjects": list(test_s), "val_subjects": list(val_s),
                        "use_velocity": use_velocity, "seed": a.seed, "data_dir": str(pool.dir),
                        "lambda_smooth": a.lambda_smooth, "backbone": a.backbone, "lr": LR, "dropout": a.dropout, "name": name}, path)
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