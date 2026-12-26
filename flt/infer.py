"""
flt/infer.py
---------------
Recharge un checkpoint avec SON découpage et SON entrée (caméra,
normalisation, sites, statistiques), puis calcule les sorties sur des fenêtres.
"""

from pathlib import Path

import numpy as np
import torch

from .data import Pool
from .model import build_model


def load_run(checkpoint, allow_fallback=False, data_dir=None):
    ck = torch.load(checkpoint, map_location="cpu", weights_only=False)
    pool = Pool(data_dir or ck["data_dir"])
    if pool.T != ck["T"]:
        raise ValueError(f"T du checkpoint ({ck['T']}) ≠ T de la base ({pool.T})")
    spec = ck["spec"]
    split = pool.restrict(pool.split_indices(ck["test_subjects"], ck["val_subjects"]),
                          spec["modality"], spec.get("camera", 1), spec.get("sites", "all"))
    model = build_model(ck["modality"], ck["n_channels"], ck["use_velocity"],
                        allow_fallback=allow_fallback,
                        backbone=ck.get("backbone", "mamba"))   # anciens checkpoints : Mamba
    model.load_state_dict(ck["model_state_dict"])
    return ck, pool, split, spec, model


@torch.no_grad()
def predict(model, pool, win_idx, spec, device, bs=1024, hidden=False):
    """r au dernier pas de chaque fenêtre (ce qu'un système en ligne verrait),
    et l'état caché du dernier pas si hidden=True."""
    model.eval().to(device)
    R, H = [], []
    for i in range(0, len(win_idx), bs):
        x = torch.from_numpy(pool.X(win_idx[i:i + bs], spec)).to(device)
        r, h = model(x)
        R.append(r.reshape(r.shape[0], r.shape[1], -1)[:, -1, 0].float().cpu().numpy())
        if hidden:
            H.append(h[:, -1, :].float().cpu().numpy())
    R = np.concatenate(R) if R else np.zeros(0, np.float32)
    return (R, np.concatenate(H)) if hidden else R


def file_key(checkpoint, pool, win_idx):
    p = Path(checkpoint)
    return f"{p.resolve()}|{p.stat().st_mtime_ns}|{pool.dir}|{len(win_idx)}|{int(win_idx.sum())}"