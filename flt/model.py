"""
flt/model.py
------------
Modèles. Le module temporel (Mamba), la vitesse [g_t, Δg_t] et la tête de risque
sont ceux de RESTCON, dont le code a été COPIÉ une fois dans ce projet
(dossiers `models/` et `configs/`). Seul l'encodeur par frame change :

    2D  : DGNN (models/dgnn.py, configs/dgnn_config.yaml)         → g_t ∈ R^128
    IMU : IMUEncoder, MLP par frame sur les canaux inertiels      → g_t ∈ R^128

L'IMU passe par la même classe FallDetectionModel : une fenêtre IMU (T, C) est
présentée comme (T, 1, C), un « squelette » à un nœud dont les C coordonnées
sont les canaux.

Option backbone (10/11/2026) : "lstm" ou "transformer" remplacent Mamba par les modules de
flt/backbones.py, dans la même FallDetectionModel (même encodeur, même vitesse, même tête).
"""

import sys
from pathlib import Path

import torch.nn as nn
import yaml

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


class IMUEncoder(nn.Module):
    """Encodeur par frame : C canaux → 128. Même rôle que la DGNN, sans graphe."""

    def __init__(self, in_channels, hidden=(64, 128), out_channels=128, dropout=0.3):
        super().__init__()
        layers, c = [], in_channels
        for h in hidden:
            layers += [nn.Linear(c, h), nn.BatchNorm1d(h), nn.ReLU(inplace=True), nn.Dropout(dropout)]
            c = h
        layers.append(nn.Linear(c, out_channels))
        self.net = nn.Sequential(*layers)

    def forward(self, x):                       # (B, 1, C)
        return self.net(x.reshape(x.shape[0], -1))


BACKBONES = ("mamba", "lstm", "transformer")


def build_model(modality, n_channels=None, use_velocity=True, allow_fallback=False, backbone="mamba",
                dropout=None):
    """Module temporel (Mamba par défaut, ou LSTM / Transformer de flt/backbones.py) + tête de
    risque (stratégie 2) de RESTCON, encodeur selon la modalité. Avec backbone="mamba", le modèle
    est exactement celui d'avant (mêmes noms de poids : les anciens checkpoints se rechargent).
    dropout (11/11/2026, réglage des backbones) : None = valeurs d'origine ; sinon la même valeur pour le
    module temporel et la tête. Le dropout n'a pas de poids : il ne change pas le rechargement."""
    try:
        from models.dgnn import build_dgnn
        from models.fall_model import build_fall_detection_model
        from models.mamba_module import MAMBA_AVAILABLE, build_mamba_module
    except ImportError as e:
        raise ImportError(f"{e}\nCopier une fois models/ et configs/ de RESTCON dans {ROOT} (voir README).")

    if backbone not in BACKBONES:
        raise ValueError(f"backbone inconnu : {backbone}")
    if backbone == "mamba" and not MAMBA_AVAILABLE and not allow_fallback:
        raise RuntimeError(
            "mamba-ssm introuvable : models/mamba_module.py remplacerait Mamba par un LSTM "
            "sans prévenir. Installer mamba-ssm avant d'entraîner ou de sonder.")
    if backbone != "mamba" and not use_velocity:
        raise ValueError("--no_velocity n'est prévu que pour Mamba (la projection suppose d_model = 256).")

    with open(ROOT / "configs" / "mamba_config.yaml", encoding="utf-8") as f:
        mcfg = yaml.safe_load(f)["model"]
    if modality == "2d":
        with open(ROOT / "configs" / "dgnn_config.yaml", encoding="utf-8") as f:
            enc = build_dgnn(yaml.safe_load(f)["model"])
    elif modality == "imu":
        enc = IMUEncoder(n_channels)
    else:
        raise ValueError(modality)
    if dropout is not None:
        mcfg = dict(mcfg, dropout=dropout)
    if backbone == "mamba":
        temporal = build_mamba_module(mcfg)
    else:
        from flt.backbones import build_temporal
        temporal = build_temporal(backbone, dropout)
        if temporal.d_in != 2 * 128:          # [g_t, Δg_t], g_t ∈ R^128
            raise ValueError(f"entrée du module temporel {temporal.d_in}, attendu 256")
    # Même classe pour les trois : seul le module temporel change (rangé sous l'attribut .mamba,
    # nom imposé par models/fall_model.py ; la tête est dimensionnée sur sa sortie).
    return build_fall_detection_model(enc, temporal, strategy=2, num_classes=3,
                                      dropout=0.1 if dropout is None else dropout, use_velocity=use_velocity)