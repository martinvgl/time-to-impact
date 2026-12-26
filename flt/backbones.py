"""
flt/backbones.py
----------------
Modules temporels LSTM et Transformer, pour comparer les trois backbones dans les
conditions du chapitre ICAROB (UP-Fall, cible falling, impact physique).

Chaque module prend la place de Mamba DANS LA MÊME FallDetectionModel (models/fall_model.py) :
encodeur par frame appelé en un seul bloc, vitesse [g_t, Δg_t] (g_{t-1} détaché), tête de
risque Linear(d, d/2) → ReLU → Dropout(0,1) → Linear(d/2, 1) → Sigmoid, où d est la
sortie du module temporel. Seul le module temporel change.

Réglages repris de RESTCON (training/train.py et models/baselines/) :
    LSTM        : entrée 256, cachée 320, 3 couches, dropout 0,3 entre les couches → sortie 320
    Transformer : d_model 256, 8 têtes, 3 couches, feed-forward 1024, dropout 0,1,
                  encodage positionnel sinusoïdal, masque causal → sortie 256

Écarts avec les baselines de RESTCON (voulus : seul le module temporel doit différer) :
    - DGNN en un seul bloc à l'entraînement aussi (RESTCON : boucle par frame), comme Mamba ;
    - g_{t-1} détaché dans la vitesse, comme Mamba (RESTCON baselines : non détaché) ;
    - tête du LSTM avec dropout 0,1 comme Mamba (RESTCON LSTM : 0,3).
"""

import math

import torch
import torch.nn as nn

LSTM_HIDDEN, LSTM_LAYERS, LSTM_DROPOUT = 320, 3, 0.3
TF_D_MODEL, TF_HEADS, TF_LAYERS, TF_FF, TF_DROPOUT = 256, 8, 3, 1024, 0.1


class LSTMTemporal(nn.Module):
    """(B, T, 256) → (B, T, 320). Causal par construction (unidirectionnel)."""

    def __init__(self, d_in=256, hidden=LSTM_HIDDEN, num_layers=LSTM_LAYERS, dropout=LSTM_DROPOUT):
        super().__init__()
        self.d_in = d_in
        self.d_model = hidden          # lu par FallDetectionModel pour dimensionner la tête
        self.lstm = nn.LSTM(input_size=d_in, hidden_size=hidden, num_layers=num_layers,
                            dropout=dropout if num_layers > 1 else 0.0, batch_first=True)

    def forward(self, x):
        h, _ = self.lstm(x)
        return h


class PositionalEncoding(nn.Module):
    """Encodage sinusoïdal, identique à models/baselines/transformer.py de RESTCON."""

    def __init__(self, d_model, max_len=5000, dropout=0.1):
        super().__init__()
        self.dropout = nn.Dropout(p=dropout)
        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, d_model, 2).float() * (-math.log(10000.0) / d_model))
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        self.register_buffer("pe", pe.unsqueeze(0))

    def forward(self, x):
        return self.dropout(x + self.pe[:, :x.size(1), :])


class TransformerTemporal(nn.Module):
    """(B, T, 256) → (B, T, 256), masque causal : la frame t ne voit que 0..t."""

    def __init__(self, d_model=TF_D_MODEL, nhead=TF_HEADS, num_layers=TF_LAYERS,
                 dim_feedforward=TF_FF, dropout=TF_DROPOUT):
        super().__init__()
        self.d_in = d_model
        self.d_model = d_model
        self.pos_encoder = PositionalEncoding(d_model, dropout=dropout)
        layer = nn.TransformerEncoderLayer(d_model=d_model, nhead=nhead, dim_feedforward=dim_feedforward,
                                           dropout=dropout, batch_first=True)
        self.encoder = nn.TransformerEncoder(layer, num_layers=num_layers)

    def forward(self, x):
        T = x.shape[1]
        mask = torch.triu(torch.ones(T, T, device=x.device), diagonal=1).bool()   # True = futur, bloqué
        return self.encoder(self.pos_encoder(x), mask=mask)


def build_temporal(backbone, dropout=None):
    """dropout=None : valeurs de RESTCON (LSTM 0,3 entre couches ; Transformer 0,1)."""
    if backbone == "lstm":
        return LSTMTemporal() if dropout is None else LSTMTemporal(dropout=dropout)
    if backbone == "transformer":
        return TransformerTemporal() if dropout is None else TransformerTemporal(dropout=dropout)
    raise ValueError(backbone)