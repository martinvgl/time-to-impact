"""
flt/risk.py
-----------
Rampe de risque continue, copiée à l'identique de RESTCON
(fall-risk-mamba/preprocessing/make_windows.py, build_risk_ramp), pour que la
cible soit exactement la même qu'au chapitre 1.

    stable (−1) → 0 ; transitoire (0) → rampe linéaire 0 → 1 sur chaque plage
    contiguë ; au sol (1) → 1.
"""

import numpy as np

# 13 joints gardés sur les 17 COCO (yeux et oreilles retirés), comme RESTCON
KEEP_IDXS = [0, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16]


def build_risk_ramp(labels):
    F = len(labels)
    risk = np.zeros(F, dtype=np.float32)
    risk[labels == 1] = 1.0
    t = 0
    while t < F:
        if labels[t] == 0:
            t0 = t
            while t < F and labels[t] == 0:
                t += 1
            span = t - t0
            if span == 1:
                risk[t0] = 1.0
            else:
                risk[t0:t] = np.linspace(0.0, 1.0, span, dtype=np.float32)
        else:
            t += 1
    return risk
