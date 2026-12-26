"""
tools/check_backbones.py — contrôle avant de lancer les 24 entraînements (quelques secondes sur GPU).
Usage (depuis fall-lead-time, venv activé) :  python3 tools/check_backbones.py

Vérifie :
  1. Mamba : un checkpoint existant se recharge sans erreur avec le nouveau flt/model.py (modèle inchangé) ;
  2. LSTM et Transformer : formes de sortie, risque dans [0, 1], causalité (changer les frames futures
     ne change pas les sorties passées), paramètres hors encodeur (valeurs exactes attendues) ;
  3. un pas d'entraînement (batch 256, T 15) passe sur le GPU pour les deux.
"""
import glob
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from flt.model import build_model  # noqa: E402

dev = "cuda"
ok = []


def check(name, cond, info=""):
    ok.append(bool(cond))
    print(("OK     " if cond else "ÉCHEC  ") + name, info)


# 1. Mamba inchangé
ck = sorted(glob.glob("results/checkpoints/*2d-cam1-window_mamba_falling-bce*seed42*best.pth"))
if ck:
    m = build_model("2d", backbone="mamba")
    try:
        m.load_state_dict(torch.load(ck[0], map_location="cpu")["model_state_dict"], strict=True)
        check("mamba : ancien checkpoint rechargé (strict)", True, Path(ck[0]).name)
    except RuntimeError as e:
        check("mamba : ancien checkpoint rechargé (strict)", False, str(e)[:300])
    print(f"       mamba : {sum(p.numel() for p in m.parameters()):,} paramètres (attendu 2 395 841)")
else:
    print("pas de checkpoint mamba caméra 1 trouvé : test 1 sauté")

# 2. et 3. LSTM, Transformer
torch.manual_seed(0)
x = torch.randn(4, 15, 13, 2, device=dev)
expected = {"lstm": (320, 2_434_881, 2.49), "transformer": (256, 2_402_305, 2.46)}   # hors encodeur DGNN
for b, (d, n_exp, restcon) in expected.items():
    m = build_model("2d", backbone=b).to(dev).eval()
    with torch.no_grad():
        r, h = m(x)
        x2 = x.clone()
        x2[:, 6:] = torch.randn_like(x2[:, 6:])
        r2, _ = m(x2)
    check(f"{b} : sorties (4, 15, 1) et (4, 15, {d})", r.shape == (4, 15, 1) and h.shape == (4, 15, d))
    check(f"{b} : risque dans [0, 1]", bool((r >= 0).all() and (r <= 1).all()))
    past, fut = (r[:, :6] - r2[:, :6]).abs().max().item(), (r[:, 6:] - r2[:, 6:]).abs().max().item()
    check(f"{b} : causal", past < 1e-5 and fut > 1e-6, f"(écart passé {past:.1e}, futur {fut:.1e})")
    n_all = sum(p.numel() for p in m.parameters())
    n_enc = sum(p.numel() for p in m.dgnn.parameters())
    check(f"{b} : paramètres hors encodeur = {n_exp:,}", n_all - n_enc == n_exp,
          f"(trouvé {n_all - n_enc:,} ; total {n_all:,}, RESTCON ≈ {restcon} M)")
    m.train()
    opt = torch.optim.AdamW(m.parameters(), lr=1e-3)
    xb = torch.randn(256, 15, 13, 2, device=dev)
    loss = torch.nn.functional.binary_cross_entropy(m(xb)[0].squeeze(-1).clamp(1e-6, 1 - 1e-6),
                                                    torch.randint(0, 2, (256, 15), device=dev).float())
    opt.zero_grad()
    loss.backward()
    opt.step()
    check(f"{b} : un pas d'entraînement (batch 256)", torch.isfinite(loss).item(), f"(perte {loss.item():.3f})")

print(f"\n{sum(ok)} / {len(ok)} attentes conformes")
