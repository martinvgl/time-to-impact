"""
models/mamba_module.py
----------------------
Mamba SSM (Selective State Space Model) temporal module for fall detection.

Reference: Gu & Dao (2023) - "Mamba: Linear-Time Sequence Modeling with Selective State Spaces"

Key properties:
- O(n) complexity (vs O(n²) for Transformers)
- Explicit state dynamics: x_{t+1} = f(x_t, g_t)
- Selective scan: input-dependent state transitions
- No attention mechanism, but retains long-range dependencies

Architecture:
    Input: (batch, T, d_model) - temporal sequence from DGNN
    ↓
    Mamba Block × num_layers (SSM + MLP)
    ↓
    Output: (batch, T, d_model) - enriched temporal features
"""

import torch
import torch.nn as nn

try:
    from mamba_ssm import Mamba as MambaBlock
    MAMBA_AVAILABLE = True
except ImportError:
    MAMBA_AVAILABLE = False
    print("Warning: mamba-ssm not installed. Install with: pip install mamba-ssm")
    print("Falling back to placeholder implementation (for testing only).")


class MambaLayer(nn.Module):
    """
    Single Mamba layer with residual connection.

    If mamba-ssm is available, uses official implementation.
    Otherwise, falls back to LSTM (for compatibility).
    """

    def __init__(self, d_model, d_state=16, d_conv=4, expand=2, dropout=0.1):
        super().__init__()

        self.d_model = d_model
        self.is_lstm_fallback = False

        if MAMBA_AVAILABLE:
            self.mamba = MambaBlock(
                d_model=d_model,
                d_state=d_state,
                d_conv=d_conv,
                expand=expand,
            )
        else:
            print("Warning: Using LSTM fallback for Mamba layer")
            self.mamba = nn.LSTM(
                input_size=d_model,
                hidden_size=d_model,
                num_layers=1,
                batch_first=True,
            )
            self.is_lstm_fallback = True

        self.norm = nn.LayerNorm(d_model)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: (batch, T, d_model)
        Returns:
            (batch, T, d_model)
        """
        residual = x

        x = self.norm(x)

        if MAMBA_AVAILABLE and not self.is_lstm_fallback:
            x = self.mamba(x)          # expects CUDA tensors if CUDA kernels are used
        else:
            x, _ = self.mamba(x)       # LSTM fallback

        x = self.dropout(x)
        return x + residual


class MambaTemporalModule(nn.Module):
    """
    Multi-layer Mamba temporal encoder.
    Stacks multiple Mamba layers to model temporal dynamics.
    """

    def __init__(
        self,
        d_model=128,
        d_state=16,
        d_conv=4,
        expand=2,
        num_layers=2,
        dropout=0.1,
        auto_move_to_device: bool = True,
    ):
        super().__init__()

        self.d_model = d_model
        self.num_layers = num_layers
        self.auto_move_to_device = auto_move_to_device

        self.layers = nn.ModuleList(
            [
                MambaLayer(
                    d_model=d_model,
                    d_state=d_state,
                    d_conv=d_conv,
                    expand=expand,
                    dropout=dropout,
                )
                for _ in range(num_layers)
            ]
        )

        self.norm = nn.LayerNorm(d_model)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: (batch, T, d_model)
        Returns:
            h: (batch, T, d_model)
        """
        # --- Robust device handling ---
        # Mamba CUDA kernels require CUDA tensors; this prevents "u.is_cuda() got false"
        if self.auto_move_to_device:
            device = next(self.parameters()).device
            if x.device != device:
                x = x.to(device)

        for layer in self.layers:
            x = layer(x)

        return self.norm(x)


def build_mamba_module(config: dict) -> MambaTemporalModule:
    """Factory function to build Mamba temporal module from config."""
    return MambaTemporalModule(
        d_model=config.get("d_model", 128),
        d_state=config.get("d_state", 16),
        d_conv=config.get("d_conv", 4),
        expand=config.get("expand", 2),
        num_layers=config.get("num_layers", 2),
        dropout=config.get("dropout", 0.1),
        auto_move_to_device=config.get("auto_move_to_device", True),
    )


# ── Test ──────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    print("Testing Mamba Temporal Module\n")

    config = {
        "d_model": 128,
        "d_state": 16,
        "d_conv": 4,
        "expand": 2,
        "num_layers": 2,
        "dropout": 0.1,
        "auto_move_to_device": True,
    }

    # Pick device once
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # Build + move module
    mamba = build_mamba_module(config).to(device)

    batch_size = 4
    T = 30
    d_model = 128

    # Create input on the same device
    x = torch.randn(batch_size, T, d_model, device=device)

    print(f"Input shape: {x.shape}")
    print(f"Input device: {x.device}")
    print(f"Model device: {next(mamba.parameters()).device}")

    with torch.no_grad():
        h = mamba(x)

    print(f"\nOutput shape: {h.shape}")
    print(f"Output device: {h.device}")
    print(f"Expected: ({batch_size}, {T}, {d_model})")

    n_params = sum(p.numel() for p in mamba.parameters() if p.requires_grad)
    print(f"\nTotal parameters: {n_params:,}")

    if MAMBA_AVAILABLE:
        print("\nMamba-ssm available — using official implementation")
    else:
        print("\nMamba-ssm not available — using LSTM fallback")

    print("\nMamba module test complete.")