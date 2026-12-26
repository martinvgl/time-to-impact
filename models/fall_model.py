"""
models/fall_model.py
--------------------
Complete fall detection model: DGNN → Mamba → Head

Architecture:
    Input: (batch, T, 13, 2) - windowed keypoint sequences
    ↓
    DGNN (per-frame spatial encoding) → g_t ∈ R^128
    ↓
    [Velocity] : concat [g_t, Δg_t] → 256-dim (default)
                 or projection g_t → 256-dim (when use_velocity=False)
    ↓
    Mamba (temporal modeling with selective SSM)
    ↓
    Head (Classification or Risk prediction)
    ↓
    Output: logits (Strategy 1) or risk (Strategy 2)

Strategy 1 (Classification):
    - Output: (batch, T, 3) - {stable, transient, fall} per frame
    - Head: Linear classifier
    - Loss: Cross-entropy on last frame

Strategy 2 (Continuous Risk):
    - Output: (batch, T, 1) - risk r_t ∈ [0,1] per frame
    - Head: Risk predictor with sigmoid
    - Loss: L_anchor + L_ord + L_smooth

Velocity ablation:
    use_velocity=True  (default): input = [g_t, Δg_t] (256-dim, concat)
        This gives Mamba both "where" and "how fast" instability propagates.
        The SSM recurrence x_{t+1} = f(x_t, u_t) naturally consumes temporal
        derivatives — this is the theoretical argument for Mamba's advantage.

    use_velocity=False (ablation): input = proj(g_t) (256-dim, linear projection)
        Same dimensionality, same architecture, same parameters.
        Only the information content changes.
        If Mamba degrades more than LSTM/Transformer without velocity,
        it proves the SSM structurally exploits temporal derivatives.

Usage:
    # With velocity (default)
    model = build_fall_detection_model(dgnn, mamba, strategy=2)

    # Without velocity (ablation)
    model = build_fall_detection_model(dgnn, mamba, strategy=2, use_velocity=False)
"""

import torch
import torch.nn as nn


class FallDetectionModel(nn.Module):
    """
    Complete DGNN + Mamba fall detection model.
    
    Supports both Strategy 1 (classification) and Strategy 2 (continuous risk).
    Supports velocity ablation via use_velocity flag.
    """
    
    def __init__(
        self,
        dgnn_model,
        mamba_module,
        num_classes=3,
        strategy=1,
        dropout=0.1,
        use_velocity=True,
    ):
        """
        Args:
            dgnn_model: Pre-built DGNN spatial encoder (output: 128-dim)
            mamba_module: Pre-built Mamba temporal module (input: d_model-dim)
            num_classes: Number of classes for Strategy 1 (default: 3)
            strategy: 1 (classification) or 2 (continuous risk)
            dropout: Dropout probability for head
            use_velocity: If True, concat [g_t, Δg_t]. If False, project g_t.
        """
        super().__init__()
        
        self.dgnn = dgnn_model
        self.mamba = mamba_module
        self.strategy = strategy
        self.use_velocity = use_velocity
        self.d_model = mamba_module.d_model  # Now 256
        
        # When velocity is disabled, we need a projection from DGNN output (128)
        # to d_model (256) to keep the temporal module input dimension unchanged.
        # This ensures the ablation tests information content, not capacity.
        if not use_velocity:
            dgnn_out_dim = self.d_model // 2  # 128
            self.input_proj = nn.Linear(dgnn_out_dim, self.d_model)
        
        # Head depends on strategy
        if strategy == 1:
            # Classification head
            self.head = nn.Sequential(
                nn.Linear(self.d_model, self.d_model),
                nn.ReLU(),
                nn.Dropout(dropout),
                nn.Linear(self.d_model, num_classes)
            )
        elif strategy == 2:
            # Risk head (outputs continuous risk per frame)
            self.head = nn.Sequential(
                nn.Linear(self.d_model, self.d_model // 2),
                nn.ReLU(),
                nn.Dropout(dropout),
                nn.Linear(self.d_model // 2, 1),
                nn.Sigmoid()  # r_t ∈ [0, 1]
            )
        else:
            raise ValueError(f"Invalid strategy: {strategy}. Must be 1 or 2.")
    
    def forward(self, x):
        """
        Forward pass with optional velocity-augmented features.

        DGNN is applied to all T frames in a single batched call
        (batch*T, 13, 2) instead of a Python loop over T, which is
        5-10x faster on GPU. BatchNorm now sees batch*T samples, which
        is generally beneficial (more stable statistics).

        Args:
            x: (batch, T, 13, 2) - windowed keypoint sequences

        Returns:
            output:   (batch, T, num_classes) for Strategy 1
                      (batch, T, 1) for Strategy 2
            features: (batch, T, d_model) - Mamba temporal features
        """
        batch_size, T, num_joints, coords = x.shape

        # ── Batched DGNN over all frames ──
        # (batch, T, J, C) -> (batch*T, J, C) -> DGNN -> (batch*T, 128) -> (batch, T, 128)
        x_flat = x.reshape(batch_size * T, num_joints, coords).contiguous()
        g_flat = self.dgnn(x_flat)                       # (batch*T, 128)
        g = g_flat.view(batch_size, T, -1)               # (batch, T, 128)

        if self.use_velocity:
            # Velocity = temporal derivative of spatial features.
            # g_diff[:, t] = g[:, t] - g[:, t-1], with zeros at t=0.
            # g_prev is treated as a reference (detached), matching the
            # original per-frame implementation.
            g_prev = torch.zeros_like(g)
            g_prev[:, 1:, :] = g[:, :-1, :].detach()
            g_diff = g - g_prev                          # (batch, T, 128)
            g_diff[:, 0, :] = 0.0                        # no velocity on first frame
            spatial_features = torch.cat([g, g_diff], dim=-1)  # (batch, T, 256)
        else:
            # Ablation: project g to d_model (no velocity info)
            spatial_features = self.input_proj(g)        # (batch, T, 256)

        # ── Mamba temporal modeling ──
        temporal_features = self.mamba(spatial_features)  # (batch, T, 256)

        # ── Head ──
        output = self.head(temporal_features)  # (batch, T, num_classes) or (batch, T, 1)

        return output, temporal_features


def build_fall_detection_model(dgnn_model, mamba_module, strategy=1,
                                num_classes=3, dropout=0.1, use_velocity=True):
    """
    Factory function to build complete fall detection model.
    
    Args:
        dgnn_model: Pre-built DGNN spatial encoder
        mamba_module: Pre-built Mamba temporal module
        strategy: 1 (classification) or 2 (continuous risk)
        num_classes: Number of classes for Strategy 1
        dropout: Dropout probability
        use_velocity: If True, concat [g_t, Δg_t]. If False, project g_t.
    
    Returns:
        FallDetectionModel instance
    """
    return FallDetectionModel(
        dgnn_model=dgnn_model,
        mamba_module=mamba_module,
        num_classes=num_classes,
        strategy=strategy,
        dropout=dropout,
        use_velocity=use_velocity,
    )


# ── Test ──────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    """Test complete fall detection model."""
    
    import yaml
    import sys
    from pathlib import Path
    
    # Add project root to path
    sys.path.append(str(Path(__file__).parent.parent))
    
    from models.dgnn import build_dgnn
    from models.mamba_module import build_mamba_module
    
    print("Testing Complete Fall Detection Model\n")
    
    # Load configs
    with open("configs/dgnn_config.yaml", encoding='utf-8') as f:
        dgnn_config = yaml.safe_load(f)
    
    with open("configs/mamba_config.yaml", encoding='utf-8') as f:
        mamba_config = yaml.safe_load(f)
    
    # Build components
    print("Building DGNN...")
    dgnn = build_dgnn(dgnn_config['model'])
    
    print("Building Mamba...")
    mamba = build_mamba_module(mamba_config['model'])
    
    # Test both strategies and velocity modes
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}\n")
    
    for strategy in [1, 2]:
        for use_vel in [True, False]:
            vel_str = "WITH velocity" if use_vel else "WITHOUT velocity (ablation)"
            print(f"{'='*60}")
            print(f"Testing Strategy {strategy} — {vel_str}")
            print(f"{'='*60}")
            
            model = build_fall_detection_model(
                dgnn_model=dgnn,
                mamba_module=mamba,
                strategy=strategy,
                num_classes=3,
                dropout=0.1,
                use_velocity=use_vel,
            ).to(device)
            
            # Test input
            batch_size = 4
            T = 30
            num_joints = 13
            coords = 2
            
            x = torch.randn(batch_size, T, num_joints, coords, device=device)
            
            print(f"Input shape: {x.shape}")
            
            # Forward pass
            output, features = model(x)
            
            print(f"Output shape: {output.shape}")
            print(f"Features shape: {features.shape}")
            
            if strategy == 1:
                print(f"Expected output: ({batch_size}, {T}, 3) - classification logits")
            else:
                print(f"Expected output: ({batch_size}, {T}, 1) - continuous risk")
            
            # Count parameters
            n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
            print(f"Total parameters: {n_params:,}\n")
    
    print("Fall detection model test complete.")