"""
models/baselines/lstm.py
------------------------
DGNN + LSTM baseline model for fall risk prediction.

Architecture:
    Input : (batch, T, 13, 2) skeleton sequences
    DGNN  : Spatial encoder per frame → (batch, T, 128)
    [Velocity] : concat [g_t, Δg_t] → (batch, T, 256)
                 or projection g_t → (batch, T, 256) when use_velocity=False
    LSTM  : Temporal dynamics → (batch, T, hidden_dim)
    Head  : Classification → (batch, T, num_classes)

This is Baseline 1 — the controlled comparison to DGNN + Mamba.
Same spatial encoder (DGNN), different temporal module (LSTM vs Mamba).

Velocity ablation:
    use_velocity=True  (default): input = [g_t, Δg_t] (256-dim, concat)
    use_velocity=False (ablation): input = proj(g_t) (256-dim, linear projection)

    The LSTM sees the same dimensionality in both cases.
    Same architecture, same parameters — only the information content changes.

Usage:
    # With velocity (default)
    model = build_dgnn_lstm_baseline(dgnn, hidden_dim=128, num_layers=2, strategy=2)

    # Without velocity (ablation)
    model = build_dgnn_lstm_baseline(dgnn, hidden_dim=128, num_layers=2, strategy=2, use_velocity=False)
"""

import torch
import torch.nn as nn


class DGNNLSTMBaseline(nn.Module):
    """
    DGNN spatial encoder + LSTM temporal module.
    
    Args:
        dgnn_model : Pre-initialized DGNN encoder (from models.dgnn)
        hidden_dim : LSTM hidden state dimension
        num_layers : Number of LSTM layers
        num_classes : Output classes (3 for stable/transient/fall)
        dropout : Dropout probability
        bidirectional : Use bidirectional LSTM
        strategy : 1 (classification) or 2 (continuous risk)
        use_velocity : If True, concat [g_t, Δg_t]. If False, project g_t.
    """
    
    def __init__(
        self,
        dgnn_model,
        hidden_dim: int = 128,
        num_layers: int = 2,
        num_classes: int = 3,
        dropout: float = 0.3,
        bidirectional: bool = False,
        strategy: int = 1,
        use_velocity: bool = True,
    ):
        super().__init__()
        
        self.dgnn = dgnn_model  # Spatial encoder (shared with Mamba model)
        self.strategy = strategy
        self.use_velocity = use_velocity
        
        # DGNN output is 128-dim, with velocity (Δg_t) it's 256-dim
        # Without velocity, a linear projection maps 128 → 256
        lstm_input_dim = 256  # [g_t, Δg_t] or proj(g_t)
        
        if not use_velocity:
            self.input_proj = nn.Linear(128, lstm_input_dim)
        
        self.lstm = nn.LSTM(
            input_size=lstm_input_dim,
            hidden_size=hidden_dim,
            num_layers=num_layers,
            dropout=dropout if num_layers > 1 else 0.0,
            batch_first=True,
            bidirectional=bidirectional
        )
        
        # If bidirectional, LSTM output is 2 * hidden_dim
        lstm_output_dim = hidden_dim * (2 if bidirectional else 1)
        
        # Head depends on strategy
        if strategy == 1:
            # Classification head
            self.head = nn.Sequential(
                nn.Linear(lstm_output_dim, hidden_dim),
                nn.ReLU(),
                nn.Dropout(dropout),
                nn.Linear(hidden_dim, num_classes)
            )
        elif strategy == 2:
            # Risk head (continuous risk prediction)
            self.head = nn.Sequential(
                nn.Linear(lstm_output_dim, hidden_dim // 2),
                nn.ReLU(),
                nn.Dropout(dropout),
                nn.Linear(hidden_dim // 2, 1),
                nn.Sigmoid()  # r_t ∈ [0, 1]
            )
        else:
            raise ValueError(f"Invalid strategy: {strategy}")
        
        self.hidden_dim = hidden_dim
        self.num_layers = num_layers
        self.bidirectional = bidirectional
    
    
    def forward(self, x):
        """
        Forward pass with optional velocity-augmented features.
        
        Args:
            x : (batch, T, 13, 2) skeleton sequences
            
        Returns:
            output : (batch, T, num_classes) for Strategy 1
                     (batch, T, 1) for Strategy 2
            features : (batch, T, hidden_dim) — LSTM hidden states
        """
        batch_size, T, num_joints, coords = x.shape
        
        # Step 1: DGNN spatial encoding per frame WITH velocity
        spatial_features = []
        g_prev = None
        
        for t in range(T):
            frame_t = x[:, t, :, :].contiguous()  # (batch, 13, 2)
            g_t = self.dgnn(frame_t)  # (batch, 128)
            
            if self.use_velocity:
                # Compute velocity (temporal derivative of spatial features)
                if t > 0 and g_prev is not None:
                    g_diff = g_t - g_prev  # (batch, 128)
                else:
                    g_diff = torch.zeros_like(g_t)
                
                # Concatenate position and velocity
                g_augmented = torch.cat([g_t, g_diff], dim=-1)  # (batch, 256)
            else:
                # Ablation: project g_t to 256-dim (no velocity info)
                g_augmented = self.input_proj(g_t)  # (batch, 256)
            
            spatial_features.append(g_augmented)
            g_prev = g_t.clone()
        
        spatial_features = torch.stack(spatial_features, dim=1)  # (batch, T, 256)
        
        # Step 2: LSTM temporal dynamics
        h_t, (h_n, c_n) = self.lstm(spatial_features)  # h_t: (B, T, hidden_dim) or (B, T, 2*hidden_dim)
        
        # Step 3: Head (classification or risk) applied per frame
        output = self.head(h_t)  # (B, T, num_classes) or (B, T, 1)
        
        return output, h_t
    
    
    def predict(self, x):
        """
        Inference mode — returns class predictions.
        
        Args:
            x : (batch, T, 13, 2)
            
        Returns:
            preds : (batch, T) — predicted class indices
            probs : (batch, T, num_classes) — class probabilities
        """
        logits, _ = self.forward(x)
        probs = torch.softmax(logits, dim=-1)
        preds = torch.argmax(probs, dim=-1)
        return preds, probs


# ── Helper function ───────────────────────────────────────────────────────────

def build_dgnn_lstm_baseline(
    dgnn_model,
    hidden_dim: int = 128,
    num_layers: int = 2,
    num_classes: int = 3,
    dropout: float = 0.3,
    bidirectional: bool = False,
    strategy: int = 1,
    use_velocity: bool = True,
):
    """
    Factory function to build DGNN+LSTM baseline.
    
    Args:
        dgnn_model : Pre-built DGNN spatial encoder
        hidden_dim : LSTM hidden state dimension
        num_layers : Number of LSTM layers
        num_classes : Output classes (3 for stable/transient/fall)
        dropout : Dropout probability
        bidirectional : Use bidirectional LSTM
        strategy : 1 (classification) or 2 (continuous risk)
        use_velocity : If True, concat [g_t, Δg_t]. If False, project g_t.
    
    Usage:
        from models.dgnn import build_dgnn
        dgnn = build_dgnn(config)
        model = build_dgnn_lstm_baseline(dgnn, hidden_dim=128, num_layers=2, strategy=2)
    """
    return DGNNLSTMBaseline(
        dgnn_model=dgnn_model,
        hidden_dim=hidden_dim,
        num_layers=num_layers,
        num_classes=num_classes,
        dropout=dropout,
        bidirectional=bidirectional,
        strategy=strategy,
        use_velocity=use_velocity,
    )