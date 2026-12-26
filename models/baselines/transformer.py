"""
models/baselines/transformer.py
--------------------------------
DGNN + Transformer baseline for fall detection.

CRITICAL: This Transformer uses a CAUSAL MASK to ensure fairness.
Without causal masking, the model would see future frames, making it
incomparable to LSTM and Mamba (which are causal by design).

Architecture:
    Input : (batch, T, 13, 2) skeleton sequences
    DGNN  : Spatial encoder per frame → (batch, T, 128)
    [Velocity] : concat [g_t, Δg_t] → (batch, T, 256)
                 or projection g_t → (batch, T, 256) when use_velocity=False
    Positional Encoding → (batch, T, 256)
    Transformer Encoder (temporal, causal) → (batch, T, 256)
    Head  : Classification or Risk → output

Velocity ablation:
    use_velocity=True  (default): input = [g_t, Δg_t] (256-dim, concat)
    use_velocity=False (ablation): input = proj(g_t) (256-dim, linear projection)

    The Transformer sees the same dimensionality in both cases.
    Same architecture, same parameters — only the information content changes.

Usage:
    # Strategy 1 - Classification
    python evaluation/evaluate.py --checkpoint results/checkpoints/transformer_strategy1_best.pth --model transformer --strategy 1

    # Strategy 1 - Weighted
    python evaluation/evaluate.py --checkpoint results/checkpoints/transformer_strategy1_weighted_best.pth --model transformer --strategy 1

    # Strategy 2 - Continuous risk
    python evaluation/evaluate.py --checkpoint results/checkpoints/transformer_strategy2_best.pth --model transformer --strategy 2

    # Strategy 2 - Without velocity (ablation)
    model = build_dgnn_transformer_baseline(dgnn, strategy=2, use_velocity=False)
"""

import torch
import torch.nn as nn
import math


class PositionalEncoding(nn.Module):
    """
    Positional encoding for Transformer.
    Adds sinusoidal position information to input embeddings.
    """
    
    def __init__(self, d_model, max_len=5000, dropout=0.1):
        super().__init__()
        self.dropout = nn.Dropout(p=dropout)
        
        # Create positional encoding matrix
        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, d_model, 2).float() * (-math.log(10000.0) / d_model))
        
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        pe = pe.unsqueeze(0)  # (1, max_len, d_model)
        
        self.register_buffer('pe', pe)
    
    def forward(self, x):
        """
        Args:
            x: (batch, seq_len, d_model)
        Returns:
            x with positional encoding added
        """
        x = x + self.pe[:, :x.size(1), :]
        return self.dropout(x)


def generate_causal_mask(T, device):
    """
    Generate causal attention mask for Transformer.
    
    Args:
        T: sequence length
        device: torch device
    
    Returns:
        mask: (T, T) boolean mask
              mask[i, j] = True means position i CANNOT attend to position j
              i.e., True = masked (blocked), False = allowed
    
    Causal constraint: position i can only attend to j if j <= i
                      (cannot see future)
    """
    # Upper triangular matrix (excluding diagonal)
    # mask[i, j] = True if j > i (future positions)
    mask = torch.triu(torch.ones(T, T, device=device), diagonal=1).bool()
    return mask


class DGNNTransformerBaseline(nn.Module):
    """
    DGNN → Transformer → Classifier/Risk Head baseline.
    
    Transformer is causal (cannot see future frames).
    Supports velocity-augmented features [g_t, Δg_t].
    """
    
    def __init__(
        self,
        dgnn_model,
        d_model=256,           # ← 128→256 to match Mamba (no bottleneck)
        nhead=8,
        num_encoder_layers=2,
        dim_feedforward=512,   # ← 256→512 (scaled with d_model)
        dropout=0.1,
        num_classes=3,
        strategy=1,            # 1 (classification) or 2 (risk)
        use_velocity=True,     # If False, project g_t instead of concat [g_t, Δg_t]
    ):
        super().__init__()
        
        self.dgnn = dgnn_model
        self.d_model = d_model
        self.strategy = strategy
        self.use_velocity = use_velocity
        
        # When velocity is disabled, project DGNN output (128) to d_model (256)
        if not use_velocity:
            self.input_proj = nn.Linear(128, d_model)
        
        # Positional encoding
        self.pos_encoder = PositionalEncoding(d_model, dropout=dropout)
        
        # Transformer encoder
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=nhead,
            dim_feedforward=dim_feedforward,
            dropout=dropout,
            batch_first=True  # (batch, seq, feature)
        )
        
        self.transformer_encoder = nn.TransformerEncoder(
            encoder_layer,
            num_layers=num_encoder_layers
        )
        
        # Head depends on strategy
        if strategy == 1:
            # Classification head
            self.head = nn.Sequential(
                nn.Linear(d_model, d_model),
                nn.ReLU(),
                nn.Dropout(dropout),
                nn.Linear(d_model, num_classes)
            )
        elif strategy == 2:
            # Risk head (continuous risk)
            self.head = nn.Sequential(
                nn.Linear(d_model, d_model // 2),
                nn.ReLU(),
                nn.Dropout(dropout),
                nn.Linear(d_model // 2, 1),
                nn.Sigmoid()  # r_t ∈ [0, 1]
            )
        else:
            raise ValueError(f"Invalid strategy: {strategy}")
    
    def forward(self, x):
        """
        Forward pass with optional velocity-augmented features and causal masking.
        
        Args:
            x: (batch, T, 13, 2) - skeleton sequences
        
        Returns:
            output: (batch, T, num_classes) for Strategy 1
                    (batch, T, 1) for Strategy 2
            features: (batch, T, d_model) - latent representations
        """
        batch_size, T, num_joints, coords = x.shape
        
        # Apply DGNN per-frame WITH velocity
        features = []
        g_prev = None
        
        for t in range(T):
            frame_t = x[:, t, :, :].contiguous()  # (batch, 13, 2)
            g_t = self.dgnn(frame_t)  # (batch, 128)
            
            if self.use_velocity:
                # Compute velocity (same as Mamba)
                if t > 0 and g_prev is not None:
                    g_diff = g_t - g_prev  # (batch, 128)
                else:
                    g_diff = torch.zeros_like(g_t)
                
                # Concatenate position and velocity
                g_augmented = torch.cat([g_t, g_diff], dim=-1)  # (batch, 256)
            else:
                # Ablation: project g_t to d_model dimension (no velocity info)
                g_augmented = self.input_proj(g_t)  # (batch, 256)
            
            features.append(g_augmented)
            g_prev = g_t.clone()
        
        features = torch.stack(features, dim=1)  # (batch, T, 256)
        
        # Add positional encoding
        features = self.pos_encoder(features)
        
        # Generate causal mask
        # CRITICAL: Without this, Transformer sees future frames
        causal_mask = generate_causal_mask(T, device=x.device)
        
        # Apply Transformer with causal mask
        # src_mask ensures position i cannot attend to j > i
        h = self.transformer_encoder(features, mask=causal_mask)  # (batch, T, d_model)
        
        # Apply head (classifier or risk)
        output = self.head(h)  # (batch, T, num_classes) or (batch, T, 1)
        
        return output, h


def build_dgnn_transformer_baseline(
    dgnn_model,
    d_model=256,  # Match Mamba
    nhead=8,
    num_encoder_layers=2,
    dim_feedforward=512,  # Scaled with d_model
    dropout=0.1,
    num_classes=3,
    strategy=1,  # 1=classification, 2=risk
    use_velocity=True,
):
    """
    Factory function to build DGNN + Transformer baseline.
    
    Args:
        dgnn_model: Pre-built DGNN spatial encoder
        d_model: Transformer hidden dimension (must match DGNN output)
        nhead: Number of attention heads
        num_encoder_layers: Number of Transformer layers
        dim_feedforward: Feedforward network dimension
        dropout: Dropout probability
        num_classes: Number of output classes {stable, transient, fall}
        strategy: 1 (classification) or 2 (continuous risk)
        use_velocity: If True, concat [g_t, Δg_t]. If False, project g_t.
    
    Returns:
        DGNNTransformerBaseline model
    """
    model = DGNNTransformerBaseline(
        dgnn_model=dgnn_model,
        d_model=d_model,
        nhead=nhead,
        num_encoder_layers=num_encoder_layers,
        dim_feedforward=dim_feedforward,
        dropout=dropout,
        num_classes=num_classes,
        strategy=strategy,
        use_velocity=use_velocity,
    )
    
    return model


# ── Test ──────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    """Test Transformer baseline with causal mask."""
    
    # Mock DGNN
    class MockDGNN(nn.Module):
        def __init__(self):
            super().__init__()
            self.fc = nn.Linear(26, 128)
        
        def forward(self, x):
            # x: (batch, 13, 2)
            x = x.reshape(x.size(0), -1)  # (batch, 26)
            return self.fc(x)  # (batch, 128)
    
    dgnn = MockDGNN()
    model = build_dgnn_transformer_baseline(
        dgnn_model=dgnn,
        d_model=256,  # Match Mamba
        nhead=8,
        num_encoder_layers=2,
        num_classes=3,
        strategy=1
    )
    
    # Test input
    x = torch.randn(4, 30, 13, 2)  # (batch=4, T=30, 13 joints, (x,y))
    
    logits, features = model(x)
    
    print("Input shape:", x.shape)
    print("Logits shape:", logits.shape)  # (4, 30, 3)
    print("Features shape:", features.shape)  # (4, 30, 256)
    
    # Test causal mask
    T = 30
    mask = generate_causal_mask(T, device='cpu')
    print("\nCausal mask shape:", mask.shape)
    print("Mask[0, :5]:", mask[0, :5])  # Frame 0 can see frames 0 (False = allowed)
    print("Mask[5, :10]:", mask[5, :10])  # Frame 5 can see 0-5, not 6+ (True = blocked)
    
    # Count parameters
    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"\nTotal parameters: {n_params:,}")
    
    print("\n✓ Transformer baseline with causal masking implemented successfully.")