"""
models/dgnn.py
--------------
Directed Graph Neural Network (DGNN) for skeleton-based spatial encoding.

Reference: Shi et al., CVPR 2019
"Skeleton-Based Action Recognition with Directed Graph Neural Networks"

This implementation:
- Uses only the DGN (Directed Graph Network) blocks from Shi et al.
- Excludes the TCN layers (temporal modeling is handled by Mamba/LSTM)
- Excludes the classification head (handled by downstream modules)
- Output: g_t ∈ R^128 per frame — spatial biomechanical features
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class DirectedGraphConv(nn.Module):
    """
    Single directed graph convolution layer.
    
    Aggregates features from neighbors along directed edges.
    Edge direction encodes anatomical hierarchy (proximal → distal).
    """
    
    def __init__(self, in_channels, out_channels, adj_matrix):
        super().__init__()
        
        self.in_channels = in_channels
        self.out_channels = out_channels
        
        # Adjacency matrix defines graph structure
        # Convention: adj_matrix[src, dst] = 1 means edge from src → dst
        # For aggregation: destination receives from sources
        # Therefore we need adj.T @ x so that row dst aggregates from column src
        self.register_buffer('adj', adj_matrix.transpose(0, 1))  # Transpose once at init
        
        # Learnable weight for aggregation
        self.weight = nn.Parameter(torch.FloatTensor(in_channels, out_channels))
        self.bias = nn.Parameter(torch.zeros(out_channels))
        nn.init.kaiming_uniform_(self.weight)
    
    
    def forward(self, x):
        """
        x : (batch, num_joints, in_channels)
        returns : (batch, num_joints, out_channels)
        """
        # Graph convolution: aggregate features along edges
        # x_agg[dst] = sum over src of x[src] (weighted by adj)
        x_agg = torch.matmul(self.adj, x)  # (batch, num_joints, in_channels)
        out = torch.matmul(x_agg, self.weight) + self.bias  # (batch, num_joints, out_channels)
        
        return out


class DGNBlock(nn.Module):
    """
    Directed Graph Network block with residual connection.
    
    DGConv → BatchNorm → ReLU → Dropout → Residual
    """
    
    def __init__(self, in_channels, out_channels, adj_matrix, dropout=0.3):
        super().__init__()
        
        self.dgconv = DirectedGraphConv(in_channels, out_channels, adj_matrix)
        self.bn = nn.BatchNorm1d(out_channels)
        self.relu = nn.ReLU(inplace=True)
        self.dropout = nn.Dropout(dropout)
        
        # Residual projection if channels mismatch
        self.residual = None
        if in_channels != out_channels:
            self.residual = nn.Linear(in_channels, out_channels)
    
    
    def forward(self, x):
        """
        x : (batch, num_joints, in_channels)
        returns : (batch, num_joints, out_channels)
        """
        identity = x
        
        out = self.dgconv(x)  # (batch, num_joints, out_channels)
        
        # BatchNorm expects (batch, channels, spatial)
        out = out.permute(0, 2, 1)  # (batch, out_channels, num_joints)
        out = self.bn(out)
        out = out.permute(0, 2, 1)  # (batch, num_joints, out_channels)
        
        out = self.relu(out)
        out = self.dropout(out)
        
        # Residual connection
        if self.residual is not None:
            identity = self.residual(identity)
        
        out = out + identity
        
        return out


class DGNN(nn.Module):
    """
    DGNN spatial encoder.
    
    Stacks multiple DGN blocks to learn hierarchical spatial features.
    No temporal component — processes one frame at a time.
    """
    
    def __init__(
        self,
        num_joints: int = 13,
        in_channels: int = 2,
        hidden_channels: list = [64, 64, 128, 128],
        output_channels: int = 128,
        adj_matrix: torch.Tensor = None,
        dropout: float = 0.5
    ):
        super().__init__()
        
        self.num_joints = num_joints
        self.in_channels = in_channels
        
        # Build adjacency matrix if not provided
        if adj_matrix is None:
            adj_matrix = self._build_default_adjacency()
        self.register_buffer('adj', adj_matrix)
        
        # Input projection: (num_joints, 2) → (num_joints, hidden_channels[0])
        self.input_proj = nn.Sequential(
            nn.Linear(in_channels, hidden_channels[0]),
            nn.BatchNorm1d(hidden_channels[0]),
            nn.ReLU(inplace=True)
        )
        
        # Stack of DGN blocks
        self.dgn_blocks = nn.ModuleList()
        channels = [hidden_channels[0]] + hidden_channels
        
        for i in range(len(hidden_channels)):
            self.dgn_blocks.append(
                DGNBlock(
                    in_channels=channels[i],
                    out_channels=channels[i + 1],
                    adj_matrix=self.adj,
                    dropout=dropout
                )
            )
        
        # Global pooling: aggregate all joints into single feature vector
        # (batch, num_joints, hidden_channels[-1]) → (batch, output_channels)
        self.global_pool = nn.AdaptiveAvgPool1d(1)
        
        # Output projection
        self.output_proj = nn.Linear(hidden_channels[-1], output_channels)
    
    
    def _build_default_adjacency(self):
        """
        Build default adjacency matrix for 13-joint skeleton.
        Based on dgnn_config.yaml edges.
        """
        num_joints = self.num_joints
        adj = torch.zeros((num_joints, num_joints))
        
        # Directed edges from config (proximal → distal)
        edges = [
            (1, 0), (2, 0),    # shoulders → nose
            (1, 3), (3, 5),    # left arm
            (2, 4), (4, 6),    # right arm
            (1, 2),            # shoulders
            (1, 7), (2, 8),    # shoulders → hips
            (7, 8),            # hips
            (7, 9), (9, 11),   # left leg
            (8, 10), (10, 12)  # right leg
        ]
        
        for (i, j) in edges:
            adj[i, j] = 1.0
        
        # Add self-loops for stability
        adj += torch.eye(num_joints)
        
        # Normalize adjacency matrix (row-wise)
        row_sum = adj.sum(dim=1, keepdim=True)
        adj = adj / (row_sum + 1e-6)
        
        return adj
    
    
    def forward(self, x):
        """
        Forward pass — spatial encoding only.
        
        Args:
            x : (batch, num_joints, 2) — single frame keypoints
        
        Returns:
            g_t : (batch, output_channels) — spatial feature vector
        """
        batch_size = x.shape[0]
        
        # Input projection per joint
        # x: (batch, num_joints, 2)
        x_proj = x.view(batch_size * self.num_joints, self.in_channels)
        x_proj = self.input_proj(x_proj)  # (batch*num_joints, hidden[0])
        x_proj = x_proj.view(batch_size, self.num_joints, -1)  # (batch, num_joints, hidden[0])
        
        # Apply DGN blocks
        out = x_proj
        for block in self.dgn_blocks:
            out = block(out)  # (batch, num_joints, hidden[-1])
        
        # Global pooling across joints
        out = out.permute(0, 2, 1)  # (batch, hidden[-1], num_joints)
        out = self.global_pool(out)  # (batch, hidden[-1], 1)
        out = out.squeeze(-1)  # (batch, hidden[-1])
        
        # Output projection
        g_t = self.output_proj(out)  # (batch, output_channels)
        
        return g_t


# ── Factory function ──────────────────────────────────────────────────────────

def build_dgnn(config: dict = None):
    """
    Build DGNN from config dict or use defaults.
    
    Usage:
        import yaml
        with open('configs/dgnn_config.yaml') as f:
            config = yaml.safe_load(f)
        dgnn = build_dgnn(config['model'])
    """
    if config is None:
        config = {}
    
    return DGNN(
        num_joints=config.get('num_joints', 13),
        in_channels=config.get('in_channels', 2),
        hidden_channels=config.get('layers', {}).get('hidden_channels', [64, 64, 128, 128]),
        output_channels=config.get('layers', {}).get('output_channels', 128),
        dropout=config.get('dropout', 0.5)
    )