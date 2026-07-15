"""
GNN model architectures for circuit power and performance metric prediction.

Project: ML-Driven Circuit Optimization using Graph Neural Networks
Stack  : Python · PyTorch Geometric · NumPy · Pandas · Streamlit | Nov 2025

Two architectures are provided:

  GraphNet            — 2-layer GCN used as a lightweight baseline.
  GraphAttentionNet   — 2-layer GAT with multi-head attention, BatchNorm,
                        dropout, and proper batched global pooling.
                        This is the primary model for resume-level quality.

Key design choice — why GAT over plain GCN for circuit data?
  In ISPD benchmark circuits, not all net connections are equally important.
  Critical-path nets, high-fanout drivers, and clock networks deserve more
  weight during message passing. GAT learns these attention weights end-to-end,
  making it significantly more expressive than a uniform-aggregation GCN.
"""

import torch
import torch.nn.functional as F
from torch_geometric.nn import GCNConv, GATConv, global_mean_pool


# Baseline: 2-layer Graph Convolutional Network

class GraphNet(torch.nn.Module):
    """
    2-layer Graph Convolutional Network (GCN) — baseline model.

    Used as a performance comparison point against GraphAttentionNet.
    Aggregates neighbour features with uniform (degree-normalised) weights.

    Args:
        input_dim  (int): Node feature dimension (auto-detected from data)
        hidden_dim (int): Hidden layer width (default: 64)
        output_dim (int): Number of regression targets (default: 1)
    """

    def __init__(self, input_dim: int = 5, hidden_dim: int = 64, output_dim: int = 1):
        super().__init__()
        self.conv1 = GCNConv(input_dim, hidden_dim)
        self.conv2 = GCNConv(hidden_dim, hidden_dim)
        self.bn1   = torch.nn.BatchNorm1d(hidden_dim)
        self.bn2   = torch.nn.BatchNorm1d(hidden_dim)
        self.fc    = torch.nn.Linear(hidden_dim, output_dim)

    def forward(self, x: torch.Tensor, edge_index: torch.Tensor,
                batch: torch.Tensor = None) -> torch.Tensor:
        """
        Args:
            x          : Node features          [num_nodes, input_dim]
            edge_index : COO edge list           [2, num_edges]
            batch      : Node-to-graph mapping   [num_nodes]  (None for single graph)

        Returns:
            Predicted metric per graph           [num_graphs, output_dim]
        """
        x = F.relu(self.bn1(self.conv1(x, edge_index)))
        x = F.relu(self.bn2(self.conv2(x, edge_index)))

        # Graph-level pooling — use PyG batch vector when training in batches
        x = global_mean_pool(x, batch) if batch is not None else x.mean(dim=0, keepdim=True)
        return self.fc(x)


# Primary model: 2-layer Graph Attention Network

class GraphAttentionNet(torch.nn.Module):
    """
    2-layer Graph Attention Network (GAT) — primary prediction model.

    Learns per-edge attention coefficients so the network can focus on
    structurally important connections (e.g. critical nets in ISPD circuits)
    during neighbourhood aggregation — a key advantage over plain GCN.

    Architecture:
        Dropout(p)
        GATConv(input_dim → hidden_dim, heads=heads, concat=True)
        BatchNorm1d(hidden_dim)  →  ELU
        Dropout(p)
        GATConv(hidden_dim → hidden_dim, heads=1, concat=False)
        BatchNorm1d(hidden_dim)  →  ELU
        Global Mean Pooling  →  Linear(hidden_dim → output_dim)

    Args:
        input_dim  (int)  : Node feature dimension (auto-detected from data)
        hidden_dim (int)  : Total width after multi-head concat (default: 64)
        output_dim (int)  : Regression targets — 1 for single-metric (default: 1)
        heads      (int)  : Attention heads in layer 1 (default: 4)
        dropout  (float)  : Feature & attention dropout rate (default: 0.1)

    Note:
        hidden_dim must be divisible by heads.
        Layer 1 uses hidden_dim // heads per head; after concat the width is
        restored to hidden_dim, keeping the parameter count predictable.
    """

    def __init__(self, input_dim: int = 5, hidden_dim: int = 64,
                 output_dim: int = 1, heads: int = 4, dropout: float = 0.1):
        assert hidden_dim % heads == 0, "hidden_dim must be divisible by heads"
        super().__init__()

        # Layer 1 — multi-head attention; heads × (hidden_dim // heads) → concat → hidden_dim
        self.conv1 = GATConv(input_dim, hidden_dim // heads,
                             heads=heads, concat=True, dropout=dropout)
        # Layer 2 — single-head attention; output = hidden_dim (no concat)
        self.conv2 = GATConv(hidden_dim, hidden_dim,
                             heads=1, concat=False, dropout=dropout)

        self.bn1  = torch.nn.BatchNorm1d(hidden_dim)
        self.bn2  = torch.nn.BatchNorm1d(hidden_dim)
        self.fc   = torch.nn.Linear(hidden_dim, output_dim)
        self.drop = dropout

    def forward(self, x: torch.Tensor, edge_index: torch.Tensor,
                batch: torch.Tensor = None) -> torch.Tensor:
        """
        Args:
            x          : Node features          [num_nodes, input_dim]
            edge_index : COO edge list           [2, num_edges]
            batch      : Node-to-graph mapping   [num_nodes]  (None for single graph)

        Returns:
            Predicted metric per graph           [num_graphs, output_dim]
        """
        x = F.dropout(x, p=self.drop, training=self.training)
        x = F.elu(self.bn1(self.conv1(x, edge_index)))
        x = F.dropout(x, p=self.drop, training=self.training)
        x = F.elu(self.bn2(self.conv2(x, edge_index)))

        x = global_mean_pool(x, batch) if batch is not None else x.mean(dim=0, keepdim=True)
        return self.fc(x)
