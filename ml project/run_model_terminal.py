"""
CLI inference script — load trained model and run prediction on a sample graph.

Usage:
    python run_model_terminal.py

Requires:
    - trained_model.pt  (produced by train_model.py)
    - data_processed/data.pt  (produced by dataset.py)
"""

import torch
from torch_geometric.data import Data
from model import GraphNet, GraphAttentionNet

# SAFE GLOBALS (required for PyTorch >= 2.x when weights_only=False)
try:
    from torch.serialization import add_safe_globals
    add_safe_globals([Data])
except Exception:
    pass  # Older PyTorch versions don't need this

# LOAD DATASET FIRST — so we can auto-detect input_dim
print("📂 Loading dataset...")
graphs = torch.load("data_processed/data.pt", weights_only=False)

if not isinstance(graphs, list) or len(graphs) == 0:
    print("⚠️  No graph data found in data_processed/data.pt. Run dataset.py first.")
    exit(1)

# Auto-detect feature dimension from the actual data
# (avoids hardcoded mismatch between training and inference)
input_dim = graphs[0].x.shape[1]
print(f"📊 Detected node feature dimension: {input_dim}")

# LOAD MODEL — dimensions must match those used during training
print("\n🔧 Loading trained model...")

# Load raw state dict to infer hidden_dim automatically
state_dict = torch.load("trained_model.pt", weights_only=False)

# Infer hidden_dim from the saved weight shape (conv1.lin.weight or fc.weight)
# fc.weight shape is [output_dim, hidden_dim] → hidden_dim is dim 1
hidden_dim = state_dict["fc.weight"].shape[1]
print(f"📊 Detected hidden dimension from weights: {hidden_dim}")

# Detect architecture from saved weight keys (GAT has attention weight keys)
if any("att_src" in k or "lin_src" in k for k in state_dict):
    model     = GraphAttentionNet(input_dim=input_dim, hidden_dim=hidden_dim, output_dim=1)
    arch_name = "GraphAttentionNet (GAT)"
else:
    model     = GraphNet(input_dim=input_dim, hidden_dim=hidden_dim, output_dim=1)
    arch_name = "GraphNet (GCN)"

model.load_state_dict(state_dict)
model.eval()
print(f"✅ Model loaded successfully!  [{arch_name}]\n")

# RUN INFERENCE ON ALL GRAPHS
print(f"🔍 Running inference on {len(graphs)} graph(s)...\n")

with torch.no_grad():
    for i, sample in enumerate(graphs):
        pred_val = model(sample.x, sample.edge_index).view(-1).mean().item()
        true_val = f"{sample.y.item():.4f}" if sample.y is not None else "N/A"
        print(
            f"  Graph {i:3d} | nodes: {sample.num_nodes:4d} | "
            f"edges: {sample.num_edges:4d} | "
            f"pred: {pred_val:.4f} | "
            f"true: {true_val}"
        )

print("\n✅ Inference complete.")
