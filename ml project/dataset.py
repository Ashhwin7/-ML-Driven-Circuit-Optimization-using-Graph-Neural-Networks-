"""
Build the PyTorch dataset of ISPD circuit graphs for GNN training.

Pipeline position: Step 2 of 4
  parse_ispd_data.py → [dataset.py] → train_model.py → test_model.py

Run this script AFTER parse_ispd_data.py to create data_processed/data.pt.

What it does:
  1. Scans data_raw/ for graph.json files created by parse_ispd_data.py
  2. Converts each JSON into a PyTorch Geometric Data object
  3. Saves the list of graphs to data_processed/data.pt

Why a plain list (not InMemoryDataset)?
  All downstream scripts (train_model, test_model, run_model_terminal,
  app_with_model) load data with:
      graphs = torch.load("data_processed/data.pt")
  and iterate directly:
      for g in graphs: ...
  Using PyG's InMemoryDataset saves a (data, slices) tuple which is
  incompatible with that pattern. A plain list is simpler and correct.

Critical note on edge_index orientation:
  parse_ispd_data.py stores edges as [[src, dst], [src, dst], ...]
  → shape [num_edges, 2].
  PyTorch Geometric requires shape [2, num_edges].
  We fix this with .t().contiguous() during loading.

Usage:
    python dataset.py

Output:
    data_processed/data.pt  — list of torch_geometric.data.Data objects
"""

import os
import json

import numpy as np
import torch
from torch_geometric.data import Data

# CONFIGURATION
INPUT_DIR  = "data_raw"
OUTPUT_DIR = "data_processed"
OUTPUT_FILE = os.path.join(OUTPUT_DIR, "data.pt")

os.makedirs(OUTPUT_DIR, exist_ok=True)

# LOAD RAW GRAPHS
print("🔄 Building dataset from graph JSON files...\n")

raw_graphs = []   # (x_tensor, edge_index_tensor, y_tensor)

for folder in sorted(os.listdir(INPUT_DIR)):
    json_path = os.path.join(INPUT_DIR, folder, "graph.json")

    if not os.path.isfile(json_path):
        continue

    with open(json_path, "r") as f:
        js = json.load(f)

    # Node features: [num_nodes, num_features]
    x = torch.tensor(js["node_features"], dtype=torch.float)

    # Edge index: JSON stores [[src, dst], ...] → shape [num_edges, 2]
    # PyG requires [2, num_edges] → transpose
    edge_index = torch.tensor(js["edge_index"], dtype=torch.long).t().contiguous()

    # Regression target (normalised HPWL from parse_ispd_data.py)
    y = torch.tensor([js.get("target_metric", 0.0)], dtype=torch.float)

    raw_graphs.append((folder, x, edge_index, y))
    print(f"  📄 {folder:30s} — nodes: {x.shape[0]:4d}, edges: {edge_index.shape[1]:4d}")

if not raw_graphs:
    print("⚠️  No graph.json files found. Run parse_ispd_data.py first.")
    exit(1)

# FEATURE NORMALISATION  (per-feature min-max across all graphs)
# Stack all node feature matrices to compute global per-column statistics.
# This ensures consistent scale regardless of die size or coordinate system.
all_x = torch.cat([x for _, x, _, _ in raw_graphs], dim=0)  # [total_nodes, F]

feat_min = all_x.min(dim=0).values   # [F]
feat_max = all_x.max(dim=0).values   # [F]
feat_range = (feat_max - feat_min).clamp(min=1e-8)

print(f"\n📊 Feature ranges before normalisation:")
for i in range(all_x.shape[1]):
    print(f"   feat[{i}]: [{feat_min[i]:.4f}, {feat_max[i]:.4f}]")

# BUILD FINAL DATASET
data_list = []
for folder, x, edge_index, y in raw_graphs:
    x_norm = (x - feat_min) / feat_range   # min-max normalise to [0, 1]
    graph  = Data(x=x_norm, edge_index=edge_index, y=y)
    data_list.append(graph)

torch.save(data_list, OUTPUT_FILE)
print(f"\n✅ Saved {len(data_list)} graphs → {OUTPUT_FILE}")
print(f"   Node feature dim : {data_list[0].x.shape[1]}")
print(f"   Target range     : [{min(g.y.item() for g in data_list):.4f}, "
      f"{max(g.y.item() for g in data_list):.4f}]")
