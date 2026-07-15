"""
Interactive Streamlit Dashboard — ML-Driven Circuit Optimization using GNNs

Project: ML-Driven Circuit Optimization using Graph Neural Networks
Stack  : Python · PyTorch Geometric · NumPy · Pandas · Streamlit | Nov 2025

Tabs
----
  🏠 Overview        — model info, dataset stats, evaluation summary
  📊 Predictions     — interactive prediction explorer with true-vs-pred chart
  🔬 Graph Explorer  — circuit topology viewer per design
  📈 Training        — loss curve and training history table
"""

import os
import csv

import streamlit as st
import torch
import numpy as np
import pandas as pd
import networkx as nx
import matplotlib.pyplot as plt
from torch_geometric.data import Data
from torch.serialization import add_safe_globals
from model import GraphAttentionNet, GraphNet

add_safe_globals([Data])

# PAGE CONFIG
st.set_page_config(
    page_title="ML-Driven Circuit Optimization",
    page_icon="⚡",
    layout="wide",
)

# HEADER
st.title("⚡ ML-Driven Circuit Optimization using Graph Neural Networks")
st.caption("Python · PyTorch Geometric · NumPy · Pandas · Streamlit | Nov 2025")
st.divider()

# GUARD — required files
missing = []
if not os.path.exists("trained_model.pt"):
    missing.append("`trained_model.pt` — run `python train_model.py`")
if not os.path.exists("data_processed/data.pt"):
    missing.append("`data_processed/data.pt` — run `python dataset.py`")

if missing:
    st.error("Required files not found:")
    for m in missing:
        st.markdown(f"  - {m}")
    st.stop()

# LOAD DATA & MODEL  (cached so Streamlit doesn't reload on every interaction)
@st.cache_resource(show_spinner="Loading model and running inference…")
def load_model_and_data():
    """
    Load dataset, model, and run inference in one cached call.

    Using @st.cache_resource (not @st.cache_data) because the model is a
    mutable, non-serialisable PyTorch object. Predictions are computed here
    so we never need to reference `model` from a @st.cache_data closure,
    which would cause an UnhashableTypeError in Streamlit's cache system.
    """
    graphs     = torch.load("data_processed/data.pt", map_location="cpu", weights_only=False)
    state_dict = torch.load("trained_model.pt",       map_location="cpu", weights_only=False)

    in_channels = graphs[0].x.shape[1]
    hidden_dim  = state_dict["fc.weight"].shape[1]

    if any("att_src" in k or "lin_src" in k for k in state_dict):
        model      = GraphAttentionNet(input_dim=in_channels, hidden_dim=hidden_dim)
        arch_label = "GraphAttentionNet (GAT)"
    else:
        model      = GraphNet(input_dim=in_channels, hidden_dim=hidden_dim)
        arch_label = "GraphNet (GCN)"

    model.load_state_dict(state_dict)
    model.eval()

    # Run inference for all graphs while model is in scope
    preds, trues = [], []
    with torch.no_grad():
        for g in graphs:
            p = model(g.x, g.edge_index).view(-1).mean().item()
            preds.append(p)
            trues.append(float(g.y.item()) if g.y is not None else None)

    return graphs, model, arch_label, in_channels, hidden_dim, preds, trues


graphs, model, arch_label, in_channels, hidden_dim, all_preds, all_trues = load_model_and_data()

# TABS
tab_overview, tab_preds, tab_graph, tab_train = st.tabs(
    ["🏠 Overview", "📊 Predictions", "🔬 Graph Explorer", "📈 Training"]
)

# TAB 1 — OVERVIEW
with tab_overview:
    st.subheader("Project Summary")
    st.markdown("""
    **Objective**: Predict circuit power and performance metrics from ISPD benchmark
    circuit files using Graph Neural Networks, enabling fast data-driven design-space
    exploration without expensive physical simulation.

    **Pipeline**:
    ```
    ISPD DEF Files → Graph JSON → PyTorch Dataset → GNN Training → Evaluation → Dashboard
    ```
    """)

    st.divider()

    # Model details
    col1, col2, col3 = st.columns(3)
    num_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    col1.metric("Architecture",   arch_label.split("(")[0].strip())
    col2.metric("Parameters",     f"{num_params:,}")
    col3.metric("Node Feature Dim", str(in_channels))

    col4, col5, col6 = st.columns(3)
    col4.metric("Total Graphs",   str(len(graphs)))
    col5.metric("Hidden Dim",     str(hidden_dim))
    col6.metric("Attention Heads", "4" if "GAT" in arch_label else "—")

    st.divider()

    # Evaluation summary if file exists
    summary_path = "results/evaluation_summary.txt"
    if os.path.exists(summary_path):
        st.subheader("📋 Evaluation Summary")
        with open(summary_path) as f:
            content = f.read()
        # Parse into a table
        rows = []
        current = {}
        for line in content.splitlines():
            if ":" in line:
                key, val = line.split(":", 1)
                key, val = key.strip(), val.strip()
                if key == "Model":
                    if current:
                        rows.append(current)
                    current = {"Model": val}
                elif key in ("MSE", "RMSE", "MAE", "R²", "Pearson"):
                    current[key] = val
        if current:
            rows.append(current)

        if rows:
            df_eval = pd.DataFrame(rows).set_index("Model")
            st.dataframe(df_eval, use_container_width=True)
        else:
            st.code(content)
    else:
        st.info("Run `python test_model.py` to generate the evaluation summary.")

    # Architecture diagram
    st.divider()
    st.subheader("🧠 Model Architecture")
    if "GAT" in arch_label:
        st.markdown("""
        ```
        Input: Node feature matrix  [num_nodes × 5]
            ↓ Dropout(0.1)
        GATConv(5 → 64, heads=4)  — 4 parallel attention heads
            ↓ BatchNorm1d  →  ELU
            ↓ Dropout(0.1)
        GATConv(64 → 64, heads=1) — single-head refinement
            ↓ BatchNorm1d  →  ELU
        Global Mean Pooling       — graph-level embedding [1 × 64]
            ↓
        Linear(64 → 1)            — regression head
            ↓
        Output: Predicted Power / Performance Metric
        ```
        """)
    else:
        st.markdown("""
        ```
        Input: Node feature matrix  [num_nodes × 5]
        GCNConv(5 → 64)   →  BatchNorm  →  ReLU
        GCNConv(64 → 64)  →  BatchNorm  →  ReLU
        Global Mean Pooling  →  Linear(64 → 1)
        Output: Predicted Power / Performance Metric
        ```
        """)


# TAB 2 — PREDICTIONS
with tab_preds:
    st.subheader("Prediction Explorer")

    # Predictions table
    df_preds = pd.DataFrame({
        "Graph Index": range(len(all_preds)),
        "Predicted":   [f"{p:.4f}" for p in all_preds],
        "True":        [f"{t:.4f}" if t is not None else "—" for t in all_trues],
        "Error":       [f"{abs(p - t):.4f}" if t is not None else "—"
                        for p, t in zip(all_preds, all_trues)],
    })

    st.dataframe(df_preds, use_container_width=True, height=280)

    # Aggregate stats
    valid_pairs = [(p, t) for p, t in zip(all_preds, all_trues) if t is not None]
    if valid_pairs:
        st.divider()
        preds_arr = np.array([p for p, _ in valid_pairs])
        trues_arr = np.array([t for _, t in valid_pairs])

        c1, c2, c3, c4 = st.columns(4)
        mse  = float(np.mean((preds_arr - trues_arr) ** 2))
        rmse = float(np.sqrt(mse))
        mae  = float(np.mean(np.abs(preds_arr - trues_arr)))
        ss_res = np.sum((trues_arr - preds_arr) ** 2)
        ss_tot = np.sum((trues_arr - trues_arr.mean()) ** 2)
        r2 = float(1 - ss_res / (ss_tot + 1e-10))

        c1.metric("MSE",  f"{mse:.5f}")
        c2.metric("RMSE", f"{rmse:.5f}")
        c3.metric("MAE",  f"{mae:.5f}")
        c4.metric("R²",   f"{r2:.4f}")

        # Scatter plot
        st.divider()
        st.subheader("Predicted vs True")
        fig, ax = plt.subplots(figsize=(5, 4))
        ax.scatter(trues_arr, preds_arr, alpha=0.7, s=60, color="steelblue")
        lo = min(trues_arr.min(), preds_arr.min()) - 0.05
        hi = max(trues_arr.max(), preds_arr.max()) + 0.05
        ax.plot([lo, hi], [lo, hi], "k--", lw=1.5, label="Perfect fit")
        ax.set_xlabel("True Value")
        ax.set_ylabel("Predicted Value")
        ax.set_title(f"GNN Predictions (R²={r2:.3f})")
        ax.legend()
        ax.grid(True, alpha=0.3)
        plt.tight_layout()
        st.pyplot(fig)
        plt.close()


# TAB 3 — GRAPH EXPLORER
with tab_graph:
    st.subheader("Circuit Graph Explorer")

    index = st.slider("Select Circuit Design", 0, len(graphs) - 1, 0,
                      help="Navigate through ISPD benchmark designs")
    g     = graphs[index]
    pred  = all_preds[index]
    true  = all_trues[index]

    # Stats row
    c1, c2, c3, c4, c5 = st.columns(5)
    c1.metric("Design Index",  str(index))
    c2.metric("Components (nodes)", str(g.num_nodes))
    c3.metric("Net Connections (edges)", str(g.num_edges))
    c4.metric("Predicted Metric", f"{pred:.4f}")
    c5.metric("True Metric", f"{true:.4f}" if true is not None else "N/A")

    st.divider()

    # Build NetworkX graph
    edge_np = g.edge_index.cpu().numpy()
    G = nx.Graph()
    G.add_nodes_from(range(g.num_nodes))
    for src, dst in edge_np.T:
        G.add_edge(int(src), int(dst))

    # Colour nodes by degree (highlights high-fanout nets)
    degrees   = np.array([G.degree(n) for n in range(g.num_nodes)])
    norm_deg  = (degrees - degrees.min()) / (degrees.max() - degrees.min() + 1e-8)
    node_colors = plt.cm.plasma(norm_deg)   # type: ignore

    col_graph, col_info = st.columns([2, 1])

    with col_graph:
        fig, ax = plt.subplots(figsize=(6, 5))
        pos = nx.spring_layout(G, seed=42, k=0.5)
        nx.draw(
            G, pos, ax=ax,
            node_color=node_colors, node_size=max(10, 300 // max(g.num_nodes, 1)),
            edge_color="#cccccc", width=0.5, with_labels=False
        )
        ax.set_title(f"Design {index} — {g.num_nodes} nodes, {g.num_edges} edges\n"
                     f"Node colour = connection degree (purple→yellow = low→high)")
        plt.tight_layout()
        st.pyplot(fig)
        plt.close()

    with col_info:
        st.markdown("**Graph Statistics**")
        deg_arr = np.array([d for _, d in G.degree()])
        stats = {
            "Avg degree":    f"{deg_arr.mean():.2f}",
            "Max degree":    str(int(deg_arr.max())),
            "Min degree":    str(int(deg_arr.min())),
            "Connected":     str(nx.is_connected(G)),
            "Components":    str(nx.number_connected_components(G)),
        }
        for k, v in stats.items():
            st.markdown(f"- **{k}**: {v}")

        st.divider()
        st.markdown("**Feature Statistics**")
        feat = g.x.numpy()
        feat_df = pd.DataFrame(feat).describe().round(3)
        feat_df.index.name = "stat"
        feat_df.columns = [f"f{i}" for i in range(feat.shape[1])]
        st.dataframe(feat_df, use_container_width=True)


# TAB 4 — TRAINING
with tab_train:
    st.subheader("Training History")

    loss_csv  = "results/loss_history.csv"
    loss_img  = "results/training_loss.png"

    if os.path.exists(loss_csv):
        df_loss = pd.read_csv(loss_csv)

        # Dual loss curve
        fig, ax = plt.subplots(figsize=(8, 4))
        ax.plot(df_loss["epoch"], df_loss["train_mse"],
                label="Train MSE", color="steelblue", lw=2)
        ax.plot(df_loss["epoch"], df_loss["val_mse"],
                label="Val MSE",   color="tomato",    lw=2, linestyle="--")

        best_epoch = df_loss["val_mse"].idxmin() + 1
        best_val   = df_loss["val_mse"].min()
        ax.axvline(x=best_epoch, color="green", linestyle=":", lw=1.5,
                   label=f"Best epoch ({best_epoch})")
        ax.set_xlabel("Epoch")
        ax.set_ylabel("MSE Loss")
        ax.set_title("GNN Training — Circuit Power/Performance Prediction")
        ax.legend()
        ax.grid(True, alpha=0.3)
        plt.tight_layout()
        st.pyplot(fig)
        plt.close()

        # Summary metrics
        c1, c2, c3 = st.columns(3)
        c1.metric("Best Epoch",     str(best_epoch))
        c2.metric("Best Val MSE",   f"{best_val:.5f}")
        c3.metric("Total Epochs",   str(len(df_loss)))

        st.divider()
        st.subheader("Full Loss Table")
        st.dataframe(df_loss.style.format({"train_mse": "{:.5f}", "val_mse": "{:.5f}"}),
                     use_container_width=True, height=300)

    elif os.path.exists(loss_img):
        st.image(loss_img, caption="Training Loss Curve", use_container_width=True)
    else:
        st.info("Run `python train_model.py` to generate training history.")
