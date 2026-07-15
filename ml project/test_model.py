"""
Evaluate the trained GNN on circuit power/performance predictions.

Project: ML-Driven Circuit Optimization using Graph Neural Networks
Pipeline: parse_ispd_data.py → dataset.py → train_model.py → [test_model.py]

Evaluation suite
----------------
Primary metrics (GNN model):
  - MSE   — Mean Squared Error
  - RMSE  — Root MSE (same units as target)
  - MAE   — Mean Absolute Error
  - R²    — Coefficient of Determination (how much variance is explained)
  - ρ     — Pearson Correlation Coefficient (linearity of predictions)

Baseline comparison:
  A simple Linear Regression (MLP with no hidden layers) is trained on the
  graph-level mean feature vector and evaluated on the same data.
  The GNN's R² should significantly exceed the baseline — demonstrating
  that graph structure carries predictive signal beyond node features alone.

Output files
------------
  results/predictions.csv           — index, gnn_pred, baseline_pred, true
  results/prediction_histogram.png  — distribution of GNN predictions
  results/pred_vs_true.png          — scatter: GNN & baseline vs ground truth
  results/evaluation_summary.txt    — plain-text metric table
"""

import os
import csv

import numpy as np
import torch
import matplotlib
matplotlib.use("Agg")   # non-interactive backend — no display required
import matplotlib.pyplot as plt
from scipy.stats import pearsonr
from model import GraphAttentionNet, GraphNet

# ─────────────────────────────────────────────────────────────────────────────
# CONFIGURATION
# ─────────────────────────────────────────────────────────────────────────────
DATA_PATH   = "data_processed/data.pt"
MODEL_PATH  = "trained_model.pt"
RESULTS_DIR = "results"
os.makedirs(RESULTS_DIR, exist_ok=True)

# ─────────────────────────────────────────────────────────────────────────────
# LOAD DATA
# ─────────────────────────────────────────────────────────────────────────────
print("📂 Loading dataset...")
graphs = torch.load(DATA_PATH, weights_only=False)
print(f"✅ {len(graphs)} circuit graphs loaded")

in_channels = graphs[0].x.shape[1]
print(f"📊 Node feature dim: {in_channels}")

# ─────────────────────────────────────────────────────────────────────────────
# LOAD TRAINED GNN MODEL (auto-detect dims from saved weights)
# ─────────────────────────────────────────────────────────────────────────────
print(f"\n🧠 Loading model from {MODEL_PATH}...")
state = torch.load(MODEL_PATH, map_location="cpu", weights_only=False)

# Infer hidden_dim from saved Linear layer: fc.weight shape = [output, hidden]
hidden_dim = state["fc.weight"].shape[1]
print(f"   Auto-detected hidden_dim: {hidden_dim}")

# Try GAT first (primary model), fall back to GCN if key mismatch
if any("conv1.lin_src.weight" in k or "att_src" in k for k in state):
    model = GraphAttentionNet(input_dim=in_channels, hidden_dim=hidden_dim)
    arch_name = "GraphAttentionNet (GAT)"
else:
    model = GraphNet(input_dim=in_channels, hidden_dim=hidden_dim)
    arch_name = "GraphNet (GCN)"

model.load_state_dict(state)
model.eval()
print(f"✅ Loaded {arch_name}")

# ─────────────────────────────────────────────────────────────────────────────
# GNN INFERENCE
# ─────────────────────────────────────────────────────────────────────────────
print("\n🔮 Running GNN inference...")
gnn_preds, true_vals = [], []

with torch.no_grad():
    for g in graphs:
        pred = model(g.x, g.edge_index).view(-1).mean().item()
        gnn_preds.append(pred)
        true_vals.append(float(g.y.item()) if g.y is not None else None)

gnn_preds_arr = np.array(gnn_preds)
true_arr      = np.array([t for t in true_vals if t is not None], dtype=float)
has_labels    = len(true_arr) == len(gnn_preds_arr)

# ─────────────────────────────────────────────────────────────────────────────
# BASELINE: Linear Regression on mean node features
# ─────────────────────────────────────────────────────────────────────────────
print("📐 Training linear baseline...")

# Feature: mean node feature vector per graph → [num_graphs, feat_dim]
X_feat = np.stack([g.x.numpy().mean(axis=0) for g in graphs])  # [N, F]
y_feat = np.array([g.y.item() for g in graphs])                 # [N]

# Closed-form OLS: w = (XᵀX)⁻¹Xᵀy
X_b   = np.hstack([X_feat, np.ones((len(X_feat), 1))])           # add bias
try:
    w         = np.linalg.lstsq(X_b, y_feat, rcond=None)[0]
    base_preds = (X_b @ w)
except np.linalg.LinAlgError:
    base_preds = np.full_like(y_feat, y_feat.mean())

print("✅ Baseline fitted")

# COMPUTE METRICS

def compute_metrics(preds: np.ndarray, targets: np.ndarray, name: str) -> dict:
    """Return MSE, RMSE, MAE, R², Pearson ρ for a set of predictions."""
    mse    = float(np.mean((preds - targets) ** 2))
    rmse   = float(np.sqrt(mse))
    mae    = float(np.mean(np.abs(preds - targets)))
    ss_res = np.sum((targets - preds) ** 2)
    ss_tot = np.sum((targets - targets.mean()) ** 2)
    r2     = float(1 - ss_res / (ss_tot + 1e-10))

    # pearsonr requires at least 2 data points
    if len(preds) >= 2:
        rho, p_val = pearsonr(preds, targets)
        rho, p_val = float(rho), float(p_val)
    else:
        rho, p_val = 0.0, 1.0   # not meaningful for n=1

    return {"name": name, "MSE": mse, "RMSE": rmse,
            "MAE": mae, "R2": r2, "Pearson_rho": rho, "p_value": p_val}


results = {}
if has_labels:
    results["gnn"]      = compute_metrics(gnn_preds_arr, true_arr, arch_name)
    results["baseline"] = compute_metrics(base_preds,    true_arr, "Linear Baseline")

# PRINT EVALUATION TABLE
def print_metrics(m: dict):
    print(f"\n  ── {m['name']} ──")
    print(f"     MSE         : {m['MSE']:.6f}")
    print(f"     RMSE        : {m['RMSE']:.6f}")
    print(f"     MAE         : {m['MAE']:.6f}")
    print(f"     R²          : {m['R2']:.4f}  (1.0 = perfect)")
    print(f"     Pearson ρ   : {m['Pearson_rho']:.4f}  (p={m['p_value']:.3e})")

if has_labels:
    print("\n📈 Evaluation Results")
    print("=" * 50)
    for m in results.values():
        print_metrics(m)
    print()
    if results["gnn"]["R2"] > results["baseline"]["R2"]:
        lift = results["gnn"]["R2"] - results["baseline"]["R2"]
        print(f"  🎯 GNN outperforms linear baseline by ΔR² = +{lift:.4f}")
else:
    print("⚠️  No ground-truth labels — skipping metric computation.")

# SAVE SUMMARY TEXT FILE
summary_path = os.path.join(RESULTS_DIR, "evaluation_summary.txt")
with open(summary_path, "w") as f:
    f.write("ML-Driven Circuit Optimization — Evaluation Summary\n")
    f.write("=" * 52 + "\n\n")
    for m in results.values():
        f.write(f"Model   : {m['name']}\n")
        f.write(f"MSE     : {m['MSE']:.6f}\n")
        f.write(f"RMSE    : {m['RMSE']:.6f}\n")
        f.write(f"MAE     : {m['MAE']:.6f}\n")
        f.write(f"R²      : {m['R2']:.4f}\n")
        f.write(f"Pearson : {m['Pearson_rho']:.4f}  (p={m['p_value']:.3e})\n\n")
print(f"✅ Saved evaluation summary → {summary_path}")

# SAVE PREDICTIONS CSV
csv_path = os.path.join(RESULTS_DIR, "predictions.csv")
with open(csv_path, "w", newline="") as f:
    writer = csv.writer(f)
    writer.writerow(["index", "gnn_predicted", "baseline_predicted", "true"])
    for i, (gp, bp, t) in enumerate(zip(gnn_preds, base_preds, true_vals)):
        writer.writerow([i, f"{gp:.6f}", f"{bp:.6f}",
                         f"{t:.6f}" if t is not None else ""])
print(f"✅ Predictions → {csv_path}")

# VISUALIZATION 1 — Prediction distribution
plt.figure(figsize=(6, 3))
plt.hist(gnn_preds, bins=20, alpha=0.7, label="GNN", color="steelblue", edgecolor="white")
if has_labels:
    plt.hist(true_arr, bins=20, alpha=0.5, label="Ground Truth",
             color="green", edgecolor="white")
plt.xlabel("Metric Value")
plt.ylabel("Count")
plt.title("Prediction Distribution — Circuit Power/Performance")
plt.legend()
plt.tight_layout()
hist_path = os.path.join(RESULTS_DIR, "prediction_histogram.png")
plt.savefig(hist_path, dpi=150)
plt.close()
print(f"✅ Histogram → {hist_path}")

# VISUALIZATION 2 — Predicted vs True (GNN + baseline)
if has_labels:
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))

    for ax, preds, name, color in zip(
        axes,
        [gnn_preds_arr, base_preds],
        [arch_name, "Linear Baseline"],
        ["steelblue", "tomato"]
    ):
        m = results["gnn"] if "GAT" in name or "GCN" in name else results["baseline"]
        ax.scatter(true_arr, preds, alpha=0.7, s=50, color=color)
        lo = min(true_arr.min(), preds.min()) - 0.05
        hi = max(true_arr.max(), preds.max()) + 0.05
        ax.plot([lo, hi], [lo, hi], "k--", lw=1.5, label="Perfect fit")
        ax.set_xlabel("True Value")
        ax.set_ylabel("Predicted Value")
        ax.set_title(f"{name}\nR²={m['R2']:.3f}  ρ={m['Pearson_rho']:.3f}")
        ax.legend(fontsize=8)
        ax.grid(True, alpha=0.3)

    plt.suptitle("Predicted vs True — Circuit Power/Performance Metric",
                 fontsize=12, y=1.01)
    plt.tight_layout()
    scatter_path = os.path.join(RESULTS_DIR, "pred_vs_true.png")
    plt.savefig(scatter_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"✅ Scatter plot → {scatter_path}")

print("\n✅ Evaluation complete.")
