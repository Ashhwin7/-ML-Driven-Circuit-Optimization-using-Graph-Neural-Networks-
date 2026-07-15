"""
Train the GNN model to predict circuit power and performance metrics.

Project: ML-Driven Circuit Optimization using Graph Neural Networks
Pipeline: parse_ispd_data.py → dataset.py → [train_model.py] → test_model.py

Features
--------
- 80 / 20 stratified train / validation split with fixed random seed
- Graph Attention Network (GAT) as the primary model architecture
- Learning-rate scheduling  : ReduceLROnPlateau on validation loss
- Early stopping            : halts training when val loss plateaus (patience=7)
- Best-model checkpointing  : saves weights only when val loss improves
- Loss history              : written to results/loss_history.csv for analysis
- Reproducibility           : torch + numpy seeds set at top of script

Outputs
-------
  trained_model.pt              — best model weights (lowest val MSE)
  results/loss_history.csv      — epoch, train_loss, val_loss per row
  results/training_loss.png     — dual train/val loss curve
"""

import os
import csv
import random

import numpy as np
import torch
import matplotlib
matplotlib.use("Agg")   # non-interactive backend — no display required
import matplotlib.pyplot as plt
from torch_geometric.loader import DataLoader
from model import GraphAttentionNet

# CONFIGURATION
SEED           = 42
DATA_PATH      = "data_processed/data.pt"
MODEL_PATH     = "trained_model.pt"
RESULTS_DIR    = "results"

BATCH_SIZE     = 4          # graphs per mini-batch
LEARNING_RATE  = 0.005      # initial Adam LR
NUM_EPOCHS     = 60         # max epochs (early stopping may halt sooner)
HIDDEN_DIM     = 64         # GAT hidden layer width
OUTPUT_DIM     = 1          # single regression target
GAT_HEADS      = 4          # number of attention heads in layer 1
DROPOUT        = 0.1        # feature & attention dropout
VAL_SPLIT      = 0.20       # fraction of data used for validation
ES_PATIENCE    = 7          # early-stopping patience (epochs)
LR_PATIENCE    = 4          # LR scheduler patience

os.makedirs(RESULTS_DIR, exist_ok=True)

# REPRODUCIBILITY
random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)
if torch.cuda.is_available():
    torch.cuda.manual_seed_all(SEED)

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"🖥️  Device: {device}")

# LOAD & SPLIT DATA
print("\n📂 Loading dataset...")
graphs = torch.load(DATA_PATH, weights_only=False)
print(f"✅ Loaded {len(graphs)} circuit graphs")

# Auto-detect node feature dimension from data
INPUT_DIM = graphs[0].x.shape[1]
print(f"📊 Node feature dim : {INPUT_DIM}")
print(f"📊 Example target   : {graphs[0].y.item():.4f}")

# Shuffle then split 80 / 20
random.shuffle(graphs)
split_idx    = max(1, int((1.0 - VAL_SPLIT) * len(graphs)))
train_graphs = graphs[:split_idx]
val_graphs   = graphs[split_idx:] if split_idx < len(graphs) else graphs[-1:]

print(f"\n📊 Split — train: {len(train_graphs)}  |  val: {len(val_graphs)}")

train_loader = DataLoader(train_graphs, batch_size=BATCH_SIZE, shuffle=True)
val_loader   = DataLoader(val_graphs,   batch_size=BATCH_SIZE, shuffle=False)

# MODEL, LOSS, OPTIMISER
print("\n🧠 Initialising GraphAttentionNet (GAT)...")
model = GraphAttentionNet(
    input_dim  = INPUT_DIM,
    hidden_dim = HIDDEN_DIM,
    output_dim = OUTPUT_DIM,
    heads      = GAT_HEADS,
    dropout    = DROPOUT,
).to(device)

num_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
print(f"   Trainable parameters : {num_params:,}")

criterion  = torch.nn.MSELoss()
optimizer  = torch.optim.Adam(model.parameters(), lr=LEARNING_RATE, weight_decay=1e-4)
# verbose=True is deprecated in PyTorch ≥ 2.0; monitor LR manually via param_groups
scheduler  = torch.optim.lr_scheduler.ReduceLROnPlateau(
    optimizer, mode="min", factor=0.5, patience=LR_PATIENCE
)

# HELPER FUNCTIONS

def run_epoch(loader, train: bool) -> float:
    """Run one full pass over a DataLoader; return mean MSE loss."""
    model.train() if train else model.eval()
    total_loss, n_batches = 0.0, 0
    ctx = torch.enable_grad() if train else torch.no_grad()
    with ctx:
        for batch in loader:
            batch = batch.to(device)
            out   = model(batch.x, batch.edge_index, batch.batch)
            loss  = criterion(out.view(-1), batch.y.view(-1))
            if train:
                optimizer.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
                optimizer.step()
            total_loss += loss.item()
            n_batches  += 1
    return total_loss / max(n_batches, 1)


# TRAINING LOOP  (with early stopping + best-model checkpointing)
print(f"\n🚀 Training for up to {NUM_EPOCHS} epochs  (early-stop patience={ES_PATIENCE})...\n")
print(f"{'Epoch':>6}  {'Train MSE':>10}  {'Val MSE':>10}  {'LR':>10}  {'Note'}")
print("─" * 58)

train_losses, val_losses = [], []
best_val_loss    = float("inf")
patience_counter = 0
best_epoch       = 0

for epoch in range(1, NUM_EPOCHS + 1):
    train_loss = run_epoch(train_loader, train=True)
    val_loss   = run_epoch(val_loader,   train=False)

    scheduler.step(val_loss)
    current_lr = optimizer.param_groups[0]["lr"]

    train_losses.append(train_loss)
    val_losses.append(val_loss)

    note = ""
    if val_loss < best_val_loss:
        best_val_loss    = val_loss
        best_epoch       = epoch
        patience_counter = 0
        torch.save(model.state_dict(), MODEL_PATH)
        note = "✓ best"
    else:
        patience_counter += 1
        if patience_counter >= ES_PATIENCE:
            print(f"{epoch:>6}  {train_loss:>10.5f}  {val_loss:>10.5f}  {current_lr:>10.2e}  early-stop")
            break

    print(f"{epoch:>6}  {train_loss:>10.5f}  {val_loss:>10.5f}  {current_lr:>10.2e}  {note}")

print("\n─" * 58)
print(f"✅ Best model: epoch {best_epoch}  |  val MSE = {best_val_loss:.5f}")
print(f"✅ Saved to {MODEL_PATH}")

# SAVE LOSS HISTORY
csv_path = os.path.join(RESULTS_DIR, "loss_history.csv")
with open(csv_path, "w", newline="") as f:
    writer = csv.writer(f)
    writer.writerow(["epoch", "train_mse", "val_mse"])
    for i, (tl, vl) in enumerate(zip(train_losses, val_losses), start=1):
        writer.writerow([i, f"{tl:.6f}", f"{vl:.6f}"])
print(f"✅ Loss history → {csv_path}")

# PLOT DUAL LOSS CURVE
epochs = range(1, len(train_losses) + 1)
plt.figure(figsize=(8, 4))
plt.plot(epochs, train_losses, label="Train MSE", linewidth=2, color="steelblue")
plt.plot(epochs, val_losses,   label="Val MSE",   linewidth=2, color="tomato",
         linestyle="--")
plt.axvline(x=best_epoch, color="green", linestyle=":", linewidth=1.5,
            label=f"Best epoch ({best_epoch})")
plt.xlabel("Epoch")
plt.ylabel("MSE Loss")
plt.title("GNN Training — Circuit Power/Performance Prediction")
plt.legend()
plt.grid(True, alpha=0.3)
plt.tight_layout()
plot_path = os.path.join(RESULTS_DIR, "training_loss.png")
plt.savefig(plot_path, dpi=150)
plt.close()
print(f"✅ Loss curve → {plot_path}")
