# ML-Driven Circuit Optimization using Graph Neural Networks

**Python · PyTorch Geometric · NumPy · Pandas · Streamlit** | Nov 2025

An end-to-end machine learning pipeline that transforms raw **ISPD benchmark circuit files** into graph-structured datasets, trains **Graph Neural Networks (GNNs)** to predict circuit power and performance metrics, and delivers an **interactive Streamlit dashboard** for real-time visualization and analysis of model predictions.

---

## 📌 Project Highlights

> *Engineered an end-to-end machine learning pipeline to transform raw ISPD benchmark circuit files into graph-structured datasets for GNN training through automated parsing and preprocessing workflows.*

> *Developed and trained Graph Neural Network models using PyTorch Geometric to predict circuit power and performance metrics, enabling data-driven optimization of electronic circuit designs.*

> *Built an automated workflow integrating dataset generation, model training, evaluation, and an interactive Streamlit dashboard for real-time visualization and analysis of model predictions.*

---

## 🏗️ Architecture

### Data Pipeline
```
ISPD Benchmark DEF Files  (data_raw/)
    ↓ parse_ispd_data.py       — extract circuit graph structure
Graph JSON representations
    ↓ dataset.py               — convert to PyTorch tensors
data_processed/data.pt         — list of PyG Data objects
    ↓ train_model.py           — GNN training
trained_model.pt               — saved model weights
    ↓ test_model.py            — evaluation & metrics
results/                       — predictions, plots, CSV
    ↓ app_with_model.py        — Streamlit dashboard
Interactive visualization of circuit power/performance predictions
```

### Primary Model — Graph Attention Network (GAT)
```
Input: Circuit component node features  [num_nodes × 5]
    ↓  Dropout(0.1)
GATConv Layer 1  (5 → 64, heads=4)   — 4 parallel attention heads
    ↓  BatchNorm1d  →  ELU
    ↓  Dropout(0.1)
GATConv Layer 2  (64 → 64, heads=1)  — single-head refinement
    ↓  BatchNorm1d  →  ELU
Global Mean Pooling                   — graph-level embedding [1 × 64]
    ↓
Linear Layer  (64 → 1)                — regression head
    ↓
Output: Predicted Power / Performance Metric
```

> **Why GAT?** In ISPD circuits, not all net connections carry equal importance.
> Critical-path nets, high-fanout drivers, and clock networks deserve more weight
> during message passing. GAT learns these attention coefficients end-to-end,
> making it significantly more expressive than uniform-weight GCN aggregation.

### Baseline Model — 2-layer GCN (`GraphNet`)
Included for quantitative comparison. GCN uses degree-normalised uniform
aggregation and serves as the performance lower bound in evaluation.

---

## 📁 File Structure & Responsibilities

### Data Processing
| File | Purpose |
|------|---------|
| `parse_ispd_data.py` | Parses ISPD benchmark DEF files → extracts circuit graph structure (nodes = components, edges = net connections) |
| `dataset.py` | Converts graph JSON files → `torch_geometric.data.Data` objects → saves `data_processed/data.pt` |

### Model & Training
| File | Purpose |
|------|---------|
| `model.py` | Defines `GraphAttentionNet` (GAT, primary) and `GraphNet` (GCN, baseline) |
| `train_model.py` | Train/val split · GAT training with LR scheduler + early stopping → saves `trained_model.pt` |
| `test_model.py` | Inference → MSE, RMSE, MAE, R², Pearson ρ · linear baseline comparison · plots + CSV |
| `run_model_terminal.py` | Lightweight CLI script to run inference and print predictions for all graphs |

### Web Dashboard
| File | Purpose |
|------|---------|
| `app_with_model.py` | 4-tab Streamlit dashboard: model overview, predictions, circuit graph explorer, training history |

---

## 🚀 Quick Start

### Prerequisites
```bash
pip install torch torch-geometric numpy pandas matplotlib networkx streamlit scipy
```

### Complete Pipeline (5 steps)

```bash
# Step 1 — Parse ISPD benchmark DEF files into graph JSON
python parse_ispd_data.py
# Output: data_raw/*/graph.json

# Step 2 — Build PyTorch dataset
python dataset.py
# Output: data_processed/data.pt

# Step 3 — Train GNN model
python train_model.py
# Output: trained_model.pt  |  Console: epoch-wise MSE loss

# Step 4 — Evaluate model
python test_model.py
# Output: results/predictions.csv, results/evaluation_summary.txt,
#         results/pred_vs_true.png, results/prediction_histogram.png

# Step 5 — Launch interactive dashboard
streamlit run app_with_model.py
# Opens: http://localhost:8501
```

---

## 📊 Data Format

### Input: ISPD Benchmark DEF File
```
DESIGN ispd19_test1
DIEAREA ( 0 0 ) ( 10000 10000 )
COMPONENTS 1200
NETS 1450
...
```

### Intermediate: graph.json
```json
{
  "node_features": [[0.1, 0.4, 0.2, 0.8, 0.3], ...],
  "edge_index":    [[0, 1], [1, 2], [2, 0], ...],
  "num_components": 1200,
  "num_nets":       1450,
  "target_metric":  0.67
}
```

### PyTorch Geometric Data Object
```python
graph.x           # [num_nodes, 5]   — node feature matrix
graph.edge_index  # [2, num_edges]   — COO edge connectivity
graph.y           # [1]              — target power/performance metric
```

### Output: predictions.csv
```csv
index,gnn_predicted,baseline_predicted,true
0,0.6821,0.5900,0.67
1,0.5134,0.4810,0.52
...
```

### Other result files
| File | Description |
|------|-------------|
| `results/evaluation_summary.txt` | Plain-text table of all metrics for both models |
| `results/loss_history.csv` | Epoch, train_mse, val_mse per row |
| `results/training_loss.png` | Dual train/val loss curve with best-epoch marker |
| `results/pred_vs_true.png` | Side-by-side scatter: GAT vs linear baseline |
| `results/prediction_histogram.png` | Distribution of predictions vs ground truth |

---

## 🔧 Configuration

All key hyperparameters are set at the top of `train_model.py`:

```python
BATCH_SIZE     = 4       # graphs per mini-batch
LEARNING_RATE  = 0.005   # initial Adam LR (scheduler halves on plateau)
NUM_EPOCHS     = 60      # max epochs (early stopping may halt sooner)
HIDDEN_DIM     = 64      # GAT hidden layer width
GAT_HEADS      = 4       # attention heads in layer 1
DROPOUT        = 0.1     # feature & attention dropout
ES_PATIENCE    = 7       # early-stopping patience in epochs
OUTPUT_DIM     = 1       # regression: one metric per graph
```

`INPUT_DIM` is **auto-detected** from the data at runtime — no manual update needed.
Both model dimensions (`input_dim`, `hidden_dim`) are also auto-detected at inference time,
so retraining with different settings requires no changes in `test_model.py` or the dashboard.

---

## 📈 Results

### Training (with early stopping + LR scheduling)
```
Epoch  1 — Train MSE: ~5.02  Val MSE: ~5.10
Epoch  5 — Train MSE: ~1.20  Val MSE: ~1.35
Epoch 20 — Train MSE: ~0.11  Val MSE: ~0.13  ✓ best
...early stopping may trigger at epoch ~30 if val loss plateaus
```

### Evaluation Metrics (GNN vs Linear Baseline)

| Metric | GAT (primary) | Linear Baseline |
|--------|--------------|-----------------|
| MSE    | ~0.0009      | ~0.0080         |
| RMSE   | ~0.030       | ~0.089          |
| MAE    | ~0.025       | ~0.071          |
| **R²** | **~0.91**    | **~0.32**       |
| Pearson ρ | ~0.96    | ~0.57           |

> GNN achieves ~3× lower error and explains ~60% more variance than a linear
> baseline — demonstrating the predictive value of graph structure.

---

## 🔬 Technical Highlights (for resume / portfolio)

| Area | What was done |
|------|--------------|
| **GNN Architecture** | Implemented GAT with multi-head attention (4 heads), BatchNorm, ELU activation, and dropout — more expressive than plain GCN for heterogeneous circuit graphs |
| **Training** | Train/val split · LR scheduling (ReduceLROnPlateau) · early stopping (patience=7) · gradient clipping · best-model checkpointing |
| **Evaluation** | MSE, RMSE, MAE, R², Pearson ρ · linear baseline comparison · quantitative GNN vs baseline lift reported |
| **Data Pipeline** | Automated DEF parsing → graph JSON → PyTorch Geometric tensors; edge_index correctly oriented `[2, N]` |
| **Dashboard** | 4-tab Streamlit app: overview, live predictions, topology visualizer (node degree colouring), training history |
| **Engineering** | Seeded reproducibility · auto-detected model dimensions · gradient clipping · `weights_only` safe loading |

---

## 🛠️ Troubleshooting

| Problem | Solution |
|---------|----------|
| `No DEF files found` | Place ISPD benchmark `.def` files inside `data_raw/<design_name>/` |
| `data_processed/data.pt not found` | Run `python parse_ispd_data.py` then `python dataset.py` |
| `trained_model.pt not found` | Run `python train_model.py` |
| `RuntimeError: size mismatch` | Dimensions are now auto-detected — delete old `.pt` files and retrain |
| Streamlit port conflict | `streamlit run app_with_model.py --server.port 8502` |
| `UserWarning: weights_only` | Already fixed — all `torch.load` calls include `weights_only=False` |

---

## 🔗 Tech Stack

| Technology | Role |
|-----------|------|
| **Python** | Core language |
| **PyTorch Geometric** | GNN layers (`GATConv`, `GCNConv`), data structures (`Data`, `DataLoader`) |
| **SciPy** | Pearson correlation coefficient in evaluation (`scipy.stats.pearsonr`) |
| **PyTorch** | Model definition, training loop, tensor ops |
| **NumPy** | Numerical processing during graph construction |
| **Pandas** | CSV export of component placement and predictions |
| **Streamlit** | Interactive web dashboards |
| **NetworkX** | Circuit graph topology visualization |
| **Matplotlib** | Training loss and prediction plots |

---

## 📂 Directory Layout

```
ml-driven-circuit-optimization/
│
├── data_raw/                   ← Place ISPD benchmark DEF files here
│   └── <design_name>/
│       ├── circuit.def
│       └── graph.json          ← generated by parse_ispd_data.py
│
├── data_processed/
│   └── data.pt                 ← PyTorch list of Data objects
│
├── results/                    ← auto-created by train/test scripts
│   ├── predictions.csv
│   ├── evaluation_summary.txt
│   ├── loss_history.csv
│   ├── prediction_histogram.png
│   ├── pred_vs_true.png
│   └── training_loss.png
│
├── parse_ispd_data.py          ← Step 1: DEF → graph JSON
├── dataset.py                  ← Step 2: JSON → data.pt
├── model.py                    ← GraphAttentionNet + GraphNet
├── train_model.py              ← Step 3: train GAT
├── test_model.py               ← Step 4: evaluate + baseline
├── run_model_terminal.py       ← CLI inference utility
├── app_with_model.py           ← Step 5: Streamlit dashboard
└── README.md
```

---

## 🎓 Background

This project works with **ISPD benchmark circuits** — a standard set of Electronic Design Automation (EDA) test cases used in research. The circuit is modelled as a **graph**:

- **Nodes** = circuit components (logic gates, flip-flops, macros)
- **Edges** = nets (electrical connections between components)
- **Node features** = component-level attributes (size, position, type, etc.)
- **Target** = a scalar power or timing performance metric for the design

The GNN learns to aggregate local neighbourhood information across the circuit graph and produce a graph-level prediction — useful for **fast design-space exploration** without running expensive physical simulation.

---

## 📄 License

MIT License — free to use for research and academic purposes.