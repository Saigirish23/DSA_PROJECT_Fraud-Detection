# 🚨 Fraud Detection in Transaction Graphs (Elliptic + Dynamic Features)

<p align="center">

![Python](https://img.shields.io/badge/Python-3.10+-3776AB?logo=python\&logoColor=white)
![C++](https://img.shields.io/badge/C++-00599C?logo=cplusplus\&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-EE4C2C?logo=pytorch\&logoColor=white)
![PyTorch Geometric](https://img.shields.io/badge/PyTorch%20Geometric-GNN-orange)
![NetworkX](https://img.shields.io/badge/NetworkX-Graph%20Analytics-green)
![NumPy](https://img.shields.io/badge/NumPy-013243?logo=numpy\&logoColor=white)
![Pandas](https://img.shields.io/badge/Pandas-150458?logo=pandas\&logoColor=white)
![Scikit--Learn](https://img.shields.io/badge/Scikit--Learn-F7931E?logo=scikitlearn\&logoColor=white)
![CUDA](https://img.shields.io/badge/CUDA-76B900?logo=nvidia\&logoColor=white)

</p>

---

## 📖 Overview

This repository implements an end-to-end fraud detection pipeline that combines:

* 🕸️ Graph-based Heuristics
* 🤖 Graph Neural Networks (PyTorch Geometric)
* 🔗 Hybrid Fusion Strategies

The system supports the **Elliptic Bitcoin Dataset** and a **Dynamic Graph Feature Pipeline** for fraud detection in evolving transaction networks.

---

## ⚙️ Current Implementation

* ✅ Primary dataset path is **Elliptic** when raw Elliptic CSVs are available
* ✅ Dynamic pipeline enabled via:

```bash
python main.py --dynamic
```

* ✅ Training capped to a maximum of **100 epochs** in `src/train.py`
* ✅ Dashboard reads latest artifacts from:

  * `data/processed`
  * `outputs/results`

---

## 🏗️ Pipeline Overview

```text
1. Load dataset (Elliptic or canonical fallback)
2. Build directed transaction graph
3. Feature Engineering
      ├─ Static Path (python main.py)
      └─ Dynamic Path (python main.py --dynamic)
4. Heuristic Fraud Scoring + Pseudo Labels
5. PyTorch Geometric Data Preparation
6. Train / Validation / Test Split
7. GNN Training
8. Evaluation & Hybrid Comparisons
```

### Evaluated Approaches

* 📌 Heuristic Baseline (degree, clustering, PageRank with train-only top-15% threshold)
* 📌 LightGBM Tabular Baseline (with XGBoost / HistGradientBoosting fallback, validation-tuned threshold)
* 📌 GNN (`AMLDetector` with logit-difference `AsymmetricFocalLoss`)
* 📌 Hybrid Strategy A (Early Fusion on shared temporal masks)
* 📌 Hybrid Strategy B (Late Fusion on shared temporal masks)

---

## 🚀 Quick Start

### Requirements

* Python 3.10+
* CUDA-capable GPU (recommended)
* Linux / Windows / macOS

### Installation

```bash
pip install -r requirements.txt
```

### Run Static Pipeline

```bash
python main.py
```

### Run Multi-Seed Elliptic Benchmark

```bash
python src/benchmark_multiseed.py
```

### Run Test Suite

```bash
pytest -v
```

---

## 📊 Dashboard

Launch the dashboard:

```bash
python dashboard/dashboard_server.py
```

Open:

```text
http://localhost:5000
```

---

## 📈 Current Result Snapshot

*(Verified 3-seed benchmark across seeds `42, 43, 44` on the real Elliptic Bitcoin dataset — `203,769` nodes, `234,355` edges; canonical temporal split: train `≤ 34` (`29,894`), val `35–39` (`5,486`), test `≥ 40` (`11,184`), generated from `artifacts/multiseed_metrics.csv`)*

| Model | PR-AUC | ROC-AUC | F1 | Precision | Recall |
| --- | ---: | ---: | ---: | ---: | ---: |
| Heuristic Baseline | 0.0499 ± 0.0000 | 0.4820 ± 0.0000 | 0.0333 ± 0.0000 | 0.0257 ± 0.0000 | 0.0472 ± 0.0000 |
| LightGBM Baseline | 0.0938 ± 0.0181 | 0.6531 ± 0.0077 | 0.1593 ± 0.0045 | 0.0916 ± 0.0033 | **0.6143 ± 0.0214** |
| GNN | 0.1822 ± 0.0482 | **0.7508 ± 0.0085** | **0.2463 ± 0.0107** | 0.1691 ± 0.0013 | 0.4581 ± 0.0661 |
| Hybrid A (Early Fusion) | **0.1878 ± 0.0388** | 0.7336 ± 0.0082 | 0.2290 ± 0.0916 | **0.2840 ± 0.0587** | 0.1976 ± 0.0965 |
| Hybrid B (Late Fusion) | 0.1771 ± 0.0459 | **0.7508 ± 0.0103** | 0.2448 ± 0.0070 | 0.1646 ± 0.0035 | 0.4796 ± 0.0432 |

### 🏆 Key Findings & Benchmark Plots

* **Graph structure drives lift over tabular baselines:** On identical canonical node features and temporal splits, **GNN** improves `PR-AUC` by **+94%** (`0.1822` vs `0.0938`) and `F1` by **+55%** (`0.2463` vs `0.1593`) over `LightGBM`.
* **Precision vs. Recall tradeoff:** `Hybrid A (Early Fusion)` achieves the highest `PR-AUC` (`0.1878`) and `Precision` (`0.2840`), while `Hybrid B (Late Fusion)` improves `Recall` (`0.4796`) over `GNN` (`0.4581`).
* **Test suite (`pytest -v`):** `18 passed` covering NetworkX oracle parity for `DynamicFraudGraph`, logit-difference `AsymmetricFocalLoss` calibration, leak-free temporal splits & scaling, `LightGBM` threshold tuning, and pipeline smoke checks.

#### Temporal Concept Drift (Elliptic Steps 40–49)

![Temporal Drift F1 and PR-AUC](artifacts/temporal_drift_f1.png)

#### Alert Review Budget Cost Curve (Top 1%, 2%, 5%, 10%)

![Threshold Cost Curve](artifacts/threshold_cost_curve.png)

---

## 📂 Repository Structure

```text
dsa_project/
│
├── config.py
├── main.py
├── README.md
├── requirements.txt
├── train_elliptic.py
│
├── cpp/
│   ├── Makefile
│   ├── graph_algorithms.cpp
│   ├── graph_algorithms.h
│   └── graph_runner.py
│
├── dashboard/
│   ├── dashboard.html
│   ├── dashboard_server.py
│   └── static/
│       ├── charts.js
│       └── style.css
│
├── data/
│   ├── raw/
│   ├── processed/
│   └── external/
│
├── models/
│   └── best_gcn.pt
│
├── outputs/
│   ├── plots/
│   └── results/
│
├── artifacts/
│   ├── multiseed_metrics.csv
│   ├── temporal_drift_f1.png
│   └── threshold_cost_curve.png
│
├── src/
│   ├── benchmark_multiseed.py
│   ├── data_loader.py
│   ├── dynamic_graph.py
│   ├── features.py
│   ├── heuristics.py
│   ├── gnn_model.py
│   ├── splits.py
│   ├── train.py
│   ├── tree_baseline.py
│   ├── evaluate.py
│   ├── hybrid.py
│   ├── bitcoin_loader.py
│   ├── bitcoin_model.py
│   ├── bitcoin_train.py
│   ├── bitcoin_train_tuned.py
│   ├── elliptic_loader.py
│   └── hparam_sweep.py
│
└── tests/
    ├── test_benchmark_multiseed.py
    ├── test_dynamic_graph.py
    ├── test_loss_parity.py
    ├── test_splits_and_tree.py
    └── test_workstream5_smoke.py
```

---

## 📝 Notes

* `data/external/` is ignored for GitHub push safety due to large artifacts.
* Regeneratable artifacts are written to:

  * `data/processed/`
  * `outputs/results/`
* If the dashboard fails to start because port **5000** is already in use, terminate the existing process and restart the server.

