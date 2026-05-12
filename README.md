# Spatial Graph Convolutional Networks on the Cora Citation Network

A mathematical and experimental study of Graph Convolutional Networks (GCNs) for semi-supervised node classification using PyTorch Geometric.

## Overview

This project investigates spatial Graph Convolutional Networks (GCNs) on the Cora citation dataset, combining:

- mathematical derivation of graph convolution
- spectral graph theory foundations
- full PyTorch Geometric implementation
- oversmoothing experiments
- edge ablation studies
- feature masking studies
- t-SNE embedding visualisation
- confusion matrix analysis

The repository accompanies a full research paper exploring the theoretical and empirical behaviour of GCNs.

---

## Results

| Model | Test Accuracy |
|---|---|
| GCN (2-layer) | 80.6% |
| MLP Baseline | 56.6% |

Additional experiments demonstrate:

- severe oversmoothing in deep GCNs
- graceful degradation under edge removal
- complementary contributions of topology and node features

---

## Repository Structure

```text
GCN-Cora-Study/
│
├── notebooks/     # Jupyter notebooks
├── src/           # Modular source code
├── results/       # Figures and plots
├── data/          # Dataset cache
├── README.md
└── requirements.txt
```

---

## Installation

Clone the repository:

```bash
git clone https://github.com/andy2008football/GCN-Cora-Study.git
cd GCN-Cora-Study
```

Install dependencies:

```bash
pip install -r requirements.txt
```

---

## Running the Project

Launch Jupyter Notebook:

```bash
jupyter notebook
```

Open:

```text
notebooks/GCN-Cora-Study.ipynb
```

---

## Technologies Used

- Python
- PyTorch
- PyTorch Geometric
- NumPy
- scikit-learn
- matplotlib
- NetworkX

---

## Key Concepts

- Graph Neural Networks (GNNs)
- Graph Convolutional Networks (GCNs)
- Spectral Graph Theory
- Message Passing
- Semi-Supervised Learning
- Oversmoothing
- Node Classification

---

## References

- Kipf & Welling (2017) — Graph Convolutional Networks
- Defferrard et al. (2016) — ChebNet
- Veličković et al. (2018) — Graph Attention Networks