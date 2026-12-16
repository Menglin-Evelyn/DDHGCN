# DDHGCN

PyTorch implementation of **Dual-channel Dynamic Hypergraph Convolution Network for Clustering Trucks with High-order Mobility Correlations**.

DDHGCN learns truck representations from time-varying high-order mobility relationships. It combines a hypergraph channel for within-group correlations with a line graph channel for group-to-group interactions, followed by adaptive fusion and temporal context modeling for unsupervised clustering.

This repository provides the core model, graph construction, loss functions, and evaluation utilities. Datasets, labels, pretrained weights, and experimental result files are not included.

## Overview

The model consists of five components:

1. **Dynamic graph construction:** sliding windows and categorical DTW define truck-centered KNN hyperedges; intersecting hyperedges form the corresponding line graph.
2. **Dual-channel learning:** three hypergraph convolution layers and two line graph convolution layers use sparse graph propagation.
3. **Adaptive fusion:** a linear projection, dropout, and sigmoid gate combine the two channel representations feature by feature.
4. **Temporal context modeling:** cross-window residual connections and a two-layer, four-head Transformer encoder produce a global representation through mean pooling.
5. **Deep clustering:** Student-t soft assignments are optimized with a DEC-style KL objective, cross-channel consistency, and balanced sampled hypergraph reconstruction.

## Installation

Requirements: Python 3.8 or later, PyTorch 1.12 or later, NumPy, SciPy, and scikit-learn. Install from the repository root:

```bash
python -m pip install -e .
```

For GPU execution, install a PyTorch build compatible with your CUDA environment. The component tests have been run with Python 3.8.20 and PyTorch 2.4.1+cu118 on CPU and CUDA.

## Repository structure

```text
ddhgcn/
    model.py          # Sparse graph operators, dual-channel encoder, and clustering
    graphs.py         # Categorical DTW and sliding-window hypergraph construction
    losses.py         # Balanced reconstruction sampling and composite objective
    sparse.py         # SciPy and PyTorch sparse incidence conversions
    evaluation.py     # ACC, NMI, ARI, and macro-F1
    __init__.py
tests/
    test_components.py
pyproject.toml
README.md
```

## Quick start

The following example performs one optimization step on synthetic activity states. It requires no dataset files. The small window size, model width, cluster count, temperature, positional encoding, and sampling budget illustrate the API; they are not a configuration for reproducing the reported experiments.

```python
import numpy as np
import torch

from ddhgcn import DDHGCN, graph_operators, target_distribution
from ddhgcn.graphs import truck_hypergraphs
from ddhgcn.losses import ReconstructionSampler, objective

torch.manual_seed(42)
rng = np.random.default_rng(42)

# Categorical activity states: [nodes, time steps].
states = rng.integers(-2, 9, size=(12, 10))
incidences = [h for _, h in truck_hypergraphs(
    states, window=8, stride=2, neighbors=2
)]
operators = [graph_operators(h, torch.ones(h.shape[1])) for h in incidences]
samplers = [ReconstructionSampler(h) for h in incidences]

width = 16
windows = len(incidences)
model = DDHGCN(width, cluster_count=3, max_windows=windows, student_alpha=1.0)
optimizer = torch.optim.AdamW(model.parameters(), lr=0.005, weight_decay=0.01)

# Generate fixed node features once and reuse them across windows and steps.
node_features = torch.randn(len(states), 256)

# Example sinusoidal positional encoding: [1, windows, width].
steps = torch.arange(windows, dtype=torch.float32)[:, None]
frequency = torch.exp(torch.arange(0, width, 2) * (-np.log(10000.0) / width))
position = torch.zeros(1, windows, width)
position[0, :, 0::2] = torch.sin(steps * frequency)
position[0, :, 1::2] = torch.cos(steps * frequency)

model.train()
optimizer.zero_grad()
z, q, hyper, line = model(node_features, operators, position)
loss = objective(
    q, target_distribution(q), hyper, line, incidences,
    alpha=1.5, beta=0.01, gamma=0.001, temperature=0.5,
    reduce_windows=torch.mean,
    reconstruction_pairs_per_class=16,
    reconstruction_samplers=samplers,
    rng=rng,
)
loss.backward()
optimizer.step()

print("Embedding shape:", tuple(z.shape))       # (12, 16)
print("Assignment shape:", tuple(q.shape))      # (12, 3)
print("Loss:", loss.item())
```

`q.argmax(dim=1)` gives the cluster assignments. To evaluate assignments against reference labels, use `ddhgcn.evaluation.evaluate(labels, assignments)`. The evaluator applies Hungarian matching for ACC and macro-F1 and uses raw cluster assignments for NMI and ARI. Reference labels are not inputs to the training objective.

## Inputs and configuration

| Input | Format |
| --- | --- |
| Activity states | Array of shape `[N, T]` with integer codes from -2 to 8, for the truck graph builder |
| Incidence matrix | Sparse matrix of shape `[N, N]`; column `i` is the hyperedge anchored at node `i` |
| Node features | Tensor of shape `[N, input_dim]`; `input_dim` defaults to 256 |
| Hyperedge weights | Tensor of shape `[N]`, supplied to `graph_operators` |
| Positional encoding | Tensor broadcastable to `[N, M, width]`, such as `[1, M, width]` |

`N` is the node count and `M` is the number of complete temporal windows. Model width must be divisible by four. Keep node and anchor order consistent across windows. The fixed-feature convention uses one Gaussian random vector per node, reused throughout a run; the example follows this convention. Hyperedge weights, positional encodings, and the across-window loss reduction are supplied by the caller.

The graph builder defaults to a 48-slot window, stride 2, and 8 neighbors. Each hyperedge contains its anchor and the selected neighbors. These defaults correspond to the manuscript's truck settings. The manuscript reports loss coefficients `(alpha, beta, gamma) = (1.5, 0.01, 0.001)` and AdamW training with learning rate 0.005, weight decay 0.01, dropout 0.6, and 200 epochs. The model's dropout default is 0.6.

### Sparse computation and sampling

`truck_hypergraphs` returns SciPy CSR incidence matrices. `graph_operators` accepts SciPy sparse, PyTorch sparse, and dense incidence inputs and returns a factored sparse hypergraph operator and a sparse COO line graph operator. Hypergraph propagation uses node-to-edge and edge-to-node multiplication without forming a dense node-by-node operator. Line graph edges are binary, with no self-loops.

For CUDA execution, move the model, node features, positional encoding, and both operators in each window to the same device. Both operators support `.to(device)`.

Reconstruction samples equal numbers of positive and negative unordered node pairs, without self-pairs or replacement within either class. `reconstruction_pairs_per_class` defaults to 1024 and is capped by the smaller available class. This budget is an implementation default, not a sampling count specified in the manuscript. A graph with no positive pairs or no negative pairs raises `ValueError` because balanced sampling requires both classes.

Reuse one `ReconstructionSampler` per window across optimization steps. It prepares sparse positive-pair structure once; reconstruction then evaluates only sampled pair logits with a sum reduction. Supply a NumPy `Generator` through `rng` to control sampling reproducibly. The cross-channel consistency term uses all nodes in its denominator and retains a quadratic similarity matrix.

## Tests

Run from the repository root:

```bash
python -B -m unittest discover -s tests -v
```

The tests cover sparse/dense numerical and gradient equivalence, graph construction, sampling correctness, gate dropout, and model forward/backward computation. CUDA tests run when a compatible GPU is available. These synthetic checks validate components; they do not reproduce the manuscript's experimental results.

## Release scope

The release contains reusable model components and a direct serial, exact DTW graph builder. Experiment-specific data preprocessing, full experiment runners, and large-scale DTW optimizations (subsequence deduplication, parallel distance computation, and cross-run graph caching) are outside this repository.

## Citation

If you use DDHGCN in your research, please cite the accompanying paper:

Xia Zhao, Menglin Wu, Zhihong Li, Xiaolei Ma, and Yong Zhang. *Dual-channel Dynamic Hypergraph Convolution Network for Clustering Trucks with High-order Mobility Correlations*.

## Code availability and licensing

This repository is publicly accessible for inspection of the DDHGCN implementation. No open-source license is granted at this stage. Rights provided by applicable law and GitHub's Terms of Service are unaffected.

An open-source license is planned following publication of the associated paper.
