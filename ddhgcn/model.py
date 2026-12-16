"""DDHGCN operators and encoder from Sections III and IV."""

import torch
from torch import nn
from torch.nn import functional as F

from .sparse import as_csr, as_sparse_tensor


def inverse_degree(degree, power):
    return torch.where(degree > 0, degree.clamp_min(torch.finfo(degree.dtype).tiny).pow(power),
                       torch.zeros_like(degree))


class SparseHypergraphOperator:
    """Apply Eq. (6) through sparse incidence factors, without an N-by-N matrix."""

    def __init__(self, normalized_incidence, edge_scale):
        self.incidence = normalized_incidence.coalesce()
        self.edge_scale = edge_scale

    def __matmul__(self, features):
        edges = torch.sparse.mm(self.incidence.transpose(0, 1), features)
        return torch.sparse.mm(self.incidence, self.edge_scale[:, None] * edges)

    def to(self, *args, **kwargs):
        return SparseHypergraphOperator(self.incidence.to(*args, **kwargs),
                                        self.edge_scale.to(*args, **kwargs))


def graph_operators(incidence, edge_weights):
    """Return a factored sparse HGCN operator and a sparse COO LGCN operator.

    Columns follow their anchor-node order. Line-graph construction uses sparse
    incidence intersection; it never allocates a dense N-by-N adjacency matrix.
    """
    h = as_sparse_tensor(incidence, device=edge_weights.device, dtype=edge_weights.dtype)
    if edge_weights.ndim != 1 or edge_weights.numel() != h.shape[1]:
        raise ValueError("Expected one weight per hyperedge")
    if not torch.isfinite(edge_weights).all() or (edge_weights < 0).any():
        raise ValueError("Hyperedge weights must be finite and nonnegative")
    rows, cols = h.indices()
    values = h.values()
    node_degree = values.new_zeros(h.shape[0]).scatter_add_(0, rows, values * edge_weights[cols])
    edge_degree = values.new_zeros(h.shape[1]).scatter_add_(0, cols, values)
    normalized = torch.sparse_coo_tensor(
        h.indices(), values * inverse_degree(node_degree, -0.5)[rows], h.shape,
        device=h.device, dtype=h.dtype,
    ).coalesce()
    hypergraph = SparseHypergraphOperator(
        normalized, edge_weights * inverse_degree(edge_degree, -1))

    members = as_csr(h)
    adjacency = (members.T @ members).tocsr()
    adjacency.setdiag(0)
    adjacency.eliminate_zeros()
    adjacency.data.fill(1)
    line = as_sparse_tensor(adjacency, device=h.device, dtype=h.dtype)
    left, right = line.indices()
    degree = values.new_zeros(h.shape[1]).scatter_add_(0, left, line.values())
    scale = inverse_degree(degree, -0.5)
    line = torch.sparse_coo_tensor(
        line.indices(), line.values() * scale[left] * scale[right], line.shape,
        device=h.device, dtype=h.dtype,
    ).coalesce()
    return hypergraph, line


def target_distribution(q):
    """DEC frequency-corrected sharpening."""
    weights = q.square() / q.sum(dim=0).clamp_min(1e-12)
    return weights / weights.sum(dim=1, keepdim=True).clamp_min(1e-12)


class DDHGCN(nn.Module):
    def __init__(self, width, cluster_count, max_windows, *, student_alpha, dropout=0.6,
                 input_dim=256):
        super().__init__()
        if width < 4 or width % 4 or min(cluster_count, max_windows) < 1:
            raise ValueError("Use width divisible by four and positive cluster/window counts")
        if student_alpha <= 0:
            raise ValueError("Student's t degrees of freedom must be positive")
        self.input_projection = nn.Linear(input_dim, width)
        self.hypergraph = nn.ModuleList(nn.Linear(width, width, bias=False)
                                        for _ in range(3))
        self.line_graph = nn.ModuleList(nn.Linear(width, width, bias=False)
                                        for _ in range(2))
        self.gate = nn.Linear(2 * width, width)
        self.gate_dropout = nn.Dropout(dropout)
        layer = nn.TransformerEncoderLayer(width, 4, dropout=dropout, batch_first=True)
        self.temporal = nn.TransformerEncoder(layer, num_layers=2)
        self.max_windows = max_windows
        self.centers = nn.Parameter(torch.empty(cluster_count, width))
        nn.init.xavier_uniform_(self.centers)
        self.student_alpha = student_alpha

    @staticmethod
    def propagate(x, operator, layers):
        for layer in layers:
            features = layer(x)
            if isinstance(operator, torch.Tensor) and operator.layout != torch.strided:
                features = torch.sparse.mm(operator, features)
            else:
                features = operator @ features
            x = F.relu(features)
        return x

    def forward(self, node_features, operators, position):
        """Project fixed node features once and reuse them across windows."""
        if node_features.ndim != 2 or not 0 < len(operators) <= self.max_windows:
            raise ValueError("Expected [nodes, input_dim] and a nonempty operator sequence")
        base = self.input_projection(node_features)
        hyper, line, fused = [], [], []
        for h, l in operators:
            current = base if not fused else base + 0.1 * fused[-1]
            h = self.propagate(current, h, self.hypergraph)
            l = self.propagate(current, l, self.line_graph)
            gate = torch.sigmoid(self.gate_dropout(self.gate(torch.cat((h, l), dim=-1))))
            hyper.append(h)
            line.append(l)
            fused.append(gate * h + (1 - gate) * l)
        sequence = torch.stack(fused, dim=1)
        z = self.temporal(sequence + position).mean(dim=1)
        distance = (z[:, None] - self.centers[None, :]).square().sum(dim=-1)
        alpha = self.student_alpha
        q = (1 + distance / alpha).pow(-(alpha + 1) / 2)
        return z, q / q.sum(dim=1, keepdim=True), hyper, line
