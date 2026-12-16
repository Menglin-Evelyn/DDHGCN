"""Sparse incidence conversions shared by graph propagation and pair sampling."""

import numpy as np
import torch
from scipy import sparse


def as_csr(incidence):
    """Return a CPU CSR incidence matrix without densifying sparse inputs."""
    if isinstance(incidence, torch.Tensor):
        if incidence.layout == torch.strided:
            matrix = sparse.csr_matrix(incidence.detach().cpu().numpy())
        else:
            tensor = incidence.detach().to_sparse_coo().coalesce().cpu()
            indices = tensor.indices().numpy()
            matrix = sparse.coo_matrix(
                (tensor.values().numpy(), (indices[0], indices[1])),
                shape=tuple(tensor.shape),
            ).tocsr()
    else:
        matrix = sparse.csr_matrix(incidence, dtype=np.float32, copy=True)
    if not np.isfinite(matrix.data).all() or (matrix.data < 0).any():
        raise ValueError("Incidence entries must be finite and nonnegative")
    matrix.eliminate_zeros()
    return matrix


def as_sparse_tensor(incidence, *, device, dtype):
    """Accept legacy dense inputs as well as SciPy and PyTorch sparse inputs."""
    if isinstance(incidence, torch.Tensor):
        tensor = incidence.to(device=device, dtype=dtype)
        tensor = tensor.to_sparse_coo().coalesce()
    else:
        matrix = as_csr(incidence).tocoo()
        indices = torch.as_tensor(np.stack((matrix.row, matrix.col)),
                                  dtype=torch.long, device=device)
        values = torch.as_tensor(matrix.data, dtype=dtype, device=device)
        tensor = torch.sparse_coo_tensor(indices, values, matrix.shape,
                                         device=device, dtype=dtype).coalesce()
    values = tensor.values()
    if not torch.isfinite(values).all() or (values < 0).any():
        raise ValueError("Incidence entries must be finite and nonnegative")
    keep = values != 0
    return torch.sparse_coo_tensor(tensor.indices()[:, keep], values[keep],
                                  tensor.shape, device=device, dtype=dtype).coalesce()
