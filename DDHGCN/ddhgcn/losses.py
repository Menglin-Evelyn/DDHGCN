"""Objectives from equations (7), (11), (14), and (16)."""

import numpy as np
import torch
from scipy import sparse
from torch.nn import functional as F

from .sparse import as_csr


class ReconstructionSampler:
    """Prepare sparse positive pairs once; sample balanced pairs on each call.

    Negative pairs are sampled by complement ranks, without constructing an
    all-pairs mask or using rejection sampling on nearly complete graphs.
    """

    def __init__(self, incidence):
        members = as_csr(incidence)
        members.data.fill(1)
        self.node_count = members.shape[0]
        nodes = np.arange(self.node_count, dtype=np.int64)
        self.offsets = nodes * (2 * self.node_count - nodes - 1) // 2
        positive = sparse.triu(members @ members.T, k=1, format="coo")
        self.positive_ranks = np.sort(
            self.offsets[positive.row] + positive.col - positive.row - 1)
        self.negative_count = self.node_count * (self.node_count - 1) // 2 - len(self.positive_ranks)
        self.blocked_offsets = self.positive_ranks - np.arange(len(self.positive_ranks))

    def sample(self, pairs_per_class=1024, *, rng=None):
        """Sample equal positive/negative counts, without replacement per class."""
        if not isinstance(pairs_per_class, (int, np.integer)) or pairs_per_class < 1:
            raise ValueError("pairs_per_class must be a positive integer")
        count = min(pairs_per_class, len(self.positive_ranks), self.negative_count)
        if count == 0:
            raise ValueError("Balanced reconstruction requires both positive and negative node pairs")
        rng = np.random.default_rng() if rng is None else rng
        positive = self.positive_ranks[rng.choice(len(self.positive_ranks), count, replace=False)]
        negative = rng.choice(self.negative_count, count, replace=False)
        negative = negative + np.searchsorted(self.blocked_offsets, negative, side="right")
        ranks = np.concatenate((positive, negative))
        left = np.searchsorted(self.offsets, ranks, side="right") - 1
        right = left + 1 + ranks - self.offsets[left]
        labels = np.concatenate((np.ones(count, dtype=np.float32),
                                 np.zeros(count, dtype=np.float32)))
        return np.stack((left, right)), labels


def reconstruction_loss(embedding, incidence, *, pairs_per_class=1024, rng=None):
    """Evaluate Eq. (7) on balanced sampled pairs, without dense pair logits.

    Pass a prebuilt ReconstructionSampler as incidence to reuse pair structure
    across epochs. rng is a NumPy Generator for reproducible pair sampling.
    """
    sampler = incidence if isinstance(incidence, ReconstructionSampler) else ReconstructionSampler(incidence)
    if len(embedding) != sampler.node_count:
        raise ValueError("Embedding and incidence must have the same node count")
    pairs, labels = sampler.sample(pairs_per_class, rng=rng)
    left, right = torch.as_tensor(pairs, dtype=torch.long, device=embedding.device)
    logits = (embedding[left] * embedding[right]).sum(dim=-1)
    return F.binary_cross_entropy_with_logits(
        logits, torch.as_tensor(labels, dtype=logits.dtype, device=logits.device), reduction="sum"
    )


def consistency_loss(hyper, line, temperature):
    logits = F.normalize(hyper) @ F.normalize(line).T / temperature
    return F.cross_entropy(logits, torch.arange(len(hyper), device=hyper.device),
                           reduction="sum")


def objective(q, p, hyper, line, incidences, *, alpha, beta, gamma, temperature, reduce_windows,
              reconstruction_pairs_per_class=1024, reconstruction_samplers=None, rng=None):
    if not len(hyper) == len(line) == len(incidences) or not len(hyper):
        raise ValueError("Expected aligned, nonempty window inputs")
    samplers = incidences if reconstruction_samplers is None else reconstruction_samplers
    if len(samplers) != len(hyper):
        raise ValueError("Expected one reconstruction sampler per window")
    clustering = F.kl_div(q.clamp_min(1e-12).log(), p.detach(), reduction="sum")
    consistency = reduce_windows(torch.stack([
        consistency_loss(h, l, temperature) for h, l in zip(hyper, line)
    ]))
    reconstruction = reduce_windows(torch.stack([
        reconstruction_loss(h, incidence, pairs_per_class=reconstruction_pairs_per_class, rng=rng)
        for h, incidence in zip(hyper, samplers)
    ]))
    return alpha * clustering + beta * consistency + gamma * reconstruction
