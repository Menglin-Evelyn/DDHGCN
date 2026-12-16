"""Synthetic regression checks for the four changes in DDHGCN-OPEN."""

import unittest

import numpy as np
import torch
from scipy import sparse
from torch.nn import functional as F

from ddhgcn import DDHGCN, graph_operators, target_distribution
from ddhgcn.graphs import categorical_dtw, truck_hypergraphs
from ddhgcn.losses import ReconstructionSampler, objective, reconstruction_loss


def ring_incidence(n=12):
    cols = np.repeat(np.arange(n), 3)
    rows = ((np.arange(n)[:, None] + np.arange(3)) % n).ravel()
    return sparse.csr_matrix((np.ones(len(rows)), (rows, cols)), shape=(n, n))


def dense_operators(h, weights):
    degree = h @ weights
    node_scale = torch.zeros_like(degree)
    node_scale[degree > 0] = degree[degree > 0].pow(-0.5)
    edge_degree = h.sum(0)
    edge_scale = torch.zeros_like(edge_degree)
    edge_scale[edge_degree > 0] = weights[edge_degree > 0] / edge_degree[edge_degree > 0]
    normalized = node_scale[:, None] * h
    hyper = (normalized * edge_scale) @ normalized.T
    adjacency = (h.T @ h > 0).to(h.dtype)
    adjacency.fill_diagonal_(0)
    degree = adjacency.sum(1)
    scale = torch.zeros_like(degree)
    scale[degree > 0] = degree[degree > 0].pow(-0.5)
    return hyper, scale[:, None] * adjacency * scale[None, :]


class SparseGraphTests(unittest.TestCase):
    def test_dtw_knn_unchanged_and_csr_output(self):
        states = np.array([[0, 0, 1, 1], [0, 0, 1, 1],
                           [2, 2, 2, 2], [3, 3, 3, 3]])
        windows = list(truck_hypergraphs(states, window=3, stride=1, neighbors=1))
        self.assertEqual([bounds for bounds, _ in windows], [(0, 3), (1, 4)])
        for (start, stop), h in windows:
            self.assertTrue(sparse.isspmatrix_csr(h))
            distances = np.full((4, 4), np.inf)
            for i in range(4):
                for j in range(i + 1, 4):
                    distances[i, j] = distances[j, i] = categorical_dtw(
                        states[i, start:stop], states[j, start:stop])
            nearest = np.argsort(distances, axis=1, kind="stable")[:, :1]
            expected = np.eye(4, dtype=np.float32)
            expected[nearest, np.arange(4)[:, None]] = 1
            np.testing.assert_array_equal(h.toarray(), expected)

    def test_sparse_dense_equivalence_and_gradients(self):
        h = torch.tensor(ring_incidence().toarray(), dtype=torch.float64)
        for incidence in (h, h.to_sparse(), h.to_sparse_csr(), sparse.csr_matrix(h.numpy())):
            weights = torch.linspace(0.5, 2, 12, dtype=torch.float64, requires_grad=True)
            x = torch.randn(12, 5, dtype=torch.float64, requires_grad=True)
            hyper, line = graph_operators(incidence, weights)
            reference_h, reference_l = dense_operators(h, weights)
            self.assertEqual(hyper.incidence.layout, torch.sparse_coo)
            self.assertEqual(line.layout, torch.sparse_coo)
            actual = hyper @ x + torch.sparse.mm(line, x)
            expected = reference_h @ x + reference_l @ x
            torch.testing.assert_close(actual, expected)
            actual_grad = torch.autograd.grad(actual.square().sum(), (x, weights), retain_graph=True)
            expected_grad = torch.autograd.grad(expected.square().sum(), (x, weights))
            for a, b in zip(actual_grad, expected_grad):
                torch.testing.assert_close(a, b)

    def test_isolated_nodes_empty_edges_and_zero_weights(self):
        h = torch.tensor([[1., 0., 0.], [1., 0., 0.], [0., 0., 0.]])
        for weights in (torch.ones(3), torch.zeros(3)):
            hyper, line = graph_operators(h, weights)
            reference_h, reference_l = dense_operators(h, weights)
            x = torch.randn(3, 4)
            torch.testing.assert_close(hyper @ x, reference_h @ x)
            torch.testing.assert_close(torch.sparse.mm(line, x), reference_l @ x)
            self.assertTrue(torch.isfinite(hyper @ x).all())


class ReconstructionTests(unittest.TestCase):
    def test_balanced_unique_pairs_and_labels(self):
        h = ring_incidence()
        sampler = ReconstructionSampler(h)
        pairs, labels = sampler.sample(10, rng=np.random.default_rng(42))
        self.assertEqual(int(labels.sum()), 10)
        self.assertEqual(len(labels), 20)
        self.assertTrue((pairs[0] < pairs[1]).all())
        self.assertEqual(len(set(zip(*pairs))), len(labels))
        dense_positive = h.toarray() @ h.toarray().T > 0
        np.testing.assert_array_equal(dense_positive[pairs[0], pairs[1]], labels.astype(bool))
        again = sampler.sample(10, rng=np.random.default_rng(42))
        np.testing.assert_array_equal(pairs, again[0])

    def test_complement_sampling_covers_all_negative_pairs(self):
        # One large hyperedge creates a nearly complete graph; one isolated node
        # leaves only the pairs incident to that node negative.
        h = sparse.csr_matrix(np.array([[1], [1], [1], [1], [0]], dtype=np.float32))
        sampler = ReconstructionSampler(h)
        pairs, labels = sampler.sample(100, rng=np.random.default_rng(1))
        self.assertEqual(len(labels), 8)
        negative = pairs[:, labels == 0]
        self.assertEqual(set(zip(*negative)), {(0, 4), (1, 4), (2, 4), (3, 4)})

    def test_loss_and_gradient_match_sampled_reference(self):
        sampler = ReconstructionSampler(ring_incidence())
        z = torch.randn(12, 5, dtype=torch.float64, requires_grad=True)
        pairs, labels = sampler.sample(8, rng=np.random.default_rng(2))
        loss = reconstruction_loss(z, sampler, pairs_per_class=8, rng=np.random.default_rng(2))
        expected = F.binary_cross_entropy_with_logits(
            (z[pairs[0]] * z[pairs[1]]).sum(-1), torch.tensor(labels, dtype=z.dtype), reduction="sum")
        torch.testing.assert_close(loss, expected)
        actual_grad = torch.autograd.grad(loss, z, retain_graph=True)[0]
        torch.testing.assert_close(actual_grad, torch.autograd.grad(expected, z)[0])

    def test_degenerate_pair_classes_raise(self):
        for h in (sparse.eye(4), sparse.csr_matrix(np.ones((4, 1)))):
            with self.assertRaisesRegex(ValueError, "both positive and negative"):
                ReconstructionSampler(h).sample()


class ModelTests(unittest.TestCase):
    def test_depth_gate_dropout_and_end_to_end_update(self):
        torch.manual_seed(42)
        model = DDHGCN(16, 3, 2, student_alpha=1, input_dim=8)
        self.assertEqual(len(model.hypergraph), 3)
        self.assertEqual(len(model.line_graph), 2)
        self.assertEqual(model.gate_dropout.p, 0.6)
        h = ring_incidence()
        operators = [graph_operators(h, torch.ones(12)) for _ in range(2)]
        inputs = torch.randn(12, 8)
        position = torch.zeros(1, 2, 16)
        gate_inputs, gate_outputs = [], []

        def record_gate(module, args, output):
            gate_inputs.append(args[0].detach().clone())
            gate_outputs.append(output.detach().clone())

        hook = model.gate_dropout.register_forward_hook(record_gate)
        z, q, hyper, line = model(inputs, operators, position)
        self.assertEqual(len(gate_outputs), 2)
        for before, after in zip(gate_inputs, gate_outputs):
            self.assertTrue((after == 0).any())
            torch.testing.assert_close(after[after != 0], before[after != 0] / 0.4)
        sampler = ReconstructionSampler(h)
        loss = objective(q, target_distribution(q), hyper, line, [h, h],
                         alpha=1.5, beta=.01, gamma=.001, temperature=.5,
                         reduce_windows=torch.mean, reconstruction_pairs_per_class=8,
                         reconstruction_samplers=[sampler, sampler], rng=np.random.default_rng(3))
        loss.backward()
        self.assertTrue(torch.isfinite(loss))
        for name, parameter in model.named_parameters():
            self.assertIsNotNone(parameter.grad, name)
            self.assertTrue(torch.isfinite(parameter.grad).all(), name)
        torch.optim.AdamW(model.parameters(), lr=.005, weight_decay=.01).step()
        model.eval()
        with torch.no_grad():
            first = model(inputs, operators, position)
            second = model(inputs, operators, position)
        torch.testing.assert_close(first[0], second[0])
        torch.testing.assert_close(first[1].sum(1), torch.ones(12))
        for before, after in zip(gate_inputs[2:], gate_outputs[2:]):
            torch.testing.assert_close(before, after)
        hook.remove()

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA unavailable")
    def test_cuda_sparse_forward_backward(self):
        model = DDHGCN(16, 3, 1, student_alpha=1, input_dim=8).cuda()
        h = ring_incidence()
        hyper_op, line_op = graph_operators(h, torch.ones(12))
        operators = [(hyper_op.to("cuda"), line_op.to("cuda"))]
        _, q, hyper, line = model(torch.randn(12, 8, device="cuda"), operators,
                                   torch.zeros(1, 1, 16, device="cuda"))
        loss = objective(q, target_distribution(q), hyper, line, [h],
                         alpha=1.5, beta=.01, gamma=.001, temperature=.5,
                         reduce_windows=torch.mean, rng=np.random.default_rng(4))
        loss.backward()
        self.assertTrue(all(p.grad is not None and torch.isfinite(p.grad).all()
                            for p in model.parameters()))


if __name__ == "__main__":
    unittest.main()
