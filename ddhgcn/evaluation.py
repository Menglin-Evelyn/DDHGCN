"""Evaluate unsupervised assignments against reference labels."""

import numpy as np
from scipy.optimize import linear_sum_assignment
from sklearn.metrics import adjusted_rand_score, f1_score, normalized_mutual_info_score
from sklearn.metrics.cluster import contingency_matrix


def evaluate(labels, assignments):
    labels = np.asarray(labels)
    assignments = np.asarray(assignments)
    if labels.ndim != 1 or labels.shape != assignments.shape or not labels.size:
        raise ValueError("Expected aligned, nonempty 1-D labels and assignments")
    _, truth = np.unique(labels, return_inverse=True)
    _, groups = np.unique(assignments, return_inverse=True)
    table = contingency_matrix(truth, groups)
    rows, cols = linear_sum_assignment(-table)
    mapping = np.full(table.shape[1], -1)
    mapping[cols] = rows
    prediction = mapping[groups]
    classes = np.arange(table.shape[0])
    return {
        "ACC": float(np.mean(truth == prediction)),
        "NMI": normalized_mutual_info_score(truth, groups),
        "ARI": adjusted_rand_score(truth, groups),
        "F1_macro": f1_score(truth, prediction, labels=classes, average="macro", zero_division=0),
    }
