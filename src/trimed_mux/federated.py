"""Sample-weighted FedAvg and fixed label-skew client partitions."""
from __future__ import annotations
import numpy as np
import torch


def weighted_average(states, sizes):
    if not states or len(states) != len(sizes) or min(sizes) <= 0:
        raise ValueError("Need one positive sample count per participating client")
    if any(set(s) != set(states[0]) for s in states):
        raise ValueError("State dictionaries must have identical keys")
    total = sum(sizes)
    output = {}
    for key, tensor in states[0].items():
        if not tensor.is_floating_point():
            if any(not torch.equal(tensor, s[key]) for s in states[1:]):
                raise ValueError("Nonfloating buffers differ; define their aggregation explicitly")
            output[key] = tensor.clone()
        else:
            output[key] = sum(s[key].double() * (n / total) for s, n in zip(states, sizes)).to(tensor.dtype)
    return output


def state_bytes(state):
    return sum(value.numel() * value.element_size() for value in state.values())


def iid_partition(labels, groups, clients, seed):
    """Approximately class-balanced allocation, respecting variable-size source groups."""
    labels, groups = np.asarray(labels), np.asarray(groups)
    if len(np.unique(groups)) < clients or clients < 1:
        raise ValueError("Too few source groups")
    rng = np.random.default_rng(seed)
    result = [[] for _ in range(clients)]
    for label in sorted(set(labels.tolist())):
        unique = np.unique(groups[labels == label])
        rng.shuffle(unique)
        offset = int(rng.integers(clients))
        for i, group in enumerate(unique):
            result[(i + offset) % clients].extend(np.where(groups == group)[0].tolist())
    return [np.asarray(sorted(r), dtype=np.int64) for r in result]


def dirichlet_partition(labels, groups, clients, alpha, seed):
    """Keep each source-image group on one client, with per-class Dirichlet skew."""
    labels, groups = np.asarray(labels), np.asarray(groups)
    if clients < 1 or alpha <= 0 or len(np.unique(groups)) < clients:
        raise ValueError("Need positive alpha and at least one source group per client")
    if any(len(set(labels[groups == g])) > 1 for g in np.unique(groups)):
        raise ValueError("Source-group labels are inconsistent")
    rng = np.random.default_rng(seed)
    result = [[] for _ in range(clients)]
    for label in sorted(set(labels.tolist())):
        unique = np.unique(groups[labels == label])
        rng.shuffle(unique)
        probs = rng.dirichlet(np.full(clients, alpha))
        assignments = rng.choice(clients, size=len(unique), p=probs)
        for group, client in zip(unique, assignments):
            result[client].extend(np.where(groups == group)[0].tolist())
    # Retry with a fresh deterministic draw if an entire client is empty.
    if any(not r for r in result):
        return dirichlet_partition(labels, groups, clients, alpha, seed + 1)
    return [np.asarray(sorted(r), dtype=np.int64) for r in result]
