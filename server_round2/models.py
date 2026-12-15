"""One matched comparison for the original five-term head on cross-fitted scores."""

from types import SimpleNamespace
import numpy as np
import torch

from server_bench.networks import interaction
from .backbones import crossfit, fit_backbones
from .residual import predict


def score_graph(train, valid, obs, offset, held, seed):
    """Retain Branch's trainable residual encoders and table, with one scalar per side."""
    scores = torch.tensor(np.vstack((train, valid)), dtype=torch.float32)
    n = len(train)
    views = (scores[:, :1, None], torch.ones((len(scores), 1)), scores[:, 1:])

    def moments(idx):
        x, z = scores[idx, :1], scores[idx, 1:]
        return x.mean(0), x.std(0, unbiased=False), z.mean(0), z.std(0, unbiased=False)

    data = SimpleNamespace(views=views, c=SimpleNamespace(transform=moments))
    outputs, audit = interaction(data, np.arange(n), np.arange(n, len(scores)), obs,
                                 offset, held, seed)
    return {name.replace("B9_", "G_"): p for name, p in outputs.items()}, audit


def fit_fold(mean, rna, spread, training, held_indices, seed):
    """Receives training labels only. Patient rows are indexed by original position."""
    tr = training.index.to_numpy()
    if not training.index.is_unique or np.intersect1d(tr, held_indices).size:
        raise ValueError("Non-disjoint patients")
    out, scores, km, obs = fit_backbones(mean, rna, spread, training, held_indices)
    offset, axes = crossfit(mean, rna, training, seed)
    compact, detail = predict(axes, scores, offset, out["B4_mean"], obs)
    graph, audit = score_graph(axes, scores, obs, offset, out["B4_mean"], seed)
    out.update(compact)
    out.update(graph)
    return out, km, dict(residual=detail, graph=audit, n_train=len(tr), n_eval=len(held_indices))
