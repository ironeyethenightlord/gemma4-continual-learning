# -*- coding: utf-8 -*-
"""Season 4 learned sparse addresser (Exp02).

Interface-compatible with MeanPoolAddresser: any object with
encode_from_hidden(hidden) -> 1-D list can drive StreamMemory.

Pipeline: mean-pool token hidden states -> standardize (train-split
statistics stored in the checkpoint) -> Linear -> ReLU -> TopK sparsity
-> L2 normalize.  Keys live in the same cosine space for facts and
queries; sparsity (keep only the k largest activations) is what forces
pattern separation instead of the dense mean-pool hub collapse seen in
the Exp06 debug run (Recall@1 2.5% at 100 slots, top-1 always a hub).

Requires torch (available on the experiment laptop; the pure-numpy
evaluation helpers live in s4_exp02_train_addresser.py).
"""

import os

import torch
import torch.nn as nn
import torch.nn.functional as F


def _load_checkpoint_file(path):
    try:
        return torch.load(path, map_location="cpu", weights_only=False)
    except TypeError:
        return torch.load(path, map_location="cpu")


class SparseProjection(nn.Module):
    def __init__(self, in_dim, out_dim, topk, feat_mean=None, feat_std=None, bias=False):
        super().__init__()
        self.in_dim = int(in_dim)
        self.out_dim = int(out_dim)
        self.topk = int(topk)
        self.linear = nn.Linear(self.in_dim, self.out_dim, bias=bool(bias))
        if feat_mean is None:
            feat_mean = [0.0] * self.in_dim
        if feat_std is None:
            feat_std = [1.0] * self.in_dim
        self.register_buffer("feat_mean", torch.tensor(feat_mean, dtype=torch.float32))
        self.register_buffer("feat_std", torch.tensor(feat_std, dtype=torch.float32))

    def forward(self, x):
        x = (x - self.feat_mean) / self.feat_std.clamp_min(1e-6)
        h = torch.relu(self.linear(x))
        if 0 < self.topk < self.out_dim:
            kth = torch.topk(h, k=self.topk, dim=-1).values[:, -1:]
            h = torch.where(h >= kth, h, torch.zeros_like(h))
        return F.normalize(h, p=2, dim=-1, eps=1e-8)


def build_projection(config):
    return SparseProjection(
        config["in_dim"], config["out_dim"], config.get("topk", 32),
        config.get("feat_mean"), config.get("feat_std"), config.get("bias", False))


class LearnedSparseAddresser:
    """Production addresser loaded from an Exp02 checkpoint."""

    def __init__(self, checkpoint_path):
        self.checkpoint_path = checkpoint_path
        payload = _load_checkpoint_file(checkpoint_path)
        self.config = payload["config"]
        self.metrics = payload.get("metrics", {})
        self.tau = payload.get("tau")
        self.delta = payload.get("delta", 0.0)
        self.model = build_projection(self.config)
        self.model.load_state_dict(payload["state_dict"])
        self.model.eval()

    def encode_from_hidden(self, hidden):
        from s4_stream_memory import _hidden_to_rows

        rows = _hidden_to_rows(hidden)
        if not rows:
            raise ValueError("empty hidden states")
        if self.config.get("pool", "mean") == "last":
            vec = [float(v) for v in rows[-1]]
        else:
            dim = len(rows[0])
            vec = [0.0] * dim
            for row in rows:
                for i, v in enumerate(row[:dim]):
                    vec[i] += float(v)
            vec = [v / len(rows) for v in vec]
        with torch.no_grad():
            out = self.model(torch.tensor([vec], dtype=torch.float32))[0]
        return [float(v) for v in out.tolist()]


def load_learned_addresser(checkpoint_path):
    if not os.path.exists(checkpoint_path):
        raise FileNotFoundError(f"addresser checkpoint not found: {checkpoint_path}")
    return LearnedSparseAddresser(checkpoint_path)


class RerankerMLP(nn.Module):
    """Pair re-ranker: [q*f, |q-f|] (standardized) -> MLP -> logit."""

    def __init__(self, in_dim, hidden=256, dropout=0.2):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden), nn.ReLU(), nn.Dropout(dropout),
            nn.Linear(hidden, 1))

    def forward(self, x):
        return self.net(x).squeeze(-1)


class LearnedReranker:
    """Production top-k re-ranker loaded from an Exp04 checkpoint.

    score_pairs(query_pooled, fact_pooled_list) -> list of logits.
    Pooled vectors are raw mean-pooled hidden states; standardization
    (addresser feat stats, then pair-feature stats) is applied here.
    """

    def __init__(self, checkpoint_path):
        self.checkpoint_path = checkpoint_path
        payload = _load_checkpoint_file(checkpoint_path)
        self.config = payload["config"]
        self.metrics = payload.get("metrics", {})
        self.model = RerankerMLP(self.config["in_dim"], self.config.get("hidden", 256),
                                 self.config.get("dropout", 0.2))
        self.model.load_state_dict(payload["state_dict"])
        self.model.eval()
        self.feat_mean = torch.tensor(self.config["feat_mean"], dtype=torch.float32)
        self.feat_std = torch.tensor(self.config["feat_std"], dtype=torch.float32).clamp_min(1e-6)
        self.pf_mean = torch.tensor(self.config["pf_mean"], dtype=torch.float32)
        self.pf_std = torch.tensor(self.config["pf_std"], dtype=torch.float32).clamp_min(1e-6)
        self.topk_cand = int(self.config.get("topk_cand", 10))

    def score_pairs(self, query_pooled, fact_pooled_list):
        if not fact_pooled_list:
            return []
        q = (torch.tensor(list(query_pooled), dtype=torch.float32) - self.feat_mean) / self.feat_std
        f = (torch.tensor([list(map(float, fp)) for fp in fact_pooled_list], dtype=torch.float32)
             - self.feat_mean) / self.feat_std
        q_exp = q.unsqueeze(0).expand_as(f)
        pairs = torch.cat([q_exp * f, torch.abs(q_exp - f)], dim=-1)
        pairs = (pairs - self.pf_mean) / self.pf_std
        with torch.no_grad():
            return [float(v) for v in self.model(pairs).tolist()]


def load_learned_reranker(checkpoint_path):
    if not os.path.exists(checkpoint_path):
        raise FileNotFoundError(f"reranker checkpoint not found: {checkpoint_path}")
    return LearnedReranker(checkpoint_path)
