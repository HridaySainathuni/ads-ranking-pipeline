"""Deep ranking model trained with PyTorch DistributedDataParallel.

A DLRM-style model: learned embeddings for users, ads, advertisers, and categories,
an MLP over the dense Spark features, pairwise dot-product interactions between all
of them, and a top MLP that outputs the click logit.

Training is data-parallel. Each process gets its own shard of the training data,
computes gradients on it, and DDP averages the gradients across processes with an
all-reduce before every optimizer step, so every replica stays identical. The global
batch size stays fixed as processes are added, so runs with 1 and N processes take
the same optimization steps on the same examples.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
import torch
from torch import nn

from adrank.features import FEATURE_COLUMNS

SPARSE_COLUMNS = ["user_id", "ad_id", "advertiser_id", "category"]


@dataclass
class DeepConfig:
    cardinalities: dict[str, int]
    embedding_dim: int = 16
    bottom_hidden: int = 64
    top_hidden: int = 64


class DeepRanker(nn.Module):
    def __init__(self, cfg: DeepConfig, n_dense: int = len(FEATURE_COLUMNS)):
        super().__init__()
        d = cfg.embedding_dim
        self.embeddings = nn.ModuleList(nn.Embedding(cfg.cardinalities[c], d) for c in SPARSE_COLUMNS)
        self.bottom = nn.Sequential(nn.Linear(n_dense, cfg.bottom_hidden), nn.ReLU(), nn.Linear(cfg.bottom_hidden, d), nn.ReLU())
        n_vectors = len(SPARSE_COLUMNS) + 1
        n_pairs = n_vectors * (n_vectors - 1) // 2
        self.top = nn.Sequential(nn.Linear(d + n_pairs, cfg.top_hidden), nn.ReLU(), nn.Linear(cfg.top_hidden, 1))
        rows, cols = torch.triu_indices(n_vectors, n_vectors, offset=1)
        self.register_buffer("pair_rows", rows, persistent=False)
        self.register_buffer("pair_cols", cols, persistent=False)
        for emb in self.embeddings:
            nn.init.normal_(emb.weight, std=0.01)

    def forward(self, sparse: torch.Tensor, dense: torch.Tensor) -> torch.Tensor:
        dense_vec = self.bottom(dense)
        vectors = torch.stack([dense_vec] + [emb(sparse[:, i]) for i, emb in enumerate(self.embeddings)], dim=1)
        dots = torch.bmm(vectors, vectors.transpose(1, 2))[:, self.pair_rows, self.pair_cols]
        return self.top(torch.cat([dense_vec, dots], dim=1)).squeeze(1)


@dataclass
class Standardizer:
    mean: np.ndarray
    std: np.ndarray

    @classmethod
    def fit(cls, df: pd.DataFrame) -> "Standardizer":
        X = df[FEATURE_COLUMNS].to_numpy(np.float64)
        return cls(X.mean(axis=0), X.std(axis=0) + 1e-6)

    def __call__(self, df: pd.DataFrame) -> np.ndarray:
        return ((df[FEATURE_COLUMNS].to_numpy(np.float64) - self.mean) / self.std).astype(np.float32)


def to_tensors(df: pd.DataFrame, scaler: Standardizer) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    sparse = torch.from_numpy(df[SPARSE_COLUMNS].to_numpy(np.int64))
    dense = torch.from_numpy(scaler(df))
    label = torch.from_numpy(df["click"].to_numpy(np.float32))
    return sparse, dense, label


@torch.no_grad()
def predict(model: nn.Module, sparse: torch.Tensor, dense: torch.Tensor, batch: int = 65_536) -> np.ndarray:
    model.eval()
    out = [torch.sigmoid(model(sparse[i : i + batch], dense[i : i + batch])) for i in range(0, len(sparse), batch)]
    return torch.cat(out).numpy()


def shard_indices(n: int, rank: int, world_size: int, epoch: int, seed: int = 0) -> torch.Tensor:
    """The same shuffle on every process, split into equal disjoint shards.

    Every process draws the same permutation from a shared seed, then takes every
    world_size-th example starting at its rank. The tail is dropped so every shard has
    the same length and every process runs the same number of steps, which DDP needs.
    """
    g = torch.Generator().manual_seed(seed + epoch)
    perm = torch.randperm(n, generator=g)
    usable = n - n % world_size
    return perm[:usable][rank::world_size]
