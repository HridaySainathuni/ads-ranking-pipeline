import numpy as np
import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp
from torch import nn
from torch.nn.parallel import DistributedDataParallel as DDP

from adrank.deep import DeepConfig, DeepRanker, shard_indices
from adrank.features import FEATURE_COLUMNS

CARDS = {"user_id": 50, "ad_id": 30, "advertiser_id": 5, "category": 4}


def batch(n=64, seed=0):
    g = torch.Generator().manual_seed(seed)
    sparse = torch.stack([torch.randint(0, c, (n,), generator=g) for c in CARDS.values()], dim=1)
    dense = torch.randn(n, len(FEATURE_COLUMNS), generator=g)
    label = (torch.rand(n, generator=g) < 0.3).float()
    return sparse, dense, label


def test_forward_returns_one_logit_per_row():
    sparse, dense, _ = batch()
    out = DeepRanker(DeepConfig(CARDS))(sparse, dense)
    assert out.shape == (64,)
    assert torch.isfinite(out).all()


def test_shards_are_disjoint_and_equal_size():
    shards = [shard_indices(103, r, 4, epoch=0) for r in range(4)]
    assert len({len(s) for s in shards}) == 1
    flat = torch.cat(shards).tolist()
    assert len(flat) == len(set(flat)) == 100


def test_shards_reshuffle_each_epoch():
    assert not torch.equal(shard_indices(100, 0, 2, epoch=0), shard_indices(100, 0, 2, epoch=1))


def _ddp_worker(rank, world, init_file, steps, out):
    dist.init_process_group("gloo", init_method=f"file://{init_file}", rank=rank, world_size=world)
    torch.manual_seed(0)
    model = DDP(DeepRanker(DeepConfig(CARDS)))
    opt = torch.optim.Adam(model.parameters(), lr=1e-2)
    for step in range(steps):
        sparse, dense, label = batch(seed=step)
        half = len(label) // world
        sl = slice(rank * half, (rank + 1) * half)   # each rank sees a different half
        opt.zero_grad()
        nn.BCEWithLogitsLoss()(model(sparse[sl], dense[sl]), label[sl]).backward()
        opt.step()
    if rank == 0:
        params = torch.cat([p.detach().flatten() for p in model.module.parameters()])
        np.save(out, params.numpy())
    dist.destroy_process_group()


def test_two_process_ddp_matches_single_process_training(tmp_path):
    """Averaged gradients over two half batches must equal the gradient of the full batch."""
    out = tmp_path / "ddp.npy"
    mp.spawn(_ddp_worker, args=(2, tmp_path / "init", 3, str(out)), nprocs=2, join=True)

    torch.manual_seed(0)
    model = DeepRanker(DeepConfig(CARDS))
    opt = torch.optim.Adam(model.parameters(), lr=1e-2)
    for step in range(3):
        sparse, dense, label = batch(seed=step)
        opt.zero_grad()
        nn.BCEWithLogitsLoss()(model(sparse, dense), label).backward()
        opt.step()
    single = torch.cat([p.detach().flatten() for p in model.parameters()]).numpy()
    assert np.load(out) == pytest.approx(single, abs=1e-5)
