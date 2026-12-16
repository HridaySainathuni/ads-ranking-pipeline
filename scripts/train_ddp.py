"""Train the deep ranker with PyTorch DistributedDataParallel.

Launch one process per worker with torchrun. On one machine this runs on CPU with the
gloo backend. On a GPU cluster the same script runs with the nccl backend.

Usage:
    torchrun --nproc_per_node 2 scripts/train_ddp.py
    python scripts/train_ddp.py --scaling    # throughput with 1 vs 2 processes

Run scripts/run_pipeline.py first so data/features.parquet exists.
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path

import pandas as pd
import torch
import torch.distributed as dist
from torch import nn
from torch.nn.parallel import DistributedDataParallel as DDP

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from adrank.deep import DeepConfig, DeepRanker, Standardizer, predict, shard_indices, to_tensors
from adrank.metrics import summarize

ROOT = Path(__file__).resolve().parents[1]
TRAIN_DAYS, TEST_DAY = range(7, 13), 13


def load_data():
    df = pd.read_parquet(ROOT / "data" / "features.parquet").sort_values(["day", "request_id", "slot"])
    train = df[df["day"].isin(TRAIN_DAYS)].reset_index(drop=True)
    test = df[df["day"] == TEST_DAY].reset_index(drop=True)
    cards = {c: int(df[c].max()) + 1 for c in ["user_id", "ad_id", "advertiser_id", "category"]}
    return train, test, cards


def train(epochs: int, global_batch: int, lr: float, hidden: int, tag: str = "") -> dict:
    backend = "nccl" if torch.cuda.is_available() else "gloo"
    dist.init_process_group(backend)
    rank, world = dist.get_rank(), dist.get_world_size()
    torch.set_num_threads(1)  # one core per process, so scaling numbers are honest
    torch.manual_seed(0)      # same initial weights on every process

    train_df, test_df, cards = load_data()
    scaler = Standardizer.fit(train_df)
    sparse, dense, label = to_tensors(train_df, scaler)

    model = DDP(DeepRanker(DeepConfig(cards, bottom_hidden=hidden, top_hidden=hidden)))
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    loss_fn = nn.BCEWithLogitsLoss()
    local_batch = global_batch // world

    dist.barrier()
    start = time.perf_counter()
    examples = 0
    for epoch in range(epochs):
        model.train()
        idx = shard_indices(len(label), rank, world, epoch)
        for i in range(0, len(idx) - local_batch + 1, local_batch):
            b = idx[i : i + local_batch]
            opt.zero_grad(set_to_none=True)
            loss = loss_fn(model(sparse[b], dense[b]), label[b])
            loss.backward()  # DDP all-reduces gradients here
            opt.step()
            examples += len(b)
    dist.barrier()
    elapsed = time.perf_counter() - start

    total = torch.tensor([examples], dtype=torch.float64)
    dist.all_reduce(total)
    result = {}
    if rank == 0:
        s, d, y = to_tensors(test_df, scaler)
        result = {
            "processes": world,
            "backend": backend,
            "epochs": epochs,
            "global_batch": global_batch,
            "hidden_units": hidden,
            "train_seconds": round(elapsed, 2),
            "examples_per_second": round(float(total.item()) / elapsed),
            "test": summarize(y.numpy(), predict(model.module, s, d)),
        }
        out = ROOT / "artifacts"
        out.mkdir(exist_ok=True)
        if not tag:
            torch.save(model.module.state_dict(), out / "deep_ranker.pt")
            (ROOT / "reports" / "deep_ranker.json").write_text(json.dumps(result, indent=2))
        (out / f"ddp_run{tag}_{world}.json").write_text(json.dumps(result, indent=2))
        print(json.dumps(result, indent=2))
    dist.destroy_process_group()
    return result


def scaling(args) -> None:
    """Throughput with 1 and 2 processes, for the default model and a compute-heavy one.

    Data parallelism pays off when each step does enough compute to hide the gradient
    all-reduce. The small default model is communication-bound on CPU, the large one
    is not, and the report shows both.
    """
    configs = {"default": (args.hidden, args.global_batch), "large": (1024, 8192)}
    report = {"cpu_cores": os.cpu_count(), "epochs": args.scaling_epochs, "configs": {}}
    for name, (hidden, batch) in configs.items():
        runs = []
        for n in (1, 2):
            cmd = [sys.executable, "-m", "torch.distributed.run", "--standalone", f"--nproc_per_node={n}", __file__,
                   "--epochs", str(args.scaling_epochs), "--global-batch", str(batch), "--lr", str(args.lr),
                   "--hidden", str(hidden), "--tag", f"_{name}"]
            subprocess.run(cmd, check=True, env={**os.environ, "PYTHONPATH": str(ROOT)}, stdout=subprocess.DEVNULL)
            runs.append(json.loads((ROOT / "artifacts" / f"ddp_run_{name}_{n}.json").read_text()))
        base = runs[0]["examples_per_second"]
        report["configs"][name] = {
            "hidden_units": hidden,
            "global_batch": batch,
            "runs": [{"processes": r["processes"], "examples_per_second": r["examples_per_second"],
                      "speedup": round(r["examples_per_second"] / base, 2), "test_auc": round(r["test"]["auc"], 4)} for r in runs],
        }
    (ROOT / "reports" / "ddp_scaling.json").write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--epochs", type=int, default=1, help="click models overfit after one pass over the data")
    parser.add_argument("--global-batch", type=int, default=512)
    parser.add_argument("--lr", type=float, default=2e-3)
    parser.add_argument("--hidden", type=int, default=64)
    parser.add_argument("--tag", default="", help=argparse.SUPPRESS)
    parser.add_argument("--scaling", action="store_true", help="benchmark 1 vs 2 processes")
    parser.add_argument("--scaling-epochs", type=int, default=2)
    args = parser.parse_args()
    if args.scaling:
        scaling(args)
    else:
        train(args.epochs, args.global_batch, args.lr, args.hidden, args.tag)
