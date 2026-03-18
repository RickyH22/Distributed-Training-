import argparse
import csv
import os
import platform
import random
from contextlib import nullcontext

import numpy as np
import torch
import torch.distributed as dist
import torch.nn as nn
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import DataLoader, Dataset
from torch.utils.data.distributed import DistributedSampler


class ToyDataset(Dataset):
    def __init__(self, n_samples: int = 512, in_dim: int = 16, seed: int = 123):
        g = torch.Generator().manual_seed(seed)
        self.x = torch.randn(n_samples, in_dim, generator=g)
        w = torch.randn(in_dim, 1, generator=g)
        y_raw = self.x @ w
        self.y = (y_raw > 0).long().view(-1)

    def __len__(self):
        return len(self.x)

    def __getitem__(self, idx):
        return self.x[idx], self.y[idx]


class TinyNet(nn.Module):
    def __init__(self, in_dim: int = 16, hidden: int = 32, n_classes: int = 2):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden),
            nn.ReLU(),
            nn.Linear(hidden, n_classes),
        )

    def forward(self, x):
        return self.net(x)


def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def pick_backend(device: torch.device) -> str:
    if platform.system().lower().startswith("win"):
        return "gloo"
    return "nccl" if device.type == "cuda" else "gloo"


def setup_distributed(use_ddp: bool):
    if not use_ddp:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        return 0, 1, 0, device

    rank = int(os.environ["RANK"])
    world_size = int(os.environ["WORLD_SIZE"])
    local_rank = int(os.environ.get("LOCAL_RANK", 0))

    if torch.cuda.is_available():
        torch.cuda.set_device(local_rank)
        device = torch.device("cuda", local_rank)
    else:
        device = torch.device("cpu")

    dist.init_process_group(backend=pick_backend(device), init_method="env://")
    return rank, world_size, local_rank, device


def cleanup_distributed(use_ddp: bool):
    if use_ddp and dist.is_initialized():
        dist.destroy_process_group()


def append_metric(path: str, row: list):
    with open(path, "a", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(row)


def main():
    parser = argparse.ArgumentParser(description="Simple scale-ready training loop")
    parser.add_argument("--ddp", action="store_true", help="Enable DDP mode")
    parser.add_argument("--epochs", type=int, default=2)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--accum-steps", type=int, default=4)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--num-samples", type=int, default=512)
    parser.add_argument("--in-dim", type=int, default=16)
    parser.add_argument("--metrics-path", type=str, default="metrics.csv")
    args = parser.parse_args()

    set_seed(args.seed)
    rank, world_size, local_rank, device = setup_distributed(args.ddp)

    dataset = ToyDataset(n_samples=args.num_samples, in_dim=args.in_dim, seed=args.seed)
    sampler = DistributedSampler(dataset, num_replicas=world_size, rank=rank, shuffle=True) if args.ddp else None

    loader = DataLoader(
        dataset,
        batch_size=args.batch_size,
        sampler=sampler,
        shuffle=(sampler is None),
        num_workers=0,
        pin_memory=(device.type == "cuda"),
    )

    model = TinyNet(in_dim=args.in_dim).to(device)
    if args.ddp:
        model = DDP(model, device_ids=[local_rank] if device.type == "cuda" else None)

    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr)

    effective_batch_size = args.batch_size * args.accum_steps * world_size
    if rank == 0:
        with open(args.metrics_path, "w", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            writer.writerow(["step", "loss", "effective_batch_size", "world_size", "accum_steps"])

    global_step = 0
    optimizer.zero_grad(set_to_none=True)

    for epoch in range(args.epochs):
        if sampler is not None:
            sampler.set_epoch(epoch)

        total_micro_steps = len(loader)
        for micro_step, (x, y) in enumerate(loader, start=1):
            x = x.to(device)
            y = y.to(device)

            should_step = (micro_step % args.accum_steps == 0) or (micro_step == total_micro_steps)
            use_no_sync = args.ddp and (not should_step)

            sync_context = model.no_sync if use_no_sync else nullcontext
            with sync_context():
                logits = model(x)
                loss = criterion(logits, y)
                (loss / args.accum_steps).backward()

            if should_step:
                optimizer.step()
                optimizer.zero_grad(set_to_none=True)
                global_step += 1

                loss_to_log = loss.detach()
                if args.ddp:
                    dist.all_reduce(loss_to_log, op=dist.ReduceOp.SUM)
                    loss_to_log = loss_to_log / world_size

                if rank == 0:
                    append_metric(
                        args.metrics_path,
                        [
                            global_step,
                            f"{loss_to_log.item():.6f}",
                            effective_batch_size,
                            world_size,
                            args.accum_steps,
                        ],
                    )

                if rank == 0:
                    print(
                        f"epoch={epoch} step={global_step} loss={loss_to_log.item():.4f} "
                        f"effective_bs={effective_batch_size} world_size={world_size}"
                    )

    cleanup_distributed(args.ddp)


if __name__ == "__main__":
    main()
