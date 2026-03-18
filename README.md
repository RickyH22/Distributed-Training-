# Scale-Ready Training Loop (DDP + Accumulation Evidence)

This project is a simple training loop that is ready to scale.
It runs in single-process mode and can also run with DDP.
It also includes gradient accumulation and assignment evidence files.

## Main script

- train.py

## How to run

Single-process:

```bash
python train.py --epochs 2 --batch-size 8 --accum-steps 4 --seed 42 --metrics-path metrics.csv
```

DDP (2 local processes):

```bash
torchrun --standalone --nproc_per_node=2 train.py --ddp --epochs 2 --batch-size 8 --accum-steps 4 --seed 42 --metrics-path metrics.csv
```

## Evidence files

- SCALE_PLAN.md: DDP vs FSDP vs TP/PP plan and scaling metrics to track.
- metrics.csv: step-level training log with loss, effective batch size, world size, and accumulation steps.
- REPRO.md: reproducibility commands and seed.
- KNOWN_ISSUES.md: distributed failure modes and mitigations.

## Effective batch size

effective_batch_size = batch_size * world_size * accum_steps
