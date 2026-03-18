# REPRO

## Environment

- Python 3.10+
- PyTorch installed
- OS: Windows or Linux/macOS

## Seed used

- seed = 42

## Single-process baseline command

python train.py --epochs 2 --batch-size 8 --accum-steps 4 --seed 42 --metrics-path metrics.csv

## DDP command (2 processes on one machine)

torchrun --standalone --nproc_per_node=2 train.py --ddp --epochs 2 --batch-size 8 --accum-steps 4 --seed 42 --metrics-path metrics.csv

## Notes for reproducibility

1. Keep the same seed.
2. Keep the same batch size, accumulation steps, and number of processes.
3. Use the same PyTorch version when comparing runs.
