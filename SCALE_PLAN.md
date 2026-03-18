# SCALE_PLAN

## 1) Simple decision tree (DDP vs FSDP vs TP/PP)

Start with this order:

1. If one GPU can hold the model and optimizer state:
   - Use DDP first.
2. If model does not fit on one GPU but can be sharded across GPUs:
   - Use FSDP.
3. If model is very large and needs both memory sharding and faster math parallelism:
   - Combine FSDP with TP.
4. If model is so large that it must be split by layers/stages across devices:
   - Add PP.

For this toy model, DDP is enough and easiest to review.

## 2) What I would measure and why (scaling evidence report)

1. Throughput (samples/sec): shows if adding GPUs is actually faster.
2. Step time (ms/step): helps find communication overhead.
3. GPU memory per rank: shows whether model/data fit safely.
4. GPU utilization (%): catches idle time and poor overlap.
5. Loss trend stability: confirms training quality is not broken by scale changes.

## 3) Risks and checks

1. Risk: communication bottleneck at larger world size.
   - Check: step time growth vs throughput gain.
2. Risk: imbalance between compute and communication for tiny models.
   - Check: GPU utilization and all-reduce time.
3. Risk: out-of-memory when effective batch size increases.
   - Check: memory usage per rank and gradient accumulation settings.

## 4) Effective batch size formula

effective_batch_size = per_device_batch_size * world_size * accum_steps

In this project that value is logged to metrics.csv every optimizer step.
