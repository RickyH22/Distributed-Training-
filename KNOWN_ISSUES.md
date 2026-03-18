# KNOWN_ISSUES

## 1) Process group hangs at startup

Failure mode:
- One or more ranks do not join, so training never starts.

Typical cause:
- Wrong RANK/WORLD_SIZE/LOCAL_RANK env setup, or a crashed rank.

Mitigation:
- Launch with torchrun so env vars are consistent.
- Verify rank count and check all process logs.

## 2) Repeated or poorly shuffled data across ranks

Failure mode:
- Each rank may see similar batches every epoch, hurting convergence.

Typical cause:
- Missing DistributedSampler or missing sampler.set_epoch(epoch).

Mitigation:
- Use DistributedSampler in DDP mode.
- Call sampler.set_epoch(epoch) each epoch.

## 3) Wrong gradient accumulation with DDP

Failure mode:
- Too many all-reduce syncs or incorrect gradient scale.

Typical cause:
- Not using no_sync() on non-step micro-batches, or forgetting loss division by accum_steps.

Mitigation:
- Wrap non-step micro-batches in model.no_sync().
- Backpropagate loss / accum_steps.

## 4) Effective batch size surprises (accuracy drop or OOM)

Failure mode:
- Loss/quality changes a lot or memory overflows after scaling.

Typical cause:
- world_size and accum_steps changed but learning rate or memory plan not adjusted.

Mitigation:
- Log effective_batch_size every step.
- Start from small values and scale gradually.
- Re-tune learning rate when effective batch size changes.
