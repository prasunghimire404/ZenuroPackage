# `zenuro-dist`

**Path:** [`Zenuro/crates/zenuro-dist`](../Zenuro/crates/zenuro-dist)

Single-node multi-worker data-parallel training with shard splitting and weighted gradient all-reduce averaging.

## Exports
- `allreduce_average_grads(worker_grads, weights) -> Result<Vec<Tensor>>`
- `DataParallelTrainer::step_mse(master, optimizer, make_replica, x, y, devices) -> Result<DataParallelStepReport>`
- `DataParallelStepReport { mean_loss, num_workers }`

Replicates master weights onto `K` workers via `std::thread::scope`, runs shard forward/backward in parallel, synchronizes gradients on CPU, and applies the averaged step to `master` within `Tolerance::F64_DEFAULT` of full-batch single-device training.
