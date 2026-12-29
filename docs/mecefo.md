# MeCeFO

MeCeFO keeps the logical pipeline intact when a worker exits. Under the MeCeFO policy, a neighboring worker takes over the missing stage and obtains its parameters and AdamW state from another data replica. The [backward policy](../src/er_train/runtime/framework_policy.py) reduces the extra work on the worker that now owns two stages.

## Placement

Use [deepspeed.json](../configs/mecefo/deepspeed.json) or [megatron.json](../configs/mecefo/megatron.json). The launcher uses `backend="deepspeed"` or `backend="megatron"`. The GoLore launcher uses `"megatron_core"` for Core.

| Setting | Meaning |
| --- | --- |
| `gpus_per_node` | Number of slots on each host, in node order. CPU configurations count processes. |
| `parallel.pp`, `parallel.dp` | Pipeline stages and data replicas. Their product must equal the total slot count. Live MeCeFO needs at least two of each. |
| `model.layers` | Decoder layers, split into contiguous stages. Earlier stages receive the remainder. |
| `model.projection_rank`, `model.refresh` | Rank and refresh interval for the feed-forward approximation |
| `model.recompute_takeover_ffn` | Recompute selected feed-forward activations in the backward pass when enabled |
| `model.precision` | `fp32`, or `fp16_flash` on compatible NVIDIA devices with unpadded causal sequences |
| `checkpoint_storage` | `live_replica` for in-memory recovery, `shared` for shared storage, or `node_local` for per-node checkpoints |
| `export_final_weights` | Save a sharded final model once the last update commits |
| `skip_attention_optimizer` | Boolean. Share skipped attention updates during MeCeFO takeover. Defaults to `false`. |
| `rejoin_after_steps` | Minimum committed takeover updates before rejoining. Zero disables rejoin. |
| `max_live_failures` | Maximum number of sequential losses, one by default |

Set either parallel degree to `"auto"` to have the [planner](../src/er_train/mecefo/plan.py) infer it. With both set to `"auto"`, the planner favors pipelines within a single node, then balanced degrees, then shallower pipelines.

```bash
ert-mecefo plan configs/mecefo/deepspeed.json --lost 1
```

For this configuration, the two pipelines initially use slots `[0, 1]` and `[2, 3]`. If slot 1 exits, slot 0 runs stages 0 and 1. Slot 3 supplies the state of stage 1. Under the neighbor policies, if the first stage loses its worker, the next stage takes over. The placement command only computes the layout.

## DeepSpeed comparison strategies

[The training entry](../examples/train_mecefo.py) and `ert-mecefo plan` accept `--strategy`. The equivalent Python setting is `config["fault_tolerant_strategy"]`. The two additional strategies require DeepSpeed, live replica storage, PP and DP of at least two and `max_live_failures=1`. They use full backward computation after recovery.

### Oobleck-style template replan

Set `fault_tolerant_strategy` to `template_replan`. The [template planner](../src/er_train/mecefo/template.py) keeps the surviving workers in pipeline order. It evaluates contiguous assignments of logical stages, minimizing the largest estimated per-worker load, then the cost of moved stages. The estimate uses decoder dimensions, sequence length and the output head. Every stage whose owner changes receives parameters, Adam moments and step counters from a surviving replica.

The planner assigns a common microbatch count to intact replicas and a separate count to the shorter pipeline. Set `model.microbatches` to at least the original pipeline depth. Each pipeline must have at least as many microbatches as its physical stages. The total number of samples per update stays fixed. The input provider reads consecutive, disjoint ranges, and [gradient reduction](../src/er_train/mecefo/training.py) weights each local mean by the number of samples it represents.

For example, copy the [four-worker configuration](../configs/mecefo/deepspeed.json) and set `model.microbatches` to 6. With slot 1 unavailable, the allocation changes from 6 microbatches per pipeline to 4 and 8. A pipeline with more than two stages can move several logical stages. With small batches, integer constraints can leave the original allocation unchanged. An external provider must use `request.first_sample` and `request.microbatches` from each request.

### Bamboo-style redundant forward

Set `fault_tolerant_strategy` to `bamboo_eager` and use the built-in dense Llama model. The [shadow module](../src/er_train/mecefo/bamboo.py) maintains the next stage's FP32 weights. Each worker sends weights to its predecessor at initialization and after each committed update. The last stage holds a copy of the first stage's weights. Redundant forward passes follow the linear pipeline, so the last stage performs no redundant forward. Each other worker runs its neighbor's forward before receiving gradients and retains the additional activations until the optimizer boundary.

When a worker exits, the new owner uses its local copy if the stage, parameter layout and committed step match. The donor then sends only the two Adam moments and step counters. An interrupted synchronization or first-stage loss can leave the new owner without a matching copy. In that case the donor also supplies the parameters. After recovery, intact pipelines continue maintaining their copies and the shortened pipeline executes full gradients.

The per-worker result files list `replica_microbatches`, `live_transfers`, `promoted_shadow_step`, `shadow_forwards` and `shadow_synced_step`. The transfer field `component` identifies the tensor payload. `data_bytes` counts the payload only and excludes the step counters and metadata.

## Train on local tokens

Set `model.vocab` to the vocabulary size and `model.length` to the row length. Provide a two-dimensional integer NumPy array of unpadded sequences. Each row supplies both the input IDs and the next-token targets. The data provider reads each row by its logical sample number, so a repeated request returns the same tokens.

```bash
python examples/train_mecefo.py configs/mecefo/deepspeed.json --tokens data/train.npy --steps 5 --output runs/token-training
```

The minimum number of rows is `steps × DP × model.microbatches × model.micro_batch`. Every pipeline stage in one replica receives the same microbatches. For the built-in dense model, the launcher initializes new weights and uses fixed-rate AdamW. Model state is FP32. The optional `fp16_flash` path uses loss scaling and coordinates a retry on nonfinite gradients.

## Integrate an application

Call [run_training](../src/er_train/mecefo/application.py) once on each node before launching any ranks. The application owns the original training function, the configuration and the input provider. Here is a minimal wrapper.

```python
from er_train.mecefo import run_training

def train(config, original_main, read_batches, steps, output):
    return run_training(
        config=config,
        native_train=original_main,
        batch_provider=read_batches,
        steps=steps,
        output=output,
    )
```

Call the wrapper inside an `if __name__ == "__main__"` guard in the executable script. Define providers at module scope so Python can import them in spawned workers. Omit `fault_tolerant_strategy` or set it to `"none"` to call `original_main()`. Choose `"mecefo"` or `"exact"` on either backend. DeepSpeed also accepts `"template_replan"` and `"bamboo_eager"`.

- The [token provider](../src/er_train/mecefo/data.py) accepts a `BatchRequest`. A custom provider should start at `request.first_sample` and return `request.microbatches` dictionaries with `input_ids` and `labels`. Both tensors must be `torch.long` with shape `[request.micro_batch, request.length]`.
- In **DeepSpeed**, the optional `model_provider(cfg)` must return ordered pipeline layer specifications for one embedding, each supported decoder block, a final norm and an output head. Preserve the module structure used in the [DeepSpeed adapter](../src/er_train/mecefo/deepspeed.py).
- In **Megatron Core**, the optional `model_provider(**kwargs)` must accept the `GPTModel` constructor arguments used by the [Core adapter](../src/er_train/mecefo/megatron.py). Keep the layer numbering, fused projections and stage flags consistent with that mapping.

## MeCeFO and exact takeover

1. The supervisor detects a worker exit by SIGKILL. It agrees on the last committed optimizer update with the surviving workers and excludes the lost slot.
2. The survivors rebuild communication groups. The [live replica protocol](../src/er_train/mecefo/live_replica.py) transfers the lost stage's parameters, first and second moments, and step counters from a replica at the same version.
3. With `"mecefo"`, selected attention branches run without backward differentiation. Gradients continue through the residual path. Selected feed-forward weight gradients use low-rank projections. At least one replica contributes full attention gradients at each depth. With `"exact"`, every stage retains the full backward pass.
4. Training continues from the next logical batch. The supervisor records the final step and membership changes in `result.json` and `generation-*/membership.json`. Live replica mode requires no periodic model checkpoint. An optional final weight export contains model tensors only.

Live recovery needs a coordinator and a donor for each missing stage. With MeCeFO or exact live takeover, a second failure requires the first recovery to finish, a different data replica and a sufficient `max_live_failures` setting. File-based modes restart workers and may replay updates after the last saved checkpoint. These modes require a surviving storage location. The protocol does not recover arbitrary driver hangs, loss of the coordinator or a network partition.

## State sharing and rejoin

Both options use `checkpoint_storage="live_replica"` and `max_live_failures=1`. They work independently. Leave them disabled for the original takeover behavior, including jobs with multiple worker losses.

### Attention optimizer storage

With `skip_attention_optimizer=true`, the [attention layout](../src/er_train/mecefo/attention.py) omits both AdamW moments and the step counter for each skipped attention parameter on the overloaded replica. Its other parameters retain their optimizer state. Exact replicas still update attention from the reduced gradients. One of these replicas broadcasts the updated FP32 attention weights at every optimizer step, reusing the gradient buffer. This saves resident optimizer memory at the cost of an additional communication operation. It does not remove attention weights or the reduction buffer.

Use `optimizer_storage` in each generation's `membership.json` to inspect per-stage Adam storage. `moment_bytes` counts first and second moments. `full_moment_bytes` gives the corresponding full allocation. Both exclude weights, gradients, counters, workspaces and allocator reserves. The counters are reported separately as `adam_clocks`.

### Worker rejoin

Set `rejoin_after_steps` to a positive integer for MeCeFO or exact takeover. The original supervisor starts a replacement on the same slot and checks device availability in that process. The survivors continue training while it prepares. At an eligible step before the last update, the [rejoin protocol](../src/er_train/mecefo/rejoin.py) checks the replacement's readiness and every survivor's committed step. The survivors release the reduced layout and establish the original PP and DP groups without restarting their processes.

The temporary owner sends the stage to the returning worker. With full storage it sends weights, AdamW moments and counters. With shared attention state it sends weights and both previously merged stages recover their complete optimizer state from an exact replica. All replicas compare hashes of the weights, moments and counters before consuming the next batch. If the replacement never becomes ready, the job finishes in the reduced layout. A failure during the handback itself stops the job.

For example, after slot 1 exits in the four-slot example, slot 0 owns stages 0 and 1. With `rejoin_after_steps=2` and a failure after update 1, the earliest handback is after update 3. A ready slot 1 can resume its own stage at update 4. Inspect `generation-1/rejoin.json` for the slot, neighbor and boundary. The next generation records transfers in `handoff-*-state-ready.json`. The job's `result.json` records `rejoined` and any remaining lost slot.

### Replacement of a supervisor

The optional [host adapter](../src/er_train/mecefo/fenced_host.py) handles a single non-coordinator host with one training slot. A trusted scheduler must confirm that the old workload has stopped. A timeout alone cannot authorize a replacement. The coordinator and the other hosts must remain reachable.

1. Configure all original supervisors with the same `ERT_FENCED_HOST` JSON object. Its fields are the integer node `rank` and the scheduler's original `pod_uid`, `job_uid`, `pod` and `job` strings. Enable rejoin before starting the run.
2. After the scheduler has suspended the old job and confirmed that no original pod is running, its controller must atomically publish `platform-fence.json` in the coordinator's run directory. This record contains the original object under `identity`, the run identifier from `run.json` under `token`, `platform_job_suspended` set to true and an empty `live_original_pod_uids` list.
3. On the replacement host, use the same node rank, rendezvous endpoint, original identity, training configuration and data. Set `ERT_REJOIN_RUN_ID` to that run identifier only on the replacement and start the same training command. Use a fresh local output directory or the matching run directory. The coordinator accepts one candidate for the retired slot. The run identifier associates a request with a job. Keep the rendezvous service on a trusted network.

The adapter does not provision machines or restart the scheduler. It cannot restore the loss of a whole multi-slot host or the coordinator.
