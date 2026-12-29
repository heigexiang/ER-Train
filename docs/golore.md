# GoLore

The [launcher](../examples/train_golore.py) reads a [training configuration](../configs/golore/) and starts a local worker group. Each worker builds a Transformers Llama model. The [DeepSpeed adapter](../src/er_train/runtime/deepspeed_backend.py) constructs a `PipelineModule`. The [Megatron Core adapter](../src/er_train/runtime/megatron_backend.py) maps the weights into a `GPTModel` and obtains Core's pipeline schedule.

## Optimizer settings

Set `optimizer` to `golore`. The [optimizer](../src/er_train/runtime/golore_variants.py) operates on the query, key, value, output, gate, up and down matrices of each decoder layer. It splits Core's fused projection weights into their logical matrices and reassembles updates in the native layout. Embeddings and normalization parameters receive ordinary updates.

| Field | Values | Meaning |
| --- | --- | --- |
| `backend` | `deepspeed`, `megatron_core` | Native pipeline scheduler |
| `golore_implementation` | `projected`, `factorized` | Project a dense gradient, or train a low-rank correction between basis refreshes |
| `golore_rule` | `sgd`, `adamw` | Momentum SGD or AdamW with zero weight decay |
| `lr`, `beta` | Positive step size, history coefficient in [0, 1) | Optimizer update settings |
| `rank` | Positive integer | Maximum subspace dimension per logical matrix |
| `refresh` | Positive integer | Updates between basis refreshes |
| `golore_random_from` | Nonnegative integer | First zero-based step eligible for a random basis at refresh |
| `golore_momentum_transfer` | `upstream` (default), `persistent` | Projected mode only. Controls how a basis change updates the stored first moment. |
| `golore_sampler` | `qr`, `upstream` | QR-based orthogonal sampling or the reference Gram-based sampler |

In the [projected recipe](../configs/golore/deepspeed-projected.json), the first update uses a gradient SVD. With `refresh=3` and `golore_random_from=3`, the fourth update draws a random basis. Set `golore_random_from=0` to use random bases from the first update. For the factorized variant, a refresh merges the accumulated correction into the base weight and resets the trainable factors.

### Momentum at a basis change

The default `upstream` mode follows the reference projected implementation, including its first-refresh convention for SGD. When that implementation transports a moment, it uses the transported value for the current update and retains the previous buffer for subsequent steps.

With `"golore_momentum_transfer": "persistent"`, each basis change maps the stored first moment into the new basis before applying the current gradient. For a right basis the map is `(M @ B_old.T) @ B_new`. For a left basis it is `B_new.T @ (B_old @ M)`. The updated moment remains in the optimizer state. AdamW keeps its existing second-moment rule. A checkpoint must resume with the same mode. Factorized GoLore always carries its first moment across refreshes and takes no such field.

## Use a local model and tokens

Prepare a local Transformers Llama directory with `config.json`. Supply a training array and a validation array, both integer `.npy` files shaped `[samples, sequence_length]`. Use the model's tokenizer and the same sequence length for both. The input rows must be unpadded and contain valid vocabulary IDs.

```bash
python examples/prepare_golore.py --config configs/golore/deepspeed-projected.json --model models/llama --train data/train.npy --validation data/validation.npy --output assets/llama
python examples/train_golore.py --config assets/llama/train.json --slots 0 --output runs/llama
```

The [preparation script](../examples/prepare_golore.py) copies the configuration, packs the token arrays and writes a checksum manifest and a training configuration. Initialization uses random weights by default. Add `--pretrained` to the first command to copy local `model.safetensors` or indexed safetensors shards. Allow enough disk space for these copies. Use a fresh asset directory and keep the generated configuration on the same host.

Before training, set `steps`, `micro_batch`, `accumulation` and the optimizer fields in `train.json`. The native path uses FP32, bias-free dense Llama layers and zero attention dropout. The [batch reader](../src/er_train/runtime/workload.py) selects contiguous rows by logical role and wraps at the end of each array. Use a custom reader for streaming data or a different sampling policy.

## Parallelism and restart

For a single GPU, keep `initial_workers`, `pp` and `logical_roles` at 1. For four GPUs with two pipeline stages and two data replicas, set these fields to 4, 2 and 2 respectively and pass `--slots 0,1,2,3`. The number of logical roles must be divisible by the data-parallel degree. Core also requires the layer count to divide evenly across pipeline stages.

Each update consumes `logical_roles × accumulation × micro_batch` sequences. The controller commits a checkpoint every `checkpoint_every` steps and at the final update. `checkpoint_keep` is either zero for unlimited retention or at least two. To resume, repeat the original command with `--resume`. Keep the model, configuration, assets and code unchanged. The supervisor can replace workers while preserving the configured pipeline degree if enough slots remain.

## Standalone PyTorch components

[GoLoreSGD](../src/er_train/optimizer.py) implements the projected momentum recurrence for matrix and vector parameters. The native launchers use `GoLoreOptimizer` with explicit implementation and update rules. The [linear adapters](../src/er_train/adapters.py) can store INT8 or low-rank representations of activations for selected PyTorch linear layers. [Randomized feature and residual modules](../src/er_train/unbiased.py) can be integrated separately. The compression module also provides Top-k sparsification and error feedback. The launchers do not enable these optional components automatically.
