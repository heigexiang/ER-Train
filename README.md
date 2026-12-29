# ER-Train

Train dense Llama models with [GoLore](https://proceedings.mlr.press/v267/he25i.html) for lower optimizer memory or [MeCeFO](https://arxiv.org/abs/2510.16415) for recovery after a pipeline worker exits. Both training paths use DeepSpeed or Megatron Core to schedule pipeline execution.

| Training path | What changes | Devices per example | Launcher |
| --- | --- | --- | --- |
| GoLore · projected | Update optimizer state in a low-dimensional gradient subspace | 1 GPU | [train_golore.py](examples/train_golore.py) |
| GoLore · factorized | Train a low-rank correction and merge it into the base weight at each refresh | 1 GPU | [train_golore.py](examples/train_golore.py) |
| MeCeFO | Transfer a lost stage from a surviving replica and reduce backward computation on the overloaded worker | 4 GPUs | [train_mecefo.py](examples/train_mecefo.py) |
| Exact takeover | Use the same recovery layout with full backward computation | 4 GPUs | [train_mecefo.py](examples/train_mecefo.py) |
| Oobleck-style template replan · DeepSpeed | Repartition contiguous stages and rebalance microbatches across replicas | 4 GPUs | [train_mecefo.py](examples/train_mecefo.py) |
| Bamboo-style redundant forward · DeepSpeed | Maintain a neighbor's weights and run redundant forwards before receiving gradients | 4 GPUs | [train_mecefo.py](examples/train_mecefo.py) |

GoLore uses momentum SGD or AdamW with checkpoint recovery. The recovery examples use AdamW and live data-parallel replicas. Choose one path per job. The included examples construct small, randomly initialized models. They require no model or dataset download.

## Install

Run commands from the repository root in a Python 3.12 virtual environment. Install the PyTorch 2.14.1 build for your platform first. For NVIDIA GPUs, use Linux and a compatible CUDA build.

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install 'torch==2.14.1'
python -m pip install -c requirements-tested.txt -e .
```

Choose the backend used by your configuration.

**DeepSpeed**

```bash
python -m pip install setuptools wheel ninja pybind11
DS_BUILD_OPS=0 DS_ACCELERATOR=cuda python -m pip install --no-build-isolation 'deepspeed==0.19.8'
```

**Megatron Core**

```bash
python -m pip install -c requirements-tested.txt -e '.[megatron]'
```

Run `python -m pip check` after installation. See [environment setup](docs/setup.md) for CPU installation, device selection and multi-node requirements.

## One training command

Run `er-train --config FILE --output DIR` with the options for the selected job. The equivalent source entry point is [`python examples/train.py`](examples/train.py) or `python -m er_train`. The [router](src/er_train/__main__.py) selects a supervisor from the JSON configuration.

| Configuration | Additional arguments | Dedicated entry point |
| --- | --- | --- |
| `"optimizer": "golore"` | `--slots 0` or a list of assigned devices | `ert-train --config FILE` |
| `"fault_tolerant_strategy": "mecefo"`, `"exact"`, `"template_replan"` or `"bamboo_eager"` | `--steps N` and either `--synthetic` or `--tokens FILE` | `ert-mecefo run FILE` |

Choose one of the two configuration families. Recovery jobs use AdamW. A job containing both GoLore and an active recovery strategy is rejected. The `er_train` Python package exposes the same adapters for applications.

## Train with GoLore

Run one command per job. Each configuration trains for five updates with random tokens. The launcher starts its own workers. Pass the physical GPU ID or UUID allocated to the job with `--slots`.

**DeepSpeed**

```bash
er-train --config configs/golore/deepspeed-projected.json --slots 0 --output runs/ds-projected
er-train --config configs/golore/deepspeed-factorized.json --slots 0 --output runs/ds-factorized
```

**Megatron Core**

```bash
er-train --config configs/golore/megatron_core-projected.json --slots 0 --output runs/core-projected
er-train --config configs/golore/megatron_core-factorized.json --slots 0 --output runs/core-factorized
```

Set `optimizer` to `golore`, `golore_implementation` to `projected` or `factorized`, and `golore_rule` to `sgd` or `adamw`. Projected GoLore defaults to the reference update rule. Set `golore_momentum_transfer` to `persistent` to save the transported first moment at each basis change. The [GoLore guide](docs/golore.md) explains rank, basis refresh, checkpoints and training from a local model and token arrays. Look for `summary.json` and `checkpoints/` under the output directory.

## Train with MeCeFO

The example uses two pipeline stages (PP = 2) and two data replicas (DP = 2). Each node runs one supervisor. It creates its own worker processes, so launch the script directly from the shell. Use a new output directory for each job.

**DeepSpeed**

```bash
CUDA_VISIBLE_DEVICES=0,1,2,3 er-train --config configs/mecefo/deepspeed.json --synthetic --steps 5 --output runs/ds-mecefo
```

**Megatron Core**

```bash
CUDA_VISIBLE_DEVICES=0,1,2,3 er-train --config configs/mecefo/megatron.json --synthetic --steps 5 --output runs/core-mecefo
```

The launchers run normal training. If a worker exits with SIGKILL, the supervisor attempts recovery at the last committed update. To inspect the stage assignment for a hypothetical loss of slot 1 without starting workers, run

```bash
ert-mecefo plan configs/mecefo/deepspeed.json --lost 1
```

For your own data, replace `--synthetic` with `--tokens data/train.npy` and set `model.vocab` and `model.length` to match the token IDs. The supplied five-step configuration needs at least 20 rows of 16 tokens each, with IDs from 0 through 127. The run writes `result.json` and the final weight shards listed in `final-model/manifest.json`.

### Returning a stage to a recovered worker

Add these two top-level fields to a MeCeFO configuration to enable both features independently.

```json
{
  "skip_attention_optimizer": true,
  "rejoin_after_steps": 2
}
```

During takeover, an exact replica updates the skipped attention weights and broadcasts them to the worker carrying two stages. That worker omits the corresponding AdamW moments. Once the replacement is ready and at least two takeover updates have committed, the neighbor hands the stage back. The supervisor verifies the restored state before training continues.

The defaults (`false` and `0`) keep full optimizer state on the temporary owner and keep that placement for the rest of the job. Both options require live replicas and a single loss. See [state sharing and rejoin](docs/mecefo.md#state-sharing-and-rejoin) for support boundaries and recovery records.

## Select a recovery strategy

Use `fault_tolerant_strategy` in the JSON configuration or pass `--strategy` to override it for a single run. All four commands below use the same DeepSpeed application, model, input sequence and global batch. Run each job separately. For local tokens, replace `--synthetic` with the same `--tokens` path in each command.

```bash
export CUDA_VISIBLE_DEVICES=0,1,2,3
er-train --config configs/mecefo/deepspeed.json --strategy mecefo --synthetic --steps 5 --output runs/mecefo
er-train --config configs/mecefo/deepspeed.json --strategy exact --synthetic --steps 5 --output runs/exact
er-train --config configs/mecefo/deepspeed.json --strategy template_replan --synthetic --steps 5 --output runs/template
er-train --config configs/mecefo/deepspeed.json --strategy bamboo_eager --synthetic --steps 5 --output runs/bamboo
```

| Strategy | DeepSpeed | Megatron Core | Behavior |
| --- | --- | --- | --- |
| `mecefo` | Yes | Yes | Neighbor takeover with an approximate backward pass on selected stages |
| `exact` | Yes | Yes | Neighbor takeover with full backward computation |
| `template_replan` | Yes | No | Oobleck-style contiguous stage placement and microbatch redistribution |
| `bamboo_eager` | Yes | No | Bamboo-style redundant forward computation and weight synchronization |

The two DeepSpeed comparison strategies implement selected mechanisms from Oobleck and Bamboo within this library. They support one worker loss with `checkpoint_storage="live_replica"`. Keep this setting for all four runs. A healthy run exercises the redundant forward path of `bamboo_eager`. The other three strategies change execution when a worker exits. The launch commands never force a worker to exit.

To preview how a template changes, run `ert-mecefo plan configs/mecefo/deepspeed.json --strategy template_replan --lost 1`. The output includes `stage_owners` and `replica_microbatches`. See the [strategy guide](docs/mecefo.md#deepspeed-comparison-strategies) for a layout with unequal microbatch counts and the state-transfer rules.

## Run on a CPU with DeepSpeed

After [installing the CPU backend](docs/setup.md#deepspeed-on-cpu), run the examples sequentially. The recovery launcher uses four local CPU processes. It accepts the same four `--strategy` values.

```bash
er-train --config configs/golore/cpu-deepspeed-projected.json --slots cpu0 --output runs/cpu-projected
er-train --config configs/golore/cpu-deepspeed-factorized.json --slots cpu0 --output runs/cpu-factorized
er-train --config configs/mecefo/cpu-deepspeed.json --synthetic --steps 5 --output runs/cpu-mecefo
```

## Integration

The JSON files configure this library's launchers. They use the native framework schedulers and require no edits to framework source trees. To integrate an existing application, connect its model and data to the appropriate [GoLore adapter](docs/golore.md) or [MeCeFO entry point](docs/mecefo.md). Supported layouts use dense Llama layers, tensor parallelism of one and no expert parallelism. DeepSpeed uses ZeRO stage 0.

The package also includes reusable PyTorch modules for [saved activation compression](src/er_train/compression.py) and [randomized backward passes](src/er_train/unbiased.py).

## Citation

Please cite the paper for the method you use. [CITATION.cff](CITATION.cff) lists both publications. [NOTICE.md](NOTICE.md) gives implementation references and dependency attribution.

## Acknowledgments

The development of ER-Train was supported in part by the National Natural Science Foundation of China (Grant No. 124B2017).

## License

ER-Train is distributed under the [MIT License](LICENSE).
