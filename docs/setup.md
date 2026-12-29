# Environment setup

Use Python 3.12 and run the [installation commands](../README.md#install) from the source checkout. The [constraints](../requirements-tested.txt) select compatible versions of PyTorch, Transformers, NumPy and psutil. Install each framework in a separate environment if their other dependencies conflict.

## DeepSpeed on CPU

The CPU path uses Gloo and eager attention. In a fresh environment, run

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -c requirements-tested.txt -e .
python -m pip install setuptools wheel ninja pybind11
DS_BUILD_OPS=0 DS_ACCELERATOR=cpu python -m pip install --no-build-isolation 'deepspeed==0.19.8'
python -m pip check
```

Use the [CPU launch commands](../README.md#run-on-a-cpu-with-deepspeed). For a single host with multiple network interfaces, choose the loopback interface for Gloo if necessary. Typical settings are `GLOO_SOCKET_IFNAME=lo` on Linux and `GLOO_SOCKET_IFNAME=lo0` on macOS.

## CUDA

The framework adapters use DeepSpeed 0.19.8 or Megatron Core 0.19.2. Select a CUDA-enabled PyTorch build compatible with the driver. Check visibility in the environment allocated to the job.

```bash
python -c 'import torch; print(torch.__version__, torch.version.cuda, torch.cuda.device_count())'
```

- **GoLore** takes a comma-separated list of allocated CUDA IDs or UUIDs through `--slots`. The supervisor passes this list to the worker group as `CUDA_VISIBLE_DEVICES`. When a scheduler restricts device access, pass only the assigned identifiers.
- **MeCeFO** uses the first `gpus_per_node[NODE_RANK]` visible GPUs. Set `CUDA_VISIBLE_DEVICES` before starting the supervisor. Megatron Core requires CUDA for both training paths.

Each launcher creates its own rank processes. Run it directly with Python or the installed command. Do not wrap it in `torchrun`, `deepspeed` or another per-rank launcher.

## Multi-node MeCeFO

Use the same source revision, framework versions, configuration and token ordering on every node. For example, set `gpus_per_node` to `[2, 2]` for two nodes with two visible GPUs each. Set `parallel` to `{"pp": 2, "dp": 2}`. Each pipeline then occupies one node.

Set `MASTER_ADDR` to a private address reachable on node 0 and `MASTER_PORT` to an unused port there. Set `NODE_RANK` to 0 or 1 on the corresponding node. Run the same [MeCeFO command](../README.md#train-with-mecefo) once per node, using the assigned GPUs. Live recovery can use separate node-local output directories. A shared checkpoint configuration requires the same POSIX directory on all nodes.

## Run directories

Keep distributed workers on a trusted network. Access to the TCP store and process groups should be restricted to the job. Load full optimizer and Python state only from trusted checkpoints. Keep model files, token arrays and run directories outside version control. Each new job needs its own output directory. Use `--resume` only with the GoLore launcher and an existing, compatible run.
