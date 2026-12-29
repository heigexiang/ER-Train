"""Native torch.distributed.pipelining building blocks for dense Llama DP+PP.

PipelineStage schedules preserve global parameter names across stages.
"""

import copy
import io
from contextlib import nullcontext
from pathlib import Path

import torch
import torch.distributed as dist
from torch import nn
from torch.distributed.pipelining import PipelineStage, ScheduleGPipe
from transformers.masking_utils import create_causal_mask

from .activation import activation_mode
from .optimizer import LogicalGoLore
from .placement import choose_pipeline_mesh as choose_mesh  # noqa: F401
from .storage import atomic_bytes, state_digest


def layer_bounds(layers, pp, stage):
    if not 1 <= pp <= layers or not 0 <= stage < pp:
        raise ValueError("each PP stage must own at least one decoder layer")
    return layers * stage // pp, layers * (stage + 1) // pp


class LlamaSegment(nn.Module):
    def __init__(self, full, stage, pp):
        super().__init__()
        if full.config.model_type != "llama" or full.config.attention_dropout != 0:
            raise ValueError("The pipeline requires Llama with attention_dropout=0")
        if getattr(full.config, "attention_bias", False):
            raise ValueError("The pipeline requires bias-free attention")
        self.config = full.config
        self.stage, self.pp = stage, pp
        self.first, self.last = stage == 0, stage == pp - 1
        self.tied = bool(full.config.tie_word_embeddings)
        lo, hi = layer_bounds(full.config.num_hidden_layers, pp, stage)
        self.model = nn.Module()
        self.model.layers = nn.ModuleDict({str(i): full.model.layers[i] for i in range(lo, hi)})
        self.model.rotary_emb = copy.deepcopy(full.model.rotary_emb)
        if self.first:
            self.model.embed_tokens = full.model.embed_tokens
        if self.last:
            self.model.norm = full.model.norm
            self.lm_head = full.lm_head
        self.approximate = False
        self.precision = "fp32"

    def canonical(self, name):
        return "model.embed_tokens.weight" if self.tied and name == "lm_head.weight" else name

    def named_logical_parameters(self):
        return [(self.canonical(name), p) for name, p in self.named_parameters()]

    def forward(self, value):
        device = value.device
        autocast = (
            torch.autocast(device.type, dtype=torch.bfloat16)
            if self.precision == "bf16"
            else nullcontext()
        )
        with activation_mode(self.approximate), autocast:
            hidden = self.model.embed_tokens(value) if self.first else value
            positions = torch.arange(hidden.shape[1], device=device).unsqueeze(0)
            mask = create_causal_mask(
                config=self.config,
                inputs_embeds=hidden,
                attention_mask=None,
                past_key_values=None,
                position_ids=positions,
            )
            rotary = self.model.rotary_emb(hidden, position_ids=positions)
            for layer in self.model.layers.values():
                hidden = layer(
                    hidden,
                    attention_mask=mask,
                    position_ids=positions,
                    position_embeddings=rotary,
                    use_cache=False,
                )
            return self.lm_head(self.model.norm(hidden)) if self.last else hidden


def create_groups(world, pp):
    """All ranks create all groups in the same order, including tied endpoints."""
    if world % pp:
        raise ValueError("pipeline grid is not rectangular")
    dp = world // pp
    rank = dist.get_rank()
    own = {}
    for replica in range(dp):
        ranks = list(range(replica * pp, (replica + 1) * pp))
        group = dist.new_group(ranks)
        if rank in ranks:
            own["pipeline"] = group
        endpoints = sorted(set([ranks[0], ranks[-1]]))
        group = dist.new_group(endpoints)
        if rank in endpoints:
            own["embedding"] = group
    for stage in range(pp):
        ranks = list(range(stage, world, pp))
        group = dist.new_group(ranks)
        if rank in ranks:
            own["data"] = group
            own["data_source"] = ranks[0]
    return own


def make_optimizer(segment, config):
    pairs = segment.named_logical_parameters()
    if config["optimizer"] == "golore":
        return LogicalGoLore(
            pairs,
            lr=config["lr"],
            rank=config["rank"],
            refresh=config["refresh"],
            beta=config["beta"],
            seed=config["seed"],
        )
    if config["optimizer"] != "momentum":
        raise ValueError("unsupported pipeline optimizer")
    return torch.optim.SGD(
        [p for _, p in pairs], lr=config["lr"] * (1 - config["beta"]), momentum=config["beta"]
    )


def make_schedule(segment, config, device, group):
    b, s, h = config["micro_batch"], config["sequence_length"], segment.config.hidden_size
    inputs = (
        torch.empty((b, s), device=device, dtype=torch.long)
        if segment.first
        else torch.empty((b, s, h), device=device, requires_grad=True)
    )
    if segment.last:
        outputs = torch.empty(
            (b, s, segment.config.vocab_size),
            device=device,
            dtype=torch.bfloat16 if config["precision"] == "bf16" else torch.float32,
            requires_grad=True,
        )
    else:
        # HF Llama's FP32 residual stream remains FP32 under autocast.
        outputs = torch.empty((b, s, h), device=device, requires_grad=True)
    native = PipelineStage(
        segment,
        segment.stage,
        segment.pp,
        device,
        input_args=inputs,
        output_args=outputs,
        group=group,
    )

    def loss_fn(logits, labels):
        return torch.nn.functional.cross_entropy(
            logits[:, :-1].float().reshape(-1, logits.shape[-1]), labels[:, 1:].reshape(-1)
        ) / (config["logical_roles"] * config["accumulation"])

    return ScheduleGPipe(native, config["accumulation"], loss_fn=loss_fn, scale_grads=False)


def reduce_gradients(segment, groups):
    for _, parameter in segment.named_logical_parameters():
        if parameter.grad is None:
            parameter.grad = torch.zeros_like(parameter)
        dist.all_reduce(parameter.grad, group=groups["data"])
    if segment.tied and segment.pp > 1 and (segment.first or segment.last):
        parameter = segment.model.embed_tokens.weight if segment.first else segment.lm_head.weight
        # The two occurrences are one mathematical parameter. Both endpoints
        # receive their summed derivative and identical optimizer state.
        dist.all_reduce(parameter.grad, group=groups["embedding"])


def _cpu(value):
    if isinstance(value, torch.Tensor):
        return value.detach().cpu().clone()
    if isinstance(value, dict):
        return {key: _cpu(item) for key, item in value.items()}
    if isinstance(value, list):
        return [_cpu(item) for item in value]
    if isinstance(value, tuple):
        return tuple(_cpu(item) for item in value)
    return value


def local_state(segment, optimizer, policy):
    names = segment.named_logical_parameters()
    state = optimizer.state_dict()
    if len(state["param_groups"]) != 1:
        raise ValueError("pipeline prototype supports one optimizer parameter group")
    indices = state["param_groups"][0]["params"]
    return dict(
        model={
            segment.canonical(name): _cpu(tensor) for name, tensor in segment.state_dict().items()
        },
        optimizer={
            name: _cpu(state["state"].get(index, {}))
            for (name, _), index in zip(names, indices, strict=True)
        },
        optimizer_group={
            key: copy.deepcopy(v) for key, v in state["param_groups"][0].items() if key != "params"
        },
        activation_policy=policy.state_dict(),
    )


def merge_states(states):
    result = {
        "model": {},
        "optimizer": {},
        "optimizer_group": states[0]["optimizer_group"],
        "activation_policy": states[0]["activation_policy"],
    }
    for state in states:
        for kind in ["optimizer_group", "activation_policy"]:
            if state_digest(state[kind]) != state_digest(result[kind]):
                raise RuntimeError("pipeline stages disagree on optimizer clock/policy")
        for kind in ["model", "optimizer"]:
            for name, value in state[kind].items():
                if name in result[kind] and state_digest(result[kind][name]) != state_digest(value):
                    raise RuntimeError("tied or replicated state disagrees: " + name)
                result[kind][name] = value
    return result


def restore_state(segment, optimizer, policy, saved):
    segment.load_state_dict(
        {name: saved["model"][segment.canonical(name)] for name in segment.state_dict()}
    )
    state = optimizer.state_dict()
    indices = state["param_groups"][0]["params"]
    groups = dict(saved["optimizer_group"], params=indices)
    local = {
        index: saved["optimizer"][name]
        for (name, _), index in zip(segment.named_logical_parameters(), indices, strict=True)
    }
    optimizer.load_state_dict({"state": local, "param_groups": [groups]})
    policy.load_state_dict(saved["activation_policy"])


def gather_state(segment, optimizer, policy, output, epoch, version, during_stage_write=None):
    """Stage all shards, validate replicas, then form a canonical CPU snapshot.

    Only the caller subsequently publishes it through CheckpointStore.commit.
    Incomplete staging files are never used as a recovery point.
    """
    rank, world = dist.get_rank(), dist.get_world_size()
    state = local_state(segment, optimizer, policy)
    path = Path(output) / "staged" / f"epoch-{epoch}-step-{version}-rank-{rank}.pt"
    stream = io.BytesIO()
    torch.save(state, stream)
    atomic_bytes(path, stream.getvalue(), mid_write=during_stage_write)
    info = dict(stage=segment.stage, digest=state_digest(state), path=str(path))
    infos = [None] * world
    dist.all_gather_object(infos, info)
    if rank != 0:
        return None
    stages = {}
    for info in infos:
        stage = info["stage"]
        if stage in stages and stages[stage]["digest"] != info["digest"]:
            raise RuntimeError("data replicas disagree before pipeline commit")
        stages[stage] = info
    if sorted(stages) != list(range(segment.pp)):
        raise RuntimeError("incomplete pipeline state")
    states = []
    for info in stages.values():
        value = torch.load(info["path"], map_location="cpu", weights_only=False)
        if state_digest(value) != info["digest"]:
            raise RuntimeError("staged shard checksum mismatch")
        states.append(value)
    return merge_states(states)
