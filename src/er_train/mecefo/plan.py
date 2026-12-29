"""Resolve physical placements and logical stage ownership without importing a trainer."""

import json
import math
from dataclasses import asdict, dataclass
from itertools import accumulate
from pathlib import Path

from .template import allocate_microbatches, stage_costs, template_owners

DEEPSPEED_STRATEGIES = ("template_replan", "bamboo_eager")
STRATEGIES = ("mecefo", "exact", *DEEPSPEED_STRATEGIES)


def default_storage(strategy):
    return "shared" if strategy == "exact" else "live_replica"


def positive(value, key):
    if type(value) is not int or value < 1:
        raise ValueError(f"{key} must be a positive integer")
    return value


def check_keys(obj, allowed, section):
    if not isinstance(obj, dict) or set(obj) - set(allowed):
        raise ValueError(f"Unexpected fields or invalid object in {section}: {obj}")


@dataclass(frozen=True)
class Model:
    layers: int
    hidden: int
    heads: int
    ffn: int
    vocab: int
    length: int
    micro_batch: int = 1
    microbatches: int = 4
    projection_rank: int = 4
    refresh: int = 100
    lr: float = 0.0006
    seed: int = 19
    precision: str = "fp32"
    recompute_takeover_ffn: bool = True


@dataclass(frozen=True)
class Plan:
    widths: tuple
    pp: int
    model: Model
    backend: str
    device: str
    takeover: str
    comm_timeout_seconds: int | None = None
    handoff_transport: str = "native"
    rejoin_after_steps: int = 0
    skip_attention_optimizer: bool = False

    @property
    def total(self):
        return sum(self.widths)

    @property
    def dp(self):
        return self.total // self.pp

    @property
    def tokens(self):
        return self.dp * self.model.microbatches * self.model.micro_batch * self.model.length

    def local_slots(self, host):
        start = sum(self.widths[:host])
        return range(start, start + self.widths[host])

    def host(self, slot):
        return next(i for i, end in enumerate(accumulate(self.widths)) if slot < end)

    @property
    def boundaries(self):
        q, r = divmod(self.model.layers, self.pp)
        return tuple(j * q + min(j, r) for j in range(self.pp + 1))

    def layer_stage(self, layer):
        return next(j for j, end in enumerate(self.boundaries[1:]) if layer < end)

    def losses(self, lost):
        slots = () if lost is None else (lost if isinstance(lost, tuple) else (lost,))
        if any(type(slot) is not int or not 0 <= slot < self.total for slot in slots):
            raise ValueError("lost slot outside configured resources")
        if len(slots) > 1 and self.takeover in DEEPSPEED_STRATEGIES:
            raise ValueError(f"{self.takeover} supports one worker loss")
        if len({slot // self.pp for slot in slots}) != len(slots):
            raise ValueError("Repeated live recovery requires distinct DP pipelines")
        return slots

    def owners(self, replica, lost=None):
        row = list(range(replica * self.pp, (replica + 1) * self.pp))
        for slot in self.losses(lost):
            if slot in row:
                if self.takeover == "template_replan":
                    return template_owners(row, slot, stage_costs(self))
                j = row.index(slot)
                row[j] = row[j - 1 if j else 1]
        return row

    def microbatch_counts(self, lost=None):
        slots = self.losses(lost)
        if self.takeover == "template_replan" and slots:
            return allocate_microbatches(self, slots[0])
        return [self.model.microbatches] * self.dp

    def sample_range(self, step, replica, lost=None):
        counts = self.microbatch_counts(lost)
        first = ((step - 1) * sum(counts) + sum(counts[:replica])) * self.model.micro_batch
        return first, counts[replica]

    def approximate_roles(self, stage, lost):
        if self.takeover != "mecefo":
            return []
        overloaded = []
        for slot in self.losses(lost):
            role = slot // self.pp
            row = self.owners(role, lost)
            if row.count(row[stage]) > 1:
                overloaded.append(role)
        # Keep an exact attention contributor even when every replica owns a
        # merged stage at this depth. All ranks must choose the same roles.
        return sorted(overloaded)[: self.dp - 1]

    def partitions(self, owners):
        b = self.boundaries
        return [
            sum(b[j + 1] - b[j] for j, s in enumerate(owners) if s == slot)
            for slot in dict.fromkeys(owners)
        ]

    def describe(self, lost=None):
        rows = [self.owners(r, lost) for r in range(self.dp)]
        return dict(
            pp=self.pp,
            dp=self.dp,
            lost=lost,
            backend=self.backend,
            device=self.device,
            takeover=self.takeover,
            rejoin_after_steps=self.rejoin_after_steps,
            skip_attention_optimizer=self.skip_attention_optimizer,
            decoder_layers_per_physical_rank=[self.partitions(row) for row in rows],
            approximate_stages=[
                [j for j, s in enumerate(row) if replica in self.approximate_roles(j, lost)]
                for replica, row in enumerate(rows)
            ],
            tokens_per_update=self.tokens,
            replica_microbatches=self.microbatch_counts(lost),
            model=asdict(self.model),
            hosts=[list(self.local_slots(i)) for i in range(len(self.widths))],
            layers_per_stage=[list(pair) for pair in zip(self.boundaries, self.boundaries[1:])],
            stage_owners=rows,
            pipeline_members=[list(dict.fromkeys(row)) for row in rows],
            dp_members_per_stage=list(map(list, zip(*rows))),
        )


def resolve(spec):
    check_keys(
        spec,
        (
            "backend",
            "device",
            "gpus_per_node",
            "parallel",
            "model",
            "takeover",
            "fault_tolerant_strategy",
            "checkpoint_storage",
            "export_final_weights",
            "comm_timeout_seconds",
            "max_live_failures",
            "handoff_transport",
            "rejoin_after_steps",
            "skip_attention_optimizer",
        ),
        "config",
    )
    widths = spec["gpus_per_node"]
    if not isinstance(widths, list) or not widths:
        raise ValueError("gpus_per_node requires a nonempty list")
    widths = tuple(positive(n, "gpus_per_node") for n in widths)
    total = sum(widths)
    model = Model(**spec["model"])
    for k, v in asdict(model).items():
        if k == "precision":
            if v not in ("fp32", "fp16_flash"):
                raise ValueError("precision must be fp32 or fp16_flash")
        elif k == "recompute_takeover_ffn":
            if type(v) is not bool:
                raise ValueError("recompute_takeover_ffn must be boolean")
        elif k == "lr":
            if type(v) not in (float, int) or not math.isfinite(v) or v <= 0:
                raise ValueError("invalid learning rate")
        elif k == "seed":
            if type(v) is not int or not 0 <= v < 2**63:
                raise ValueError("invalid seed")
        else:
            positive(v, k)
    if (
        model.hidden % model.heads
        or (model.hidden // model.heads) % 2
        or model.length < 2
        or model.vocab < 2
    ):
        raise ValueError("RoPE requires even head size; length and vocabulary must be at least two")
    backend = spec["backend"]
    device = spec.get("device", "cuda")
    if model.precision == "fp16_flash" and (
        device != "cuda" or model.hidden // model.heads > 256 or (model.hidden // model.heads) % 8
    ):
        raise ValueError(
            "FP16 FlashAttention requires CUDA and a supported dense attention head size"
        )
    mode = spec.get("fault_tolerant_strategy", spec.get("takeover", "mecefo"))
    if "takeover" in spec and spec["takeover"] != mode:
        raise ValueError("Conflicting takeover and fault_tolerant_strategy")
    if mode == "none":
        raise ValueError(
            "The disabled strategy calls native_train through the application entry; there is no takeover layout"
        )
    if (
        backend not in ("megatron", "deepspeed")
        or device not in ("cpu", "cuda")
        or (backend == "megatron" and device == "cpu")
    ):
        raise ValueError("unsupported backend/device")
    if mode not in STRATEGIES:
        raise ValueError("unknown takeover policy")
    if mode in DEEPSPEED_STRATEGIES and backend != "deepspeed":
        raise ValueError(f"{mode} requires the DeepSpeed backend")
    parallel = spec.get("parallel", {})
    check_keys(parallel, ("pp", "dp"), "parallel")
    for key, v in parallel.items():
        if v != "auto":
            positive(v, key)
    candidates = [
        p
        for p in range(2, min(total, model.layers) + 1)
        if total % p == 0
        and (mode == "exact" or total // p >= 2)
        and (mode != "template_replan" or p <= model.microbatches)
        and parallel.get("pp", "auto") in ("auto", p)
        and parallel.get("dp", "auto") in ("auto", total // p)
    ]
    if not candidates:
        if mode == "template_replan":
            raise ValueError(
                "template_replan needs DP >= 2 and 2 <= PP <= min(layers, microbatches), with DP*PP = slots"
            )
        raise ValueError(
            "No feasible dense placement: PP >= 2, DP*PP = slots, layers >= PP; live recovery needs DP >= 2"
        )
    cuts = tuple(accumulate(widths))[:-1]
    # Prefer within-node pipelines, then balanced PP and DP, then shallower pipelines.
    pp = min(
        candidates,
        key=lambda p: (sum(c % p != 0 for c in cuts), abs(p - total // p), p),
    )
    storage = spec.get("checkpoint_storage", default_storage(mode))
    if storage not in ("live_replica", "shared", "node_local"):
        raise ValueError("checkpoint_storage must be live_replica, shared or node_local")
    if storage == "live_replica" and total // pp < 2:
        raise ValueError("Live stage recovery needs a second DP replica")
    limit = positive(spec.get("max_live_failures", 1), "max_live_failures")
    if mode in DEEPSPEED_STRATEGIES and (storage != "live_replica" or limit != 1):
        raise ValueError(f"{mode} requires live_replica with max_live_failures=1")
    if limit > 1 and (storage != "live_replica" or limit > total // pp):
        raise ValueError("Repeated live recovery requires a distinct DP pipeline per failed slot")
    if storage == "node_local" and min(widths) < 2:
        raise ValueError(
            "Node-local checkpoints require a surviving worker on every host after one slot is lost"
        )
    timeout = spec.get("comm_timeout_seconds")
    if timeout is not None:
        positive(timeout, "comm_timeout_seconds")
    handoff = spec.get("handoff_transport", "native")
    if handoff not in ("native", "gloo"):
        raise ValueError("handoff_transport must be native or gloo")
    rejoin = spec.get("rejoin_after_steps", 0)
    compact = spec.get("skip_attention_optimizer", False)
    if type(rejoin) is not int or rejoin < 0:
        raise ValueError("rejoin_after_steps must be a nonnegative integer")
    if type(compact) is not bool:
        raise ValueError("skip_attention_optimizer must be boolean")
    if compact and mode != "mecefo":
        raise ValueError("skip_attention_optimizer requires MeCeFO")
    if rejoin and mode not in ("mecefo", "exact"):
        raise ValueError("rejoin_after_steps requires MeCeFO or exact takeover")
    if (rejoin or compact) and (storage != "live_replica" or limit != 1):
        raise ValueError(
            "Rejoin and attention state sharing require live_replica and max_live_failures=1"
        )
    return Plan(widths, pp, model, backend, device, mode, timeout, handoff, rejoin, compact)


def load(path):
    spec = json.loads(Path(path).read_text())
    return spec, resolve(spec)
