"""Bamboo-style neighbor weights and redundant forward passes for DeepSpeed."""

import math
from collections import deque
from dataclasses import dataclass

import torch
import torch.distributed as dist

from .io import get, put


@dataclass
class ShadowWeights:
    stage: int
    layout: list
    weights: torch.Tensor
    step: int | None = None


class EagerShadow:
    """Hold the next stage's weights and run its forward before receiving gradients."""

    def __init__(self, live):
        from transformers.initialization import no_init_weights

        engine = live.engine
        self.pipeline = engine.engine
        self.stage = engine.stages[0]
        plan = engine.plan
        self.previous = (self.stage - 1) % plan.pp
        self.next = (self.stage + 1) % plan.pp
        self.source = live.tensors[self.stage][0][0]
        self.device = self.source.device
        self.calls = 0
        self.sent_bytes = 0
        self.queue = deque()
        self.activations = []
        self.batches = []
        self.loss_fn = engine.model.loss_fn

        # Only the adjacent partition is materialized. Rebuilding it must
        # leave the primary model's random stream untouched.
        specs = engine.model._layer_specs
        start = 0 if self.next == 0 else 1 + plan.boundaries[self.next]
        stop = len(specs) if self.next == plan.pp - 1 else 1 + plan.boundaries[self.next + 1]
        devices = [self.device.index or 0] if self.device.type == "cuda" else []
        with torch.random.fork_rng(devices=devices), no_init_weights():
            self.layers = torch.nn.ModuleList([s.build() for s in specs[start:stop]]).to(
                self.device
            )
        named = {
            engine.canonical(f"{index}.{name}"): p
            for index, layer in enumerate(self.layers, start)
            for name, p in layer.named_parameters()
        }
        layout = sorted((key, tuple(p.shape)) for key, p in named.items())
        put(live.store, f"shadow-layout/{engine.slot}", live.layout[self.stage])
        peer = engine.role * plan.pp + self.next
        expected = get(live.store, f"shadow-layout/{peer}")
        if layout != [(k, tuple(shape)) for k, shape in expected]:
            raise ValueError("Neighbor parameter layout differs from the local shadow")
        size = sum(math.prod(shape) for _, shape in layout)
        weights = torch.empty(size, dtype=torch.float32, device=self.device)
        self.snapshot = ShadowWeights(self.next, layout, weights)
        offset = 0
        for name, shape in layout:
            param = named[name]
            param.data = weights[offset : offset + param.numel()].view(shape)
            offset += param.numel()
        self.sync(live.next_step)
        self._install()

    def _install(self):
        from deepspeed.runtime.pipe import schedule

        # DeepSpeed looks up the instruction table on the engine instance.
        # Leave all other engines and DeepSpeed's class-level table unchanged.
        self.original = self.pipeline._INSTRUCTION_MAP
        forward = self.original[schedule.ForwardPass]
        receive = self.original[schedule.RecvGrad]

        def primary(ds, buffer_id):
            forward(ds, buffer_id)
            if self.next != 0:
                output = ds.pipe_buffers["outputs"][buffer_id]
                self.queue.append((self.index, output.detach()))
            self.index += 1

        def before_receive(ds, buffer_id):
            if self.queue:
                self._forward()
            return receive(ds, buffer_id)

        self.pipeline._INSTRUCTION_MAP = {
            **self.original,
            schedule.ForwardPass: primary,
            schedule.RecvGrad: before_receive,
        }

    def begin(self, batches):
        # A rejected mixed-precision update may retry the same microbatches.
        self.queue.clear()
        self.activations.clear()
        self.batches = batches
        self.index = 0

    @torch.enable_grad()
    def _forward(self):
        index, value = self.queue.popleft()
        for layer in self.layers:
            value = layer(value)
        if self.next == self.pipeline.num_stages - 1:
            value = self.loss_fn(value, self.batches[index]["labels"])
        self.activations.append(value)
        self.calls += 1

    def before_commit(self):
        while self.queue:
            self._forward()
        self.activations.clear()
        self.batches = []

    @torch.no_grad()
    def sync(self, step):
        # The ring wraps for weight copies only. The output stage has no
        # downstream activation consumer and executes no redundant forward.
        self.snapshot.step = None
        ops = [
            dist.P2POp(dist.irecv, self.snapshot.weights, self.next),
            dist.P2POp(dist.isend, self.source, self.previous),
        ]
        for request in dist.batch_isend_irecv(ops):
            request.wait()
        if self.device.type == "cuda":
            torch.cuda.current_stream().synchronize()
        self.snapshot.step = step
        self.sent_bytes += self.source.numel() * self.source.element_size()

    def detach(self):
        self.pipeline._INSTRUCTION_MAP = self.original
        self.queue.clear()
        self.activations.clear()
        self.batches = []
        return self.snapshot
