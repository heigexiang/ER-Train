"""Share attention optimizer state with exact replicas during MeCeFO takeover."""

from dataclasses import dataclass
from itertools import accumulate
from math import prod

import torch
import torch.distributed as dist


@dataclass(frozen=True)
class AttentionLayout:
    """Offsets in the canonical stage order, identical on every DP replica."""

    indices: tuple
    sizes: tuple
    source: int
    compact: bool

    @property
    def width(self):
        return sum(self.sizes)

    @property
    def shared(self):
        return sum(self.sizes[i] for i in self.indices)

    @property
    def elements(self):
        return 3 * self.width - 2 * self.shared

    @property
    def kept(self):
        return tuple(i for i in range(len(self.sizes)) if i not in self.indices)

    def allocate(self, data, clocks):
        return data.new_empty(self.elements), clocks.new_empty(len(self.kept))

    def pack(self, data, clocks):
        """Copy weights and only the Adam entries owned on this worker."""
        if tuple(data.shape) != (3, self.width):
            raise ValueError("Expected full Adam state for compaction")
        packed, counters = self.allocate(data, clocks)
        packed[: self.width].copy_(data[0])
        target = packed[self.width :].view(2, -1)
        offsets = list(accumulate(self.sizes, initial=0))
        cursor = 0
        for k, i in enumerate(self.kept):
            n = self.sizes[i]
            target[:, cursor : cursor + n].copy_(data[1:, offsets[i] : offsets[i + 1]])
            counters[k].copy_(clocks[i])
            cursor += n
        return packed, counters

    def bind(self, named, layout, optimizer, data, clocks):
        weights = data[: self.width].split(self.sizes)
        moments = data[self.width :].view(2, -1)
        cursor = counter = 0
        for i, (name, shape) in enumerate(layout):
            p = named[name]
            p.data = weights[i].view(shape)
            if i in self.indices:
                p.grad = None
                optimizer.state.pop(p, None)
                continue
            size = self.sizes[i]
            m, v = moments[:, cursor : cursor + size]
            optimizer.state[p] = dict(
                step=clocks[counter], exp_avg=m.view(shape), exp_avg_sq=v.view(shape)
            )
            cursor += size
            counter += 1


def describe(engine, stage, layout):
    if not engine.plan.skip_attention_optimizer:
        return None
    affected = engine.plan.approximate_roles(stage, engine.lost)
    if not affected:
        return None
    attention = {
        p for _, _, module, *_ in engine.policies[stage].bindings for p in module.parameters()
    }
    named = engine.params[stage]
    indices = tuple(i for i, (name, _) in enumerate(layout) if named[name] in attention)
    if not indices or len(indices) != len(attention):
        raise ValueError("Could not identify all attention parameters on this stage")
    source = next(role for role in range(engine.plan.dp) if role not in affected)
    return AttentionLayout(
        indices, tuple(prod(shape) for _, shape in layout), source, engine.role in affected
    )


@torch.no_grad()
def sync_weights(engine, plans):
    """Reuse the completed reduction buffer as scratch for one broadcast per stage."""
    for stage, plan in plans.items():
        named = engine.params[stage]
        ordered = sorted(named)
        params = [named[ordered[i]] for i in plan.indices]
        buf = engine.flat_gradients[stage][: plan.shared]
        pieces = buf.split([p.numel() for p in params])
        if engine.role == plan.source:
            for p, part in zip(params, pieces, strict=True):
                part.copy_(p.view(-1))
        options = dist.BroadcastOptions()
        options.rootRank = plan.source
        engine.groups[stage].broadcast([buf], options).wait()
        if plan.compact:
            for p, part in zip(params, pieces, strict=True):
                p.copy_(part.view_as(p))
