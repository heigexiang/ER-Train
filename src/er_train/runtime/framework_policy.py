"""MeCeFO bindings that preserve native framework modules and checkpoint names.

The dense TP=1 adapters support FP32 and FP16 compute with FP32 master weights.
Only this policy's FFN recomputation is enabled. Native PP scheduling is retained.
"""

from types import MethodType

import torch
import torch.distributed as dist
from torch.utils.checkpoint import checkpoint

from .activation import _mode, _SavedProjection, activation_mode
from .optimizer import seed_for


@torch.no_grad()
def truncated_right_basis(weight, rank, seed, previous=None):
    """Randomized subspace iteration followed by a small SVD; preserve the training RNG."""
    columns = min(min(weight.shape), rank + 16)
    generator = torch.Generator(device=weight.device).manual_seed(seed)
    trial = torch.randn(
        weight.shape[1], columns, device=weight.device, dtype=weight.dtype, generator=generator
    )
    if previous is not None:
        trial[:, :rank].copy_(previous)
    left = torch.linalg.qr(weight @ trial, mode="reduced").Q
    for _ in range(2):
        right = torch.linalg.qr(weight.T @ left, mode="reduced").Q
        left = torch.linalg.qr(weight @ right, mode="reduced").Q
    # The final SVD is square and at most (rank + oversampling) on either side.
    right, triangular = torch.linalg.qr(weight.T @ left, mode="reduced")
    vh = torch.linalg.svd(triangular.T.contiguous(), full_matrices=False).Vh
    return (right @ vh[:rank].T).contiguous()


class _AccumulatedProjection(torch.autograd.Function):
    """Accumulate Dᵀ(XV) across microbatches before expanding it into a dense weight gradient."""

    @staticmethod
    def forward(ctx, x, weight, policy, name):
        dtype = (
            torch.get_autocast_dtype(x.device.type)
            if torch.is_autocast_enabled(x.device.type)
            else x.dtype
        )
        ctx.dtype, ctx.policy, ctx.name = dtype, policy, name
        ctx.save_for_backward(x, weight)
        if x.is_cuda and weight.dtype != dtype:
            # The FP32 master is fixed until all microbatches have contributed.
            # Both the selective replay and the input-gradient GEMM reuse its cast.
            cast = policy.compute_weights.get(name)
            if cast is None:
                cast = weight.detach().to(dtype)
                policy.compute_weights[name] = cast
            with torch.autocast("cuda", enabled=False):
                return torch.nn.functional.linear(x.to(dtype), cast)
        return torch.nn.functional.linear(x, weight)

    @staticmethod
    def backward(ctx, delta):
        x, weight = ctx.saved_tensors
        policy, dtype = ctx.policy, ctx.dtype
        with torch.autocast(x.device.type, enabled=False):
            inputs = x.reshape(-1, x.shape[-1]).to(dtype)
            grad = delta.reshape(-1, delta.shape[-1]).to(dtype)
            names = policy.parts[ctx.name]
            for name, piece in zip(names, grad.chunk(len(names), dim=-1), strict=True):
                compressed = inputs @ policy.bases[name].to(dtype)
                if compressed.is_cuda and dtype in (torch.float16, torch.bfloat16):
                    contribution = torch.mm(piece.T, compressed, out_dtype=torch.float32)
                else:
                    contribution = (piece.T @ compressed).float()
                if name in policy.projected_gradients:
                    policy.projected_gradients[name].add_(contribution)
                else:
                    policy.projected_gradients[name] = contribution
            cast = (
                policy.compute_weights.get(ctx.name)
                if x.is_cuda and weight.dtype != dtype
                else None
            )
            dx = (grad @ (cast if cast is not None else weight.to(dtype))).view_as(x).to(x.dtype)
        return dx, None, None, None


class NativePolicy:
    def __init__(
        self,
        bindings,
        rank,
        refresh,
        group=None,
        source=0,
        local_only=False,
        truncated=False,
        accumulate_low_rank=False,
        fp16_basis=False,
        preserve_rng_state=True,
        recompute_takeover_ffn=True,
    ):
        self.bindings = list(bindings)
        self.rank, self.refresh, self.group, self.source = rank, refresh, group, source
        self.truncated = truncated
        self.accumulate_low_rank = accumulate_low_rank
        self.fp16_basis = fp16_basis
        self.preserve_rng_state = preserve_rng_state
        self.recompute_takeover_ffn = recompute_takeover_ffn
        self.ffn_replay_calls = 0
        self.parts = {}
        self.projected_gradients = {}
        self.compute_weights = {}
        self.refresh_steps = []
        self.local_only = local_only
        self.prepared = None
        self.bases = {}
        self.linears = {}
        self.modes = []
        self.counters = {}
        self.attention_scale = 1.0
        self.approximate_forwards = 0
        self.handles = []
        for name, layer, attention, ffn, linears, tuple_output in self.bindings:
            self._bind_layer(name, layer)
            original = attention.forward

            def attention_forward(module, *args, _original=original, **kwargs):
                if _mode.get():
                    with torch.no_grad():
                        return _original(*args, **kwargs)
                return _original(*args, **kwargs)

            attention.forward = MethodType(attention_forward, attention)
            for p in attention.parameters():
                if p.ndim == 2:
                    self.handles.append(
                        p.register_hook(
                            lambda grad: (
                                grad if self.attention_scale == 1.0 else self.attention_scale * grad
                            )
                        )
                    )
            for key, linear in linears:
                if linear.weight.ndim != 2 or linear.bias is not None:
                    raise ValueError("The backward policy requires dense, bias-free linear layers")
                config = getattr(linear, "config", None)
                if config is not None and (
                    config.tensor_model_parallel_size != 1
                    or config.sequence_parallel
                    or config.gradient_accumulation_fusion
                ):
                    raise ValueError(
                        "native projection requires TP1, no sequence parallel or fused gradient accumulation"
                    )
                full_name = name + "." + key
                self.linears[full_name] = linear
                # Megatron packs gate and up into the two output halves of linear_fc1.
                if accumulate_low_rank and tuple_output and key == "linear_fc1":
                    self.parts[full_name] = (full_name + ".gate", full_name + ".up")
                else:
                    self.parts[full_name] = (full_name,)
                original_linear = linear.forward

                def linear_forward(
                    module,
                    x,
                    *args,
                    _original=original_linear,
                    _name=full_name,
                    _tuple=tuple_output,
                    **kwargs,
                ):
                    if not _mode.get():
                        return _original(x, *args, **kwargs)
                    if args or any(value is not None for value in kwargs.values()):
                        raise ValueError("unsupported native linear override in approximate path")
                    if self.accumulate_low_rank:
                        result = _AccumulatedProjection.apply(x, module.weight, self, _name)
                    else:
                        result = _SavedProjection.apply(x, module.weight, None, self.bases[_name])
                    return (result, None) if _tuple else result

                linear.forward = MethodType(linear_forward, linear)
            original_ffn = ffn.forward

            def ffn_forward(module, *args, _original=original_ffn, **kwargs):
                enabled = bool(_mode.get())
                if not enabled or not self.recompute_takeover_ffn or not torch.is_grad_enabled():
                    return _original(*args, **kwargs)
                first_forward = True

                def recompute(*values):
                    nonlocal first_forward
                    if not first_forward:
                        self.ffn_replay_calls += 1
                    first_forward = False
                    with activation_mode(enabled):
                        return _original(*values, **kwargs)

                return checkpoint(
                    recompute,
                    *args,
                    use_reentrant=False,
                    preserve_rng_state=self.preserve_rng_state,
                )

            ffn.forward = MethodType(ffn_forward, ffn)

    def _bind_layer(self, name, layer):
        original = layer.forward

        def forward(module, *args, **kwargs):
            index = self.counters.get(name, 0)
            if index >= len(self.modes):
                raise RuntimeError("native PP forward count exceeded prepared microbatches")
            enabled = self.modes[index]
            self.counters[name] = index + 1
            self.approximate_forwards += int(enabled)
            with activation_mode(enabled):
                return original(*args, **kwargs)

        layer.forward = MethodType(forward, layer)

    def begin(self, modes, total_roles, approximate_roles):
        active = total_roles - len(approximate_roles)
        if active < 1:
            raise ValueError("no exact attention contribution remains")
        self.projected_gradients.clear()
        self.compute_weights.clear()
        self.modes = list(modes)
        self.counters = {}
        self.approximate_forwards = 0
        self.attention_scale = total_roles / active

    def assert_consumed(self):
        if any(self.counters.get(name, 0) != len(self.modes) for name, *_ in self.bindings):
            raise RuntimeError("native PP did not execute each prepared logical microbatch")

    @torch.no_grad()
    def prepare(self, step):
        if self.prepared is not None and step - self.prepared < self.refresh:
            return
        for name, linear in self.linears.items():
            parts = self.parts[name]
            for part, weight in zip(
                parts, linear.weight.detach().chunk(len(parts), 0), strict=True
            ):
                width = min(self.rank, *weight.shape)
                distributed = dist.is_initialized() and not self.local_only
                dtype = torch.float16 if self.fp16_basis else torch.float32
                basis = torch.empty(weight.shape[1], width, device=weight.device, dtype=dtype)
                if not distributed or dist.get_rank() == self.source:
                    w = weight.float()
                    if self.truncated and width < min(w.shape):
                        value = truncated_right_basis(
                            w, width, seed_for(19, part, step), self.bases.get(part)
                        )
                    else:
                        value = torch.linalg.svd(w, full_matrices=False).Vh[:width].T.contiguous()
                    pivots = value.abs().argmax(dim=0)
                    signs = value[pivots, torch.arange(width, device=value.device)].sign()
                    basis.copy_(value * signs.masked_fill(signs == 0, 1))
                if distributed:
                    dist.broadcast(basis, src=self.source, group=self.group)
                self.bases[part] = basis
        self.prepared = step
        self.refresh_steps.append(step)

    @torch.no_grad()
    def finish_weight_gradients(self, destinations=None):
        if self.fp16_basis:
            self.compute_weights.clear()
        for name, linear in self.linears.items():
            parts = self.parts[name]
            if parts[0] not in self.projected_gradients:
                continue
            weight = linear.weight
            if weight.grad is None:
                weight.grad = (
                    destinations[weight] if destinations is not None else torch.empty_like(weight)
                )
                add = False
            else:
                add = True
            for part, dest in zip(parts, weight.grad.chunk(len(parts), dim=0), strict=True):
                projected = self.projected_gradients.pop(part)
                basis = self.bases[part]
                if self.fp16_basis:
                    low_rank = projected.to(basis.dtype)
                    if add:
                        dest.add_(torch.mm(low_rank, basis.T, out_dtype=torch.float32))
                    else:
                        torch.mm(low_rank, basis.T, out_dtype=torch.float32, out=dest)
                else:
                    dest.addmm_(projected, basis.T, beta=float(add))

    def state_dict(self):
        return dict(
            last_refresh_step=self.prepared,
            bases={name: b.detach().cpu().clone() for name, b in self.bases.items()},
        )

    def load_state_dict(self, state):
        if state["last_refresh_step"] is not None and set(state["bases"]) != {
            part for parts in self.parts.values() for part in parts
        }:
            raise RuntimeError("native checkpoint activation basis coverage mismatch")
        owners = {part: self.linears[name] for name, parts in self.parts.items() for part in parts}
        self.bases = {
            name: value.to(owners[name].weight.device) for name, value in state["bases"].items()
        }
        self.prepared = state["last_refresh_step"]
