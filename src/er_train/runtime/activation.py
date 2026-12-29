"""Exact-forward, selectable approximate backward for supported Transformers Llama blocks."""

from contextlib import contextmanager
from contextvars import ContextVar

import torch
from torch import nn

from .optimizer import seed_for

_mode = ContextVar("ert_activation_mode", default=None)


@contextmanager
def activation_mode(enabled):
    """Capture a microbatch's policy independently of later module switches."""
    token = _mode.set(bool(enabled))
    try:
        yield
    finally:
        _mode.reset(token)


def _enabled(module):
    mode = _mode.get()
    return module.enabled if mode is None else mode


class _SavedProjection(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, weight, bias, basis):
        dt = (
            torch.get_autocast_dtype(x.device.type)
            if torch.is_autocast_enabled(x.device.type)
            else x.dtype
        )
        with torch.autocast(x.device.type, enabled=False):
            small = x.to(dt) @ basis.to(dt)
            output = torch.nn.functional.linear(
                x.to(dt), weight.to(dt), None if bias is None else bias.to(dt)
            )
        ctx.save_for_backward(small, basis, weight)
        ctx.input_dtype, ctx.compute_dtype = x.dtype, dt
        ctx.has_bias = bias is not None
        ctx.bias_dtype = bias.dtype if bias is not None else None
        return output

    @staticmethod
    def backward(ctx, delta):
        small, basis, weight = ctx.saved_tensors
        with torch.autocast(delta.device.type, enabled=False):
            d = delta.to(ctx.compute_dtype).reshape(-1, delta.shape[-1])
            s = small.reshape(-1, small.shape[-1])
            dw = (d.T @ s) @ basis.to(ctx.compute_dtype).T
            dx = delta.to(ctx.compute_dtype) @ weight.to(ctx.compute_dtype)
            db = d.sum(0).to(ctx.bias_dtype) if ctx.has_bias else None
        return dx.to(ctx.input_dtype), dw.to(weight.dtype), db, None


class ProjectedSavedLinear(nn.Linear):
    def __init__(self, old, rank):
        super().__init__(old.in_features, old.out_features, old.bias is not None)
        self.weight, self.bias = old.weight, old.bias
        self.register_buffer(
            "basis", torch.zeros(old.in_features, min(rank, old.in_features, old.out_features))
        )
        self.enabled = False

    def forward(self, x):
        if _enabled(self):
            return _SavedProjection.apply(x, self.weight, self.bias, self.basis)
        return torch.nn.functional.linear(x, self.weight, self.bias)


class NoBackwardAttention(nn.Module):
    def __init__(self, inner):
        super().__init__()
        self.inner = inner
        self.enabled = False

    def forward(self, *args, **kwargs):
        if _enabled(self):
            with torch.no_grad():
                return self.inner(*args, **kwargs)
        return self.inner(*args, **kwargs)


class RecomputedFFN(nn.Module):
    def __init__(self, inner):
        super().__init__()
        self.inner = inner
        self.enabled = False

    def forward(self, hidden):
        enabled = _enabled(self)
        if enabled and self.training and torch.is_grad_enabled():
            from torch.utils.checkpoint import checkpoint

            def recompute(value):
                with activation_mode(enabled):
                    return self.inner(value)

            return checkpoint(recompute, hidden, use_reentrant=False, preserve_rng_state=True)
        return self.inner(hidden)


class ActivationPolicy:
    """Select attention and feed-forward backward policies per data replica."""

    def __init__(
        self,
        model,
        rank=4,
        seed=19,
        refresh=10,
        basis_mode="weight_svd",
        process_group=None,
        source=0,
        local_only=False,
    ):
        layers = getattr(getattr(model, "model", None), "layers", None)
        if layers is None:
            raise ValueError("approximate takeover currently requires a Transformers Llama decoder")
        self.seed, self.refresh = seed, refresh
        self.process_group, self.source = process_group, source
        self.local_only = local_only
        if basis_mode not in ["weight_svd", "random"]:
            raise ValueError("unsupported activation basis policy")
        self.basis_mode = basis_mode
        self.prepared = None
        self.linears, self.attention, self.ffn = [], [], []
        items = layers.items() if isinstance(layers, nn.ModuleDict) else enumerate(layers)
        for i, layer in items:
            layer.self_attn = NoBackwardAttention(layer.self_attn)
            self.attention.append(layer.self_attn)
            for name in ["up_proj", "gate_proj", "down_proj"]:
                new = ProjectedSavedLinear(getattr(layer.mlp, name), rank)
                setattr(layer.mlp, name, new)
                self.linears.append((f"layer.{i}.{name}", new))
            layer.mlp = RecomputedFFN(layer.mlp)
            self.ffn.append(layer.mlp)

    @torch.no_grad()
    def prepare(self, logical_step):
        if self.prepared is not None and logical_step - self.prepared < self.refresh:
            return
        import torch.distributed as dist

        for name, linear in self.linears:
            dt = torch.float64 if linear.weight.dtype == torch.float64 else torch.float32
            distributed = dist.is_initialized() and not self.local_only
            leader = not distributed or dist.get_rank() == self.source
            if leader:
                if self.basis_mode == "weight_svd":
                    # MeCeFO Eq. (2): leading RIGHT singular vectors of W,
                    # computed before the current samples, not SVD of a batch.
                    _, _, vh = torch.linalg.svd(linear.weight.to(dt), full_matrices=False)
                    basis = vh[: linear.basis.shape[1]].T.contiguous()
                    pivots = basis.abs().argmax(dim=0)
                    signs = basis[pivots, torch.arange(basis.shape[1], device=basis.device)].sign()
                else:
                    rng = torch.Generator(device=linear.weight.device).manual_seed(
                        seed_for(self.seed, name, logical_step)
                    )
                    basis, triangle = torch.linalg.qr(
                        torch.randn(
                            linear.basis.shape, generator=rng, device=linear.weight.device, dtype=dt
                        ),
                        mode="reduced",
                    )
                    signs = triangle.diagonal().sign()
                signs[signs == 0] = 1
                linear.basis.copy_((basis * signs).to(linear.basis.dtype))
            if distributed:
                dist.broadcast(linear.basis, src=self.source, group=self.process_group)
        self.prepared = logical_step

    def state_dict(self):
        return {"last_refresh_step": self.prepared, "basis_mode": self.basis_mode}

    def load_state_dict(self, state):
        if state["basis_mode"] != self.basis_mode:
            raise RuntimeError("activation basis mode changed across recovery")
        self.prepared = state["last_refresh_step"]

    def set(self, enabled):
        for module in [*self.attention, *self.ffn, *(x[1] for x in self.linears)]:
            module.enabled = enabled


def normalize_attention_contributions(model, logical_roles, active_roles):
    """MeCeFO Eq. (1): attention matrices average over active contributions.

    Call AFTER all physical ranks have SUM-reduced gradients already divided by
    logical_roles. FFN, norm gains and other blocks keep the ordinary average.
    """
    if not 0 < active_roles <= logical_roles:
        raise ValueError("no exact attention contribution remains")
    for name, parameter in model.named_parameters():
        if ".self_attn.inner." in name and parameter.ndim == 2 and parameter.grad is not None:
            parameter.grad.mul_(logical_roles / active_roles)
