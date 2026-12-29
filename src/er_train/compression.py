"""Saved-activation codecs and exact-forward / approximate-weight-backward linear layer."""

from dataclasses import dataclass

import torch
from torch import nn


@dataclass
class Int8Tensor:
    values: torch.Tensor
    scale: torch.Tensor
    shape: tuple
    dtype: torch.dtype

    @property
    def nbytes(self):
        return self.values.numel() + self.scale.numel() * self.scale.element_size()


def pack_int8(x):
    if not x.is_floating_point() or not torch.isfinite(x).all():
        raise ValueError("finite floating tensor required")
    if x.ndim == 0:
        x = x.reshape(1)
    shape = tuple(x.shape)
    v = x.detach().reshape(-1, x.shape[-1]).float()
    if v.numel() == 0:
        return Int8Tensor(
            v.to(torch.int8), torch.empty((v.shape[0], 1), device=v.device), shape, x.dtype
        )
    scale = v.abs().amax(dim=1, keepdim=True) / 127
    scale = torch.where(scale > 0, scale, torch.ones_like(scale))
    q = torch.round(v / scale).clamp(-127, 127).to(torch.int8)
    return Int8Tensor(q, scale, shape, x.dtype)


def unpack_int8(p):
    return (p.values.float() * p.scale).reshape(p.shape).to(p.dtype)


class _Int8Linear(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, w, b):
        packed = pack_int8(x)
        ctx.save_for_backward(packed.values, packed.scale, w)
        ctx.shape = packed.shape
        ctx.dtype = packed.dtype
        ctx.has_bias = b is not None
        return torch.nn.functional.linear(x, w, b)

    @staticmethod
    def backward(ctx, dy):
        values, scale, w = ctx.saved_tensors
        x = unpack_int8(Int8Tensor(values, scale, ctx.shape, ctx.dtype))
        d = dy.reshape(-1, dy.shape[-1])
        x = x.reshape(-1, x.shape[-1])
        return dy @ w, d.T @ x, d.sum(0) if ctx.has_bias else None


class Int8SavedLinear(nn.Linear):
    """Exact forward; row-int8 saved input only changes the weight derivative."""

    approximate = True

    def forward(self, x):
        return (
            _Int8Linear.apply(x, self.weight, self.bias) if self.approximate else super().forward(x)
        )


def topk(x, k):
    if not 1 <= k <= x.numel():
        raise ValueError("invalid k")
    flat = x.reshape(-1)
    idx = torch.topk(flat.abs(), k).indices
    out = torch.zeros_like(flat)
    out[idx] = flat[idx]
    return out.reshape_as(x)


class ErrorFeedback:
    def __init__(self, k):
        self.k = k
        self.residual = None

    def __call__(self, x):
        u = x if self.residual is None else x + self.residual
        y = topk(u, self.k)
        self.residual = (u - y).detach()
        return y

    def state_dict(self):
        return {"k": self.k, "residual": self.residual}

    def load_state_dict(self, state):
        self.k = state["k"]
        self.residual = state["residual"]


class _SketchLinear(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, w, b, basis):
        small = x @ basis
        ctx.save_for_backward(small, basis, w)
        ctx.has_bias = b is not None
        return torch.nn.functional.linear(x, w, b)

    @staticmethod
    def backward(ctx, dy):
        small, basis, w = ctx.saved_tensors
        d = dy.reshape(-1, dy.shape[-1])
        s = small.reshape(-1, small.shape[-1])
        dw = (d.T @ s) @ basis.T
        dx = dy @ w
        db = d.sum(0) if ctx.has_bias else None
        return dx, dw, db, None


class SketchLinear(nn.Linear):
    """Save the projected activation X P, the projection basis P and the weight W."""

    def __init__(self, in_features, out_features, bias=True, rank=4):
        super().__init__(in_features, out_features, bias)
        if not 1 <= rank <= in_features:
            raise ValueError("invalid sketch rank")
        self.rank = rank
        self.approximate = False
        self.register_buffer("basis", torch.eye(in_features)[:, :rank].clone())
        self.refresh_basis()

    @torch.no_grad()
    def refresh_basis(self):
        q, r = torch.linalg.qr(torch.randn_like(self.basis), mode="reduced")
        sign = torch.sign(r.diagonal())
        sign[sign == 0] = 1
        self.basis.copy_(q * sign)

    def forward(self, x):
        if not self.approximate:
            return super().forward(x)
        return _SketchLinear.apply(x, self.weight, self.bias, self.basis)
