"""Randomized first-order backward passes with an unchanged forward pass.

Sample independent features or residual gates on every call. Branch outputs
must be independent of grad mode and of the randomness used for the backward pass.
"""

import torch
from torch import nn


class _UnbiasedLinear(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, w, b, index):
        d = x.shape[-1]
        k = index.numel()
        if (
            not 1 <= k <= d
            or torch.unique(index).numel() != k
            or index.min() < 0
            or index.max() >= d
        ):
            raise ValueError("valid distinct feature indices required")
        selected = x.index_select(-1, index) * (d / k)
        ctx.save_for_backward(selected, index, w)
        ctx.has_bias = b is not None
        ctx.d = d
        return torch.nn.functional.linear(x, w, b)

    @staticmethod
    def backward(ctx, dy):
        selected, index, w = ctx.saved_tensors
        D = dy.reshape(-1, dy.shape[-1])
        X = selected.reshape(-1, selected.shape[-1])
        dw = torch.zeros_like(w)
        dw.index_copy_(1, index, D.T @ X)
        return dy @ w, dw, D.sum(0) if ctx.has_bias else None, None


class UnbiasedSavedLinear(nn.Linear):
    def __init__(self, in_features, out_features, bias=True, keep=4):
        super().__init__(in_features, out_features, bias)
        if not 1 <= keep <= in_features:
            raise ValueError("keep must be in [1,input width]")
        self.keep = keep
        self.approximate = True

    def forward(self, x):
        if not self.approximate or not torch.is_grad_enabled():
            return super().forward(x)
        index = torch.randperm(self.in_features, device=x.device)[: self.keep]
        return _UnbiasedLinear.apply(x, self.weight, self.bias, index)


class _BackwardScale(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, scale):
        ctx.scale = scale
        return x

    @staticmethod
    def backward(ctx, dy):
        return dy * ctx.scale, None


def residual_with_gate(x, branch, retention, gate):
    """Deterministic gate helper for exact enumeration. Runtime unbiasedness requires Bernoulli(retention)."""
    if not 0 < retention <= 1 or gate not in [0, 1]:
        raise ValueError("positive retention and binary gate required")
    if gate:
        return x + _BackwardScale.apply(branch(x), 1 / retention)
    with torch.no_grad():
        y = branch(x)
    return x + y


class RandomBackwardResidual(nn.Module):
    def __init__(self, branch, retention=0.5):
        super().__init__()
        if not 0 < retention <= 1:
            raise ValueError("positive retention required")
        self.branch = branch
        self.retention = retention
        self.approximate = True
        self.last_gate = None

    def forward(self, x):
        if not self.approximate or not self.training or not torch.is_grad_enabled():
            return x + self.branch(x)
        gate = int(torch.rand((), device=x.device) < self.retention)
        self.last_gate = gate
        return residual_with_gate(x, self.branch, self.retention, gate)
