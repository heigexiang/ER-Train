"""GoLore with projected SGD momentum.

The history coefficient beta corresponds to 1 - beta_1 in Eq. (2) of GoLore.
"""

import torch
from torch.optim import Optimizer


class GoLoreSGD(Optimizer):
    def __init__(self, params, lr=0.01, rank=4, refresh=10, beta=0.9):
        if lr <= 0 or rank < 1 or refresh < 1 or not 0 <= beta < 1:
            raise ValueError("invalid optimizer setting")
        super().__init__(params, dict(lr=lr, rank=rank, refresh=refresh, beta=beta))

    @torch.no_grad()
    def step(self, closure=None):
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()
        for group in self.param_groups:
            for p in group["params"]:
                if p.grad is None:
                    continue
                g = p.grad
                if g.is_sparse or not torch.isfinite(g).all():
                    raise ValueError("dense finite gradient required")
                if p.ndim not in [1, 2]:
                    raise ValueError("use matrix/vector parameters")
                s = self.state[p]
                step = s.get("step", 0)
                beta = group["beta"]
                if p.ndim == 1:
                    m = s.setdefault("momentum", torch.zeros_like(g))
                    m.mul_(beta).add_(g, alpha=1 - beta)
                    direction = m
                else:
                    m, n = p.shape
                    left = m <= n
                    dim = min(m, n)
                    r = min(group["rank"], dim)
                    if step % group["refresh"] == 0 or "basis" not in s:
                        # QR with positive diagonal produces a uniform Stiefel frame.
                        z = torch.randn(
                            dim,
                            r,
                            device=p.device,
                            dtype=torch.float64 if p.dtype == torch.float64 else torch.float32,
                        )
                        basis, R = torch.linalg.qr(z, mode="reduced")
                        sign = torch.sign(torch.diagonal(R))
                        sign[sign == 0] = 1
                        basis = (basis * sign).to(p.dtype)
                        if "basis" in s:
                            old = s["basis"]
                            buf = s["momentum"]
                            s["momentum"] = basis.T @ old @ buf if left else buf @ old.T @ basis
                        s["basis"] = basis
                    basis = s["basis"]
                    small = basis.T @ g if left else g @ basis
                    buf = s.setdefault("momentum", torch.zeros_like(small))
                    buf.mul_(beta).add_(small, alpha=1 - beta)
                    direction = basis @ buf if left else buf @ basis.T
                p.add_(direction, alpha=-group["lr"])
                s["step"] = step + 1
        return loss


def state_bytes(optimizer):
    return sum(
        x.numel() * x.element_size()
        for s in optimizer.state.values()
        for x in s.values()
        if isinstance(x, torch.Tensor)
    )
