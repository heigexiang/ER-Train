"""Logical-step projection randomness, independent of physical rank and global RNG."""

import hashlib

import torch


def seed_for(seed, *keys):
    text = repr((int(seed), keys)).encode()
    return int.from_bytes(hashlib.sha256(text).digest()[:8], "little") % (2**63 - 1)


class LogicalGoLore(torch.optim.Optimizer):
    def __init__(self, named_parameters, lr=0.01, rank=4, refresh=10, beta=0.9, seed=19):
        pairs = list(named_parameters)
        if lr <= 0 or rank < 1 or refresh < 1 or not 0 <= beta < 1:
            raise ValueError("invalid optimizer settings")
        super().__init__(
            [p for _, p in pairs],
            dict(lr=lr, beta=beta, rank=rank, refresh=refresh, seed=seed, logical_step=0),
        )
        self.names = {p: name for name, p in pairs}

    @torch.no_grad()
    def step(self, closure=None):
        if closure is not None:
            raise ValueError("closure not supported")
        for group in self.param_groups:
            for p in group["params"]:
                if p.grad is not None and (p.grad.is_sparse or not torch.isfinite(p.grad).all()):
                    raise ValueError(
                        "finite dense gradients required before updating any parameter"
                    )
        for group in self.param_groups:
            step = group["logical_step"]
            for p in group["params"]:
                if p.grad is None:
                    continue
                dtype = torch.float64 if p.dtype == torch.float64 else torch.float32
                g = p.grad.to(dtype)
                state = self.state[p]
                if p.ndim == 2:
                    m, n = p.shape
                    left = m <= n
                    r = min(group["rank"], m, n)
                    if "basis" not in state or step % group["refresh"] == 0:
                        rng = torch.Generator(device=p.device).manual_seed(
                            seed_for(group["seed"], self.names[p], step)
                        )
                        basis, triangle = torch.linalg.qr(
                            torch.randn(min(m, n), r, device=p.device, dtype=dtype, generator=rng),
                            mode="reduced",
                        )
                        signs = triangle.diagonal().sign()
                        signs[signs == 0] = 1
                        basis *= signs
                        if "basis" in state:
                            old, velocity = state["basis"], state["momentum"]
                            state["momentum"] = (
                                basis.T @ old @ velocity if left else velocity @ old.T @ basis
                            )
                        state["basis"] = basis
                    basis = state["basis"]
                    reduced = basis.T @ g if left else g @ basis
                    velocity = state.setdefault("momentum", torch.zeros_like(reduced))
                    velocity.mul_(group["beta"]).add_(reduced, alpha=1 - group["beta"])
                    direction = basis @ velocity if left else velocity @ basis.T
                else:
                    velocity = state.setdefault("momentum", torch.zeros_like(g))
                    velocity.mul_(group["beta"]).add_(g, alpha=1 - group["beta"])
                    direction = velocity
                p.add_(direction.to(p.dtype), alpha=-group["lr"])
            group["logical_step"] += 1
