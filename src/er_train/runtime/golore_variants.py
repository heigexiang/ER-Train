"""Native, selectable GoLore implementations for bias-free Llama and TP=1.

The projected optimizer follows peft_pretraining/golore_torch at 7ee5a8a.
The factorized path trains the correction inside the forward graph, then
merges and reinitializes it. Both use the HF logical (unfused) projections.
"""

import math
import re

import torch
from torch import nn
from torch.nn import functional as F

from .optimizer import seed_for


class LayerLayout:
    """Split or join Core's fused rows without changing the underlying model."""

    def __init__(self, names, groups=1, widths=()):
        self.names = names
        self.groups = groups
        self.widths = widths

    def split(self, tensor):
        if len(self.names) == 1:
            return [tensor]
        shape = tensor.shape[1:]
        grouped = tensor.reshape(self.groups, sum(self.widths), *shape)
        return [piece.reshape(-1, *shape) for piece in grouped.split(self.widths, dim=1)]

    def join(self, tensors):
        if len(tensors) == 1:
            return tensors[0]
        tail = tensors[0].shape[1:]
        groups = [
            t.reshape(self.groups, width, *tail)
            for t, width in zip(tensors, self.widths, strict=True)
        ]
        return torch.cat(groups, dim=1).reshape(-1, *tail)


def layout_for(name, config):
    if re.fullmatch(
        r"model\.layers\.\d+\.(self_attn\.[qkvo]_proj|mlp\.(up|gate|down)_proj)\.weight", name
    ):
        return LayerLayout([name])
    match = re.fullmatch(r"decoder\.layers\.(\d+)\.(.*)\.weight", name)
    if not match:
        return None
    prefix, sub = "model.layers." + match[1] + ".", match[2]
    if sub == "self_attention.linear_qkv":
        groups = config.num_key_value_heads
        head_dim = config.hidden_size // config.num_attention_heads
        q = config.num_attention_heads // groups * head_dim
        return LayerLayout(
            [prefix + "self_attn." + k + "_proj.weight" for k in "qkv"],
            groups,
            (q, head_dim, head_dim),
        )
    if sub == "mlp.linear_fc1":
        return LayerLayout(
            [prefix + "mlp." + k + "_proj.weight" for k in ("gate", "up")],
            1,
            (config.intermediate_size,) * 2,
        )
    single = {"self_attention.linear_proj": "self_attn.o_proj", "mlp.linear_fc2": "mlp.down_proj"}
    return LayerLayout([prefix + single[sub] + ".weight"]) if sub in single else None


def new_basis(grad, name, step, group):
    rows, cols = grad.shape
    rank = min(rows, cols, group["rank"])
    if step < group["random_from"]:
        u, _, vh = torch.linalg.svd(grad, full_matrices=False)
        return (vh[:rank].T if rows >= cols else u[:, :rank]).contiguous()
    rng = torch.Generator(device=grad.device).manual_seed(seed_for(group["seed"], name, step))
    if group["sampler"] == "upstream":
        # Replay the published Gram/polar sampler in its original orientation.
        # The direct and factorized sources use different working precision.
        right = rows >= cols
        shape = (rank, cols) if right else (rows, rank)
        dtype = torch.float64 if group["implementation"] == "factorized" else torch.float32
        z = torch.randn(shape, device=grad.device, dtype=dtype, generator=rng)
        u, singular, vh = torch.linalg.svd(z.T @ z)
        raw = z @ u @ torch.diag(1 / torch.sqrt(singular)) @ vh
        if not torch.isfinite(raw).all():
            raise ValueError("Upstream Gram sampler produced a nonfinite basis")
        return (raw.T if right else raw).to(grad.dtype).contiguous()
    z = torch.randn(min(rows, cols), rank, dtype=grad.dtype, device=grad.device, generator=rng)
    q, r = torch.linalg.qr(z, mode="reduced")
    return q * torch.where(r.diagonal() < 0, -1.0, 1.0)


def project(g, basis, right):
    return g @ basis if right else basis.T @ g


def lift(s, basis, right):
    return s @ basis.T if right else basis @ s


def transport(m, old, new, right):
    # Keep upstream's parenthesization. It matters at FP32.
    return (m @ old.T) @ new if right else new.T @ (old @ m)


def direction(state, grad, group, step, first=None):
    """Use the literal LR, zero weight decay and upstream bias correction."""
    beta = group["beta"]
    if group["rule"] == "sgd":
        if not beta:
            return grad, group["lr"]
        if "first" not in state:
            state["first"] = grad.clone()
            return state["first"], group["lr"]
        first = state["first"] if first is None else first
        first.mul_(beta).add_(grad)
        return first, group["lr"]
    if "first" not in state:
        state["first"] = torch.zeros_like(grad)
        state["second"] = torch.zeros_like(grad)
    first = state["first"] if first is None else first
    first.mul_(beta).add_(grad, alpha=1 - beta)
    second = state["second"]
    beta2 = group["beta2"]
    second.mul_(beta2).addcmul_(grad, grad, value=1 - beta2)
    scale = group["lr"] * math.sqrt(1 - beta2 ** (step + 1)) / (1 - beta ** (step + 1))
    return first / (second.sqrt() + group["eps"]), scale


class GoLoreOptimizer(torch.optim.Optimizer):
    """Update logical Llama projections in low-rank coordinates.

    Construct once, before the backend wraps the module. The factorized mode
    registers trainable parameters and forward hooks. `canonical` maps stage
    parameter names to logical model names, including Core's fused projections.
    """

    def __init__(self, model, canonical, hf, config):
        self.variant = config["golore_implementation"]
        self.blocks = {}
        self.factors = set()
        self.names = {}
        defaults = dict(
            lr=config["lr"],
            beta=config["beta"],
            rank=config["rank"],
            refresh=config["refresh"],
            seed=config["seed"],
            logical_step=0,
            rule=config.get("golore_rule", "sgd"),
            beta2=config.get("golore_beta2", 0.999),
            eps=config.get("golore_eps", 1e-8),
            random_from=config.get("golore_random_from", 0),
            implementation=self.variant,
            sampler=config.get("golore_sampler", "qr"),
            momentum_transfer=config.get("golore_momentum_transfer", "upstream"),
        )
        if self.variant not in ("projected", "factorized") or defaults["rule"] not in (
            "sgd",
            "adamw",
        ):
            raise ValueError("Unknown GoLore implementation or inner optimizer")
        if defaults["momentum_transfer"] not in ("upstream", "persistent") or (
            self.variant != "projected" and "golore_momentum_transfer" in config
        ):
            raise ValueError(
                "Only projected GoLore accepts upstream or persistent momentum transfer"
            )
        if defaults["sampler"] not in ("qr", "upstream"):
            raise ValueError("golore_sampler must be qr or upstream")
        if (
            defaults["lr"] <= 0
            or not 0 <= defaults["beta"] < 1
            or not 0 <= defaults["beta2"] < 1
            or defaults["eps"] <= 0
            or defaults["rank"] < 1
            or defaults["refresh"] < 1
            or defaults["random_from"] < 0
        ):
            raise ValueError("Invalid GoLore settings")
        for path, module in list(model.named_modules()):
            p = getattr(module, "weight", None)
            if not isinstance(p, nn.Parameter) or p.ndim != 2:
                continue
            layout = layout_for(canonical(path + ".weight"), hf)
            if layout is None:
                continue
            factors = []
            if self.variant == "factorized":
                for i, w in enumerate(layout.split(p)):
                    m, n = w.shape
                    r = min(defaults["rank"], m, n)
                    factor = nn.Parameter(w.new_zeros((m, r) if m >= n else (r, n)))
                    module.register_parameter("golore_factor_" + str(i), factor)
                    factors.append(factor)
                    self.factors.add(factor)
                module.register_forward_pre_hook(self._prepare_factor)
                module.register_forward_hook(self._add_factor)
            self.blocks[p] = (layout, factors)
        pairs = [(canonical(n), p) for n, p in model.named_parameters()]
        self.names = {p: n for n, p in pairs}
        super().__init__([p for _, p in pairs], defaults)

    def load_state_dict(self, saved):
        if saved["param_groups"][0].get("implementation") != self.variant:
            raise ValueError("Checkpoint GoLore implementation differs from the active model")
        if saved["param_groups"][0].get("rule") != self.param_groups[0]["rule"]:
            raise ValueError("Checkpoint GoLore inner optimizer differs from the active model")
        mode = saved["param_groups"][0].get("momentum_transfer", "upstream")
        if mode != self.param_groups[0]["momentum_transfer"]:
            raise ValueError(
                "Checkpoint GoLore momentum transfer mode differs from the active model"
            )
        return super().load_state_dict(saved)

    def _prepare_factor(self, module, args):
        if torch.is_grad_enabled():
            group = self.param_groups[0]
            module.weight.requires_grad_(group["logical_step"] % group["refresh"] == 0)

    def _add_factor(self, module, args, output):
        layout, factors = self.blocks[module.weight]
        corrections = []
        for factor in factors:
            basis = self.state[factor].get("basis")
            if basis is None:  # Both upstream factors start at zero.
                return output
            if self.state[factor]["right"]:
                change = F.linear(F.linear(args[0], basis.T), factor)
            else:
                change = F.linear(F.linear(args[0], factor), basis)
            corrections.append(change.movedim(-1, 0))
        delta = layout.join(corrections).movedim(0, -1)
        if isinstance(output, tuple):
            return (output[0] - delta, *output[1:])
        return output - delta

    def _direct(self, p, group, step, refresh):
        layout, _ = self.blocks[p]
        delta = []
        for i, (name, g) in enumerate(zip(layout.names, layout.split(p.grad), strict=True)):
            state = self.state[p].setdefault(i, {})
            right = g.shape[0] >= g.shape[1]
            temporary = None
            if refresh:
                old = state.get("basis")
                basis = new_basis(g, name, step, group)
                # Pinned direct SGD first registers its previous matrix on the
                # first refresh AFTER initialization. Both upstream direct
                # optimizers use the transported moment locally on a refresh.
                # It does not replace the stored first-moment tensor.
                adam = group["rule"] == "adamw"
                remember = adam or (
                    step > 0 and step + 1 >= group["random_from"] and group["beta"] != 0
                )
                if old is not None and "first" in state:
                    if group.get("momentum_transfer", "upstream") == "persistent":
                        state["first"].copy_(transport(state["first"], old, basis, right))
                    elif remember and state.get("remembered"):
                        temporary = transport(state["first"], old, basis, right)
                state["remembered"] = remember
                state["basis"] = basis
            basis = state["basis"]
            d, scale = direction(state, project(g, basis, right), group, step, temporary)
            delta.append(lift(d, basis, right))
        p.add_(layout.join(delta), alpha=-scale)

    def _factorized(self, p, group, step, refresh):
        layout, factors = self.blocks[p]
        grads = layout.split(p.grad) if refresh else [None] * len(factors)
        merged = []
        weights = layout.split(p) if refresh else []
        for i, (name, factor, g) in enumerate(zip(layout.names, factors, grads, strict=True)):
            state = self.state[factor]
            if refresh:
                old = state.get("basis")
                right = g.shape[0] >= g.shape[1]
                if old is not None:
                    # addmm matches the upstream merge into the base weight.
                    a, b = (factor, old.T) if right else (old, factor)
                    merged.append(torch.addmm(weights[i], a, b, alpha=-1.0))
                basis = new_basis(g, name, step, group)
                if old is not None and "first" in state:
                    state["first"].copy_(transport(state["first"], old, basis, right))
                state["basis"], state["right"] = basis, right
                factor.zero_()
                grad = -project(g, basis, right)
            else:
                grad = factor.grad
                if grad is None:
                    raise RuntimeError("Factor gradient missing on a non-refresh step")
            d, scale = direction(state, grad, group, step)
            factor.add_(d, alpha=-scale)
        if merged:
            p.copy_(layout.join(merged))

    @torch.no_grad()
    def step(self, closure=None):
        if closure is not None:
            raise ValueError("Optimizer closures are unsupported")
        group = self.param_groups[0]
        step = group["logical_step"]
        refresh = step % group["refresh"] == 0
        for p in group["params"]:
            if p.grad is not None and (p.grad.is_sparse or not torch.isfinite(p.grad).all()):
                raise ValueError("GoLore requires finite dense gradients")
        for p in group["params"]:
            if p in self.factors:
                continue
            if (
                p in self.blocks
                and self.variant == "factorized"
                and (p.grad is not None or not refresh)
            ):
                self._factorized(p, group, step, refresh)
            elif p.grad is None:
                continue
            elif p in self.blocks:
                self._direct(p, group, step, refresh)
            else:
                change, scale = direction(self.state[p], p.grad, group, step)
                p.add_(change, alpha=-scale)
        group["logical_step"] += 1
