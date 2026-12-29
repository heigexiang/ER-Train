"""Canonical model and optimizer snapshots for the native frameworks."""

from .pipeline import _cpu
from .storage import state_digest


def snapshot(backend):
    state = backend.optimizer.state_dict()
    if len(state["param_groups"]) != 1:
        raise ValueError("Native checkpoints require a single parameter group")
    names = backend.named_parameters()
    indices = state["param_groups"][0]["params"]
    return dict(
        model={
            backend.canonical(name): _cpu(value)
            for name, value in backend.model.state_dict().items()
        },
        optimizer={
            name: _cpu(state["state"].get(index, {}))
            for (name, _), index in zip(names, indices, strict=True)
        },
        optimizer_group={
            key: value for key, value in state["param_groups"][0].items() if key != "params"
        },
        activation_policy=backend.policy.state_dict(),
    )


def merge(snapshots):
    result = dict(
        model={},
        optimizer={},
        optimizer_group=snapshots[0]["optimizer_group"],
        activation_policy=dict(
            last_refresh_step=snapshots[0]["activation_policy"]["last_refresh_step"], bases={}
        ),
    )
    for state in snapshots:
        if state_digest(result["optimizer_group"]) != state_digest(state["optimizer_group"]):
            raise RuntimeError("native optimizer clocks differ")
        if (
            state["activation_policy"]["last_refresh_step"]
            != result["activation_policy"]["last_refresh_step"]
        ):
            raise RuntimeError("native activation refresh clocks differ")
        for target, source in [
            (result["model"], state["model"]),
            (result["optimizer"], state["optimizer"]),
            (result["activation_policy"]["bases"], state["activation_policy"]["bases"]),
        ]:
            for name, value in source.items():
                if name in target and state_digest(target[name]) != state_digest(value):
                    raise RuntimeError("native tied or DP-replicated state differs: " + name)
                target[name] = value
    return result
