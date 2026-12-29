"""Replace standard torch Linear modules, including Transformers FFN projections."""

from torch import nn

from .compression import Int8SavedLinear, SketchLinear


def replace_linears(model, predicate, codec="sketch", rank=4):
    if codec not in ["sketch", "int8"]:
        raise ValueError("unknown codec")
    replaced = []
    for name, old in list(model.named_modules()):
        if not isinstance(old, nn.Linear) or not predicate(name):
            continue
        parent_name, _, leaf = name.rpartition(".")
        parent = model.get_submodule(parent_name) if parent_name else model
        new = (
            SketchLinear(
                old.in_features, old.out_features, old.bias is not None, min(rank, old.in_features)
            )
            if codec == "sketch"
            else Int8SavedLinear(old.in_features, old.out_features, old.bias is not None)
        )
        new = new.to(device=old.weight.device, dtype=old.weight.dtype)
        new.weight = old.weight
        new.bias = old.bias
        new.train(old.training)
        setattr(parent, leaf, new)
        replaced.append(name)
    return replaced


def set_approximation(model, enabled):
    for module in model.modules():
        if isinstance(module, (SketchLinear, Int8SavedLinear)):
            module.approximate = enabled
