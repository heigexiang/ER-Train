"""Logical-role batches are independent of physical rank and restart count."""

import json
from pathlib import Path

import numpy as np
import torch
from transformers import AutoConfig, AutoModelForCausalLM, LlamaConfig, LlamaForCausalLM

from .optimizer import seed_for


def build_workload(config):
    if config["workload"] == "tiny_llama":
        model = LlamaForCausalLM(
            LlamaConfig(
                vocab_size=64,
                hidden_size=config.get("hidden", 32),
                intermediate_size=config.get("hidden", 32) * 2,
                num_hidden_layers=config.get("layers", 2),
                num_attention_heads=2,
                num_key_value_heads=2,
                max_position_embeddings=512,
                attention_dropout=0.0,
                tie_word_embeddings=config.get("tied_embeddings", False),
                use_cache=False,
                attn_implementation="eager",
            )
        )
        return (
            model,
            None,
            {"scope": "Random token batches for a small Llama model"},
        )
    assets = Path(config["assets"])
    manifest = json.loads((assets / "manifest.json").read_text())
    if manifest["task"] != "causal_lm":
        raise ValueError("this runner requires causal language-model assets")
    # Assets are local and immutable during training; there is no training-time download.
    if config.get("pretrained", False):
        model = AutoModelForCausalLM.from_pretrained(
            assets / "model", local_files_only=True, attn_implementation="eager"
        )
    else:
        model = AutoModelForCausalLM.from_config(
            AutoConfig.from_pretrained(assets / "model", local_files_only=True),
            attn_implementation="eager",
        )
    model.config.use_cache = False
    data = np.load(assets / "tokens.npz", allow_pickle=False)
    # Transformers may honor a pretrained config's BF16 dtype by default.
    # The runtime uses FP32 master parameters and explicit autocast for BF16.
    return model.float(), data, manifest


def batch(config, data, step, role, micro, device, validation=False):
    size, length = config["micro_batch"], config["sequence_length"]
    if data is None:
        rng = torch.Generator().manual_seed(
            seed_for(config["seed"], "data", validation, step, role, micro)
        )
        ids = torch.randint(0, 64, (size, length), generator=rng)
    else:
        source = data["validation" if validation else "train"]
        if len(source) < size:
            raise ValueError("not enough token blocks")
        offset = ((step * config["logical_roles"] + role) * config["accumulation"] + micro) * size
        if validation:
            offset = micro * size
        indices = (np.arange(size) + offset) % len(source)
        ids = torch.from_numpy(source[indices].astype(np.int64, copy=True))
        if ids.shape[-1] != length:
            raise ValueError("asset sequence length differs from the run configuration")
    ids = ids.to(device)
    return {"input_ids": ids, "attention_mask": torch.ones_like(ids), "labels": ids.clone()}
