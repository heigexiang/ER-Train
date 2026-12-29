"""Prepare local Llama assets and a runnable GoLore configuration without network access."""

import argparse
import hashlib
import json
import shutil
from pathlib import Path

import numpy as np


def token_array(path, vocab, batch_size):
    data = np.load(path, mmap_mode="r", allow_pickle=False)
    if not isinstance(data, np.ndarray) or data.ndim != 2 or data.dtype.kind not in "iu":
        raise ValueError(f"{path} must be an integer .npy array of shape [samples, length]")
    if data.shape[0] < batch_size or data.shape[1] < 2:
        raise ValueError(f"{path} needs at least one microbatch and two tokens per row")
    if data.min() < 0 or data.max() >= vocab:
        raise ValueError(f"Out-of-vocabulary token in {path}")
    return data


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True, type=Path, help="Base GoLore configuration")
    parser.add_argument(
        "--model", required=True, type=Path, help="Local Transformers Llama directory"
    )
    parser.add_argument("--train", required=True, type=Path, help="Training token IDs (.npy)")
    parser.add_argument(
        "--validation", required=True, type=Path, help="Validation token IDs (.npy)"
    )
    parser.add_argument("--output", required=True, type=Path, help="New asset directory")
    parser.add_argument("--pretrained", action="store_true", help="Copy local safetensors weights")
    args = parser.parse_args()
    config = json.loads(args.config.read_text())
    model_path = args.model / "config.json"
    model = json.loads(model_path.read_text())
    if config.get("optimizer") != "golore" or config.get("backend") not in (
        "deepspeed",
        "megatron_core",
    ):
        parser.error("Choose a native GoLore configuration")
    if model.get("model_type") != "llama" or any(
        model.get(k) for k in ("attention_bias", "mlp_bias", "attention_dropout")
    ):
        parser.error("Use a bias-free Llama configuration with attention dropout disabled")
    weights = []
    if args.pretrained:
        index = args.model / "model.safetensors.index.json"
        single = args.model / "model.safetensors"
        if single.is_file():
            weights.append(single)
        elif index.is_file():
            names = sorted(set(json.loads(index.read_text())["weight_map"].values()))
            if not names or any(Path(n).name != n or not n.endswith(".safetensors") for n in names):
                parser.error("Expected local safetensors shard filenames")
            weights = [index, *(args.model / name for name in names)]
        if not weights or not all(w.is_file() for w in weights):
            parser.error("Missing pretrained safetensors weights")
    arrays = {
        key: token_array(path, model["vocab_size"], config["micro_batch"])
        for key, path in [("train", args.train), ("validation", args.validation)]
    }
    length = arrays["train"].shape[1]
    if arrays["validation"].shape[1] != length or length > model["max_position_embeddings"]:
        parser.error("Training and validation need the same length within the model context")
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=False)
    (output / "model").mkdir()
    for file in [model_path, *weights]:
        shutil.copyfile(file, output / "model" / file.name)
    np.savez(output / "tokens.npz", **arrays)
    files = {}
    for p in sorted(output.rglob("*")):
        if p.is_file():
            with p.open("rb") as stream:
                files[p.relative_to(output).as_posix()] = hashlib.file_digest(
                    stream, "sha256"
                ).hexdigest()
    manifest = dict(task="causal_lm", includes_pretrained=args.pretrained, files=files)
    config.update(
        assets=str(output),
        workload="causal_lm",
        pretrained=args.pretrained,
        sequence_length=length,
        hidden=model["hidden_size"],
        layers=model["num_hidden_layers"],
        tied_embeddings=model.get("tie_word_embeddings", False),
    )
    for key, value in [("manifest", manifest), ("train", config)]:
        (output / f"{key}.json").write_text(json.dumps(value, indent=2) + "\n")
    print(output / "train.json")


if __name__ == "__main__":
    main()
