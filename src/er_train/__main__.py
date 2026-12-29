"""Run one ER-Train configuration with its native training supervisor."""

import argparse
import json
from pathlib import Path


def route(spec):
    if not isinstance(spec, dict):
        raise ValueError("Expected a JSON configuration object")
    recovery = spec.get("fault_tolerant_strategy") not in (None, "none")
    optimizer = spec.get("optimizer") == "golore"
    if optimizer and recovery:
        raise ValueError("Select GoLore or a recovery strategy in a single job")
    if recovery:
        return "recovery"
    if optimizer:
        return "golore"
    raise ValueError("Set optimizer to golore or specify fault_tolerant_strategy")


def main(argv=None):
    parser = argparse.ArgumentParser(
        description=__doc__,
        allow_abbrev=False,
        epilog=(
            "GoLore: --slots ID[,ID...] [--resume]. "
            "Recovery: --steps N (--synthetic | --tokens FILE) [--strategy NAME] "
            "[--checkpoint-interval N]."
        ),
    )
    parser.add_argument("--config", required=True, type=Path, help="JSON job configuration")
    parser.add_argument("--output", required=True, help="Run directory")
    args, options = parser.parse_known_args(argv)
    try:
        target = route(json.loads(args.config.read_text()))
    except (OSError, ValueError) as exc:
        parser.error(str(exc))
    if target == "golore":
        from .runtime.controller import main as train

        return train(["--config", str(args.config), "--output", args.output, *options])

    from .mecefo.__main__ import main as recover

    return recover(["run", str(args.config), "--output", args.output, *options])


if __name__ == "__main__":
    main()
