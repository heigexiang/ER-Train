"""Plan a pipeline layout or start one MeCeFO supervisor on this node."""

import argparse
import json
from pathlib import Path

from .application import run_training
from .data import TokenBatches
from .plan import STRATEGIES, positive, resolve


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    preview = commands.add_parser("plan", help="Inspect a layout without starting any workers")
    preview.add_argument("config", type=Path)
    preview.add_argument("--lost", type=int, nargs="+", help="Preview sequential slot losses")
    train = commands.add_parser("run", help="Train a dense causal language model")
    train.add_argument("config", type=Path)
    train.add_argument("--steps", required=True, type=int, help="Number of optimizer updates")
    train.add_argument("--output", required=True, type=Path, help="A new run directory")
    train.add_argument(
        "--checkpoint-interval", type=int, default=1, help="File checkpoint modes only"
    )
    source = train.add_mutually_exclusive_group(required=True)
    source.add_argument("--tokens", type=Path, help="Integer .npy array [samples, sequence length]")
    source.add_argument("--synthetic", action="store_true", help="Generate random tokens locally")
    for action in (preview, train):
        action.add_argument(
            "--strategy",
            choices=STRATEGIES,
            help="Override fault_tolerant_strategy for this invocation",
        )
    args = parser.parse_args(argv)
    try:
        spec = json.loads(args.config.read_text())
        if args.strategy:
            spec["fault_tolerant_strategy"] = args.strategy
        mesh = resolve(spec)
        if args.command == "plan":
            layout = {"healthy": mesh.describe()}
            if args.lost:
                if len(args.lost) > spec.get("max_live_failures", 1):
                    parser.error("Increase max_live_failures to preview more than one loss")
                loss = args.lost[0] if len(args.lost) == 1 else tuple(args.lost)
                layout["recovered"] = mesh.describe(loss)
            print(json.dumps(layout, indent=2))
            return
        if spec.get("fault_tolerant_strategy") not in STRATEGIES:
            parser.error("Set fault_tolerant_strategy or pass --strategy")
        positive(args.steps, "steps")
        m = mesh.model
        batches = TokenBatches(args.tokens.resolve() if args.tokens else None, m.vocab, m.seed)
        batches.validate(m.length, args.steps * mesh.dp * m.microbatches * m.micro_batch)
    except (OSError, ValueError, KeyError, TypeError) as exc:
        parser.error(str(exc))

    result = run_training(
        config=spec,
        native_train=None,
        batch_provider=batches,
        steps=args.steps,
        output=args.output,
        checkpoint_interval=args.checkpoint_interval,
    )
    print(json.dumps(result, indent=2), flush=True)


if __name__ == "__main__":
    main()
