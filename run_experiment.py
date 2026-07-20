"""Command-line entry point for reproducible Digital Guardian experiments."""

from __future__ import annotations

import argparse
from pathlib import Path

from digital_guardian.config import load_config


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--config",
        type=Path,
        default=Path("configs/experiment.yaml"),
        help="Path to the experiment configuration.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    config = load_config(args.config)
    print(f"Loaded experiment: {config['project']['name']}")
    print(config["research"]["framing"])
    print("Pipeline implementation will be added in the next development stages.")


if __name__ == "__main__":
    main()
