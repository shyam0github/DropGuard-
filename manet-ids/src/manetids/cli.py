"""Command-line entry point.

    python -m manetids.cli simulate  --config configs/sim_default.yaml
    python -m manetids.cli featurize --config configs/sim_default.yaml
    python -m manetids.cli train     --config configs/train.yaml
    python -m manetids.cli evaluate  --config configs/train.yaml
    python -m manetids.cli sweep     --config configs/sweep.yaml
"""

from __future__ import annotations

import argparse
import sys

from .config import Config
from .utils import get_logger

log = get_logger("cli")


def cmd_simulate(cfg: Config) -> None:
    from .sim import simulate_all

    simulate_all(cfg)


def cmd_featurize(cfg: Config) -> None:
    from .features import featurize_scenario

    featurize_scenario(cfg)


def cmd_train(cfg: Config) -> None:
    from .models.train import train_all

    results = train_all(cfg)
    print(results.to_string(index=False))


def cmd_evaluate(cfg: Config) -> None:
    from pathlib import Path

    import pandas as pd

    from .evaluation.plots import plot_congestion_tradeoff, plot_model_comparison

    report = Path(cfg.get("paths.report_dir", "artifacts/reports")) / "model_comparison.csv"
    if not report.exists():
        log.error("no results at %s -- run train first", report)
        sys.exit(1)
    results = pd.read_csv(report)
    figure_dir = cfg.get("paths.figure_dir", "artifacts/figures")
    plot_model_comparison(results, figure_dir)
    plot_congestion_tradeoff(results, figure_dir)
    log.info("figures written to %s", figure_dir)


def cmd_sweep(cfg: Config) -> None:
    from .experiments import run_sweep

    run_sweep(cfg)


COMMANDS = {
    "simulate": cmd_simulate,
    "featurize": cmd_featurize,
    "train": cmd_train,
    "evaluate": cmd_evaluate,
    "sweep": cmd_sweep,
}


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(prog="manetids")
    parser.add_argument("command", choices=sorted(COMMANDS))
    parser.add_argument("--config", required=True)
    args = parser.parse_args(argv)

    cfg = Config.load(args.config)
    log.info("%s with %s", args.command, args.config)
    COMMANDS[args.command](cfg)


if __name__ == "__main__":
    main()
