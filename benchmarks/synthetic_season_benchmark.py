#!/usr/bin/env python3
"""Reproducible offline synthetic season benchmark.

Compares:
  1. Expanding-window walk-forward calibration presets (raw_mfl, mfl_qb_shifted,
     empirical_blend_75_25, sleeper_only, walk_forward_fitted).
  2. Probabilistic Monte Carlo simulators at late-game remaining exposure (f=0.25):
     zero-clamped Gaussian vs independent Shifted-Lognormal vs correlated
     Factor-Copula Shifted-Lognormal.

Usage:
    PYTHONPATH=src python3 benchmarks/synthetic_season_benchmark.py --weeks 10 --seed 42
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from ff_engine.cli import main as cli_main  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser(description="Run reproducible synthetic season benchmark.")
    ap.add_argument("--weeks", type=int, default=10)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--sims", type=int, default=1000)
    ap.add_argument("--format", default="text", choices=["text", "json"])
    args = ap.parse_args()
    return cli_main([
        "backtest",
        "--weeks", str(args.weeks),
        "--seed", str(args.seed),
        "--sims", str(args.sims),
        "--format", args.format,
    ])


if __name__ == "__main__":
    raise SystemExit(main())
