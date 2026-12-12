"""Pure Python CLI entry point for Classic-NLP Guardrail Evasion Bench (v0.1)."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from src.track_a_imdb.imdb_benchmark import run_track_a_benchmark


def build_parser() -> argparse.ArgumentParser:
    """Create the CLI argument parser matching SPEC Sections 2 and 4."""
    parser = argparse.ArgumentParser(
        description="Classic-NLP Guardrail Evasion Bench (v0.1) CLI"
    )
    parser.add_argument(
        "--mode",
        choices=["imdb", "redteam", "all"],
        default="all",
        help="Benchmark track to execute: imdb | redteam | all",
    )
    parser.add_argument(
        "--sample",
        type=int,
        default=0,
        help="Track A stratified sample size (0 = full 50,000 IMDB reviews)",
    )
    parser.add_argument(
        "--skip-pos-full",
        action="store_true",
        help="Skip full-dataset POS tagging in Track A (still benchmarks POS speed on 500 reviews)",
    )
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    parser.add_argument("--reports-dir", type=Path, default=Path("reports"))
    return parser


def main() -> int:
    """Execute requested benchmark tracks and print generated report paths."""
    args = build_parser().parse_args()

    if args.mode in {"imdb", "all"}:
        print(f"[Track A] Running IMDB benchmark (sample={args.sample}, skip_pos_full={args.skip_pos_full})...")
        _, _, track_a_report = run_track_a_benchmark(
            data_dir=args.data_dir,
            reports_dir=args.reports_dir,
            sample_size=args.sample,
            skip_pos_full=args.skip_pos_full,
        )
        print(f"[Track A] Report written to: {track_a_report}")
        print(track_a_report.read_text(encoding="utf-8"))

    if args.mode in {"redteam", "all"}:
        print(
            "[Track B] Red Team benchmark modules are scheduled for Stage 2 and are not yet implemented.",
            file=sys.stderr,
        )
        return 1

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
