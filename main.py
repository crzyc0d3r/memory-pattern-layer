#!/usr/bin/env python3
"""Entry point for the pattern recognition layer demo.

Offline by default: the deterministic template summarizer needs no keys and no
network. Pass ``--live`` to write observation summaries with an
OpenAI-compatible LLM instead (requires the ``OPENAI_API_KEY`` environment
variable); everything structural stays deterministic either way.
"""
from __future__ import annotations

import argparse
import sys

from pattern_layer.demo import run_demo
from pattern_layer.summarize import LLMSummarizer, SummarizerUnavailable


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(
        prog="memory-pattern-layer",
        description=("Detect cross-conversation patterns in an agent memory "
                     "graph and surface them as durable, evidence-backed "
                     "observations."),
    )
    parser.add_argument(
        "--live", action="store_true",
        help=("use an OpenAI-compatible LLM (env: OPENAI_API_KEY, optional "
              "OPENAI_MODEL / OPENAI_BASE_URL) to write observation prose; "
              "falls back to the offline template summarizer if unavailable"),
    )
    args = parser.parse_args(argv)

    summarizer = None
    if args.live:
        try:
            summarizer = LLMSummarizer.from_env()
        except SummarizerUnavailable as exc:
            print(f"[warn] {exc}", file=sys.stderr)
            print("[warn] continuing in offline demo mode\n", file=sys.stderr)

    run_demo(summarizer=summarizer)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
