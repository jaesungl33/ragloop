#!/usr/bin/env python3
"""Repo-root entry point for the eval regression harness.

Plain script: imports ragloop as a library. Orchestration lives in
``.github/workflows/eval.yml`` (Claude Code + this process), not in the
ragloop graph.

    python eval_harness.py --offline --out results.json --compare evals/baseline.json
"""
from evals.harness import main

if __name__ == "__main__":
    raise SystemExit(main())
