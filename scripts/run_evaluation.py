from __future__ import annotations

import argparse
import asyncio
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from evaluation.runner import EvaluationRunner


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run isolated and optional real E2E multi-agent evaluations")
    parser.add_argument("--suite", choices=["recommendation", "inventory", "order", "tools", "graph", "robustness", "generation", "performance", "performance-isolated", "performance-e2e", "all"], default="all")
    parser.add_argument("--runs", type=int, default=20)
    parser.add_argument("--warmup", type=int, default=3)
    parser.add_argument("--include-order-write", action="store_true")
    parser.add_argument("--save-baseline", action="store_true")
    parser.add_argument("--compare-baseline", action="store_true")
    parser.add_argument("--llm-judge", action="store_true")
    return parser.parse_args()



async def main() -> int:
    args = parse_args()
    report, path = await EvaluationRunner().run(
        suite=args.suite, runs=args.runs, save_baseline=args.save_baseline,
        compare_baseline=args.compare_baseline, llm_judge=args.llm_judge,
        warmup=args.warmup, include_order_write=args.include_order_write,
    )
    print(f"Evaluation status: {report.status}")
    print(f"Report: {path}")
    return 1 if report.status == "FAIL" else 0

#


if __name__ == "__main__":
    raise SystemExit(asyncio.run(main()))
