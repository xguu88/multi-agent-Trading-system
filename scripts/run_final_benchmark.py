"""Run the versioned final Multi-Agent benchmark and generate JSON/Markdown reports."""

from __future__ import annotations

import argparse
import asyncio
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from evaluation.benchmark_runner import run_benchmark


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--suite", choices=["all", "recommendation", "quality", "reliability", "performance"], default="all")
    args = parser.parse_args()
    result = asyncio.run(run_benchmark(args.suite))
    print(json.dumps({"status": result["status"], "output_json": str(ROOT / "evaluation_reports" / "final_benchmark_results.json"), "output_markdown": str(ROOT / "evaluation_reports" / "FINAL_BENCHMARK_REPORT.md")}, ensure_ascii=False))
