#!/usr/bin/env python3
"""Print the raw k6 summaries in loadtest/results/ as Markdown tables (stdlib only)."""

from __future__ import annotations

import csv
import json
import re
from pathlib import Path

RESULTS = Path(__file__).parent / "results"
STATS = ["med", "p(90)", "p(95)", "p(99)", "max"]
UNITS = {"KiB": 1 / 1024, "MiB": 1.0, "GiB": 1024.0}


def latency(values: dict) -> str:
    return " | ".join(f"{values[name]:.2f}" for name in STATS)


def server_usage(name: str) -> str:
    rows = list(csv.DictReader((RESULTS / f"{name}.stats.csv").open()))
    cpu = [float(row["cpu_percent"].rstrip("%")) for row in rows]
    memory = []
    for row in rows:
        number, unit = re.fullmatch(r"([\d.]+)(\w+)", row["memory"]).groups()
        memory.append(float(number) * UNITS[unit])
    return (
        f"server CPU avg {sum(cpu) / len(cpu):.0f}% max {max(cpu):.0f}%, "
        f"memory {memory[0]:.0f} -> {memory[-1]:.0f} MiB (max {max(memory):.0f})"
    )


def main() -> None:
    for path in sorted(RESULTS.glob("*.json")):
        name = path.stem
        summary = json.loads(path.read_text())
        metrics = {k: v["values"] for k, v in summary["metrics"].items()}
        duration, failed = metrics["http_req_duration"], metrics["http_req_failed"]
        checks, requests = metrics["checks"], metrics["http_reqs"]
        dropped = metrics.get("dropped_iterations", {}).get("count", 0)
        print(f"\n### {name}\n")
        print(
            f"{requests['count']} requests, {requests['rate']:.0f} RPS, "
            f"failed {failed['rate']:.4%}, checks passed {checks['rate']:.4%}, "
            f"dropped iterations {dropped}; {server_usage(name)}\n"
        )
        print("| Load | Requests | RPS | " + " | ".join(STATS) + " |")
        print("|---|---|---|" + "---|" * len(STATS))
        steps = [k for k in metrics if k.startswith("http_req_duration{scenario:")]
        for key in sorted(steps, key=lambda k: [int(n) for n in re.findall(r"\d+", k)] or [0]):
            scenario = key.split(":", 1)[1].rstrip("}")
            count = metrics.get(f"http_reqs{{scenario:{scenario}}}", {}).get("count")
            seconds = summary.get("scenario_seconds", {}).get(scenario, summary.get("step_seconds"))
            rps = f"{count / seconds:.0f}" if count and seconds else "-"
            print(f"| {scenario} | {count or '-'} | {rps} | {latency(metrics[key])} |")
        print(f"| all | {requests['count']} | {requests['rate']:.0f} | {latency(duration)} |")


if __name__ == "__main__":
    main()
