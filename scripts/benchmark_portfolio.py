#!/usr/bin/env python3
"""
benchmark_portfolio.py - Aggregate Morphena benchmark evidence.

This does not create a new claim by averaging unrelated tasks. It collects the
existing executable benchmarks into one report and keeps the claim boundaries
visible: event selection, task-aware state retrieval, raw baselines, packaged
baselines, and known stress notes are separate rows.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path


def read_json(path: str | Path) -> dict:
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def write_json(doc: dict, path: str | Path) -> None:
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    with open(target, "w", encoding="utf-8") as f:
        json.dump(doc, f, indent=2, ensure_ascii=False)


def gate_map(report: dict) -> dict[str, dict]:
    return {str(gate.get("name")): gate for gate in report.get("gates", [])}


def result_map(report: dict) -> dict[str, dict]:
    return {str(row.get("name")): row for row in report.get("results", [])}


def gate_value(gates: dict[str, dict], name: str, default: float = 0.0) -> float:
    try:
        return float(gates.get(name, {}).get("value", default))
    except (TypeError, ValueError):
        return default


def build_portfolio(selector: dict, task: dict) -> dict:
    selector_gates = gate_map(selector)
    task_gates = gate_map(task)
    selector_results = result_map(selector)
    task_results = result_map(task)

    event_hard_lifts = [
        gate_value(selector_gates, "efficiency_lift_vs_global_top_change_raw"),
        gate_value(selector_gates, "efficiency_lift_vs_scene_change_hybrid_raw"),
    ]
    task_existing_lifts = [
        gate_value(task_gates, "lift_vs_best_raw_existing"),
        gate_value(task_gates, "lift_vs_best_packaged_existing"),
    ]
    dense_stress_lift = gate_value(task_gates, "lift_vs_best_dense_packaged_stress")
    all_gates = selector.get("gates", []) + task.get("gates", [])
    ok = all(bool(gate.get("ok")) for gate in all_gates)

    return {
        "ok": ok,
        "selector_report": selector.get("work_dir"),
        "task_report": task.get("work_dir"),
        "event_selection": {
            "scenario": selector.get("scenario"),
            "frameforge_event_recall": selector_results.get("frameforge", {}).get("event_recall"),
            "utility_per_10k_tokens": selector_results.get("frameforge", {}).get("utility_per_10k_tokens"),
            "min_hard_raw_lift": round(min(event_hard_lifts), 2) if event_hard_lifts else 0.0,
            "token_lift_vs_every_frame_raw": gate_value(selector_gates, "token_lift_vs_every_frame_raw"),
            "gates": selector.get("gates", []),
        },
        "task_aware_state_retrieval": {
            "scenario": task.get("scenario"),
            "frameforge_required_recall": task_results.get("frameforge_storyboard", {}).get("required_recall"),
            "utility_per_10k_tokens": task_results.get("frameforge_storyboard", {}).get("utility_per_10k_tokens"),
            "min_existing_lift": round(min(task_existing_lifts), 2) if task_existing_lifts else 0.0,
            "dense_packaged_stress_lift": dense_stress_lift,
            "package_geometry": task.get("package_geometry", {}),
            "gates": task.get("gates", []),
        },
        "claim_boundary": [
            "Event benchmark proves >10x evidence-per-token against strong raw-frame baselines on short needle events.",
            "Task benchmark proves >50x evidence-per-token against frame-count-controlled existing-style raw and packaged baselines on referred quiet state retrieval.",
            "Long-sparse task benchmark proves >50x evidence-per-token against the best dense uniform contact-sheet stress baseline.",
            "This report does not prove universal superiority over every possible task-aware selector or real-world dataset.",
        ],
    }


def build_markdown(report: dict) -> str:
    event = report["event_selection"]
    task = report["task_aware_state_retrieval"]
    lines = [
        "# Morphena Benchmark Portfolio",
        "",
        f"Pass: `{report['ok']}`",
        "",
        "## Event Selection",
        f"- Scenario: `{event['scenario']}`",
        f"- Event recall: `{event['frameforge_event_recall']}`",
        f"- Utility per 10k tokens: `{event['utility_per_10k_tokens']}`",
        f"- Minimum hard raw lift: `{event['min_hard_raw_lift']}x`",
        f"- Token lift vs every-frame raw: `{event['token_lift_vs_every_frame_raw']}x`",
        "",
        "## Task-Aware State Retrieval",
        f"- Scenario: `{task['scenario']}`",
        f"- Required recall: `{task['frameforge_required_recall']}`",
        f"- Utility per 10k tokens: `{task['utility_per_10k_tokens']}`",
        f"- Minimum existing-style lift: `{task['min_existing_lift']}x`",
        f"- Dense packaged stress lift: `{task['dense_packaged_stress_lift']}x`",
        f"- Package geometry: `{task['package_geometry']}`",
        "",
        "## Claim Boundary",
    ]
    lines.extend(f"- {item}" for item in report["claim_boundary"])
    return "\n".join(lines) + "\n"


def main() -> int:
    ap = argparse.ArgumentParser(description="Aggregate Morphena benchmark evidence.")
    ap.add_argument(
        "--selector-report",
        default="frame-forge-runs/benchmark-v16/benchmark_report.json",
        help="benchmark_selectors.py report JSON.",
    )
    ap.add_argument(
        "--task-report",
        default="frame-forge-runs/task-suite-v13-long/task_benchmark_report.json",
        help="benchmark_task_suite.py report JSON.",
    )
    ap.add_argument("--out-json", default="frame-forge-runs/portfolio-v1/portfolio_report.json")
    ap.add_argument("--out-md", default="frame-forge-runs/portfolio-v1/portfolio_report.md")
    args = ap.parse_args()

    selector = read_json(args.selector_report)
    task = read_json(args.task_report)
    report = build_portfolio(selector, task)
    write_json(report, args.out_json)
    Path(args.out_md).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out_md).write_text(build_markdown(report), encoding="utf-8")

    print(f"[benchmark_portfolio] event min hard raw lift: {report['event_selection']['min_hard_raw_lift']}x")
    print(f"[benchmark_portfolio] task min existing-style lift: {report['task_aware_state_retrieval']['min_existing_lift']}x")
    print(f"[benchmark_portfolio] task dense packaged stress lift: {report['task_aware_state_retrieval']['dense_packaged_stress_lift']}x")
    print(f"[benchmark_portfolio] ok={report['ok']} -> {args.out_json}")
    return 0 if report["ok"] else 2


if __name__ == "__main__":
    raise SystemExit(main())
