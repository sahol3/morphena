#!/usr/bin/env python3
"""
benchmark_selectors.py - Compare Morphena against simple video baselines.

This is not a smoke test. It is an adversarial-ish synthetic benchmark for the
thing Morphena claims to do: keep event/scene evidence while spending far
fewer Claude visual tokens than raw video or uniform sampling.
"""

from __future__ import annotations

import argparse
import math
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from lib.common import (  # noqa: E402
    maybe_reexec_venv, ensure_dir, image_tokens, grid_tokens, read_json, write_json,
)

maybe_reexec_venv(__file__)


def run(cmd: list[str]) -> None:
    print(f"$ {' '.join(cmd)}")
    result = subprocess.run(cmd, text=True, capture_output=True)
    if result.stdout:
        print(result.stdout, end="")
    if result.stderr:
        print(result.stderr, end="", file=sys.stderr)
    if result.returncode != 0:
        raise subprocess.CalledProcessError(
            result.returncode, cmd, output=result.stdout, stderr=result.stderr
        )


def make_needle_video(path: Path, duration_s=90.0, fps=10.0, width=1920, height=1080) -> dict:
    """Create a long mostly-quiet clip with sub-second visual events."""
    import cv2
    import numpy as np

    path.parent.mkdir(parents=True, exist_ok=True)
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(str(path), fourcc, fps, (width, height))
    if not writer.isOpened():
        raise RuntimeError(f"could not open video writer for {path}")

    events = []
    event_centers = [7.35, 14.35, 21.35, 28.35, 35.35, 42.35, 49.35, 56.35, 63.35, 70.35, 77.35, 84.35]
    colors = [
        (30, 30, 240), (30, 220, 30), (230, 80, 30), (220, 220, 30),
        (210, 60, 210), (40, 210, 210), (245, 245, 245), (60, 110, 245),
    ]
    for idx, center in enumerate(event_centers):
        events.append({
            "id": idx,
            "label": f"needle_{idx}",
            "start_s": round(center - 0.12, 3),
            "end_s": round(center + 0.12, 3),
            "center_s": center,
        })

    scene_len = 10.0
    scenes = []
    for sid in range(int(duration_s // scene_len)):
        scenes.append({
            "index": sid,
            "start_s": sid * scene_len,
            "end_s": (sid + 1) * scene_len,
        })

    frame_count = int(duration_s * fps)
    for frame_idx in range(frame_count):
        t = frame_idx / fps
        sid = min(int(t // scene_len), len(scenes) - 1)
        base = 22 + sid * 22
        frame = np.zeros((height, width, 3), dtype=np.uint8)
        frame[:, :] = (base, max(12, 70 - sid * 4), 90 + sid * 12)

        # Slow continuous motion that uniform sampling can represent, so the
        # benchmark rewards Morphena specifically for the short event spikes.
        x = int((math.sin(t * 0.9) * 0.5 + 0.5) * (width - 54))
        y = 32 + (sid % 3) * 34
        cv2.rectangle(frame, (x, y), (x + 46, y + 24), (180, 180, 210), -1)
        cv2.putText(frame, f"scene {sid}", (12, height - 18),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, (245, 245, 245), 1, cv2.LINE_AA)

        for event in events:
            color = colors[event["id"] % len(colors)]
            if event["start_s"] <= t <= event["end_s"]:
                cv2.rectangle(frame, (0, 0), (width - 1, height - 1), color, -1)
                cv2.putText(frame, f"EVENT {event['id']}", (width // 3, height // 2),
                            cv2.FONT_HERSHEY_SIMPLEX, 3.0, (0, 0, 0), 8, cv2.LINE_AA)
                cv2.putText(frame, f"EVENT {event['id']}", (width // 3, height // 2),
                            cv2.FONT_HERSHEY_SIMPLEX, 3.0, (255, 255, 255), 3, cv2.LINE_AA)
                break
        writer.write(frame)

    writer.release()
    return {
        "scenario": "needle_events_90s",
        "duration_s": duration_s,
        "fps": fps,
        "width": width,
        "height": height,
        "frame_count": frame_count,
        "scenes": scenes,
        "events": events,
    }


def uniform_times(duration_s: float, count: int) -> list[float]:
    if count <= 0:
        return []
    if count == 1:
        return [0.0]
    return [(duration_s * i) / (count - 1) for i in range(count)]


def one_fps_times(duration_s: float) -> list[float]:
    return [float(i) for i in range(int(duration_s))]


def scene_start_fill_times(scenes: list[dict], duration_s: float, count: int) -> list[float]:
    times = [float(scene["start_s"]) for scene in scenes]
    for t in uniform_times(duration_s, max(0, count - len(times))):
        if all(abs(t - existing) > 0.25 for existing in times):
            times.append(t)
    return sorted(times[:count])


def ranked_clustered_top_signal_times(video: Path, fps: float, count: int, min_gap_s: float) -> list[float]:
    """Top global frame-change times in salience order with clustering."""
    from extract_keyframes import compute_frame_signals

    signals = compute_frame_signals(str(video))
    scores = signals["composite"]
    ranked = sorted(range(len(scores)), key=lambda idx: float(scores[idx]), reverse=True)
    min_gap = max(1, int(round(min_gap_s * fps)))
    selected: list[int] = []
    for idx in ranked:
        if all(abs(idx - other) >= min_gap for other in selected):
            selected.append(idx)
        if len(selected) >= count:
            break
    return [idx / fps for idx in selected]


def clustered_top_signal_times(video: Path, fps: float, count: int, min_gap_s: float) -> list[float]:
    """Strong raw-frame baseline: top global frame-change scores with clustering."""
    return sorted(ranked_clustered_top_signal_times(video, fps, count, min_gap_s))


def scene_change_hybrid_times(
    video: Path,
    scenes: list[dict],
    duration_s: float,
    fps: float,
    count: int,
    min_gap_s: float,
) -> list[float]:
    """Harder raw baseline: scene starts plus globally strongest changes."""
    if count <= 0:
        return []
    starts = [float(scene["start_s"]) for scene in scenes]
    if count <= len(starts):
        return scene_start_fill_times(scenes, duration_s, count)

    top_pool = ranked_clustered_top_signal_times(
        video, fps, max(count * 3, count + len(starts)), min_gap_s
    )
    selected: list[float] = []
    gap = max(min_gap_s, 0.001)
    for t in starts:
        if all(abs(t - existing) >= gap for existing in selected):
            selected.append(t)
        if len(selected) >= count:
            return sorted(selected)
    for t in top_pool:
        if all(abs(t - existing) >= gap for existing in selected):
            selected.append(t)
        if len(selected) >= count:
            return sorted(selected)
    for t in uniform_times(duration_s, count):
        if all(abs(t - existing) >= gap for existing in selected):
            selected.append(t)
        if len(selected) >= count:
            break
    return sorted(selected[:count])


def event_recall(times: list[float], events: list[dict], tolerance_s: float) -> tuple[float, list[int]]:
    hits = []
    for event in events:
        ok = any(
            event["start_s"] - tolerance_s <= t <= event["end_s"] + tolerance_s
            for t in times
        )
        if ok:
            hits.append(event["id"])
    return (len(hits) / len(events) if events else 1.0), hits


def scene_coverage(times: list[float], scenes: list[dict]) -> float:
    if not scenes:
        return 1.0
    covered = 0
    for scene in scenes:
        if any(scene["start_s"] <= t < scene["end_s"] for t in times):
            covered += 1
    return covered / len(scenes)


def cadence_score(times: list[float], duration_s: float, target_gap_s: float) -> float:
    if not times:
        return 0.0
    ordered = sorted(times)
    gaps = [ordered[0]]
    gaps.extend(b - a for a, b in zip(ordered, ordered[1:]))
    gaps.append(max(0.0, duration_s - ordered[-1]))
    max_gap = max(gaps) if gaps else duration_s
    return math.exp(-max(0.0, max_gap - target_gap_s) / max(target_gap_s, 0.1))


def score_method(name: str, times: list[float], truth: dict, tokens: int, target_gap_s: float, tolerance_s: float) -> dict:
    recall, hits = event_recall(times, truth["events"], tolerance_s)
    scenes = scene_coverage(times, truth["scenes"])
    cadence = cadence_score(times, truth["duration_s"], target_gap_s)
    # Needle-event recall dominates. Cadence and scene coverage matter, but they
    # cannot rescue a selector that misses the decisive sub-second evidence.
    utility = 0.80 * recall + 0.12 * scenes + 0.08 * cadence
    return {
        "name": name,
        "frame_count": len(times),
        "tokens": int(tokens),
        "event_recall": round(recall, 4),
        "event_hits": hits,
        "scene_coverage": round(scenes, 4),
        "cadence_score": round(cadence, 4),
        "evidence_utility": round(utility, 4),
        "utility_per_10k_tokens": round((utility * 10000) / max(tokens, 1), 4),
    }


def packaged_selector_tokens(
    frame_count: int,
    detail_top_k: int,
    width: int,
    height: int,
    vision_tier: str,
    grid_cols: int,
    grid_rows: int,
    text_tokens: int,
) -> int:
    sheets = math.ceil(frame_count / max(1, grid_cols * grid_rows))
    return (
        sheets * grid_tokens(grid_cols, grid_rows, 512, 310, tier=vision_tier)
        + min(frame_count, detail_top_k) * image_tokens(width, height, tier=vision_tier)
        + text_tokens
    )


def build_markdown(report: dict) -> str:
    lines = [
        "# Morphena Selector Benchmark",
        "",
        f"Scenario: `{report['scenario']}`",
        f"Pass: `{report['ok']}`",
        "",
        "## Gates",
    ]
    for gate in report["gates"]:
        lines.append(f"- {gate['name']}: {gate['value']} >= {gate['target']} -> {gate['ok']}")
    lines += ["", "## Results"]
    for result in report["results"]:
        lines.append(
            f"- {result['name']}: utility {result['evidence_utility']}, "
            f"tokens {result['tokens']}, efficiency {result['utility_per_10k_tokens']}, "
            f"event recall {result['event_recall']}"
        )
    quality = report.get("frameforge_quality", {})
    lines += [
        "",
        "## Morphena Quality",
        f"- Coverage score: {quality.get('coverage_score')}",
        f"- Evidence readiness score: {quality.get('evidence_readiness_score')}",
        f"- Salience capture score: {quality.get('salience_capture_score')}",
        f"- Salience recall: {quality.get('salience_recall')}",
        f"- Salience mass capture: {quality.get('salience_mass_capture')}",
        f"- State observability score: {quality.get('state_observability_score')}",
        f"- Signal capture: {quality.get('signal_capture')}",
        f"- Unobserved signal mass: {quality.get('unobserved_signal_mass')}",
        "",
        "## Interpretation",
        "- `every_frame_raw` is the quality upper bound and token-cost lower bound failure case.",
        "- `one_fps_raw` represents common uniform video sampling.",
        "- `uniform_budget_raw` controls for frame count without adaptive selection.",
        "- `scene_start_fill_raw` controls for structural sampling without event salience.",
        "- `global_top_change_raw` is a strong raw-frame competitor that scans all frames and keeps the largest visual changes.",
        "- `scene_change_hybrid_raw` is a harder raw competitor: scene starts plus globally strongest changes.",
        "- `uniform_budget_packaged` is an ablation: Morphena packaging without Morphena selection.",
        "- `global_top_change_packaged` is an upper-bound ablation using Morphena packaging with a global-change selector; it is reported, not used as an external raw-baseline gate.",
    ]
    return "\n".join(lines)


def main() -> int:
    ap = argparse.ArgumentParser(description="Benchmark Morphena selection against baselines.")
    ap.add_argument("--work-dir", default="frame-forge-runs/selector-benchmark")
    ap.add_argument("--budget", type=int, default=32)
    ap.add_argument("--detail-top-k", type=int, default=0)
    ap.add_argument("--grid-cols", type=int, default=8)
    ap.add_argument("--grid-rows", type=int, default=4)
    ap.add_argument("--vision-tier", default="standard", choices=["standard", "high"])
    ap.add_argument("--target-gap", type=float, default=3.0)
    ap.add_argument("--event-tolerance", type=float, default=0.08)
    ap.add_argument("--min-efficiency-lift", type=float, default=5.0)
    ap.add_argument("--min-hard-baseline-lift", type=float, default=10.0)
    ap.add_argument("--min-token-lift", type=float, default=10.0)
    ap.add_argument("--min-event-recall", type=float, default=0.85)
    args = ap.parse_args()

    work = ensure_dir(args.work_dir)
    video = work / "needle_events_90s.mp4"
    run_dir = work / "frameforge_run"
    truth = make_needle_video(video)
    write_json(truth, work / "ground_truth.json")

    run([
        sys.executable, str(HERE / "run_pipeline.py"), str(video),
        "--run-dir", str(run_dir),
        "--budget", str(args.budget),
        "--detail-top-k", str(args.detail_top_k),
        "--grid-cols", str(args.grid_cols),
        "--grid-rows", str(args.grid_rows),
        "--coverage-max-gap", str(args.target_gap),
        "--min-gap", "0.100",
        "--max-refine-passes", "3",
        "--no-refine",
        "--qa-min-coverage", "45.0",
        "--no-transcript",
        "--vision-tier", args.vision_tier,
        "--preset", "analysis",
        "--expected-result", "benchmark: capture short needle events with minimal Claude visual tokens",
    ])

    keyframes = read_json(run_dir / "keyframes.json")
    coverage = read_json(run_dir / "coverage.json")
    token_report = read_json(run_dir / "package" / "token_report.json")
    ff_times = [float(kf["timestamp_s"]) for kf in keyframes["keyframes"]]
    source_tokens = image_tokens(truth["width"], truth["height"], tier=args.vision_tier)
    frameforge_tokens = int(token_report["package"]["package_total_tokens"])
    package_text_tokens = int(token_report["package"].get("text_tokens") or 0)

    uniform_budget = uniform_times(truth["duration_s"], len(ff_times))
    one_fps = one_fps_times(truth["duration_s"])
    scene_fill = scene_start_fill_times(truth["scenes"], truth["duration_s"], len(ff_times))
    every_frame = [i / truth["fps"] for i in range(truth["frame_count"])]
    top_change = clustered_top_signal_times(video, truth["fps"], len(ff_times), min_gap_s=0.35)
    scene_change_hybrid = scene_change_hybrid_times(
        video, truth["scenes"], truth["duration_s"], truth["fps"], len(ff_times), min_gap_s=0.35
    )

    results = [
        score_method("frameforge", ff_times, truth, frameforge_tokens, args.target_gap, args.event_tolerance),
        score_method("every_frame_raw", every_frame, truth, truth["frame_count"] * source_tokens, args.target_gap, args.event_tolerance),
        score_method("one_fps_raw", one_fps, truth, len(one_fps) * source_tokens, args.target_gap, args.event_tolerance),
        score_method("uniform_budget_raw", uniform_budget, truth, len(uniform_budget) * source_tokens, args.target_gap, args.event_tolerance),
        score_method("scene_start_fill_raw", scene_fill, truth, len(scene_fill) * source_tokens, args.target_gap, args.event_tolerance),
        score_method("global_top_change_raw", top_change, truth, len(top_change) * source_tokens, args.target_gap, args.event_tolerance),
        score_method("scene_change_hybrid_raw", scene_change_hybrid, truth, len(scene_change_hybrid) * source_tokens, args.target_gap, args.event_tolerance),
        score_method(
            "uniform_budget_packaged",
            uniform_budget,
            truth,
            packaged_selector_tokens(
                len(uniform_budget), args.detail_top_k, truth["width"], truth["height"],
                args.vision_tier, args.grid_cols, args.grid_rows, package_text_tokens
            ),
            args.target_gap,
            args.event_tolerance,
        ),
        score_method(
            "global_top_change_packaged",
            top_change,
            truth,
            packaged_selector_tokens(
                len(top_change), args.detail_top_k, truth["width"], truth["height"],
                args.vision_tier, args.grid_cols, args.grid_rows, package_text_tokens
            ),
            args.target_gap,
            args.event_tolerance,
        ),
    ]
    by_name = {r["name"]: r for r in results}
    ff_eff = by_name["frameforge"]["utility_per_10k_tokens"]
    one_fps_eff = max(by_name["one_fps_raw"]["utility_per_10k_tokens"], 0.0001)
    every_frame_eff = max(by_name["every_frame_raw"]["utility_per_10k_tokens"], 0.0001)
    token_lift = by_name["every_frame_raw"]["tokens"] / max(frameforge_tokens, 1)
    efficiency_lift_vs_1fps = ff_eff / one_fps_eff
    efficiency_lift_vs_every = ff_eff / every_frame_eff
    uniform_eff = max(by_name["uniform_budget_raw"]["utility_per_10k_tokens"], 0.0001)
    top_change_eff = max(by_name["global_top_change_raw"]["utility_per_10k_tokens"], 0.0001)
    hybrid_eff = max(by_name["scene_change_hybrid_raw"]["utility_per_10k_tokens"], 0.0001)
    efficiency_lift_vs_uniform = ff_eff / uniform_eff
    efficiency_lift_vs_top_change = ff_eff / top_change_eff
    efficiency_lift_vs_hybrid = ff_eff / hybrid_eff

    gates = [
        {
            "name": "event_recall",
            "value": by_name["frameforge"]["event_recall"],
            "target": args.min_event_recall,
            "ok": by_name["frameforge"]["event_recall"] >= args.min_event_recall,
        },
        {
            "name": "efficiency_lift_vs_1fps_raw",
            "value": round(efficiency_lift_vs_1fps, 2),
            "target": args.min_efficiency_lift,
            "ok": efficiency_lift_vs_1fps >= args.min_efficiency_lift,
        },
        {
            "name": "efficiency_lift_vs_uniform_budget_raw",
            "value": round(efficiency_lift_vs_uniform, 2),
            "target": args.min_hard_baseline_lift,
            "ok": efficiency_lift_vs_uniform >= args.min_hard_baseline_lift,
        },
        {
            "name": "efficiency_lift_vs_global_top_change_raw",
            "value": round(efficiency_lift_vs_top_change, 2),
            "target": args.min_hard_baseline_lift,
            "ok": efficiency_lift_vs_top_change >= args.min_hard_baseline_lift,
        },
        {
            "name": "efficiency_lift_vs_scene_change_hybrid_raw",
            "value": round(efficiency_lift_vs_hybrid, 2),
            "target": args.min_hard_baseline_lift,
            "ok": efficiency_lift_vs_hybrid >= args.min_hard_baseline_lift,
        },
        {
            "name": "efficiency_lift_vs_every_frame_raw",
            "value": round(efficiency_lift_vs_every, 2),
            "target": args.min_efficiency_lift,
            "ok": efficiency_lift_vs_every >= args.min_efficiency_lift,
        },
        {
            "name": "token_lift_vs_every_frame_raw",
            "value": round(token_lift, 2),
            "target": args.min_token_lift,
            "ok": token_lift >= args.min_token_lift,
        },
    ]
    report = {
        "scenario": truth["scenario"],
        "work_dir": str(work),
        "frameforge_run": str(run_dir),
        "ground_truth": str(work / "ground_truth.json"),
        "vision_tier": args.vision_tier,
        "frameforge_quality": {
            "coverage_score": coverage.get("coverage_score"),
            "evidence_readiness_score": coverage.get("evidence_readiness_score"),
            "salience_capture_score": coverage.get("component_scores", {}).get("salience_capture_score"),
            "salience_recall": coverage.get("selection_audit", {}).get("salience", {}).get("recall"),
            "salience_mass_capture": coverage.get("selection_audit", {}).get("salience", {}).get("mass_capture"),
            "state_observability_score": coverage.get("component_scores", {}).get("state_observability_score"),
            "signal_capture": coverage.get("selection_audit", {}).get("observability", {}).get("signal_capture"),
            "unobserved_signal_mass": coverage.get("selection_audit", {}).get("observability", {}).get("unobserved_signal_mass"),
        },
        "thresholds": {
            "min_efficiency_lift": args.min_efficiency_lift,
            "min_hard_baseline_lift": args.min_hard_baseline_lift,
            "min_token_lift": args.min_token_lift,
            "min_event_recall": args.min_event_recall,
        },
        "results": results,
        "gates": gates,
        "ok": all(g["ok"] for g in gates),
    }
    write_json(report, work / "benchmark_report.json")
    (work / "benchmark_report.md").write_text(build_markdown(report), encoding="utf-8")

    print("[benchmark_selectors] results")
    for result in results:
        print(
            f"  {result['name']}: recall={result['event_recall']} "
            f"tokens={result['tokens']} eff={result['utility_per_10k_tokens']}"
        )
    print(f"[benchmark_selectors] lift vs 1fps raw: {efficiency_lift_vs_1fps:.2f}x")
    print(f"[benchmark_selectors] lift vs uniform raw: {efficiency_lift_vs_uniform:.2f}x")
    print(f"[benchmark_selectors] lift vs global top-change raw: {efficiency_lift_vs_top_change:.2f}x")
    print(f"[benchmark_selectors] lift vs scene+change hybrid raw: {efficiency_lift_vs_hybrid:.2f}x")
    print(f"[benchmark_selectors] token lift vs every-frame raw: {token_lift:.2f}x")
    print(f"[benchmark_selectors] -> {work / 'benchmark_report.json'}")
    return 0 if report["ok"] else 2


if __name__ == "__main__":
    raise SystemExit(main())
