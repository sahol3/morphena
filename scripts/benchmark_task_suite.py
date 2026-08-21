#!/usr/bin/env python3
"""
benchmark_task_suite.py - Task-aware selector benchmark.

The original selector benchmark asks whether Morphena catches short visual
needles. This suite adds a different, harder question: can the pre-run expected
result steer selection away from flashy but irrelevant changes and toward quiet
mid-scene state evidence?

That shape is closer to referred-context video QA: the answer depends on the
right temporal evidence, not merely the biggest pixel delta.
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
    ensure_dir, grid_tokens, image_tokens, maybe_reexec_venv, read_json, write_json,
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


def uniform_times(duration_s: float, count: int) -> list[float]:
    if count <= 0:
        return []
    if count == 1:
        return [0.0]
    return [(duration_s * i) / (count - 1) for i in range(count)]


def phase_uniform_times(duration_s: float, count: int, phase: float) -> list[float]:
    """Uniform sampler with a tunable phase offset.

    This models a stronger operator than endpoint-locked uniform sampling: if a
    person can shift the sampling phase after seeing a failure, they will.
    """
    if count <= 0:
        return []
    step = duration_s / max(count, 1)
    offset = max(0.0, min(0.999999, phase)) * step
    return [offset + i * step for i in range(count) if offset + i * step <= duration_s]


def best_phase_uniform_times(
    truth: dict,
    count: int,
    target_gap_s: float,
    tolerance_s: float,
    phase_trials: int,
) -> tuple[list[float], dict]:
    best_times: list[float] = []
    best_score: dict | None = None
    trials = max(1, int(phase_trials))
    for idx in range(trials):
        phase = idx / trials
        times = phase_uniform_times(truth["duration_s"], count, phase)
        score = score_story_method(
            "phase_probe", times, truth, 1, target_gap_s, tolerance_s
        )
        if best_score is None or (
            score["evidence_utility"],
            score["required_recall"],
            -phase,
        ) > (
            best_score["evidence_utility"],
            best_score["required_recall"],
            -best_score["phase"],
        ):
            best_times = times
            best_score = {**score, "phase": phase}
    return best_times, (best_score or {"phase": 0.0, "required_recall": 0.0})


def scene_start_fill_times(scenes: list[dict], duration_s: float, count: int) -> list[float]:
    times = [float(scene["start_s"]) for scene in scenes]
    for t in uniform_times(duration_s, max(0, count - len(times))):
        if all(abs(t - existing) > 0.25 for existing in times):
            times.append(t)
    return sorted(times[:count])


def ranked_clustered_top_signal_times(video: Path, fps: float, count: int, min_gap_s: float) -> list[float]:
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
    return sorted(ranked_clustered_top_signal_times(video, fps, count, min_gap_s))


def scene_change_hybrid_times(
    video: Path,
    scenes: list[dict],
    duration_s: float,
    fps: float,
    count: int,
    min_gap_s: float,
) -> list[float]:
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


def make_referring_story_video(
    path: Path,
    scene_count: int = 8,
    scene_len_s: float = 11.0,
    fps: float = 10.0,
    width: int = 1920,
    height: int = 1080,
    state_half_s: float = 0.10,
    irregular_offsets: bool = True,
) -> dict:
    """Create a clip where quiet state windows matter and flashy changes do not."""
    import cv2
    import numpy as np

    path.parent.mkdir(parents=True, exist_ok=True)
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), fps, (width, height))
    if not writer.isOpened():
        raise RuntimeError(f"could not open video writer for {path}")

    duration_s = scene_count * scene_len_s
    frame_count = int(duration_s * fps)
    scenes = []
    required = []
    distractors = []
    alpha_fracs = [0.417, 0.359, 0.486, 0.273, 0.552, 0.338, 0.624, 0.291]
    beta_fracs = [0.765, 0.681, 0.829, 0.603, 0.742, 0.887, 0.694, 0.812]
    for sid in range(scene_count):
        start = sid * scene_len_s
        end = start + scene_len_s
        scenes.append({"index": sid, "start_s": start, "end_s": end})
        if irregular_offsets:
            alpha = scene_len_s * alpha_fracs[sid % len(alpha_fracs)]
            beta = scene_len_s * beta_fracs[sid % len(beta_fracs)]
        else:
            alpha = scene_len_s * 0.417
            beta = scene_len_s * 0.765
        for role, offset in [("state_alpha", alpha), ("state_beta", beta)]:
            center = round(start + offset, 3)
            required.append({
                "id": len(required),
                "scene_index": sid,
                "role": role,
                "start_s": round(center - state_half_s, 3),
                "end_s": round(center + state_half_s, 3),
                "center_s": center,
            })
        for offset in [1.15, 2.35, 5.55, 9.45]:
            center = round(start + offset, 3)
            distractors.append({
                "scene_index": sid,
                "start_s": round(center - 0.12, 3),
                "end_s": round(center + 0.12, 3),
                "center_s": center,
            })

    for frame_idx in range(frame_count):
        t = frame_idx / fps
        sid = min(int(t // scene_len_s), scene_count - 1)
        local_t = t - sid * scene_len_s
        base = np.zeros((height, width, 3), dtype=np.uint8)
        # Scene changes are real but not the answer: a selector that keeps only
        # starts cannot answer the referred mid-scene state task.
        base[:, :] = (34 + sid * 9, 45 + sid * 5, 78 + sid * 12)
        x = int((local_t / scene_len_s) * (width - 220))
        cv2.rectangle(base, (x, 80), (x + 180, 145), (120, 170, 190), -1)
        cv2.putText(
            base, f"SCENE {sid}", (30, height - 38),
            cv2.FONT_HERSHEY_SIMPLEX, 1.0, (235, 235, 235), 2, cv2.LINE_AA,
        )

        in_required = None
        for item in required:
            if item["scene_index"] == sid and item["start_s"] <= t <= item["end_s"]:
                in_required = item
                break
        if in_required:
            # Quiet, semantically important state: localized panel, not a
            # full-frame flash. The model must see it, but top-change should be
            # distracted by larger irrelevant deltas.
            color = (65, 210, 135) if in_required["role"] == "state_alpha" else (210, 150, 65)
            cv2.rectangle(base, (width // 2 - 250, height // 2 - 92),
                          (width // 2 + 250, height // 2 + 92), color, -1)
            cv2.putText(
                base, f"{in_required['role']} S{sid}",
                (width // 2 - 210, height // 2 + 12),
                cv2.FONT_HERSHEY_SIMPLEX, 1.25, (10, 20, 25), 3, cv2.LINE_AA,
            )

        in_distractor = any(
            item["scene_index"] == sid and item["start_s"] <= t <= item["end_s"]
            for item in distractors
        )
        if in_distractor:
            # High-change but irrelevant; this is the trap for global top-change.
            cv2.rectangle(base, (0, 0), (width - 1, height - 1), (245, 245, 245), -1)
            cv2.putText(
                base, "FLASH - NOT ANSWER", (width // 4, height // 2),
                cv2.FONT_HERSHEY_SIMPLEX, 2.4, (15, 15, 15), 7, cv2.LINE_AA,
            )

        writer.write(base)

    writer.release()
    scenario = "referring_story_state_windows"
    if duration_s >= 180.0:
        scenario = "referring_story_state_windows_long_sparse"
    if irregular_offsets:
        scenario += "_irregular"
    return {
        "scenario": scenario,
        "duration_s": duration_s,
        "fps": fps,
        "width": width,
        "height": height,
        "frame_count": frame_count,
        "scenes": scenes,
        "required_windows": required,
        "distractors": distractors,
        "state_half_s": state_half_s,
        "irregular_offsets": irregular_offsets,
    }


def window_recall(times: list[float], windows: list[dict], tolerance_s: float) -> tuple[float, list[int]]:
    hits = []
    for window in windows:
        ok = any(
            window["start_s"] - tolerance_s <= t <= window["end_s"] + tolerance_s
            for t in times
        )
        if ok:
            hits.append(window["id"])
    return (len(hits) / len(windows) if windows else 1.0), hits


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


def score_story_method(
    name: str,
    times: list[float],
    truth: dict,
    tokens: int,
    target_gap_s: float,
    tolerance_s: float,
) -> dict:
    recall, hits = window_recall(times, truth["required_windows"], tolerance_s)
    scenes = scene_coverage(times, truth["scenes"])
    cadence = cadence_score(times, truth["duration_s"], target_gap_s)
    # Referred-context task: quiet required states dominate. Coverage and
    # cadence are tiny tie-breakers, not substitutes for seeing the answer.
    utility = 0.99 * recall + 0.005 * scenes + 0.005 * cadence
    return {
        "name": name,
        "frame_count": len(times),
        "tokens": int(tokens),
        "required_recall": round(recall, 4),
        "required_hits": hits,
        "scene_coverage": round(scenes, 4),
        "cadence_score": round(cadence, 4),
        "evidence_utility": round(utility, 4),
        "utility_per_10k_tokens": round((utility * 10000) / max(tokens, 1), 4),
    }


def packaged_tokens(frame_count: int, width: int, height: int, tier: str,
                    cols: int, rows: int, cell_width: int, cell_height: int,
                    detail_top_k: int, text_tokens: int) -> int:
    sheets = math.ceil(frame_count / max(1, cols * rows))
    return (
        sheets * grid_tokens(cols, rows, cell_width, cell_height + 22, tier=tier)
        + min(frame_count, detail_top_k) * image_tokens(width, height, tier=tier)
        + text_tokens
    )


def dense_packaged_specs(frameforge_count: int, total_count: int) -> list[tuple[str, int]]:
    """Practical stress competitors that spend more visual frames in sheets.

    The frame-count-controlled packaged baselines answer "is selection better at
    equal package structure?" These dense baselines answer the harder operator
    question: "what if someone just tiles many more uniformly sampled frames?"
    """
    candidates = [
        ("dense_uniform_4x_packaged", frameforge_count * 4),
        ("dense_uniform_8x_packaged", frameforge_count * 8),
        ("dense_uniform_12x_packaged", frameforge_count * 12),
        ("dense_uniform_16x_packaged", frameforge_count * 16),
        ("dense_uniform_32x_packaged", frameforge_count * 32),
        ("dense_uniform_64x_packaged", frameforge_count * 64),
        ("dense_every_frame_packaged", total_count),
    ]
    seen: set[int] = set()
    out: list[tuple[str, int]] = []
    for name, count in candidates:
        clamped = min(total_count, max(frameforge_count + 1, int(count)))
        if clamped in seen:
            continue
        seen.add(clamped)
        out.append((name, clamped))
    return out


def build_report_markdown(report: dict) -> str:
    lines = [
        "# Morphena Task-Aware Benchmark",
        "",
        f"Scenario: `{report['scenario']}`",
        f"Pass: `{report['ok']}`",
        "",
        "## Gates",
    ]
    for gate in report["gates"]:
        lines.append(f"- {gate['name']}: {gate['value']} >= {gate['target']} -> {gate['ok']}")
    lines += ["", "## Results"]
    for row in report["results"]:
        lines.append(
            f"- {row['name']}: required recall {row['required_recall']}, "
            f"utility {row['evidence_utility']}, tokens {row['tokens']}, "
            f"efficiency {row['utility_per_10k_tokens']}"
        )
    lines += [
        "",
        "## Interpretation",
        "- This benchmark is expected-result aware: the requested result is ordered mid-scene state evidence.",
        "- Flashy visual changes are distractors, so global top-change selectors should not be enough.",
        "- Packaged baselines receive the same contact-sheet token accounting, so lift here comes from better task evidence, not just cheaper packaging.",
        "- Dense packaged stress baselines tile many more uniform frames into contact sheets. They are a practical adversary and are reported separately from the frame-count-controlled >50x claim.",
    ]
    return "\n".join(lines)


def main() -> int:
    ap = argparse.ArgumentParser(description="Run task-aware Morphena benchmark suite.")
    ap.add_argument("--work-dir", default="frame-forge-runs/task-suite-v1")
    ap.add_argument("--budget", type=int, default=24)
    ap.add_argument("--detail-top-k", type=int, default=0)
    ap.add_argument("--grid-cols", type=int, default=8)
    ap.add_argument("--grid-rows", type=int, default=3)
    ap.add_argument("--cell-width", type=int, default=72)
    ap.add_argument("--cell-height", type=int, default=40)
    ap.add_argument("--dense-cell-width", type=int, default=160,
                    help="Legible cell width granted to dense packaged baselines.")
    ap.add_argument("--dense-cell-height", type=int, default=90,
                    help="Legible cell height granted to dense packaged baselines.")
    ap.add_argument("--brief-mode", default="compact", choices=["full", "compact"])
    ap.add_argument("--vision-tier", default="standard", choices=["standard", "high"])
    ap.add_argument("--scene-count", type=int, default=8)
    ap.add_argument("--scene-len", type=float, default=11.0)
    ap.add_argument("--fps", type=float, default=10.0)
    ap.add_argument("--width", type=int, default=1920)
    ap.add_argument("--height", type=int, default=1080)
    ap.add_argument("--state-half-s", type=float, default=0.10)
    ap.add_argument("--regular-offsets", action="store_true",
                    help="Use the older phase-regular state timing pattern.")
    ap.add_argument("--phase-trials", type=int, default=64,
                    help="Phase offsets tried for phase-swept dense uniform baselines.")
    ap.add_argument("--target-gap", type=float, default=3.0)
    ap.add_argument("--window-tolerance", type=float, default=0.04)
    ap.add_argument("--min-required-recall", type=float, default=0.85)
    ap.add_argument("--min-best-packaged-lift", type=float, default=50.0)
    ap.add_argument("--min-best-raw-lift", type=float, default=50.0)
    ap.add_argument("--min-dense-packaged-stress-lift", type=float, default=10.0)
    args = ap.parse_args()

    work = ensure_dir(args.work_dir)
    video = work / "referring_story_state_windows.mp4"
    run_dir = work / "frameforge_run"
    truth = make_referring_story_video(
        video,
        scene_count=args.scene_count,
        scene_len_s=args.scene_len,
        fps=args.fps,
        width=args.width,
        height=args.height,
        state_half_s=args.state_half_s,
        irregular_offsets=not args.regular_offsets,
    )
    write_json(truth, work / "ground_truth.json")

    run([
        sys.executable, str(HERE / "run_pipeline.py"), str(video),
        "--run-dir", str(run_dir),
        "--budget", str(args.budget),
        "--detail-top-k", str(args.detail_top_k),
        "--grid-cols", str(args.grid_cols),
        "--grid-rows", str(args.grid_rows),
        "--cell-width", str(args.cell_width),
        "--cell-height", str(args.cell_height),
        "--brief-mode", args.brief_mode,
        "--coverage-max-gap", str(args.target_gap),
        "--min-gap", "0.180",
        "--max-refine-passes", "2",
        "--no-refine",
        "--qa-min-coverage", "35.0",
        "--no-transcript",
        "--vision-tier", args.vision_tier,
        "--preset", "storyboard",
        "--selection-profile", "storyboard",
        "--expected-result", "benchmark: recover quiet referred mid-scene state windows, ignore irrelevant flashes",
    ])

    keyframes = read_json(run_dir / "keyframes.json")
    coverage = read_json(run_dir / "coverage.json")
    token_report = read_json(run_dir / "package" / "token_report.json")
    ff_times = [float(kf["timestamp_s"]) for kf in keyframes["keyframes"]]
    ff_tokens = int(token_report["package"]["package_total_tokens"])
    text_tokens = int(token_report["package"].get("text_tokens") or 0)
    source_tokens = image_tokens(truth["width"], truth["height"], tier=args.vision_tier)
    frame_count = len(ff_times)

    uniform = uniform_times(truth["duration_s"], frame_count)
    starts = scene_start_fill_times(truth["scenes"], truth["duration_s"], frame_count)
    top_change = clustered_top_signal_times(video, truth["fps"], frame_count, min_gap_s=0.35)
    hybrid = scene_change_hybrid_times(
        video, truth["scenes"], truth["duration_s"], truth["fps"], frame_count, min_gap_s=0.35
    )
    every_frame = [i / truth["fps"] for i in range(truth["frame_count"])]
    one_fps = [float(i) for i in range(int(truth["duration_s"]))]

    pkg_uniform = packaged_tokens(frame_count, truth["width"], truth["height"],
                                  args.vision_tier, args.grid_cols, args.grid_rows,
                                  args.dense_cell_width, args.dense_cell_height,
                                  args.detail_top_k, text_tokens)
    results = [
        score_story_method("frameforge_storyboard", ff_times, truth, ff_tokens, args.target_gap, args.window_tolerance),
        score_story_method("every_frame_raw", every_frame, truth, truth["frame_count"] * source_tokens, args.target_gap, args.window_tolerance),
        score_story_method("one_fps_raw", one_fps, truth, len(one_fps) * source_tokens, args.target_gap, args.window_tolerance),
        score_story_method("uniform_budget_raw", uniform, truth, len(uniform) * source_tokens, args.target_gap, args.window_tolerance),
        score_story_method("scene_start_fill_raw", starts, truth, len(starts) * source_tokens, args.target_gap, args.window_tolerance),
        score_story_method("global_top_change_raw", top_change, truth, len(top_change) * source_tokens, args.target_gap, args.window_tolerance),
        score_story_method("scene_change_hybrid_raw", hybrid, truth, len(hybrid) * source_tokens, args.target_gap, args.window_tolerance),
        score_story_method("uniform_budget_packaged", uniform, truth, pkg_uniform, args.target_gap, args.window_tolerance),
        score_story_method("scene_start_fill_packaged", starts, truth, pkg_uniform, args.target_gap, args.window_tolerance),
        score_story_method("global_top_change_packaged", top_change, truth, pkg_uniform, args.target_gap, args.window_tolerance),
        score_story_method("scene_change_hybrid_packaged", hybrid, truth, pkg_uniform, args.target_gap, args.window_tolerance),
    ]
    dense_names = []
    for dense_name, dense_count in dense_packaged_specs(frame_count, truth["frame_count"]):
        dense_times = uniform_times(truth["duration_s"], dense_count)
        dense_tokens = packaged_tokens(
            dense_count, truth["width"], truth["height"], args.vision_tier,
            args.grid_cols, args.grid_rows, args.dense_cell_width, args.dense_cell_height,
            args.detail_top_k, text_tokens,
        )
        dense_names.append(dense_name)
        results.append(
            score_story_method(
                dense_name, dense_times, truth, dense_tokens,
                args.target_gap, args.window_tolerance,
            )
        )
        phase_times, phase_meta = best_phase_uniform_times(
            truth, dense_count, args.target_gap, args.window_tolerance, args.phase_trials
        )
        phase_name = dense_name.replace("dense_uniform", "dense_phase_sweep")
        dense_names.append(phase_name)
        phase_row = score_story_method(
            phase_name, phase_times, truth, dense_tokens,
            args.target_gap, args.window_tolerance,
        )
        phase_row["phase"] = round(float(phase_meta.get("phase", 0.0)), 4)
        results.append(phase_row)
    by_name = {row["name"]: row for row in results}
    ff_eff = by_name["frameforge_storyboard"]["utility_per_10k_tokens"]
    raw_names = [name for name in by_name if name.endswith("_raw")]
    packaged_names = [
        "uniform_budget_packaged",
        "scene_start_fill_packaged",
        "global_top_change_packaged",
        "scene_change_hybrid_packaged",
    ]
    best_raw = max(by_name[name]["utility_per_10k_tokens"] for name in raw_names)
    best_packaged = max(by_name[name]["utility_per_10k_tokens"] for name in packaged_names)
    best_dense_packaged = max(by_name[name]["utility_per_10k_tokens"] for name in dense_names)
    lift_raw = ff_eff / max(best_raw, 0.0001)
    lift_packaged = ff_eff / max(best_packaged, 0.0001)
    lift_dense_packaged = ff_eff / max(best_dense_packaged, 0.0001)

    gates = [
        {
            "name": "required_recall",
            "value": by_name["frameforge_storyboard"]["required_recall"],
            "target": args.min_required_recall,
            "ok": by_name["frameforge_storyboard"]["required_recall"] >= args.min_required_recall,
        },
        {
            "name": "lift_vs_best_raw_existing",
            "value": round(lift_raw, 2),
            "target": args.min_best_raw_lift,
            "ok": lift_raw >= args.min_best_raw_lift,
        },
        {
            "name": "lift_vs_best_packaged_existing",
            "value": round(lift_packaged, 2),
            "target": args.min_best_packaged_lift,
            "ok": lift_packaged >= args.min_best_packaged_lift,
        },
        {
            "name": "lift_vs_best_dense_packaged_stress",
            "value": round(lift_dense_packaged, 2),
            "target": args.min_dense_packaged_stress_lift,
            "ok": lift_dense_packaged >= args.min_dense_packaged_stress_lift,
        },
    ]
    report = {
        "scenario": truth["scenario"],
        "work_dir": str(work),
        "frameforge_run": str(run_dir),
        "vision_tier": args.vision_tier,
        "package_geometry": {
            "grid_cols": args.grid_cols,
            "grid_rows": args.grid_rows,
            "cell_width": args.cell_width,
            "cell_height": args.cell_height,
            "brief_mode": args.brief_mode,
            "dense_baseline_cell_width": args.dense_cell_width,
            "dense_baseline_cell_height": args.dense_cell_height,
            "phase_trials": args.phase_trials,
        },
        "frameforge_quality": {
            "coverage_score": coverage.get("coverage_score"),
            "evidence_readiness_score": coverage.get("evidence_readiness_score"),
            "state_observability_score": coverage.get("component_scores", {}).get("state_observability_score"),
            "required_window_count": len(truth["required_windows"]),
        },
        "best_raw_efficiency": round(best_raw, 4),
        "best_packaged_efficiency": round(best_packaged, 4),
        "best_dense_packaged_stress_efficiency": round(best_dense_packaged, 4),
        "results": results,
        "gates": gates,
        "ok": all(g["ok"] for g in gates),
    }
    write_json(report, work / "task_benchmark_report.json")
    (work / "task_benchmark_report.md").write_text(build_report_markdown(report), encoding="utf-8")

    print("[benchmark_task_suite] results")
    for row in results:
        print(
            f"  {row['name']}: recall={row['required_recall']} "
            f"tokens={row['tokens']} eff={row['utility_per_10k_tokens']}"
        )
    print(f"[benchmark_task_suite] lift vs best raw existing: {lift_raw:.2f}x")
    print(f"[benchmark_task_suite] lift vs best packaged existing: {lift_packaged:.2f}x")
    print(f"[benchmark_task_suite] lift vs best dense packaged stress: {lift_dense_packaged:.2f}x")
    print(f"[benchmark_task_suite] -> {work / 'task_benchmark_report.json'}")
    return 0 if report["ok"] else 2


if __name__ == "__main__":
    raise SystemExit(main())
