#!/usr/bin/env python3
"""
run_pipeline.py - One-shot orchestrator for the full Morphena pipeline.

Runs the stages in order and writes everything under a single run directory:

    detect_scenes -> extract_keyframes -> motion_summary -> coverage_audit
                  -> suggest_highlights -> detail_dossier
                  -> transcribe_align (if audio / long video) -> build_package
                  -> build_model_context -> build_agent_memory

It picks sensible defaults based on the probed video (short clip vs long video)
and exposes the important knobs. For videos over the long-form threshold it
raises the keyframe budget and turns on transcription + sectioning automatically.

This is what the /frame-forge:analyze command and the video-ingest-plan skill
call. The output run directory's package.md + contact_sheets + detail_frames are
the artifacts you hand to Claude Opus for understanding and creative editing.

Usage:
    python run_pipeline.py INPUT.mp4 --run-dir runs/myclip \
        [--embed siglip] [--profile auto|short|long] [--budget N] \
        [--no-transcript] [--whisper-model small]
"""

from __future__ import annotations

import argparse
import subprocess
import sys
import math
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from lib.common import (  # noqa: E402
    maybe_reexec_venv, probe_video, ensure_dir, write_json, read_json,
    image_tokens, grid_tokens,
)
from lib.control import load_control, control_value  # noqa: E402

maybe_reexec_venv(__file__)


LONG_FORM_THRESHOLD_S = 300.0  # 5 minutes


def plan_budget(
    meta, profile, scenes, grid_cols, grid_rows, cell_width, cell_height,
    detail_top_k, target_tokens, vision_tier,
):
    """Choose a keyframe budget from duration, scenes, and package token math."""
    scene_count = max(1, len(scenes))
    if profile == "long":
        profile_cap = 420
        duration_floor = max(120, int(meta.duration_s / 3))
        token_target = target_tokens or 90_000
        text_reserve = 12_000
    else:
        profile_cap = 180
        duration_floor = max(40, int(meta.duration_s / 1.5))
        token_target = target_tokens or 32_000
        text_reserve = 5_000

    scene_floor = scene_count * 2
    sqrt_motion_prior = int(((meta.duration_s * (meta.fps or 30.0)) ** 0.5) * 3.0)
    raw_budget = min(profile_cap, max(duration_floor, scene_floor, sqrt_motion_prior))

    label_h = 22
    sheet_tokens = grid_tokens(grid_cols, grid_rows, cell_width, cell_height + label_h, tier=vision_tier)
    frame_tokens = image_tokens(meta.width, meta.height, tier=vision_tier)
    detail_tokens = min(detail_top_k, raw_budget) * frame_tokens
    usable_for_sheets = max(sheet_tokens, token_target - detail_tokens - text_reserve)
    max_sheets = max(1, int(usable_for_sheets / max(sheet_tokens, 1)))
    token_budget = max(scene_count, max_sheets * grid_cols * grid_rows)
    final_budget = min(raw_budget, token_budget)

    return final_budget, {
        "profile_cap": profile_cap,
        "duration_floor": duration_floor,
        "scene_floor": scene_floor,
        "sqrt_motion_prior": sqrt_motion_prior,
        "raw_budget": raw_budget,
        "target_package_tokens": token_target,
        "vision_tier": vision_tier,
        "grid_cols": grid_cols,
        "grid_rows": grid_rows,
        "cell_width": cell_width,
        "cell_height": cell_height,
        "sheet_tokens": sheet_tokens,
        "detail_token_reserve": detail_tokens,
        "text_token_reserve": text_reserve,
        "token_limited_budget": token_budget,
        "final_budget": final_budget,
        "formula": (
            "min(profile_cap, max(duration_floor, 2*scene_count, "
            "3*sqrt(duration_s*fps)), token_limited_budget)"
        ),
    }


RUN_LOG_DIR: Path | None = None
VERBOSE_STAGES = False
STAGE_TAIL_LINES = 6


def run(cmd: list[str]) -> None:
    """Run one pipeline stage, echoing a short tail instead of the full log.

    Claude Code frequently drives this pipeline through its Bash tool, where
    every echoed line lands in the model's context. Whisper/ffmpeg stages emit
    thousands of lines with no decision value; the full output goes to
    <run_dir>/logs/<stage>.log and stays one Read away. Failures still print
    everything, and --verbose-stages restores the old behavior.
    """
    stage = Path(cmd[1]).stem if len(cmd) > 1 else Path(cmd[0]).stem
    print(f"\n$ {' '.join(cmd)}")
    result = subprocess.run(cmd, text=True, capture_output=True)

    log_path = None
    if RUN_LOG_DIR is not None:
        RUN_LOG_DIR.mkdir(parents=True, exist_ok=True)
        log_path = RUN_LOG_DIR / f"{stage}.log"
        with open(log_path, "a", encoding="utf-8") as f:
            f.write(f"$ {' '.join(cmd)}\n")
            if result.stdout:
                f.write(result.stdout)
            if result.stderr:
                f.write(result.stderr)

    if VERBOSE_STAGES or result.returncode != 0 or log_path is None:
        if result.stdout:
            print(result.stdout, end="")
        if result.stderr:
            print(result.stderr, end="", file=sys.stderr)
    else:
        for line in (result.stdout or "").strip().splitlines()[-STAGE_TAIL_LINES:]:
            print(line)
        print(f"  [full log: {log_path}]")

    if result.returncode != 0:
        raise subprocess.CalledProcessError(
            result.returncode, cmd, output=result.stdout, stderr=result.stderr
        )


def compute_gap_hints(keyframes_doc: dict, scenes_doc: dict, coverage_doc: dict,
                      limit: int = 12) -> list[int]:
    """Frame indices the next refinement pass should target.

    The audit already knows where the evidence holes are: the largest
    inter-keyframe gaps, scenes with no keyframe, and the observability
    blindspot windows. Refinement used to re-run blind with a bigger budget
    and hope density landed in the right places; these hints point the
    selector at the exact holes.
    """
    kfs = sorted(keyframes_doc.get("keyframes", []),
                 key=lambda k: int(k.get("frame_index", 0)))
    frames = [int(k["frame_index"]) for k in kfs]
    hints: list[int] = []

    spans = sorted(
        ((b - a, (a + b) // 2) for a, b in zip(frames, frames[1:]) if b - a > 1),
        reverse=True,
    )
    hints.extend(mid for _span, mid in spans[: max(1, limit // 2)])

    # Head and tail gaps count against max_gap in the audit but have no
    # keyframe pair, so the inter-keyframe scan above never sees them.
    n_frames = int(keyframes_doc.get("meta", {}).get("n_frames") or 0)
    if not n_frames and scenes_doc.get("scenes"):
        n_frames = max(int(s.get("end_frame", 0)) for s in scenes_doc["scenes"])
    if frames and n_frames:
        if frames[0] > 1:
            hints.append(frames[0] // 2)
        if n_frames - 1 - frames[-1] > 1:
            hints.append((frames[-1] + n_frames - 1) // 2)

    uncovered = set(coverage_doc.get("scene_coverage", {}).get("uncovered_scene_ids") or [])
    for scene in scenes_doc.get("scenes", []):
        if scene.get("index") in uncovered:
            hints.append((int(scene["start_frame"]) + int(scene["end_frame"])) // 2)

    observability = keyframes_doc.get("selection_audit", {}).get("observability", {})
    for window in observability.get("blindspot_windows", [])[:4]:
        if "peak_frame_index" in window:
            hints.append(int(window["peak_frame_index"]))

    seen: set[int] = set()
    ordered: list[int] = []
    for hint in hints:
        if hint not in seen:
            seen.add(hint)
            ordered.append(hint)
    return ordered[:limit]


def _observability_score(report: dict) -> float:
    return float(
        report.get("component_scores", {}).get("state_observability_score")
        or report.get("selection_audit", {}).get("observability", {}).get("observability_score")
        or 0.0
    )


def coverage_passed(report: dict, target: float, readiness_target: float = 0.0,
                    observability_target: float = 0.0) -> bool:
    score = float(report.get("coverage_score") or 0.0)
    readiness = float(report.get("evidence_readiness_score") or score)
    observability = _observability_score(report)
    flags = [
        str(flag) for flag in report.get("flags", [])
        if "passed" not in str(flag).lower()
    ]
    if score < target or flags:
        return False
    if readiness_target and readiness < readiness_target:
        return False
    if observability_target and observability < observability_target:
        return False
    return True


def refinement_reason(report: dict, target: float, readiness_target: float = 0.0,
                      observability_target: float = 0.0) -> str:
    score = float(report.get("coverage_score") or 0.0)
    readiness = float(report.get("evidence_readiness_score") or score)
    observability = _observability_score(report)
    flags = [
        str(flag) for flag in report.get("flags", [])
        if "passed" not in str(flag).lower()
    ]
    if score < target and flags:
        return f"coverage {score:.1f} below target {target:.1f}; flags: {'; '.join(flags)}"
    if score < target:
        return f"coverage {score:.1f} below target {target:.1f}"
    if flags:
        return f"coverage flags: {'; '.join(flags)}"
    if readiness_target and readiness < readiness_target:
        return f"readiness {readiness:.1f} below target {readiness_target:.1f}"
    if observability_target and observability < observability_target:
        return f"observability {observability:.1f} below target {observability_target:.1f}"
    if readiness_target and observability_target:
        return "coverage/readiness/observability target met"
    if readiness_target:
        return "coverage/readiness target met"
    if observability_target:
        return "coverage/observability target met"
    return "coverage target met"


def explicit_cli_dests(parser: argparse.ArgumentParser, argv: list[str]) -> set[str]:
    """Return argparse destinations the user explicitly set on the CLI."""
    option_map: dict[str, str] = {}
    for action in parser._actions:
        for option in action.option_strings:
            option_map[option] = action.dest

    explicit: set[str] = set()
    for token in argv:
        if not token.startswith("--"):
            continue
        option = token.split("=", 1)[0]
        dest = option_map.get(option)
        if dest:
            explicit.add(dest)
    return explicit


def apply_control(args, control: dict, preserve: set[str] | None = None) -> None:
    """Apply user-authored expected-results controls to argparse args."""
    preserve = preserve or set()
    sampling_map = {
        "budget": "budget",
        "target_package_tokens": "target_package_tokens",
        "coverage_max_gap_s": "coverage_max_gap",
        "coverage_target": "coverage_target",
        "readiness_target": "readiness_target",
        "observability_target": "observability_target",
        "qa_min_coverage": "qa_min_coverage",
        "max_refine_passes": "max_refine_passes",
        "refine_multiplier": "refine_multiplier",
        "min_gap_s": "min_gap",
        "grid_cols": "grid_cols",
        "grid_rows": "grid_rows",
        "cell_width": "cell_width",
        "cell_height": "cell_height",
        "detail_top_k": "detail_top_k",
        "brief_mode": "brief_mode",
        "vision_tier": "vision_tier",
        "selection_profile": "selection_profile",
        "detector": "detector",
        "scene_threshold": "scene_threshold",
        "min_scene_len_s": "min_scene_len",
        "embed": "embed",
    }
    sampling = control.get("controls", {}).get("sampling", {})
    for key, attr in sampling_map.items():
        value = sampling.get(key)
        if value not in (None, "") and attr not in preserve:
            setattr(args, attr, value)

    transcript = control.get("controls", {}).get("transcript", {})
    enabled = transcript.get("enabled", "auto")
    if isinstance(enabled, bool) and "no_transcript" not in preserve:
        args.no_transcript = not enabled
    if transcript.get("section_target_s") not in (None, "") and "section_target" not in preserve:
        args.section_target = transcript["section_target_s"]


def main() -> int:
    ap = argparse.ArgumentParser(description="Run the full Morphena pipeline.")
    ap.add_argument("input")
    ap.add_argument("--run-dir", required=True)
    ap.add_argument("--profile", default="auto", choices=["auto", "short", "long"])
    ap.add_argument("--embed", default="none", choices=["none", "clip", "siglip", "dino"])
    ap.add_argument("--control", default="",
                    help="Optional expected-results/control JSON created by init_control.py.")
    ap.add_argument("--preset", default="",
                    help="Control preset when no --control file is supplied.")
    ap.add_argument("--expected-result", default="",
                    help="Free-form expected result to embed in the run control contract.")
    ap.add_argument("--budget", type=int, default=0, help="0 = auto from profile.")
    ap.add_argument("--detector", default="auto",
                    choices=["content", "adaptive", "auto", "histogram"])
    ap.add_argument("--scene-threshold", type=float, default=27.0,
                    help="Scene detector threshold; higher means fewer cuts.")
    ap.add_argument("--min-scene-len", type=float, default=0.4,
                    help="Minimum scene length in seconds for detection.")
    ap.add_argument("--no-transcript", action="store_true")
    ap.add_argument("--whisper-model", default="small")
    ap.add_argument("--whisper-cpp-model", default="")
    ap.add_argument("--grid-cols", type=int, default=3)
    ap.add_argument("--grid-rows", type=int, default=3)
    ap.add_argument("--cell-width", type=int, default=512)
    ap.add_argument("--cell-height", type=int, default=288)
    ap.add_argument("--detail-top-k", type=int, default=8)
    ap.add_argument("--brief-mode", default="full", choices=["full", "compact"],
                    help="full = explanatory package.md; compact = vision-first low-text brief.")
    ap.add_argument("--vision-tier", default="standard", choices=["standard", "high"],
                    help="Claude vision token tier for package planning.")
    ap.add_argument("--no-detail-dossier", action="store_true",
                    help="Disable local visual evidence atom analysis.")
    ap.add_argument("--detail-ocr", default="auto", choices=["auto", "off", "tesseract"],
                    help="Detail dossier text detection strategy (requires tesseract).")
    ap.add_argument("--onnx-model", default="", help="Path to ONNX object detection model for semantic tags")
    ap.add_argument("--onnx-classes", default="", help="Path to classes.txt for ONNX model")
    ap.add_argument("--object-max-frames", type=int, default=8,
                    help="Max keyframes to run through optional OpenCV-DNN object probes.")
    ap.add_argument("--audio-profile", default="auto", choices=["auto", "off"],
                    help="Run lightweight audio RMS profiling when audio is present.")
    ap.add_argument("--spatial-reframe", default="off", choices=["off", "9:16"],
                    help="Emit reframe.json crop windows from motion center-of-mass.")

    # ------------------------------------------------------------------------
    # Pipeline limits
    # ------------------------------------------------------------------------
    ap.add_argument("--target-package-tokens", type=int, default=0,
                    help="0 = profile default; otherwise cap auto budget by token math.")
    ap.add_argument("--coverage-max-gap", type=float, default=0.0,
                    help="0 = profile default; preferred max seconds between keyframes.")
    ap.add_argument("--coverage-target", type=float, default=88.0,
                    help="Refine until coverage score reaches this target.")
    ap.add_argument("--readiness-target", type=float, default=0.0,
                    help="0 = disabled; otherwise refine until evidence readiness reaches this target.")
    ap.add_argument("--observability-target", type=float, default=0.0,
                    help="0 = disabled; otherwise refine until state observability reaches this target.")
    ap.add_argument("--qa-min-coverage", type=float, default=65.0,
                    help="Minimum acceptable coverage for final QA gate.")
    ap.add_argument("--max-refine-passes", type=int, default=2,
                    help="Additional bounded analysis passes when coverage is weak.")
    ap.add_argument("--refine-multiplier", type=float, default=1.45,
                    help="Budget growth factor per refinement pass.")
    ap.add_argument("--min-gap", type=float, default=0.25,
                    help="Initial minimum seconds between keyframes.")
    ap.add_argument("--selection-profile", default="balanced",
                    choices=["balanced", "event", "storyboard", "forensic"],
                    help="Selector objective tuned to the expected result.")
    ap.add_argument("--no-refine", action="store_true",
                    help="Disable automatic coverage-driven refinement.")
    ap.add_argument("--semantic-index", default="auto", choices=["auto", "on", "off"],
                    help="Vectorize keyframes+transcript for retrieval "
                         "(auto: videos >= 240s; needs open_clip_torch).")
    ap.add_argument("--verbose-stages", action="store_true",
                    help="Echo full stage stdout/stderr instead of a short "
                         "tail plus <run_dir>/logs/<stage>.log.")
    ap.add_argument("--section-target", type=float, default=90.0)
    args = ap.parse_args()
    explicit = explicit_cli_dests(ap, sys.argv[1:])

    control = load_control(args.control, args.preset, args.expected_result)
    if args.control or args.preset or args.expected_result:
        apply_control(args, control, preserve=explicit)

    meta = probe_video(args.input)
    if args.selection_profile == "forensic":
        if args.budget == 0:
            args.budget = int(meta.n_frames or 0)
        if "min_gap" not in explicit:
            args.min_gap = 0.0
        if "coverage_target" not in explicit:
            args.coverage_target = 100.0
        if "readiness_target" not in explicit:
            args.readiness_target = 100.0
        if "observability_target" not in explicit:
            args.observability_target = 100.0
        if "qa_min_coverage" not in explicit:
            args.qa_min_coverage = 100.0
    run_dir = ensure_dir(args.run_dir)
    global RUN_LOG_DIR, VERBOSE_STAGES
    RUN_LOG_DIR = run_dir / "logs"
    VERBOSE_STAGES = bool(getattr(args, "verbose_stages", False))
    control_path = run_dir / "control.json"
    write_json(control, control_path)

    profile = args.profile
    if profile == "auto":
        profile = "long" if meta.duration_s > LONG_FORM_THRESHOLD_S else "short"

    budget = args.budget
    budget_plan = {"mode": "manual", "final_budget": budget}

    want_transcript = (not args.no_transcript) and meta.has_audio

    print("=" * 64)
    print(f"Morphena pipeline")
    print(f"  input     : {args.input}")
    print(f"  duration  : {meta.duration_s:.1f}s  fps={meta.fps:.2f}  "
          f"{meta.width}x{meta.height}  audio={meta.has_audio}")
    print(f"  profile   : {profile}")
    print(f"  budget    : {'auto' if budget == 0 else budget} keyframes")
    print(f"  embed     : {args.embed}")
    print(f"  control   : {control.get('preset')} -> {control_path}")
    print(f"  transcript: {want_transcript}")
    print(f"  run dir   : {run_dir}")
    print("=" * 64)

    scenes_json = str(run_dir / "scenes.json")
    keyframes_json = str(run_dir / "keyframes.json")
    motion_json = str(run_dir / "motion.json")
    coverage_json = str(run_dir / "coverage.json")
    highlights_json = str(run_dir / "highlights.json")
    detail_json = str(run_dir / "detail_dossier.json")
    detail_md = str(run_dir / "detail_dossier.md")
    qa_json = str(run_dir / "qa_report.json")
    transcript_json = str(run_dir / "transcript.json")
    package_dir = str(run_dir / "package")

    # 1. Scene detection
    run([sys.executable, str(HERE / "detect_scenes.py"), args.input,
         "--out", scenes_json,
         "--detector", args.detector,
         "--threshold", str(args.scene_threshold),
         "--min-scene-len", str(args.min_scene_len)])

    scenes = read_json(scenes_json).get("scenes", [])
    if args.selection_profile == "forensic":
        budget_plan.update({
            "mode": "forensic_all_frames" if budget >= int(meta.n_frames or 0) else "forensic_manual",
            "final_budget": budget,
            "n_frames": int(meta.n_frames or 0),
            "formula": "n_frames when forensic selection is requested with auto budget",
        })
    elif budget == 0:
        budget, budget_plan = plan_budget(
            meta, profile, scenes, args.grid_cols, args.grid_rows,
            args.cell_width, args.cell_height,
            args.detail_top_k, args.target_package_tokens, args.vision_tier
        )
        budget_plan["mode"] = "auto"
    else:
        budget_plan.update({"mode": "manual", "final_budget": budget})
    print(f"[run_pipeline] planned budget: {budget} keyframes ({budget_plan['mode']})")

    coverage_gap = args.coverage_max_gap or (8.0 if profile == "long" else 3.0)
    refine_passes = 0 if args.no_refine else max(0, args.max_refine_passes)
    budget_cap = max(
        budget,
        min(720 if profile == "long" else 260, int(math.ceil(budget * (args.refine_multiplier ** refine_passes))))
    )
    current_budget = budget
    current_min_gap = args.min_gap
    refinement_log = []

    audio_json = str(run_dir / "audio.json")
    reframe_json = str(run_dir / "reframe.json")

    if args.audio_profile == "auto" and meta.has_audio:
        run([sys.executable, str(HERE / "audio_profile.py"), args.input,
             "--out", audio_json])
    else:
        write_json({
            "input": args.input,
            "has_audio": bool(meta.has_audio),
            "sample_rate": 8000,
            "fps": meta.fps or 30.0,
            "frame_chunk_samples": max(1, int(round(8000 / max(meta.fps or 30.0, 0.001)))),
            "chunk_count": 0,
            "duration_s": 0.0,
            "peaks": [],
            "transients": [],
            "silence_ranges": [],
            "rms_stats": {},
            "profile_version": "disabled" if args.audio_profile == "off" else "no_audio",
        }, audio_json)

    def run_analysis_pass(pass_budget: int, pass_min_gap: float,
                          max_per_scene: int, hints: list[int]) -> dict:
        kf_cmd = [sys.executable, str(HERE / "extract_keyframes.py"), args.input,
                  "--scenes", scenes_json, "--out-dir", str(run_dir),
                  "--budget", str(pass_budget),
                  "--min-gap", f"{pass_min_gap:.3f}",
                  "--max-per-scene", str(max_per_scene),
                  "--embed", args.embed,
                  "--audio", audio_json,
                  "--selection-profile", args.selection_profile]
        if hints:
            kf_cmd += ["--gap-hints", ",".join(str(h) for h in hints)]
        if args.embed != "none":
            kf_cmd.append("--save-embeddings")
        run(kf_cmd)

        run([sys.executable, str(HERE / "motion_summary.py"), args.input,
             "--keyframes", keyframes_json, "--out", motion_json])

        run([sys.executable, str(HERE / "coverage_audit.py"), args.input,
             "--scenes", scenes_json, "--keyframes", keyframes_json,
             "--motion", motion_json, "--out", coverage_json,
             "--max-gap", str(coverage_gap)])
        return read_json(coverage_json)

    current_hints: list[int] = []
    for pass_idx in range(refine_passes + 1):
        print(
            f"[run_pipeline] analysis pass {pass_idx + 1}/{refine_passes + 1}: "
            f"budget={current_budget}, min_gap={current_min_gap:.3f}s, "
            f"gap_hints={len(current_hints)}"
        )
        max_per_scene = 24 + pass_idx * 8
        coverage = run_analysis_pass(current_budget, current_min_gap,
                                     max_per_scene, current_hints)
        passed = coverage_passed(
            coverage, args.coverage_target, args.readiness_target, args.observability_target
        )
        reason = refinement_reason(
            coverage, args.coverage_target, args.readiness_target, args.observability_target
        )
        refinement_log.append({
            "pass": pass_idx + 1,
            "budget": current_budget,
            "min_gap_s": round(current_min_gap, 3),
            "max_per_scene": max_per_scene,
            "gap_hints_count": len(current_hints),
            "gap_hints": list(current_hints),
            "coverage_score": coverage.get("coverage_score"),
            "evidence_readiness_score": coverage.get("evidence_readiness_score"),
            "state_observability_score": _observability_score(coverage),
            "keyframe_count": coverage.get("temporal_coverage", {}).get("keyframe_count"),
            "max_gap_s": coverage.get("temporal_coverage", {}).get("max_gap_s"),
            "passed": passed,
            "reason": reason,
        })
        print(f"[run_pipeline] coverage decision: {reason}")

        if passed:
            break
        if pass_idx >= refine_passes:
            break

        current_hints = compute_gap_hints(
            read_json(keyframes_json), read_json(scenes_json), coverage
        )
        next_budget = min(
            budget_cap,
            max(current_budget + 1, int(math.ceil(current_budget * args.refine_multiplier)))
        )
        next_min_gap = (
            current_min_gap
            if args.selection_profile == "forensic"
            else max(0.08, current_min_gap * 0.72)
        )
        if next_budget == current_budget and abs(next_min_gap - current_min_gap) < 1e-6:
            print("[run_pipeline] refinement cannot increase density further; stopping.")
            break
        current_budget = next_budget
        current_min_gap = next_min_gap

    # Keep-best guarantee: re-solving with a bigger budget usually improves
    # coverage but is not guaranteed to. The pipeline is deterministic, so a
    # regressed final pass can be restored by re-running the best pass's
    # exact parameters.
    def _pass_score(entry: dict) -> tuple[float, float]:
        return (float(entry.get("coverage_score") or 0.0),
                float(entry.get("evidence_readiness_score") or 0.0))

    if refinement_log:
        best_entry = max(refinement_log, key=_pass_score)
        if best_entry is not refinement_log[-1] and _pass_score(best_entry) > _pass_score(refinement_log[-1]):
            print(f"[run_pipeline] pass {best_entry['pass']} beat the final pass; restoring it.")
            coverage = run_analysis_pass(
                int(best_entry["budget"]), float(best_entry["min_gap_s"]),
                int(best_entry.get("max_per_scene", 24)),
                list(best_entry.get("gap_hints") or []),
            )
            refinement_log.append({
                "pass": len(refinement_log) + 1,
                "restored_from_pass": best_entry["pass"],
                "budget": best_entry["budget"],
                "min_gap_s": best_entry["min_gap_s"],
                "coverage_score": coverage.get("coverage_score"),
                "evidence_readiness_score": coverage.get("evidence_readiness_score"),
                "state_observability_score": _observability_score(coverage),
                "passed": coverage_passed(
                    coverage, args.coverage_target, args.readiness_target,
                    args.observability_target
                ),
            })
            current_budget = int(best_entry["budget"])

    budget = current_budget

    run([sys.executable, str(HERE / "suggest_highlights.py"),
         "--keyframes", keyframes_json, "--motion", motion_json,
         "--coverage", coverage_json, "--out", highlights_json])

    if args.spatial_reframe != "off":
        run([sys.executable, str(HERE / "spatial_reframe.py"), args.input,
             "--motion", motion_json, "--out", reframe_json,
             "--aspect", args.spatial_reframe])
    else:
        reframe_json = ""

    # 3c. Local detail evidence atoms.
    if not args.no_detail_dossier:
        dd_cmd = [sys.executable, str(HERE / "detail_dossier.py"),
                  "--keyframes", keyframes_json,
                  "--motion", motion_json,
                  "--coverage", coverage_json,
                  "--highlights", highlights_json,
                  "--out-json", detail_json,
                  "--out-md", detail_md,
                  "--ocr", args.detail_ocr]
        if hasattr(args, "onnx_model") and args.onnx_model:
            dd_cmd.extend(["--onnx-model", args.onnx_model])
            if hasattr(args, "onnx_classes") and args.onnx_classes:
                dd_cmd.extend(["--onnx-classes", args.onnx_classes])
            dd_cmd.extend(["--object-max-frames", str(args.object_max_frames)])
        run(dd_cmd)
    else:
        detail_json = ""
        detail_md = ""

    # 3b. Transcript (conditional)
    if want_transcript:
        t_cmd = [sys.executable, str(HERE / "transcribe_align.py"), args.input,
                 "--scenes", scenes_json, "--keyframes", keyframes_json,
                 "--out", transcript_json, "--model", args.whisper_model,
                 "--section-target", str(args.section_target)]
        if args.whisper_cpp_model:
            t_cmd += ["--whisper-cpp-model", args.whisper_cpp_model]
        try:
            run(t_cmd)
        except subprocess.CalledProcessError:
            print("[run_pipeline] transcription failed; continuing without it.")
            transcript_json = ""
    else:
        transcript_json = ""

    # 4. Build package
    pkg_cmd = [sys.executable, str(HERE / "build_package.py"),
               "--keyframes", keyframes_json, "--motion", motion_json,
               "--out-dir", package_dir,
               "--grid-cols", str(args.grid_cols), "--grid-rows", str(args.grid_rows),
               "--cell-width", str(args.cell_width), "--cell-height", str(args.cell_height),
               "--detail-top-k", str(args.detail_top_k),
               "--brief-mode", str(args.brief_mode),
               "--vision-tier", str(args.vision_tier),
               "--coverage", coverage_json, "--highlights", highlights_json]
    if transcript_json:
        pkg_cmd += ["--transcript", transcript_json]
    if detail_json:
        pkg_cmd += ["--detail-dossier", detail_json]
    run(pkg_cmd)

    model_context_json = str(Path(package_dir) / "model_context.json")
    model_context_md = str(Path(package_dir) / "model_context.md")
    model_cmd = [sys.executable, str(HERE / "build_model_context.py"), args.input,
                 "--scenes", scenes_json,
                 "--keyframes", keyframes_json,
                 "--motion", motion_json,
                 "--coverage", coverage_json,
                 "--highlights", highlights_json,
                 "--token-report", str(Path(package_dir) / "token_report.json"),
                 "--control", str(control_path),
                 "--out-json", model_context_json,
                 "--out-md", model_context_md]
    if transcript_json:
        model_cmd += ["--transcript", transcript_json]
    if detail_json:
        model_cmd += ["--detail-dossier", detail_json]
    run(model_cmd)

    agent_memory_json = str(Path(package_dir) / "agent_memory.json")
    agent_memory_md = str(Path(package_dir) / "agent_memory.md")
    agent_cmd = [sys.executable, str(HERE / "build_agent_memory.py"),
                 "--scenes", scenes_json,
                 "--keyframes", keyframes_json,
                 "--motion", motion_json,
                 "--coverage", coverage_json,
                 "--highlights", highlights_json,
                 "--package-json", str(Path(package_dir) / "package.json"),
                 "--token-report", str(Path(package_dir) / "token_report.json"),
                 "--control", str(control_path),
                 "--out-json", agent_memory_json,
                 "--out-md", agent_memory_md]
    if detail_json:
        agent_cmd += ["--detail-dossier", detail_json]
    run(agent_cmd)

    run([sys.executable, str(HERE / "build_timeline.py"),
         "--scenes", scenes_json,
         "--keyframes", keyframes_json,
         "--coverage", coverage_json,
         "--highlights", highlights_json,
         "--out", str(Path(package_dir) / "timeline.svg")])

    run([sys.executable, str(HERE / "build_report.py"),
         "--keyframes", keyframes_json,
         "--package-json", str(Path(package_dir) / "package.json"),
         "--token-report", str(Path(package_dir) / "token_report.json"),
         "--coverage", coverage_json,
         "--highlights", highlights_json,
         "--detail-dossier", detail_json,
         "--agent-memory", agent_memory_json,
         "--out", str(Path(package_dir) / "report.html")])

    qa_cmd = [sys.executable, str(HERE / "qa_gate.py"),
              "--run-dir", str(run_dir),
              "--out", qa_json,
              "--min-coverage", str(args.qa_min_coverage),
              "--min-reduction", str(control_value(control, "quality", "min_token_reduction", 1.0))]
    if detail_json:
        qa_cmd += ["--min-detail-atoms", "1"]
    qa_cmd += ["--min-agent-memory-anchors", "1"]
    if args.readiness_target:
        qa_cmd += ["--min-readiness", str(args.readiness_target)]
    if args.observability_target:
        qa_cmd += ["--min-observability", str(args.observability_target)]

    # Semantic retrieval index (vectors are retrieval-only, never model
    # input). Soft-fails when open_clip is absent — the deterministic
    # default path stays torch-free.
    semantic_index_built = False
    # auto = every run: shorts benefit from retrieval too, and the builder
    # soft-skips (rc 3) when open_clip is absent, keeping defaults torch-free.
    want_semantic = args.semantic_index in ("on", "auto")
    if want_semantic:
        index_cmd = [sys.executable, str(HERE / "build_semantic_index.py"),
                     "--keyframes", keyframes_json,
                     "--kf-root", str(run_dir),
                     "--out-dir", str(Path(package_dir))]
        if transcript_json:
            index_cmd += ["--transcript", transcript_json]
        index_rc = subprocess.run(index_cmd).returncode
        semantic_index_built = index_rc == 0
        if not semantic_index_built:
            print(f"[run_pipeline] semantic index skipped (rc={index_rc}); "
                  "install open_clip_torch to enable retrieval.")

    budget_plan["refined_final_budget"] = budget

    # Run manifest — written BEFORE the QA gate so a failed run still leaves
    # the budget plan, refinement log, and artifact index behind for diagnosis
    # and agent rehydration; the QA verdict is appended after the gate runs.
    run_manifest = {
        "input": args.input,
        "profile": profile,
        "budget": budget,
        "budget_plan": budget_plan,
        "control": {
            "preset": control.get("preset"),
            "file": "control.json",
            "expected_results": control.get("expected_results", {}),
        },
        "refinement": {
            "enabled": not args.no_refine,
            "coverage_target": args.coverage_target,
            "readiness_target": args.readiness_target,
            "observability_target": args.observability_target,
            "qa_min_coverage": args.qa_min_coverage,
            "max_refine_passes": refine_passes,
            "budget_cap": budget_cap,
            "passes": refinement_log,
        },
        "embed": args.embed,
        "selection_profile": args.selection_profile,
        "scene_detection": {
            "detector": args.detector,
            "threshold": args.scene_threshold,
            "min_scene_len_s": args.min_scene_len,
        },
        "transcript": bool(transcript_json),
        "audio_profile": args.audio_profile,
        "spatial_reframe": args.spatial_reframe,
        "artifacts": {
            "scenes": "scenes.json",
            "keyframes": "keyframes.json",
            "motion": "motion.json",
            "coverage": "coverage.json",
            "highlights": "highlights.json",
            "detail_dossier": "detail_dossier.json" if detail_json else None,
            "detail_dossier_md": "detail_dossier.md" if detail_md else None,
            "qa_report": "qa_report.json",
            "control": "control.json",
            "audio": "audio.json",
            "reframe": "reframe.json" if reframe_json else None,
            "transcript": "transcript.json" if transcript_json else None,
            "package_dir": "package/",
            "brief": "package/package.md",
            "model_context": "package/model_context.md",
            "model_context_json": "package/model_context.json",
            "agent_memory": "package/agent_memory.md",
            "agent_memory_json": "package/agent_memory.json",
            "html_report": "package/report.html",
            "timeline": "package/timeline.svg",
            "token_report": "package/token_report.json",
            "semantic_index": "package/semantic_index.npz" if semantic_index_built else None,
        },
    }
    write_json(run_manifest, run_dir / "run.json")

    qa_error = None
    try:
        run(qa_cmd)
    except subprocess.CalledProcessError as exc:
        qa_error = exc
    run_manifest["qa_passed"] = qa_error is None
    write_json(run_manifest, run_dir / "run.json")
    if qa_error is not None:
        raise qa_error

    print("\n" + "=" * 64)
    print("DONE. Hand these to Claude Opus:")
    print(f"  brief : {package_dir}/package.md")
    print(f"  images: {package_dir}/contact_sheets/  + {package_dir}/detail_frames/")
    print(f"  budget: {package_dir}/token_report.json")
    print(f"  model : {package_dir}/model_context.md")
    print(f"  memory: {package_dir}/agent_memory.md")
    print(f"  ctrl  : {control_path}")
    print(f"  audit : {coverage_json}")
    if detail_json:
        print(f"  detail: {detail_json}")
    if reframe_json:
        print(f"  reframe: {reframe_json}")
    print(f"  report: {package_dir}/report.html")
    print(f"  qa    : {qa_json}")
    print("=" * 64)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
