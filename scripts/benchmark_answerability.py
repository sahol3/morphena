#!/usr/bin/env python3
"""
benchmark_answerability.py - Package-grounded visual QA benchmark.

The selector benchmark can prove that a keyframe lands inside the right temporal
window. That is not enough. Claude receives contact sheets plus text, so the
stronger question is whether the packaged evidence can answer grounded visual
questions with citations.

This benchmark reuses the referred-state synthetic video, runs the real
Morphena pipeline, decodes the actual contact-sheet cells, and verifies that
each required question has:

  1. a selected frame in the required window,
  2. a visually decodable state role in the contact-sheet cell,
  3. a matching keyframe citation in model_context.json,
  4. a package sheet index that maps the keyframe id exactly once.

Baselines are scored with the same visual decoder on sampled source frames and
the same token accounting, so answerability-per-token can be compared against
raw, packaged, phase-swept, and dense uniform strategies.
"""

from __future__ import annotations

import argparse
import math
import os
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

from lib.common import (  # noqa: E402
    ensure_dir, image_tokens, maybe_reexec_venv, read_json, write_json,
)

maybe_reexec_venv(__file__)
os.environ["FRAMEFORGE_NO_VENV_REEXEC"] = "1"

from benchmark_task_suite import (  # noqa: E402
    best_phase_uniform_times,
    clustered_top_signal_times,
    dense_packaged_specs,
    make_referring_story_video,
    packaged_tokens,
    scene_change_hybrid_times,
    scene_start_fill_times,
    uniform_times,
)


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


def classify_state_rgb(rgb: tuple[float, float, float]) -> tuple[str | None, float]:
    """Classify the generated state panel from mean RGB.

    The synthetic generator paints state_alpha as green-dominant and state_beta
    as blue-dominant after BGR->RGB conversion. Return a role and a confidence
    margin. Non-state background and white flashes return None.
    """
    r, g, b = rgb
    max_channel = max(r, g, b)
    min_channel = min(r, g, b)
    if max_channel < 80 or max_channel - min_channel < 35:
        return None, 0.0
    alpha_margin = g - max(r, b)
    beta_margin = b - max(r, g)
    if alpha_margin >= 18 and g >= 120:
        return "state_alpha", round(float(alpha_margin), 3)
    if beta_margin >= 18 and b >= 120:
        return "state_beta", round(float(beta_margin), 3)
    return None, round(float(max(alpha_margin, beta_margin, 0.0)), 3)


def classify_pil_region(image) -> tuple[str | None, float, tuple[float, float, float]]:
    import numpy as np

    arr = np.asarray(image.convert("RGB"), dtype=np.float32)
    if arr.size == 0:
        return None, 0.0, (0.0, 0.0, 0.0)
    h, w = arr.shape[:2]
    y0 = int(h * 0.39)
    y1 = max(y0 + 1, int(h * 0.62))
    x0 = int(w * 0.32)
    x1 = max(x0 + 1, int(w * 0.66))
    sample = arr[y0:y1, x0:x1]
    mean = tuple(float(v) for v in sample.mean(axis=(0, 1)))

    r = sample[:, :, 0]
    g = sample[:, :, 1]
    b = sample[:, :, 2]
    alpha_margin = g - np.maximum(r, b)
    beta_margin = b - np.maximum(r, g)
    alpha_mask = (g >= 95.0) & (alpha_margin >= 12.0)
    beta_mask = (b >= 95.0) & (beta_margin >= 12.0)

    def mask_score(mask, margin) -> tuple[float, float, tuple[float, float, float]]:
        if not bool(mask.any()):
            return 0.0, 0.0, mean
        frac = float(mask.mean())
        margin_mean = float(margin[mask].mean())
        masked_mean = tuple(float(v) for v in sample[mask].mean(axis=0))
        # Fraction prevents a few JPEG pixels from winning; margin captures role strength.
        return frac, frac * 100.0 + margin_mean, masked_mean

    alpha_frac, alpha_score, alpha_mean = mask_score(alpha_mask, alpha_margin)
    beta_frac, beta_score, beta_mean = mask_score(beta_mask, beta_margin)
    if alpha_score > beta_score and alpha_frac >= 0.04:
        return "state_alpha", round(alpha_score, 3), alpha_mean
    if beta_score > alpha_score and beta_frac >= 0.04:
        return "state_beta", round(beta_score, 3), beta_mean

    role, confidence = classify_state_rgb(mean)
    return role, confidence, mean


def decode_contact_sheet_states(
    package_dir: Path,
    expected_keyframe_ids: set[int] | None = None,
) -> tuple[dict[int, dict], dict]:
    from PIL import Image

    package = read_json(package_dir / "package.json")
    decoded: dict[int, dict] = {}
    index_counts: dict[int, int] = {}
    sheet_errors = []
    for sheet in package.get("contact_sheets", []):
        path = package_dir / sheet["file"]
        try:
            image = Image.open(path).convert("RGB")
        except Exception as exc:  # noqa: BLE001
            sheet_errors.append(f"{sheet.get('file')}: {exc}")
            continue
        cols = int(sheet.get("cols") or 1)
        cell_w = int(sheet.get("cell_w") or 1)
        cell_h = int(sheet.get("cell_h") or 1)
        label_h = max(0, int(sheet.get("pixel_h", 0) / max(1, int(sheet.get("rows") or 1)) - cell_h))
        for local_idx, keyframe_id in enumerate(sheet.get("keyframe_ids", [])):
            keyframe_id = int(keyframe_id)
            index_counts[keyframe_id] = index_counts.get(keyframe_id, 0) + 1
            row, col = divmod(local_idx, cols)
            x0 = col * cell_w
            y0 = row * (cell_h + label_h) + label_h
            crop = image.crop((x0, y0, x0 + cell_w, y0 + cell_h))
            role, confidence, mean_rgb = classify_pil_region(crop)
            decoded[keyframe_id] = {
                "role": role,
                "confidence": confidence,
                "mean_rgb": [round(v, 3) for v in mean_rgb],
                "sheet": sheet.get("file"),
                "sheet_index": sheet.get("sheet_index"),
            }
    expected = expected_keyframe_ids or set(index_counts)
    observed = set(index_counts)
    missing_ids = sorted(expected - observed)
    extra_ids = sorted(observed - expected)
    duplicate_ids = sorted(k for k, count in index_counts.items() if count != 1)
    index_ok = (
        not sheet_errors
        and not missing_ids
        and not extra_ids
        and not duplicate_ids
    )
    return decoded, {
        "ok": bool(index_ok),
        "keyframe_count": len(index_counts),
        "expected_keyframe_count": len(expected),
        "missing_ids": missing_ids,
        "extra_ids": extra_ids,
        "duplicate_ids": duplicate_ids,
        "sheet_errors": sheet_errors,
    }


def citations_from_model_context(model_context: dict) -> set[str]:
    citations: set[str] = set()
    for packet in model_context.get("scene_packets", []):
        for keyframe in packet.get("keyframes", []):
            citation = keyframe.get("citation")
            if citation:
                citations.add(str(citation))
    return citations


def answer_questions_from_package(run_dir: Path, truth: dict,
                                  tolerance_s: float) -> tuple[list[dict], dict]:
    keyframes = read_json(run_dir / "keyframes.json").get("keyframes", [])
    expected_ids = {int(kf["id"]) for kf in keyframes}
    decoded, package_index = decode_contact_sheet_states(run_dir / "package", expected_ids)
    model_context = read_json(run_dir / "package" / "model_context.json")
    citations = citations_from_model_context(model_context)

    rows = []
    for window in truth["required_windows"]:
        candidates = []
        for keyframe in keyframes:
            t = float(keyframe["timestamp_s"])
            if window["start_s"] - tolerance_s <= t <= window["end_s"] + tolerance_s:
                keyframe_id = int(keyframe["id"])
                decoded_state = decoded.get(keyframe_id, {})
                citation = f"#{keyframe_id}@{keyframe['timecode']}"
                candidates.append({
                    "keyframe_id": keyframe_id,
                    "timecode": keyframe["timecode"],
                    "timestamp_s": t,
                    "decoded_role": decoded_state.get("role"),
                    "decode_confidence": decoded_state.get("confidence", 0.0),
                    "citation": citation,
                    "citation_present": citation in citations,
                })
        expected = window["role"]
        answer = next(
            (
                candidate for candidate in candidates
                if candidate["decoded_role"] == expected and candidate["citation_present"]
            ),
            None,
        )
        rows.append({
            "question_id": window["id"],
            "scene_index": window["scene_index"],
            "question": f"What referred state is visible in scene {window['scene_index']} at {window['role']}?",
            "expected_answer": expected,
            "window": {
                "start_s": window["start_s"],
                "end_s": window["end_s"],
                "center_s": window["center_s"],
            },
            "answered": answer is not None,
            "answer": answer,
            "candidate_evidence": candidates,
        })

    answered = sum(1 for row in rows if row["answered"])
    citation_candidates = [
        candidate
        for row in rows
        for candidate in row["candidate_evidence"]
        if candidate["decoded_role"] == row["expected_answer"]
    ]
    citation_ok = sum(1 for candidate in citation_candidates if candidate["citation_present"])
    summary = {
        "answered": answered,
        "question_count": len(rows),
        "answer_accuracy": round(answered / max(1, len(rows)), 4),
        "citation_integrity": round(citation_ok / max(1, len(citation_candidates)), 4),
        "package_index_integrity": 1.0 if package_index["ok"] else 0.0,
        "package_index": package_index,
        "decoded_keyframes": len(decoded),
        "model_context_citation_count": len(citations),
    }
    return rows, summary


def decode_video_times(video: Path, times: list[float], fps: float) -> list[tuple[float, str | None, float]]:
    import cv2
    from PIL import Image

    cap = cv2.VideoCapture(str(video))
    try:
        frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        max_idx = max(0, frame_count - 1)
        decoded_by_idx: dict[int, tuple[str | None, float]] = {}
        wanted: dict[int, list[float]] = {}
        for t in times:
            frame_idx = max(0, int(round(float(t) * max(fps, 0.001))))
            if frame_count:
                frame_idx = min(frame_idx, max_idx)
            wanted.setdefault(frame_idx, []).append(float(t))

        for frame_idx in sorted(wanted):
            cap.set(cv2.CAP_PROP_POS_FRAMES, frame_idx)
            ok, frame = cap.read()
            if not ok:
                decoded_by_idx[frame_idx] = (None, 0.0)
                continue
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            role, confidence, _mean = classify_pil_region(Image.fromarray(rgb))
            decoded_by_idx[frame_idx] = (role, confidence)

        rows = []
        for t in times:
            frame_idx = max(0, int(round(float(t) * max(fps, 0.001))))
            if frame_count:
                frame_idx = min(frame_idx, max_idx)
            role, confidence = decoded_by_idx.get(frame_idx, (None, 0.0))
            rows.append((float(t), role, confidence))
        return rows
    finally:
        cap.release()


def answer_accuracy_for_times(video: Path, times: list[float], truth: dict,
                              tolerance_s: float) -> tuple[float, list[int]]:
    fps = float(truth.get("fps") or 30.0)
    decoded = decode_video_times(video, times, fps)
    hits = []
    for window in truth["required_windows"]:
        expected = window["role"]
        if any(
            window["start_s"] - tolerance_s <= t <= window["end_s"] + tolerance_s
            and role == expected
            for t, role, _confidence in decoded
        ):
            hits.append(window["id"])
    return (len(hits) / max(1, len(truth["required_windows"])), hits)


def score_answer_method(name: str, accuracy: float, hits: list[int], frame_count: int,
                        tokens: int) -> dict:
    return {
        "name": name,
        "frame_count": int(frame_count),
        "tokens": int(tokens),
        "answer_accuracy": round(float(accuracy), 4),
        "answered_ids": hits,
        "answerability_per_10k_tokens": round((float(accuracy) * 10000) / max(1, int(tokens)), 4),
    }


def build_markdown(report: dict) -> str:
    lines = [
        "# Morphena Answerability Benchmark",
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
            f"- {row['name']}: answer accuracy {row['answer_accuracy']}, "
            f"tokens {row['tokens']}, answerability {row['answerability_per_10k_tokens']}"
        )
    lines += [
        "",
        "## What This Adds",
        "- The Morphena row is decoded from the actual contact-sheet pixels, not just timestamps.",
        "- A required question only passes when the decoded state role matches and model_context contains the citation.",
        "- Baselines are decoded from sampled source frames with the same generated visual oracle.",
    ]
    return "\n".join(lines) + "\n"


def main() -> int:
    ap = argparse.ArgumentParser(description="Run package-grounded answerability benchmark.")
    ap.add_argument("--work-dir", default="frame-forge-runs/answerability-v1")
    ap.add_argument("--budget", type=int, default=24)
    ap.add_argument("--grid-cols", type=int, default=8)
    ap.add_argument("--grid-rows", type=int, default=3)
    ap.add_argument("--cell-width", type=int, default=72)
    ap.add_argument("--cell-height", type=int, default=40)
    ap.add_argument("--dense-cell-width", type=int, default=160)
    ap.add_argument("--dense-cell-height", type=int, default=90)
    ap.add_argument("--scene-count", type=int, default=8)
    ap.add_argument("--scene-len", type=float, default=11.0)
    ap.add_argument("--fps", type=float, default=10.0)
    ap.add_argument("--width", type=int, default=1920)
    ap.add_argument("--height", type=int, default=1080)
    ap.add_argument("--state-half-s", type=float, default=0.10)
    ap.add_argument("--phase-trials", type=int, default=64)
    ap.add_argument("--window-tolerance", type=float, default=0.04)
    ap.add_argument("--target-gap", type=float, default=3.0)
    ap.add_argument("--vision-tier", default="standard", choices=["standard", "high"])
    ap.add_argument("--min-answer-accuracy", type=float, default=0.95)
    ap.add_argument("--min-citation-integrity", type=float, default=1.0)
    ap.add_argument("--min-package-index-integrity", type=float, default=1.0)
    ap.add_argument("--min-best-packaged-lift", type=float, default=50.0)
    ap.add_argument("--min-dense-packaged-stress-lift", type=float, default=25.0)
    args = ap.parse_args()

    work = ensure_dir(args.work_dir)
    video = work / "answerability_story.mp4"
    run_dir = work / "frameforge_run"
    truth = make_referring_story_video(
        video,
        scene_count=args.scene_count,
        scene_len_s=args.scene_len,
        fps=args.fps,
        width=args.width,
        height=args.height,
        state_half_s=args.state_half_s,
        irregular_offsets=True,
    )
    truth["scenario"] = truth["scenario"].replace("referring_story", "answerability_story")
    write_json(truth, work / "ground_truth.json")

    run([
        sys.executable, str(HERE / "run_pipeline.py"), str(video),
        "--run-dir", str(run_dir),
        "--budget", str(args.budget),
        "--detail-top-k", "0",
        "--grid-cols", str(args.grid_cols),
        "--grid-rows", str(args.grid_rows),
        "--cell-width", str(args.cell_width),
        "--cell-height", str(args.cell_height),
        "--brief-mode", "compact",
        "--coverage-max-gap", str(args.target_gap),
        "--min-gap", "0.180",
        "--max-refine-passes", "2",
        "--no-refine",
        "--qa-min-coverage", "35.0",
        "--no-transcript",
        "--vision-tier", args.vision_tier,
        "--preset", "storyboard",
        "--selection-profile", "storyboard",
        "--expected-result", "benchmark: answer visual questions from cited contact-sheet evidence",
    ])

    keyframes = read_json(run_dir / "keyframes.json")
    token_report = read_json(run_dir / "package" / "token_report.json")
    ff_times = [float(kf["timestamp_s"]) for kf in keyframes["keyframes"]]
    ff_tokens = int(token_report["package"]["package_total_tokens"])
    text_tokens = int(token_report["package"].get("text_tokens") or 0)
    source_tokens = image_tokens(truth["width"], truth["height"], tier=args.vision_tier)
    frame_count = len(ff_times)

    questions, package_summary = answer_questions_from_package(
        run_dir, truth, args.window_tolerance
    )

    uniform = uniform_times(truth["duration_s"], frame_count)
    starts = scene_start_fill_times(truth["scenes"], truth["duration_s"], frame_count)
    top_change = clustered_top_signal_times(video, truth["fps"], frame_count, min_gap_s=0.35)
    hybrid = scene_change_hybrid_times(
        video, truth["scenes"], truth["duration_s"], truth["fps"], frame_count, min_gap_s=0.35
    )
    every_frame = [i / truth["fps"] for i in range(truth["frame_count"])]
    one_fps = [float(i) for i in range(int(truth["duration_s"]))]
    pkg_uniform = packaged_tokens(
        frame_count, truth["width"], truth["height"], args.vision_tier,
        args.grid_cols, args.grid_rows, args.dense_cell_width, args.dense_cell_height,
        0, text_tokens,
    )

    def score_times(name: str, times: list[float], tokens: int) -> dict:
        accuracy, hits = answer_accuracy_for_times(video, times, truth, args.window_tolerance)
        return score_answer_method(name, accuracy, hits, len(times), tokens)

    results = [
        score_answer_method(
            "frameforge_contact_sheet",
            package_summary["answer_accuracy"],
            [row["question_id"] for row in questions if row["answered"]],
            frame_count,
            ff_tokens,
        ),
        score_times("every_frame_raw", every_frame, truth["frame_count"] * source_tokens),
        score_times("one_fps_raw", one_fps, len(one_fps) * source_tokens),
        score_times("uniform_budget_raw", uniform, len(uniform) * source_tokens),
        score_times("scene_start_fill_raw", starts, len(starts) * source_tokens),
        score_times("global_top_change_raw", top_change, len(top_change) * source_tokens),
        score_times("scene_change_hybrid_raw", hybrid, len(hybrid) * source_tokens),
        score_times("uniform_budget_packaged", uniform, pkg_uniform),
        score_times("scene_start_fill_packaged", starts, pkg_uniform),
        score_times("global_top_change_packaged", top_change, pkg_uniform),
        score_times("scene_change_hybrid_packaged", hybrid, pkg_uniform),
    ]

    dense_names = []
    for dense_name, dense_count in dense_packaged_specs(frame_count, truth["frame_count"]):
        dense_tokens = packaged_tokens(
            dense_count, truth["width"], truth["height"], args.vision_tier,
            args.grid_cols, args.grid_rows, args.dense_cell_width, args.dense_cell_height,
            0, text_tokens,
        )
        dense_times = uniform_times(truth["duration_s"], dense_count)
        dense_names.append(dense_name)
        results.append(score_times(dense_name, dense_times, dense_tokens))
        phase_times, phase_meta = best_phase_uniform_times(
            truth, dense_count, args.target_gap, args.window_tolerance, args.phase_trials
        )
        phase_name = dense_name.replace("dense_uniform", "dense_phase_sweep")
        dense_names.append(phase_name)
        phase_row = score_times(phase_name, phase_times, dense_tokens)
        phase_row["phase"] = round(float(phase_meta.get("phase", 0.0)), 4)
        results.append(phase_row)

    by_name = {row["name"]: row for row in results}
    ff_eff = by_name["frameforge_contact_sheet"]["answerability_per_10k_tokens"]
    packaged_names = [
        "uniform_budget_packaged",
        "scene_start_fill_packaged",
        "global_top_change_packaged",
        "scene_change_hybrid_packaged",
    ]
    best_packaged = max(by_name[name]["answerability_per_10k_tokens"] for name in packaged_names)
    best_dense = max(by_name[name]["answerability_per_10k_tokens"] for name in dense_names)
    lift_packaged = ff_eff / max(best_packaged, 0.0001)
    lift_dense = ff_eff / max(best_dense, 0.0001)

    gates = [
        {
            "name": "answer_accuracy",
            "value": package_summary["answer_accuracy"],
            "target": args.min_answer_accuracy,
            "ok": package_summary["answer_accuracy"] >= args.min_answer_accuracy,
        },
        {
            "name": "citation_integrity",
            "value": package_summary["citation_integrity"],
            "target": args.min_citation_integrity,
            "ok": package_summary["citation_integrity"] >= args.min_citation_integrity,
        },
        {
            "name": "package_index_integrity",
            "value": package_summary["package_index_integrity"],
            "target": args.min_package_index_integrity,
            "ok": package_summary["package_index_integrity"] >= args.min_package_index_integrity,
        },
        {
            "name": "lift_vs_best_packaged_existing",
            "value": round(lift_packaged, 2),
            "target": args.min_best_packaged_lift,
            "ok": lift_packaged >= args.min_best_packaged_lift,
        },
        {
            "name": "lift_vs_best_dense_packaged_stress",
            "value": round(lift_dense, 2),
            "target": args.min_dense_packaged_stress_lift,
            "ok": lift_dense >= args.min_dense_packaged_stress_lift,
        },
    ]

    report = {
        "scenario": truth["scenario"],
        "work_dir": str(work),
        "frameforge_run": str(run_dir),
        "package_grounding": package_summary,
        "questions": questions,
        "results": results,
        "best_packaged_efficiency": round(best_packaged, 4),
        "best_dense_packaged_stress_efficiency": round(best_dense, 4),
        "gates": gates,
        "ok": all(gate["ok"] for gate in gates),
    }
    write_json(report, work / "answerability_report.json")
    (work / "answerability_report.md").write_text(build_markdown(report), encoding="utf-8")

    print("[benchmark_answerability] results")
    for row in results:
        print(
            f"  {row['name']}: accuracy={row['answer_accuracy']} "
            f"tokens={row['tokens']} eff={row['answerability_per_10k_tokens']}"
        )
    print(f"[benchmark_answerability] citation integrity: {package_summary['citation_integrity']}")
    print(f"[benchmark_answerability] package index integrity: {package_summary['package_index_integrity']}")
    print(f"[benchmark_answerability] lift vs best packaged existing: {lift_packaged:.2f}x")
    print(f"[benchmark_answerability] lift vs best dense packaged stress: {lift_dense:.2f}x")
    print(f"[benchmark_answerability] -> {work / 'answerability_report.json'}")
    return 0 if report["ok"] else 2


if __name__ == "__main__":
    raise SystemExit(main())
