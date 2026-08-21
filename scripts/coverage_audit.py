#!/usr/bin/env python3
"""
coverage_audit.py - Quantify whether the package actually covers the video.

Morphena should not merely emit frames; it should prove that the emitted frames
cover the structure of the source. This stage computes simple, auditable math:

  - every detected scene has at least one keyframe
  - temporal gaps between keyframes stay below a practical threshold
  - high-motion gaps are flagged for denser sampling or on-demand frame pulls
  - a single 0-100 coverage score summarizes scene, cadence, and motion risk

The report is intentionally conservative. It is a guardrail for the model and a
debugging surface for the user, not a claim of perfect semantic understanding.
"""

from __future__ import annotations

import argparse
import math
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from lib.common import maybe_reexec_venv, read_json, write_json, hhmmss  # noqa: E402

maybe_reexec_venv(__file__)


def percentile(values: list[float], p: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    pos = (len(ordered) - 1) * p
    lo = int(math.floor(pos))
    hi = int(math.ceil(pos))
    if lo == hi:
        return ordered[lo]
    frac = pos - lo
    return ordered[lo] * (1.0 - frac) + ordered[hi] * frac


def bucket_to_weight(bucket: str) -> float:
    return {
        "negligible": 0.0,
        "mild": 0.25,
        "moderate": 0.55,
        "strong": 0.8,
        "very strong": 1.0,
    }.get(bucket, 0.0)


def main() -> int:
    ap = argparse.ArgumentParser(description="Audit keyframe coverage.")
    ap.add_argument("input")
    ap.add_argument("--scenes", required=True)
    ap.add_argument("--keyframes", required=True)
    ap.add_argument("--motion", default="")
    ap.add_argument("--out", required=True)
    ap.add_argument("--max-gap", type=float, default=3.0,
                    help="Preferred maximum seconds between keyframes.")
    args = ap.parse_args()

    scenes_doc = read_json(args.scenes)
    kf_doc = read_json(args.keyframes)
    motion_doc = read_json(args.motion) if args.motion and Path(args.motion).exists() else {}

    scenes = scenes_doc.get("scenes", [])
    kfs = sorted(kf_doc.get("keyframes", []), key=lambda k: k["timestamp_s"])
    selection_audit = kf_doc.get("selection_audit", {})
    meta = kf_doc.get("meta", {})
    duration = float(meta.get("duration_s") or scenes_doc.get("meta", {}).get("duration_s") or 0.0)

    scene_counts = {sc["index"]: 0 for sc in scenes}
    unassigned_keyframes = 0
    for kf in kfs:
        idx = kf.get("scene_index", -1)
        if idx in scene_counts:
            scene_counts[idx] += 1
        else:
            # A keyframe with no known scene must not mint a phantom scene
            # that counts as covered and inflates the denominator.
            unassigned_keyframes += 1

    covered_scenes = [idx for idx, count in scene_counts.items() if count > 0]
    uncovered_scenes = [idx for idx, count in scene_counts.items() if count <= 0]
    scene_count_score = 100.0 * (len(covered_scenes) / len(scene_counts)) if scene_counts else 100.0
    scene_durations = {
        sc["index"]: max(0.0, float(sc.get("end_s", 0.0)) - float(sc.get("start_s", 0.0)))
        for sc in scenes
    }
    total_scene_duration = sum(scene_durations.values())
    covered_scene_duration = sum(scene_durations.get(idx, 0.0) for idx in covered_scenes)
    scene_duration_score = (
        100.0 * covered_scene_duration / total_scene_duration
        if total_scene_duration > 0 else scene_count_score
    )
    # Count coverage catches missed micro-scenes; duration coverage reflects how
    # much of the actual runtime is represented. Blend them so detector
    # fragmentation does not dominate the score, but missed scenes still hurt.
    scene_score = 0.60 * scene_count_score + 0.40 * scene_duration_score

    times = [float(k["timestamp_s"]) for k in kfs]
    gaps = []
    if times:
        if times[0] > 0:
            gaps.append({"from_s": 0.0, "to_s": times[0], "duration_s": times[0], "type": "head"})
        for a, b in zip(times, times[1:]):
            gaps.append({"from_s": a, "to_s": b, "duration_s": b - a, "type": "between"})
        if duration and times[-1] < duration:
            gaps.append({"from_s": times[-1], "to_s": duration, "duration_s": duration - times[-1], "type": "tail"})
    elif duration:
        gaps.append({"from_s": 0.0, "to_s": duration, "duration_s": duration, "type": "whole"})

    gap_lengths = [g["duration_s"] for g in gaps]
    max_gap = max(gap_lengths) if gap_lengths else 0.0
    p95_gap = percentile(gap_lengths, 0.95)
    mean_gap = sum(gap_lengths) / len(gap_lengths) if gap_lengths else 0.0
    cadence_score = 100.0 * math.exp(-max(0.0, max_gap - args.max_gap) / max(args.max_gap, 0.1))

    motion_risks = []
    for gap in motion_doc.get("gaps", []):
        dur = float(gap.get("to_s", 0.0) - gap.get("from_s", 0.0))
        motion_weight = bucket_to_weight(gap.get("overall_bucket", "negligible"))
        risk = motion_weight * max(0.0, dur / max(args.max_gap, 0.1) - 1.0)
        if risk >= 0.25:
            motion_risks.append({
                "from_keyframe": gap.get("from_keyframe"),
                "to_keyframe": gap.get("to_keyframe"),
                "from_timecode": gap.get("from_timecode"),
                "to_timecode": gap.get("to_timecode"),
                "duration_s": round(dur, 3),
                "motion_bucket": gap.get("overall_bucket"),
                "risk": round(risk, 3),
                "summary": gap.get("summary", ""),
            })

    motion_penalty = min(35.0, sum(r["risk"] for r in motion_risks) * 10.0)
    motion_score = max(0.0, 100.0 - motion_penalty)
    salience_score = selection_audit.get("salience_capture_score")
    if salience_score is not None:
        salience_score = float(salience_score)
    observability_score = (
        selection_audit.get("observability", {}).get("observability_score")
    )
    if observability_score is not None:
        observability_score = float(observability_score)
    coverage_score = round(0.45 * scene_score + 0.35 * cadence_score + 0.20 * motion_score, 1)
    if salience_score is None and observability_score is None:
        evidence_readiness_score = coverage_score
    elif observability_score is None:
        evidence_readiness_score = round(
            0.35 * scene_score +
            0.20 * cadence_score +
            0.20 * motion_score +
            0.25 * salience_score,
            1,
        )
    elif salience_score is None:
        evidence_readiness_score = round(
            0.40 * scene_score +
            0.20 * cadence_score +
            0.20 * motion_score +
            0.20 * observability_score,
            1,
        )
    else:
        evidence_readiness_score = round(
            0.30 * scene_score +
            0.15 * cadence_score +
            0.15 * motion_score +
            0.25 * salience_score +
            0.15 * observability_score,
            1,
        )

    flags = []
    if uncovered_scenes:
        flags.append(f"{len(uncovered_scenes)} scene(s) have no keyframe.")
    if max_gap > args.max_gap:
        flags.append(
            f"Max keyframe gap {max_gap:.2f}s exceeds target {args.max_gap:.2f}s."
        )
    if motion_risks:
        flags.append(f"{len(motion_risks)} high-motion gap(s) deserve review.")
    salience = selection_audit.get("salience", {})
    if salience and float(salience.get("recall", 1.0)) < 0.85:
        flags.append(
            f"High-salience capture recall {float(salience.get('recall', 0.0)):.2f} below 0.85."
        )
    observability = selection_audit.get("observability", {})
    if observability and float(observability.get("observability_score", 100.0)) < 70.0:
        flags.append(
            f"State observability {float(observability.get('observability_score', 0.0)):.1f} below 70."
        )
    if not flags:
        flags.append("Coverage audit passed with no structural flags.")

    report = {
        "input": args.input,
        "meta": meta,
        "target_max_gap_s": args.max_gap,
        "coverage_score": coverage_score,
        "evidence_readiness_score": evidence_readiness_score,
        "component_scores": {
            "scene_score": round(scene_score, 1),
            "scene_count_score": round(scene_count_score, 1),
            "scene_duration_score": round(scene_duration_score, 1),
            "cadence_score": round(cadence_score, 1),
            "motion_score": round(motion_score, 1),
            "salience_capture_score": round(salience_score, 1) if salience_score is not None else None,
            "state_observability_score": (
                round(observability_score, 1) if observability_score is not None else None
            ),
        },
        "selection_audit": selection_audit,
        "scene_coverage": {
            "scene_count": len(scene_counts),
            "covered_scene_count": len(covered_scenes),
            "uncovered_scene_ids": uncovered_scenes,
            "keyframes_per_scene": scene_counts,
            "covered_duration_s": round(covered_scene_duration, 3),
            "total_duration_s": round(total_scene_duration, 3),
        },
        "temporal_coverage": {
            "keyframe_count": len(kfs),
            "duration_s": round(duration, 3),
            "mean_gap_s": round(mean_gap, 3),
            "p95_gap_s": round(p95_gap, 3),
            "max_gap_s": round(max_gap, 3),
            "max_gap_timecode": (
                f"{hhmmss(max(gaps, key=lambda g: g['duration_s'])['from_s'])}-"
                f"{hhmmss(max(gaps, key=lambda g: g['duration_s'])['to_s'])}"
                if gaps else ""
            ),
        },
        "motion_risks": motion_risks,
        "flags": flags,
        "suggestions": [
            "Raise --budget or lower --coverage-max-gap if max gaps are too large.",
            "Use /frame-forge:get-frame on flagged high-motion gaps before detailed edits.",
            "Use a denser section-level re-run for long videos before final EDL decisions.",
        ],
    }
    write_json(report, args.out)
    print(
        f"[coverage_audit] score={coverage_score}/100 "
        f"readiness={evidence_readiness_score}/100 "
        f"max_gap={max_gap:.2f}s scenes={len(covered_scenes)}/{len(scene_counts)} "
        f"risks={len(motion_risks)} -> {args.out}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
