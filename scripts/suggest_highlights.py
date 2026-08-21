#!/usr/bin/env python3
"""
suggest_highlights.py - Rank practical edit/inspection moments.

This is a lightweight, deterministic reasoning pre-pass. It does not pretend to
replace the model; it gives the model and user a sharper starting point by
ranking keyframes and short spans from signals Morphena already computed:

  - keyframe change score and component signals
  - adjacent optical-flow motion
  - scene boundary role
  - coverage flags and high-motion gaps

Output: highlights.json with ranked moments, scene summaries, and review flags.
"""

from __future__ import annotations

import argparse
import math
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from lib.common import maybe_reexec_venv, read_json, write_json, hhmmss  # noqa: E402

maybe_reexec_venv(__file__)


MOTION_WEIGHT = {
    "negligible": 0.0,
    "mild": 0.25,
    "moderate": 0.55,
    "strong": 0.8,
    "very strong": 1.0,
}


def normalize(values: list[float]) -> list[float]:
    """Average-rank (empirical CDF) normalization to [0, 1].

    Min-max was fragile in exactly the two ways that matter here: one hard
    cut compressed every other change score toward 0, and constant input
    collapsed the whole channel to 0. Ranks are scale-free and robust to
    outliers; ties (including all-equal input) map to their average rank,
    so a constant channel contributes 0.5 rather than vanishing.
    """
    n = len(values)
    if n == 0:
        return []
    if n == 1:
        return [0.5]
    order = sorted(range(n), key=lambda i: values[i])
    ranks = [0.0] * n
    i = 0
    while i < n:
        j = i
        while j + 1 < n and values[order[j + 1]] == values[order[i]]:
            j += 1
        avg_rank = (i + j) / 2.0
        for k in range(i, j + 1):
            ranks[order[k]] = avg_rank
        i = j + 1
    return [r / (n - 1) for r in ranks]


def reason_bonus(reason: str) -> float:
    return {
        "scene_start": 0.18,
        "scene_end": 0.12,
        "change_peak": 0.2,
        "interval": 0.05,
    }.get(reason, 0.0)


def suggested_use(kf: dict, motion: float, signal_peak: float) -> str:
    reason = kf.get("reason", "")
    if reason == "scene_start":
        return "establishing cut point"
    if reason == "scene_end":
        return "exit cut point"
    if motion >= 0.75:
        return "action beat or transition"
    if signal_peak >= 0.65:
        return "detail inspection"
    return "continuity beat"


def build_adjacent_motion_index(gaps: list[dict]) -> dict[int, list[tuple[float, str]]]:
    """One pass over the motion gaps keyed by keyframe id.

    Scanning every gap for every keyframe was O(K^2) overall; forensic runs
    set budget = frame count, where that blows up. This index keeps highlight
    ranking linear in the keyframe count."""
    index: dict[int, list[tuple[float, str]]] = {}
    for gap in gaps:
        bucket = gap.get("overall_bucket", "negligible")
        weight = MOTION_WEIGHT.get(bucket, 0.0)
        label = f"#{gap.get('from_keyframe')}->{gap.get('to_keyframe')} {bucket}"
        for key in (gap.get("from_keyframe"), gap.get("to_keyframe")):
            index.setdefault(key, []).append((weight, label))
    return index


def adjacent_motion(kf_id: int, motion_index: dict[int, list[tuple[float, str]]]) -> tuple[float, list[str]]:
    entries = motion_index.get(kf_id, [])
    if not entries:
        return 0.0, []
    return max(w for w, _ in entries), [label for _, label in entries[:3]]


def select_non_overlapping(moments: list[dict], limit: int, min_gap_s: float) -> list[dict]:
    chosen = []
    for moment in sorted(moments, key=lambda m: m["salience"], reverse=True):
        t = moment["timestamp_s"]
        if all(abs(t - c["timestamp_s"]) >= min_gap_s for c in chosen):
            chosen.append(moment)
        if len(chosen) >= limit:
            break
    return sorted(chosen, key=lambda m: m["timestamp_s"])


def main() -> int:
    ap = argparse.ArgumentParser(description="Rank Morphena highlight moments.")
    ap.add_argument("--keyframes", required=True)
    ap.add_argument("--motion", default="")
    ap.add_argument("--coverage", default="")
    ap.add_argument("--out", required=True)
    ap.add_argument("--limit", type=int, default=12)
    ap.add_argument("--min-gap", type=float, default=1.0)
    args = ap.parse_args()

    kf_doc = read_json(args.keyframes)
    kfs = kf_doc.get("keyframes", [])
    gaps = read_json(args.motion).get("gaps", []) if args.motion and Path(args.motion).exists() else []
    coverage = read_json(args.coverage) if args.coverage and Path(args.coverage).exists() else {}

    raw_changes = [float(k.get("change_score", 0.0)) for k in kfs]
    norm_changes = normalize(raw_changes)
    motion_index = build_adjacent_motion_index(gaps)
    scored = []

    for idx, kf in enumerate(kfs):
        signals = kf.get("signals", {})
        signal_peak = max([float(v) for v in signals.values()] or [0.0])
        motion_score, motion_labels = adjacent_motion(kf["id"], motion_index)
        boundary_bonus = reason_bonus(kf.get("reason", ""))
        salience = (
            0.42 * (norm_changes[idx] if idx < len(norm_changes) else 0.0) +
            0.24 * motion_score +
            0.22 * min(1.0, signal_peak) +
            0.12 * min(1.0, boundary_bonus / 0.2)
        )
        scored.append({
            "keyframe_id": kf["id"],
            "timestamp_s": kf["timestamp_s"],
            "timecode": kf["timecode"],
            "scene_index": kf.get("scene_index"),
            "salience": round(float(salience), 4),
            "change_score": kf.get("change_score", 0.0),
            "signal_peak": round(float(signal_peak), 4),
            "motion_score": round(float(motion_score), 4),
            "reason": kf.get("reason", ""),
            "suggested_use": suggested_use(kf, motion_score, signal_peak),
            "why": [
                f"reason={kf.get('reason', '')}",
                f"change={kf.get('change_score', 0.0)}",
                f"signal_peak={signal_peak:.3f}",
                f"adjacent_motion={motion_score:.2f}",
                *motion_labels,
            ],
        })

    moments = select_non_overlapping(scored, args.limit, args.min_gap)

    scenes: dict[int, dict] = {}
    for kf in kfs:
        idx = int(kf.get("scene_index", -1))
        scenes.setdefault(idx, {
            "scene_index": idx,
            "keyframe_ids": [],
            "start_s": kf.get("timestamp_s", 0.0),
            "end_s": kf.get("timestamp_s", 0.0),
            "max_salience": 0.0,
            "representative_keyframe": None,
        })
        sc = scenes[idx]
        sc["keyframe_ids"].append(kf["id"])
        sc["start_s"] = min(sc["start_s"], kf.get("timestamp_s", 0.0))
        sc["end_s"] = max(sc["end_s"], kf.get("timestamp_s", 0.0))

    by_id = {m["keyframe_id"]: m for m in scored}
    for sc in scenes.values():
        reps = [by_id[kid] for kid in sc["keyframe_ids"] if kid in by_id]
        if reps:
            rep = max(reps, key=lambda m: m["salience"])
            sc["representative_keyframe"] = rep["keyframe_id"]
            sc["max_salience"] = rep["salience"]
        sc["from_timecode"] = hhmmss(sc["start_s"])
        sc["to_timecode"] = hhmmss(sc["end_s"])

    review_flags = []
    for risk in coverage.get("motion_risks", []):
        review_flags.append({
            "type": "motion_gap",
            "severity": "high" if risk.get("risk", 0) >= 0.75 else "medium",
            **risk,
        })
    for flag in coverage.get("flags", []):
        if "passed" not in flag.lower():
            review_flags.append({"type": "coverage", "severity": "medium", "message": flag})

    report = {
        "input": kf_doc.get("input"),
        "meta": kf_doc.get("meta", {}),
        "moment_count": len(moments),
        "ranked_moments": moments,
        "all_scores": sorted(scored, key=lambda m: m["salience"], reverse=True),
        "scene_summaries": sorted(scenes.values(), key=lambda s: s["scene_index"]),
        "review_flags": review_flags,
        "method": {
            "salience_formula": (
                "0.42*normalized_change + 0.24*adjacent_motion + "
                "0.22*signal_peak + 0.12*boundary_bonus"
            ),
            "min_gap_s": args.min_gap,
            "limit": args.limit,
        },
    }
    write_json(report, args.out)
    print(
        f"[suggest_highlights] {len(moments)} ranked moments, "
        f"{len(review_flags)} review flags -> {args.out}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
