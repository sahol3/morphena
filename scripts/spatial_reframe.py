#!/usr/bin/env python3
"""
spatial_reframe.py - Build low-cost crop windows from motion center-of-mass.

Uses motion_summary.py output and video metadata only. No pose model, no DNN.
"""

from __future__ import annotations

import argparse
import math
from pathlib import Path
from typing import Any

import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
from lib.common import maybe_reexec_venv, probe_video, read_json, write_json  # noqa: E402

maybe_reexec_venv(__file__)


# How strongly each center-of-mass source may pull the crop. 'center' means
# "no evidence in this gap" and must exert NO pull: the old EMA let it yank
# the crop back to frame center whenever a subject briefly stopped moving.
CENTER_WEIGHTS = {"face": 1.0, "motion": 0.6, "center": 0.0}


def smooth_centers(raw_centers: list[float], weights: list[float],
                   durations: list[float], tau_s: float) -> list[float]:
    """Zero-lag, confidence- and duration-aware smoothing of crop centers.

    Fixes three defects of the per-gap causal EMA it replaces:
      - duration blindness: a 0.3s gap moved the crop as far as a 30s gap.
        Here each observation pulls with alpha = confidence*(1 - exp(-dt/tau)),
        so reach scales with real elapsed time;
      - center snap-back: 'center' observations carry zero confidence and
        hold position instead of resetting it;
      - causal lag: the pipeline is offline, so the filter runs forward and
        backward and averages the two passes (zero phase delay).
    """
    def one_pass(centers, confs, spans):
        out = []
        seen = []
        current = 0.5
        started = False
        for center, conf, span in zip(centers, confs, spans):
            reach = 1.0 - math.exp(-max(span, 1e-3) / max(tau_s, 1e-3))
            alpha = max(0.0, min(1.0, conf * reach))
            if not started and conf > 0.0:
                current = center  # first real evidence: no pull from the 0.5 prior
                started = True
            else:
                current = (1.0 - alpha) * current + alpha * center
            out.append(current)
            seen.append(started)
        return out, seen

    forward, fwd_seen = one_pass(raw_centers, weights, durations)
    backward, bwd_seen = one_pass(list(reversed(raw_centers)),
                                  list(reversed(weights)),
                                  list(reversed(durations)))
    backward.reverse()
    bwd_seen.reverse()

    # A pass that has not yet seen evidence at a position is still sitting on
    # its arbitrary 0.5 prior — averaging that in would bias the estimate, so
    # only passes with evidence vote.
    combined = []
    for fwd_val, f_ok, bwd_val, b_ok in zip(forward, fwd_seen, backward, bwd_seen):
        if f_ok and b_ok:
            combined.append((fwd_val + bwd_val) / 2.0)
        elif f_ok:
            combined.append(fwd_val)
        elif b_ok:
            combined.append(bwd_val)
        else:
            combined.append(0.5)
    return combined


def r3(value: float) -> float:
    return round(float(value), 3)


def clamp(value: float, lo: float, hi: float) -> float:
    return max(lo, min(hi, value))


def parse_aspect(text: str) -> float:
    if ":" in text:
        left, right = text.split(":", 1)
        return float(left) / float(right)
    return float(text)


def crop_box(width: int, height: int, aspect: float, cx: float, cy: float) -> dict[str, Any]:
    source_aspect = width / max(height, 1)
    if source_aspect > aspect:
        crop_h = height
        crop_w = int(round(height * aspect))
    else:
        crop_w = width
        crop_h = int(round(width / aspect))
    crop_w = max(2, min(width, crop_w))
    crop_h = max(2, min(height, crop_h))
    x = int(round(clamp(cx * width - crop_w / 2.0, 0, width - crop_w)))
    y = int(round(clamp(cy * height - crop_h / 2.0, 0, height - crop_h)))
    return {"x": x, "y": y, "w": crop_w, "h": crop_h}


def build_reframe(input_path: str, motion: dict, aspect_text: str = "9:16",
                  smoothing: float = 0.72) -> dict[str, Any]:
    meta = probe_video(input_path)
    aspect = parse_aspect(aspect_text)
    gaps = motion.get("gaps", [])

    raw_xs, raw_ys, weights, durations, sources = [], [], [], [], []
    for gap in gaps:
        com = gap.get("center_of_mass") or {}
        source = str(com.get("source", "center"))
        raw_xs.append(clamp(float(com.get("x", 0.5)), 0.0, 1.0))
        raw_ys.append(clamp(float(com.get("y", 0.5)), 0.0, 1.0))
        weights.append(CENTER_WEIGHTS.get(source, 0.0))
        durations.append(max(0.0, float(gap.get("to_s") or 0.0) - float(gap.get("from_s") or 0.0)))
        sources.append(source)

    # --smoothing keeps its 0..0.95 'retention' intuition, reinterpreted as
    # retention per SECOND rather than per gap: tau = -1/ln(smoothing), so the
    # default 0.72 gives tau ~= 3s regardless of keyframe cadence.
    retention = clamp(smoothing, 0.05, 0.95)
    tau_s = -1.0 / math.log(retention)
    xs = smooth_centers(raw_xs, weights, durations, tau_s)
    ys = smooth_centers(raw_ys, weights, durations, tau_s)

    windows = []
    for gap, source, raw_x, raw_y, cx, cy in zip(gaps, sources, raw_xs, raw_ys, xs, ys):
        box = crop_box(meta.width, meta.height, aspect, cx, cy)
        windows.append({
            "from_keyframe": gap.get("from_keyframe"),
            "to_keyframe": gap.get("to_keyframe"),
            "start_s": gap.get("from_s"),
            "end_s": gap.get("to_s"),
            "center_x": r3(cx),
            "center_y": r3(cy),
            "raw_center_x": r3(raw_x),
            "raw_center_y": r3(raw_y),
            "center_source": source,
            "confidence": CENTER_WEIGHTS.get(source, 0.0),
            "crop_px": box,
        })
    return {
        "input": input_path,
        "aspect": aspect_text,
        "source_width": meta.width,
        "source_height": meta.height,
        "window_count": len(windows),
        "smoothing": r3(retention),
        "tau_s": r3(tau_s),
        "method": "camera_compensated_com_zero_lag_confidence_smoothing",
        "windows": windows,
    }


def main() -> int:
    ap = argparse.ArgumentParser(description="Build 9:16 spatial reframe windows from motion.json.")
    ap.add_argument("input")
    ap.add_argument("--motion", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--aspect", default="9:16")
    ap.add_argument("--smoothing", type=float, default=0.72)
    args = ap.parse_args()

    doc = build_reframe(args.input, read_json(args.motion), args.aspect, args.smoothing)
    write_json(doc, args.out)
    print(f"[spatial_reframe] windows={doc['window_count']} aspect={args.aspect} -> {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
