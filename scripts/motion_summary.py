#!/usr/bin/env python3
"""
motion_summary.py - Compact textual motion description between keyframes.

Stage 3a. Claude only sees images + text, so the *motion that happens between*
two kept keyframes has to be conveyed as text. This script computes dense
optical flow (Farneback) on a downscaled stream and summarises, per gap between
consecutive keyframes, where and how much movement occurred: dominant direction,
magnitude bucket, and which screen region (a 3x3 grid) carried the motion.

This gives the model sentences like:
  "Between 00:00:02.1 and 00:00:02.6: strong rightward motion in the
   center-right region; mild motion top-left. Likely a fast subject crossing."

That is far cheaper than extra frames and recovers the "what moved" information
that uniform frame sampling throws away.

Output: motion.json keyed by keyframe gap.

Usage:
    python motion_summary.py INPUT.mp4 --keyframes keyframes.json --out motion.json \
        [--flow-scale 0.25] [--sample-stride 2]
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from lib.common import maybe_reexec_venv, probe_video, read_json, write_json, hhmmss  # noqa: E402

maybe_reexec_venv(__file__)


REGION_NAMES = [
    ["top-left", "top-center", "top-right"],
    ["center-left", "center", "center-right"],
    ["bottom-left", "bottom-center", "bottom-right"],
]


def magnitude_bucket(mag: float) -> str:
    if mag < 0.5:
        return "negligible"
    if mag < 1.5:
        return "mild"
    if mag < 4.0:
        return "moderate"
    if mag < 9.0:
        return "strong"
    return "very strong"


def direction_label(dx: float, dy: float) -> str:
    import math
    if abs(dx) < 0.2 and abs(dy) < 0.2:
        return "in place"
    angle = math.degrees(math.atan2(-dy, dx))  # screen y is down
    dirs = [
        (0, "rightward"), (45, "up-right"), (90, "upward"), (135, "up-left"),
        (180, "leftward"), (-135, "down-left"), (-90, "downward"),
        (-45, "down-right"),
    ]
    best = min(dirs, key=lambda d: abs(((angle - d[0] + 180) % 360) - 180))
    return best[1]


def decompose_flow(fx, fy):
    """Split a dense flow field into dominant camera translation + residual.

    The per-field median is a robust estimate of global (camera) motion while
    the moving subject covers less than half the frame. Without this, any
    pan/tilt reads as 'strong motion in every region' and the center of mass
    chases the camera instead of the subject.
    """
    import numpy as np

    cam_dx = float(np.median(fx))
    cam_dy = float(np.median(fy))
    return cam_dx, cam_dy, fx - cam_dx, fy - cam_dy


def summarise_gap(path, f_start, f_end, fps, flow_scale, stride):
    import cv2
    import numpy as np

    cap = cv2.VideoCapture(path)
    cap.set(cv2.CAP_PROP_POS_FRAMES, f_start)
    ok, prev = cap.read()
    if not ok:
        cap.release()
        return None

    prev_s = cv2.resize(prev, None, fx=flow_scale, fy=flow_scale)
    prev_g = cv2.cvtColor(prev_s, cv2.COLOR_BGR2GRAY)
    h, w = prev_g.shape

    accum_dx = np.zeros((3, 3), dtype=np.float64)
    accum_dy = np.zeros((3, 3), dtype=np.float64)
    accum_mag = np.zeros((3, 3), dtype=np.float64)
    accum_total = np.zeros((3, 3), dtype=np.float64)
    counts = np.zeros((3, 3), dtype=np.float64)
    accum_cam_dx = 0.0
    accum_cam_dy = 0.0
    cam_steps = 0

    flow_com_list = []
    face_list = []
    try:
        cascade_path = cv2.data.haarcascades + 'haarcascade_frontalface_default.xml'
        face_cascade = cv2.CascadeClassifier(cascade_path)
    except Exception:
        face_cascade = None

    fidx = f_start
    steps = 0
    while fidx < f_end:
        for _ in range(stride):
            ok, cur = cap.read()
            fidx += 1
            if not ok:
                break
        if not ok:
            break
        cur_s = cv2.resize(cur, None, fx=flow_scale, fy=flow_scale)
        cur_g = cv2.cvtColor(cur_s, cv2.COLOR_BGR2GRAY)

        flow = cv2.calcOpticalFlowFarneback(
            prev_g, cur_g, None, 0.5, 3, 15, 3, 5, 1.2, 0
        )
        fx, fy = flow[..., 0], flow[..., 1]
        mag = np.sqrt(fx * fx + fy * fy)

        # Separate camera translation from subject motion: regions, direction
        # labels, and the center of mass should describe the SUBJECT, while
        # total magnitude keeps the coverage-risk meaning of "content changed".
        cam_dx, cam_dy, rx, ry = decompose_flow(fx, fy)
        res_mag = np.sqrt(rx * rx + ry * ry)
        accum_cam_dx += cam_dx
        accum_cam_dy += cam_dy
        cam_steps += 1

        # Center of mass for subject motion (camera-compensated)
        sum_mag = float(np.sum(res_mag))
        if sum_mag > 1e-5:
            y_coords, x_coords = np.mgrid[0:h, 0:w]
            cx = float(np.sum(x_coords * res_mag)) / sum_mag
            cy = float(np.sum(y_coords * res_mag)) / sum_mag
            # Normalize to 0-1 relative to frame
            flow_com_list.append((cx / w, cy / h, sum_mag))

        # Face detection fallback
        if face_cascade is not None:
            faces = face_cascade.detectMultiScale(cur_g, scaleFactor=1.1, minNeighbors=4, minSize=(20, 20))
            for (x, y, fw, fh) in faces:
                fcx = (x + fw / 2.0) / w
                fcy = (y + fh / 2.0) / h
                face_list.append((fcx, fcy))

        for r in range(3):
            for c in range(3):
                r0, r1 = r * h // 3, (r + 1) * h // 3
                c0, c1 = c * w // 3, (c + 1) * w // 3
                accum_dx[r, c] += float(rx[r0:r1, c0:c1].mean())
                accum_dy[r, c] += float(ry[r0:r1, c0:c1].mean())
                accum_mag[r, c] += float(res_mag[r0:r1, c0:c1].mean())
                accum_total[r, c] += float(mag[r0:r1, c0:c1].mean())
                counts[r, c] += 1

        prev_g = cur_g
        steps += 1

    cap.release()
    if steps == 0:
        return None

    counts = np.maximum(counts, 1)
    avg_dx = accum_dx / counts
    avg_dy = accum_dy / counts
    avg_mag = accum_mag / counts
    avg_total = accum_total / counts

    cam_dx = accum_cam_dx / max(cam_steps, 1)
    cam_dy = accum_cam_dy / max(cam_steps, 1)
    cam_mag = float(np.hypot(cam_dx, cam_dy))

    regions = []
    # overall keeps TOTAL motion (camera + subject): for coverage risk, a pan
    # still means the content changed between keyframes. Regions and the
    # center of mass describe the camera-compensated SUBJECT motion.
    overall = float(avg_total.mean())
    for r in range(3):
        for c in range(3):
            m = float(avg_mag[r, c])
            if m >= 0.5:  # only report regions with real motion
                regions.append({
                    "region": REGION_NAMES[r][c],
                    "magnitude": round(m, 2),
                    "bucket": magnitude_bucket(m),
                    "direction": direction_label(avg_dx[r, c], avg_dy[r, c]),
                })
    regions.sort(key=lambda x: x["magnitude"], reverse=True)

    # Calculate final center of mass for the gap
    com_x, com_y, com_source = 0.5, 0.5, "center"
    if face_list:
        # Prioritize faces
        com_x = float(np.mean([f[0] for f in face_list]))
        com_y = float(np.mean([f[1] for f in face_list]))
        com_source = "face"
    elif flow_com_list:
        # Weighted average of flow centers
        total_mag = sum(f[2] for f in flow_com_list)
        if total_mag > 1e-5:
            com_x = float(sum(f[0] * f[2] for f in flow_com_list) / total_mag)
            com_y = float(sum(f[1] * f[2] for f in flow_com_list) / total_mag)
            com_source = "motion" if overall >= 0.5 else "center"

    if com_source == "center":
        com_x, com_y = 0.5, 0.5

    # One-line natural language summary: camera and subject reported as
    # separate, checkable claims instead of pans masquerading as subjects.
    parts = []
    if cam_mag >= 0.5:
        parts.append(
            f"camera moves {direction_label(cam_dx, cam_dy)} "
            f"({magnitude_bucket(cam_mag)})"
        )
    for x in regions[:3]:
        parts.append(f"{x['bucket']} {x['direction']} subject motion in {x['region']}")
    if parts:
        sentence = "; ".join(parts) + "."
    else:
        sentence = "Essentially static; no significant motion."

    return {
        "overall_magnitude": round(overall, 3),
        "overall_bucket": magnitude_bucket(overall),
        "camera": {
            "dx": round(cam_dx, 3),
            "dy": round(cam_dy, 3),
            "magnitude": round(cam_mag, 3),
            "bucket": magnitude_bucket(cam_mag),
            "direction": direction_label(cam_dx, cam_dy) if cam_mag >= 0.5 else "in place",
        },
        "regions": regions,
        "summary": sentence,
        "center_of_mass": {
            "x": round(com_x, 4),
            "y": round(com_y, 4),
            "source": com_source,
        }
    }


def main() -> int:
    ap = argparse.ArgumentParser(description="Optical-flow motion summaries.")
    ap.add_argument("input")
    ap.add_argument("--keyframes", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--flow-scale", type=float, default=0.25,
                    help="Downscale factor before computing flow.")
    ap.add_argument("--sample-stride", type=int, default=2,
                    help="Compute flow every Nth frame within a gap.")
    args = ap.parse_args()

    meta = probe_video(args.input)
    kf_doc = read_json(args.keyframes)
    kfs = kf_doc["keyframes"]
    fps = meta.fps or 30.0

    gaps = []
    for i in range(len(kfs) - 1):
        a, b = kfs[i], kfs[i + 1]
        summ = summarise_gap(
            args.input, a["frame_index"], b["frame_index"], fps,
            args.flow_scale, args.sample_stride
        )
        if summ is None:
            continue
        gaps.append({
            "gap_id": i,
            "from_keyframe": a["id"],
            "to_keyframe": b["id"],
            "from_timecode": a["timecode"],
            "to_timecode": b["timecode"],
            "from_s": a["timestamp_s"],
            "to_s": b["timestamp_s"],
            **summ,
        })
        sys.stderr.write(f"\r[motion_summary] gap {i+1}/{len(kfs)-1}   ")

    sys.stderr.write("\n")
    write_json({
        "input": args.input,
        "gap_count": len(gaps),
        "flow_scale": args.flow_scale,
        "sample_stride": args.sample_stride,
        "gaps": gaps,
    }, args.out)
    print(f"[motion_summary] {len(gaps)} motion summaries -> {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
