#!/usr/bin/env python3
"""
get_frame.py - Pull one full-resolution frame on demand.

When the model, reading a contact sheet, needs a specific keyframe at full
resolution to inspect detail (text on a sign, a face, a compression artifact,
the exact pose for a VFX cut), it names the keyframe `#id`. This script resolves
that id to its frame index via keyframes.json and writes the full-res JPEG.

It also accepts a raw timecode or frame index, so the model can ask for any
moment, not just a pre-selected keyframe.

Usage:
    python get_frame.py INPUT.mp4 --keyframes keyframes.json --id 12 --out frame.jpg
    python get_frame.py INPUT.mp4 --timecode 00:01:23.500 --out frame.jpg
    python get_frame.py INPUT.mp4 --frame 2310 --out frame.jpg
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from lib.common import maybe_reexec_venv, read_json, probe_video  # noqa: E402

maybe_reexec_venv(__file__)


def parse_timecode(tc: str) -> float:
    parts = tc.split(":")
    parts = [float(p) for p in parts]
    while len(parts) < 3:
        parts.insert(0, 0.0)
    h, m, s = parts[-3], parts[-2], parts[-1]
    return h * 3600 + m * 60 + s


def main() -> int:
    ap = argparse.ArgumentParser(description="Extract one full-res frame.")
    ap.add_argument("input")
    ap.add_argument("--keyframes", default="")
    ap.add_argument("--id", type=int, default=None)
    ap.add_argument("--timecode", default="")
    ap.add_argument("--frame", type=int, default=None)
    ap.add_argument("--out", required=True)
    ap.add_argument("--jpeg-quality", type=int, default=95)
    args = ap.parse_args()

    import cv2

    meta = probe_video(args.input)
    fps = meta.fps or 30.0
    frame_idx = None

    if args.id is not None:
        if not args.keyframes:
            sys.stderr.write("--id requires --keyframes\n")
            return 2
        kfs = read_json(args.keyframes)["keyframes"]
        match = next((k for k in kfs if k["id"] == args.id), None)
        if match is None:
            sys.stderr.write(f"keyframe id {args.id} not found\n")
            return 2
        frame_idx = match["frame_index"]
    elif args.frame is not None:
        frame_idx = args.frame
    elif args.timecode:
        # Round to the nearest frame: truncation returned up to one frame
        # early, breaking the exact-citation contract for #id@timecode.
        frame_idx = int(round(parse_timecode(args.timecode) * fps))
    else:
        sys.stderr.write("Provide one of --id, --frame, or --timecode\n")
        return 2

    frame_idx = max(0, frame_idx)
    if meta.n_frames:
        frame_idx = min(frame_idx, meta.n_frames - 1)

    cap = cv2.VideoCapture(args.input)
    cap.set(cv2.CAP_PROP_POS_FRAMES, frame_idx)
    ok, frame = cap.read()
    cap.release()
    if not ok:
        sys.stderr.write(f"could not read frame {frame_idx}\n")
        return 1

    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(args.out, frame, [int(cv2.IMWRITE_JPEG_QUALITY), args.jpeg_quality])
    print(f"[get_frame] frame {frame_idx} ({frame_idx/fps:.3f}s) -> {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
