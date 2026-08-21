#!/usr/bin/env python3
"""
detect_scenes.py - Shot/scene boundary detection.

Stage 1 of the Morphena pipeline. Finds hard cuts and gradual transitions
so downstream sampling can treat each shot as its own unit. Uses PySceneDetect
when available (ContentDetector for cut-heavy footage, AdaptiveDetector for
footage with camera motion that would fool a fixed threshold), and falls back
to a histogram-difference detector built on OpenCV if PySceneDetect is absent.

Output: a JSON sidecar listing scenes as [start_s, end_s, start_frame, end_frame].

Usage:
    python detect_scenes.py INPUT.mp4 --out scenes.json [--detector content|adaptive|auto]
                            [--threshold 27.0] [--min-scene-len 0.4]
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from lib.common import maybe_reexec_venv, probe_video, write_json, VideoMeta  # noqa: E402

maybe_reexec_venv(__file__)


def detect_with_pyscenedetect(
    path: str, detector: str, threshold: float, min_scene_len_s: float, fps: float
) -> list[dict]:
    from scenedetect import open_video, SceneManager
    from scenedetect.detectors import ContentDetector, AdaptiveDetector

    video = open_video(path)
    sm = SceneManager()
    min_len_frames = max(1, int(min_scene_len_s * fps))

    if detector == "adaptive":
        sm.add_detector(AdaptiveDetector(min_scene_len=min_len_frames))
    else:
        sm.add_detector(
            ContentDetector(threshold=threshold, min_scene_len=min_len_frames)
        )

    sm.detect_scenes(video, show_progress=False)
    scene_list = sm.get_scene_list()

    def seconds(frame_time) -> float:
        value = getattr(frame_time, "seconds", None)
        return float(value if value is not None else frame_time.get_seconds())

    def frames(frame_time) -> int:
        value = getattr(frame_time, "frame_num", None)
        return int(value if value is not None else frame_time.get_frames())

    scenes = []
    for i, (start, end) in enumerate(scene_list):
        start_s = seconds(start)
        end_s = seconds(end)
        scenes.append({
            "index": i,
            "start_s": start_s,
            "end_s": end_s,
            "start_frame": frames(start),
            "end_frame": frames(end),
            "duration_s": end_s - start_s,
        })
    return scenes


def detect_with_histogram(
    path: str, meta: VideoMeta, threshold: float, min_scene_len_s: float
) -> list[dict]:
    """Fallback: per-frame HSV histogram correlation. A sharp drop in
    correlation between consecutive frames marks a cut. Cheaper than deep
    methods and dependency-light, at the cost of missing slow dissolves."""
    import cv2
    import numpy as np

    cap = cv2.VideoCapture(path)
    fps = meta.fps or 30.0
    min_gap = max(1, int(min_scene_len_s * fps))

    prev_hist = None
    cut_frames = [0]
    idx = 0
    # histogram correlation threshold: lower correlation => bigger change.
    corr_cut = 1.0 - (threshold / 100.0)  # map 0..100 sensitivity to corr

    while True:
        ok, frame = cap.read()
        if not ok:
            break
        hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
        hist = cv2.calcHist([hsv], [0, 1], None, [50, 60], [0, 180, 0, 256])
        cv2.normalize(hist, hist, 0, 1, cv2.NORM_MINMAX)
        if prev_hist is not None:
            corr = cv2.compareHist(prev_hist, hist, cv2.HISTCMP_CORREL)
            if corr < corr_cut and (idx - cut_frames[-1]) >= min_gap:
                cut_frames.append(idx)
        prev_hist = hist
        idx += 1

    cap.release()
    total = meta.n_frames or idx
    cut_frames.append(total)

    scenes = []
    for i in range(len(cut_frames) - 1):
        sf, ef = cut_frames[i], cut_frames[i + 1]
        scenes.append({
            "index": i,
            "start_s": sf / fps,
            "end_s": ef / fps,
            "start_frame": sf,
            "end_frame": ef,
            "duration_s": (ef - sf) / fps,
        })
    return scenes


def main() -> int:
    ap = argparse.ArgumentParser(description="Detect scene/shot boundaries.")
    ap.add_argument("input")
    ap.add_argument("--out", required=True)
    ap.add_argument("--detector", default="auto",
                    choices=["content", "adaptive", "auto", "histogram"])
    ap.add_argument("--threshold", type=float, default=27.0,
                    help="ContentDetector threshold; higher = fewer cuts.")
    ap.add_argument("--min-scene-len", type=float, default=0.4,
                    help="Minimum scene length in seconds.")
    args = ap.parse_args()

    meta = probe_video(args.input)

    detector = args.detector
    used = detector
    scenes: list[dict] = []

    try:
        if detector == "histogram":
            raise ImportError("forced histogram")
        # auto: pick adaptive when the footage is long-ish or likely to have
        # camera motion; content otherwise. A simple, transparent heuristic.
        chosen = detector
        if detector == "auto":
            chosen = "adaptive" if meta.duration_s > 60 else "content"
            used = f"auto->{chosen}"
        scenes = detect_with_pyscenedetect(
            args.input, chosen, args.threshold, args.min_scene_len, meta.fps
        )
    except Exception as e:  # noqa: BLE001
        sys.stderr.write(
            f"[detect_scenes] PySceneDetect unavailable or failed ({e}); "
            f"falling back to histogram detector.\n"
        )
        scenes = detect_with_histogram(
            args.input, meta, args.threshold, args.min_scene_len
        )
        used = "histogram(fallback)"

    if not scenes:
        # Degenerate: treat the whole clip as one scene.
        scenes = [{
            "index": 0, "start_s": 0.0, "end_s": meta.duration_s,
            "start_frame": 0, "end_frame": meta.n_frames,
            "duration_s": meta.duration_s,
        }]

    result = {
        "input": args.input,
        "meta": meta.to_dict(),
        "detector_used": used,
        "threshold": args.threshold,
        "min_scene_len_s": args.min_scene_len,
        "scene_count": len(scenes),
        "scenes": scenes,
    }
    write_json(result, args.out)
    print(f"[detect_scenes] {len(scenes)} scenes -> {args.out} (detector={used})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
