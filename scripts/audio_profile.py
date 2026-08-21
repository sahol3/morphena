#!/usr/bin/env python3
"""
audio_profile.py - Low-RAM audio event profiling for Morphena.

Streams an 8 kHz mono PCM downmix from ffmpeg and computes frame-aligned RMS
energy without loading the full audio track into memory. The output is an
audio.json sidecar consumed by the keyframe selector.
"""

from __future__ import annotations

import argparse
import math
import subprocess
import sys
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parent))
from lib.common import maybe_reexec_venv, require_binary, probe_video, write_json  # noqa: E402

maybe_reexec_venv(__file__)


def r3(value: float) -> float:
    return round(float(value), 3)


def empty_profile(source_path: str, fps: float, sample_rate: int, has_audio: bool) -> dict[str, Any]:
    return {
        "input": source_path,
        "has_audio": bool(has_audio),
        "sample_rate": int(sample_rate),
        "fps": float(fps),
        "frame_chunk_samples": max(1, int(round(sample_rate / max(fps, 0.001)))),
        "chunk_count": 0,
        "duration_s": 0.0,
        "peaks": [],
        "transients": [],
        "silence_ranges": [],
        "rms_stats": {
            "mean": 0.0,
            "std": 0.0,
            "median": 0.0,
            "mad": 0.0,
            "p95": 0.0,
            "max": 0.0,
            "peak_threshold": 0.0,
            "transient_threshold": 0.0,
            "silence_threshold": 0.0,
        },
        "profile_version": "streaming_rms_v1",
    }


def _robust_z(value: float, median: float, mad: float) -> float:
    scale = max(1e-6, 1.4826 * mad)
    return (float(value) - median) / scale


def _read_rms_stream(source_path: str, fps: float, sample_rate: int) -> list[float]:
    import numpy as np

    require_binary("ffmpeg")
    samples_per_frame = max(1, int(round(sample_rate / max(fps, 0.001))))
    bytes_per_frame = samples_per_frame * 2
    read_block = max(bytes_per_frame * 32, 8192)
    pending = b""
    values: list[float] = []

    cmd = [
        "ffmpeg", "-v", "error", "-i", source_path,
        "-vn", "-ac", "1", "-ar", str(sample_rate),
        "-f", "s16le", "-",
    ]
    # stderr goes to a temp file, not a pipe: a corrupt input spewing decode
    # warnings past the OS pipe buffer while we drain stdout would deadlock
    # both processes.
    import tempfile
    stderr_sink = tempfile.TemporaryFile()
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=stderr_sink)
    assert proc.stdout is not None

    while True:
        chunk = proc.stdout.read(read_block)
        if not chunk:
            break
        pending += chunk
        usable = (len(pending) // bytes_per_frame) * bytes_per_frame
        if usable <= 0:
            continue
        raw = pending[:usable]
        pending = pending[usable:]
        samples = np.frombuffer(raw, dtype=np.int16).astype(np.float32)
        if len(samples) == 0:
            continue
        frames = samples.reshape((-1, samples_per_frame))
        rms = np.sqrt(np.mean(frames * frames, axis=1))
        values.extend(float(v) for v in rms)

    rc = proc.wait()
    stderr_sink.seek(0)
    stderr = stderr_sink.read()
    stderr_sink.close()
    if rc != 0:
        msg = stderr.decode("utf-8", errors="replace").strip()
        raise RuntimeError(f"ffmpeg audio extraction failed: {msg}")

    if pending:
        samples = np.frombuffer(pending[: len(pending) - (len(pending) % 2)], dtype=np.int16)
        if len(samples):
            samples_f = samples.astype(np.float32)
            values.append(float(np.sqrt(np.mean(samples_f * samples_f))))
    return values


def _silence_ranges(rms: list[float], threshold: float, fps: float, min_silence_s: float) -> list[dict[str, Any]]:
    ranges = []
    start: int | None = None
    min_frames = max(1, int(round(min_silence_s * max(fps, 0.001))))
    for idx, value in enumerate(rms):
        silent = value <= threshold
        if silent and start is None:
            start = idx
        if (not silent or idx == len(rms) - 1) and start is not None:
            end = idx if silent and idx == len(rms) - 1 else idx - 1
            if end - start + 1 >= min_frames:
                span = rms[start:end + 1]
                ranges.append({
                    "start_frame": int(start),
                    "end_frame": int(end),
                    "start_s": r3(start / max(fps, 0.001)),
                    "end_s": r3((end + 1) / max(fps, 0.001)),
                    "duration_s": r3((end - start + 1) / max(fps, 0.001)),
                    "mean_rms": r3(sum(span) / max(len(span), 1)),
                })
            start = None
    return ranges


def _local_events(
    rms: list[float],
    fps: float,
    median: float,
    mad: float,
    peak_threshold: float,
    transient_threshold: float,
    max_events: int,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    peaks = []
    transients = []
    max_rms = max(rms) if rms else 0.0
    cooldown = max(1, int(round(0.18 * max(fps, 0.001))))
    last_peak = -cooldown

    for idx, value in enumerate(rms):
        prev_value = rms[idx - 1] if idx > 0 else value
        next_value = rms[idx + 1] if idx + 1 < len(rms) else value
        z = _robust_z(value, median, mad)
        delta = max(0.0, math.log1p(value) - math.log1p(prev_value))
        if value >= peak_threshold and value >= prev_value and value >= next_value:
            row = {
                "frame_index": int(idx),
                "timestamp_s": r3(idx / max(fps, 0.001)),
                "rms": r3(value),
                "z_score": r3(z),
                "energy_norm": r3(value / max(max_rms, 1e-6)),
            }
            if idx - last_peak >= cooldown:
                peaks.append(row)
                last_peak = idx
            elif peaks and value > peaks[-1]["rms"]:
                peaks[-1] = row
                last_peak = idx
        if delta >= transient_threshold and z >= 1.0:
            transients.append({
                "frame_index": int(idx),
                "timestamp_s": r3(idx / max(fps, 0.001)),
                "rms": r3(value),
                "delta_log_rms": r3(delta),
                "z_score": r3(z),
            })

    peaks.sort(key=lambda row: (row["z_score"], row["rms"]), reverse=True)
    transients.sort(key=lambda row: (row["delta_log_rms"], row["z_score"]), reverse=True)
    return peaks[:max_events], transients[:max_events]


def compute_audio_profile(
    source_path: str,
    fps: float,
    sample_rate: int = 8000,
    peak_z: float = 2.5,
    transient_z: float = 2.0,
    silence_ratio: float = 0.10,
    min_silence_s: float = 0.35,
    max_events: int = 256,
) -> dict[str, Any]:
    import numpy as np

    rms = _read_rms_stream(source_path, fps, sample_rate)
    if not rms:
        return empty_profile(source_path, fps, sample_rate, True)

    arr = np.asarray(rms, dtype=np.float32)
    mean = float(arr.mean())
    std = float(arr.std())
    median = float(np.median(arr))
    mad = float(np.median(np.abs(arr - median)))
    p95 = float(np.percentile(arr, 95))
    max_value = float(arr.max())
    robust_scale = max(1e-6, 1.4826 * mad)
    peak_threshold = max(p95, median + peak_z * robust_scale, mean + std)
    diff = np.diff(np.log1p(arr), prepend=float(np.log1p(arr[0])))
    diff_med = float(np.median(diff))
    diff_mad = float(np.median(np.abs(diff - diff_med)))
    transient_threshold = max(0.08, diff_med + transient_z * max(1e-6, 1.4826 * diff_mad))
    silence_threshold = max(8.0, min(median * silence_ratio, mean * silence_ratio))

    peaks, transients = _local_events(
        rms, fps, median, mad, peak_threshold, transient_threshold, max_events
    )
    silence_ranges = _silence_ranges(rms, silence_threshold, fps, min_silence_s)

    return {
        "input": source_path,
        "has_audio": True,
        "sample_rate": int(sample_rate),
        "fps": float(fps),
        "frame_chunk_samples": max(1, int(round(sample_rate / max(fps, 0.001)))),
        "chunk_count": len(rms),
        "duration_s": r3(len(rms) / max(fps, 0.001)),
        "peaks": peaks,
        "transients": transients,
        "silence_ranges": silence_ranges,
        "rms_stats": {
            "mean": r3(mean),
            "std": r3(std),
            "median": r3(median),
            "mad": r3(mad),
            "p95": r3(p95),
            "max": r3(max_value),
            "peak_threshold": r3(peak_threshold),
            "transient_threshold": r3(transient_threshold),
            "silence_threshold": r3(silence_threshold),
        },
        "profile_version": "streaming_rms_v1",
    }


def main() -> int:
    ap = argparse.ArgumentParser(description="Build a low-RAM audio event sidecar.")
    ap.add_argument("input")
    ap.add_argument("--out", required=True)
    ap.add_argument("--sample-rate", type=int, default=8000)
    ap.add_argument("--peak-z", type=float, default=2.5)
    ap.add_argument("--transient-z", type=float, default=2.0)
    ap.add_argument("--silence-ratio", type=float, default=0.10)
    ap.add_argument("--min-silence", type=float, default=0.35)
    ap.add_argument("--max-events", type=int, default=256)
    args = ap.parse_args()

    meta = probe_video(args.input)
    fps = meta.fps or 30.0
    if not meta.has_audio:
        profile = empty_profile(args.input, fps, args.sample_rate, False)
        write_json(profile, args.out)
        print(f"[audio_profile] no audio stream -> {args.out}")
        return 0

    profile = compute_audio_profile(
        args.input,
        fps,
        sample_rate=args.sample_rate,
        peak_z=args.peak_z,
        transient_z=args.transient_z,
        silence_ratio=args.silence_ratio,
        min_silence_s=args.min_silence,
        max_events=args.max_events,
    )
    write_json(profile, args.out)
    print(
        "[audio_profile] "
        f"peaks={len(profile['peaks'])} transients={len(profile['transients'])} "
        f"silence_ranges={len(profile['silence_ranges'])} -> {args.out}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
