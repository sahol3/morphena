#!/usr/bin/env python3
"""
run_long.py - Long-video support: slice, process, offload context.

A one-hour video cannot be one context window, and does not need to be. This
orchestrator:

  1. slices the source into ~slice-length pieces (ffmpeg stream copy — no
     re-encode, so an i3 slices an hour in seconds; cuts land on container
     keyframes, and every recorded time is the slice's ACTUAL start via
     ffprobe, so absolute timestamps stay exact),
  2. runs the full Morphena pipeline per slice, sequentially — peak memory
     stays one-slice-sized regardless of total duration,
  3. builds each slice's semantic index with the slice's absolute time offset
     and a slice-qualified citation prefix (s03:#12@00:07:41.200),
  4. writes a MASTER manifest + master.md: the tiny always-in-context map
     (per-slice timespan, coverage, keyframe count, package path) while every
     heavy artifact stays on disk, one search_context.py query away.

Editing stays grounded in the ORIGINAL file: citations are absolute
timecodes, so a model-authored EDL renders against the source, not a slice.

Usage:
    python run_long.py INPUT.mp4 --run-dir frame-forge-runs/long1 \
        [--slice-s 300] [--budget-per-slice 0] [--preset auto]
        [--semantic-index auto] [--no-transcript]
"""

from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from lib.common import (  # noqa: E402
    maybe_reexec_venv, probe_video, read_json, write_json, ensure_dir,
    hhmmss, require_binary,
)

maybe_reexec_venv(__file__)


def slice_source(input_path: str, out_dir: Path, slice_s: float) -> list[dict]:
    """Stream-copy the source into ~slice_s pieces; return actual spans.

    -f segment cuts on container keyframes, so slice lengths wobble around
    the target. The absolute offset of every slice is re-probed from the
    written file (start_time), not assumed from arithmetic.
    """
    require_binary("ffmpeg")
    ensure_dir(out_dir)
    pattern = out_dir / "slice_%03d.mp4"
    subprocess.run(
        ["ffmpeg", "-y", "-v", "error", "-i", input_path,
         "-c", "copy", "-map", "0",
         "-f", "segment", "-segment_time", f"{slice_s:.3f}",
         "-reset_timestamps", "1", str(pattern)],
        check=True, capture_output=True, text=True,
    )
    slices = []
    offset = 0.0
    for path in sorted(out_dir.glob("slice_*.mp4")):
        meta = probe_video(path)
        slices.append({
            "index": len(slices),
            "file": str(path),
            "offset_s": round(offset, 3),
            "duration_s": round(meta.duration_s, 3),
            "from_timecode": hhmmss(offset),
            "to_timecode": hhmmss(offset + meta.duration_s),
        })
        offset += meta.duration_s
    return slices


def map_slice_time(slice_offset_s: float, local_s: float) -> float:
    """Slice-relative seconds -> absolute source seconds."""
    return round(float(slice_offset_s) + float(local_s), 3)


def main() -> int:
    ap = argparse.ArgumentParser(description="Sliced long-video analysis.")
    ap.add_argument("input")
    ap.add_argument("--run-dir", required=True)
    ap.add_argument("--slice-s", type=float, default=300.0)
    ap.add_argument("--budget-per-slice", type=int, default=0,
                    help="0 = per-slice auto budget.")
    ap.add_argument("--preset", default="auto")
    ap.add_argument("--semantic-index", default="auto",
                    choices=["auto", "on", "off"])
    ap.add_argument("--no-transcript", action="store_true")
    ap.add_argument("--qa-min-coverage", type=float, default=55.0)
    args = ap.parse_args()

    run_dir = ensure_dir(args.run_dir)
    meta = probe_video(args.input)
    print(f"[run_long] {meta.duration_s:.1f}s source -> "
          f"~{max(1, round(meta.duration_s / max(args.slice_s, 1.0)))} slices "
          f"of {args.slice_s:.0f}s")

    slices = slice_source(args.input, run_dir / "slices_src", args.slice_s)

    master_slices = []
    for sl in slices:
        tag = f"s{sl['index']:02d}"
        slice_run = run_dir / "slices" / tag / "run"
        print(f"\n[run_long] === {tag}: {sl['from_timecode']} - {sl['to_timecode']} ===")
        cmd = [sys.executable, str(HERE / "run_pipeline.py"), sl["file"],
               "--run-dir", str(slice_run),
               "--embed", "none",
               "--qa-min-coverage", str(args.qa_min_coverage)]
        if args.budget_per_slice:
            cmd += ["--budget", str(args.budget_per_slice)]
        if args.preset != "auto":
            cmd += ["--preset", args.preset]
        if args.no_transcript:
            cmd += ["--no-transcript"]
        subprocess.run(cmd, check=True)

        want_index = args.semantic_index == "on" or (
            args.semantic_index == "auto" and meta.duration_s >= 240.0
        )
        if want_index:
            index_cmd = [sys.executable, str(HERE / "build_semantic_index.py"),
                         "--keyframes", str(slice_run / "keyframes.json"),
                         "--kf-root", str(slice_run),
                         "--out-dir", str(slice_run / "package"),
                         "--time-offset", str(sl["offset_s"]),
                         "--handle-prefix", f"{tag}:"]
            transcript = slice_run / "transcript.json"
            if transcript.exists():
                index_cmd += ["--transcript", str(transcript)]
            index_rc = subprocess.run(index_cmd).returncode
            if index_rc not in (0,):
                print(f"[run_long] semantic index skipped for {tag} (rc={index_rc})")

        coverage = read_json(slice_run / "coverage.json")
        keyframes = read_json(slice_run / "keyframes.json")
        master_slices.append({
            **sl,
            "tag": tag,
            "run_dir": str(slice_run),
            "package": str(slice_run / "package" / "package.md"),
            "agent_memory": str(slice_run / "package" / "agent_memory.md"),
            "semantic_index": str(slice_run / "package" / "semantic_index.npz")
            if (slice_run / "package" / "semantic_index.npz").exists() else None,
            "coverage_score": coverage.get("coverage_score"),
            "evidence_readiness_score": coverage.get("evidence_readiness_score"),
            "keyframe_count": keyframes.get("keyframe_count"),
        })

    master = {
        "input": args.input,
        "duration_s": round(meta.duration_s, 3),
        "slice_target_s": args.slice_s,
        "slice_count": len(master_slices),
        "citation_contract": (
            "slice citations are sNN:#id@ABSOLUTE-timecode; every timestamp in "
            "the semantic indexes is absolute source time, so EDL decisions "
            "target the ORIGINAL file directly"
        ),
        "search": "python scripts/search_context.py --run-dir <this dir> --query \"...\"",
        "slices": master_slices,
    }
    write_json(master, run_dir / "master.json")

    lines = [
        "# Morphena long-run master index",
        "",
        f"Source: `{args.input}` — {hhmmss(meta.duration_s)} in {len(master_slices)} slices.",
        "",
        "All citations and semantic-index timestamps are ABSOLUTE source time;",
        "edit decisions target the original file. Retrieve evidence with:",
        "",
        f"    python scripts/search_context.py --run-dir {run_dir} --query \"...\"",
        "",
        "| slice | span | keyframes | coverage | readiness | package |",
        "|---|---|---|---|---|---|",
    ]
    for sl in master_slices:
        lines.append(
            f"| {sl['tag']} | {sl['from_timecode']}-{sl['to_timecode']} "
            f"| {sl['keyframe_count']} | {sl['coverage_score']} "
            f"| {sl['evidence_readiness_score']} | {Path(sl['package']).as_posix()} |"
        )
    lines += [
        "",
        "Drill into a slice by reading its package.md; rehydrate coordinates",
        "from its agent_memory.md. Only retrieved winners belong in context.",
    ]
    (run_dir / "master.md").write_text("\n".join(lines) + "\n", encoding="utf-8")

    print(f"\n[run_long] master index -> {run_dir / 'master.json'} + master.md")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
