#!/usr/bin/env python3
"""
transcribe_align.py - Whisper transcription aligned to scene boundaries.

Stage 3b (used for longer videos, and useful whenever there's speech). Runs
Whisper (whisper.cpp if present, else openai-whisper) to get timestamped
segments, then aligns each segment to the scene it falls in and to the nearest
keyframes. This produces the transcript backbone the model uses to make
sectioning and editing decisions on >5 minute footage.

The alignment matters: a transcript timestamp on its own is just text, but
"this sentence happens during scene 4, near keyframes 11-13" lets the model
reason jointly about what is said and what is shown.

Whisper backends, in priority order:
  1. whisper.cpp binary ('whisper-cli' or 'main') + a ggml model file.
  2. faster-whisper if installed.
  3. openai-whisper Python package ('small' model by default).

Output: transcript.json with segments, scene_index per segment, and a
section proposal for long videos (contiguous scenes grouped to ~target length).

Usage:
    python transcribe_align.py INPUT.mp4 --scenes scenes.json \
        --keyframes keyframes.json --out transcript.json \
        [--model small] [--whisper-cpp-model /path/ggml-small.bin] \
        [--section-target 90] [--lang auto]
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from lib.common import (  # noqa: E402
    maybe_reexec_venv, probe_video, read_json, write_json, require_binary, hhmmss
)

maybe_reexec_venv(__file__)


def extract_audio_wav(path: str) -> str:
    """Whisper.cpp wants 16k mono wav. Produce one in a temp file."""
    require_binary("ffmpeg")
    tmp = tempfile.NamedTemporaryFile(suffix=".wav", delete=False)
    tmp.close()
    subprocess.run(
        ["ffmpeg", "-y", "-i", path, "-ar", "16000", "-ac", "1",
         "-c:a", "pcm_s16le", tmp.name],
        capture_output=True, check=True,
    )
    return tmp.name


def transcribe_whisper_cpp(path: str, model_file: str, lang: str):
    binary = shutil.which("whisper-cli") or shutil.which("main")
    if not binary or not model_file or not os.path.exists(model_file):
        return None
    wav = extract_audio_wav(path)
    out_prefix = wav + ".out"
    cmd = [
        binary, "-m", model_file, "-f", wav,
        "-oj", "-of", out_prefix,  # output json
    ]
    if lang and lang != "auto":
        cmd += ["-l", lang]
    try:
        subprocess.run(cmd, capture_output=True, check=True)
        with open(out_prefix + ".json", "r", encoding="utf-8") as f:
            data = json.load(f)
        segs = []
        for s in data.get("transcription", []):
            offs = s.get("offsets", {})
            segs.append({
                "start_s": offs.get("from", 0) / 1000.0,
                "end_s": offs.get("to", 0) / 1000.0,
                "text": s.get("text", "").strip(),
            })
        return segs
    except Exception as e:  # noqa: BLE001
        sys.stderr.write(f"[transcribe_align] whisper.cpp failed ({e}).\n")
        return None
    finally:
        for p in (wav, out_prefix + ".json"):
            try:
                os.unlink(p)
            except OSError:
                pass


def transcribe_openai_whisper(path: str, model_name: str, lang: str):
    try:
        import whisper
    except Exception:
        return None
    try:
        model = whisper.load_model(model_name)
        kwargs = {} if lang == "auto" else {"language": lang}
        result = model.transcribe(path, **kwargs)
        return [
            {"start_s": s["start"], "end_s": s["end"], "text": s["text"].strip()}
            for s in result.get("segments", [])
        ]
    except Exception as e:  # noqa: BLE001
        sys.stderr.write(f"[transcribe_align] openai-whisper failed ({e}).\n")
        return None


def transcribe_faster_whisper(path: str, model_name: str, lang: str):
    try:
        from faster_whisper import WhisperModel
    except Exception:
        return None
    try:
        model = WhisperModel(model_name, compute_type="int8")
        kwargs = {} if lang == "auto" else {"language": lang}
        segments, _ = model.transcribe(path, **kwargs)
        return [
            {"start_s": s.start, "end_s": s.end, "text": s.text.strip()}
            for s in segments
        ]
    except Exception as e:  # noqa: BLE001
        sys.stderr.write(f"[transcribe_align] faster-whisper failed ({e}).\n")
        return None


def scene_for_time(t: float, scenes: list[dict]) -> int:
    for sc in scenes:
        if sc["start_s"] <= t < sc["end_s"]:
            return sc["index"]
    return scenes[-1]["index"] if scenes else -1


def keyframes_in_range(a: float, b: float, kfs: list[dict]) -> list[int]:
    return [k["id"] for k in kfs if a <= k["timestamp_s"] <= b]


def _pause_at(t: float, segments: list[dict]) -> float:
    """Silence gap (seconds) around time t; 0.0 when t lands inside speech."""
    if not segments:
        return 0.0
    if any(s["start_s"] < t < s["end_s"] for s in segments):
        return 0.0
    prev_end = max((s["end_s"] for s in segments if s["end_s"] <= t), default=None)
    next_start = min((s["start_s"] for s in segments if s["start_s"] >= t), default=None)
    if prev_end is None or next_start is None:
        # Before the first or after the last spoken word: free to cut.
        return float("inf")
    return max(0.0, next_start - prev_end)


def propose_sections(scenes, segments, target_s):
    """Group contiguous scenes into ~target-length sections via dynamic
    programming, preferring to break on scene boundaries that coincide with a
    pause in speech.

    Exact DP over scene boundaries: each section costs its squared relative
    deviation from the target length, and each internal boundary earns a
    credit proportional to the silence gap it lands in (capped), so the
    optimizer trades a slightly uneven section for a cut that does not slice
    a sentence. The previous greedy accumulator documented this preference
    but never implemented it, and could leave an arbitrarily short tail.
    """
    if not scenes:
        return []

    target = max(1e-6, float(target_s))
    n = len(scenes)
    starts = [float(sc["start_s"]) for sc in scenes]
    ends = [float(sc["end_s"]) for sc in scenes]

    pause_lambda = 0.5   # credit weight relative to one squared deviation unit
    pause_cap_s = 2.0    # silence this long earns the full credit
    pause_credit = [0.0] * (n + 1)
    for i in range(1, n):
        pause_credit[i] = min(pause_cap_s, _pause_at(ends[i - 1], segments)) / pause_cap_s

    inf = float("inf")
    dp = [inf] * (n + 1)
    back = [0] * (n + 1)
    dp[0] = 0.0
    for i in range(1, n + 1):
        boundary_credit = pause_lambda * pause_credit[i] if i < n else 0.0
        for j in range(0, i):
            if dp[j] == inf:
                continue
            duration = ends[i - 1] - starts[j]
            cost = ((duration - target) / target) ** 2 - boundary_credit
            total = dp[j] + cost
            if total < dp[i]:
                dp[i] = total
                back[i] = j
    cuts = []
    i = n
    while i > 0:
        cuts.append((back[i], i))
        i = back[i]
    cuts.reverse()

    sections = []
    for j, i in cuts:
        sections.append({
            "scenes": [sc["index"] for sc in scenes[j:i]],
            "start_s": starts[j],
            "end_s": ends[i - 1],
        })

    for i, sec in enumerate(sections):
        sec["section_id"] = i
        sec["duration_s"] = round(sec["end_s"] - sec["start_s"], 2)
        sec["from_timecode"] = hhmmss(sec["start_s"])
        sec["to_timecode"] = hhmmss(sec["end_s"])
        sec["transcript"] = " ".join(
            s["text"] for s in segments
            if sec["start_s"] <= s["start_s"] < sec["end_s"]
        ).strip()
    return sections


def main() -> int:
    ap = argparse.ArgumentParser(description="Whisper transcribe + align.")
    ap.add_argument("input")
    ap.add_argument("--scenes", required=True)
    ap.add_argument("--keyframes", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--model", default="small")
    ap.add_argument("--whisper-cpp-model", default=os.environ.get("WHISPER_CPP_MODEL", ""))
    ap.add_argument("--section-target", type=float, default=90.0)
    ap.add_argument("--lang", default="auto")
    args = ap.parse_args()

    meta = probe_video(args.input)
    scenes = read_json(args.scenes)["scenes"]
    kfs = read_json(args.keyframes)["keyframes"]

    if not meta.has_audio:
        print("[transcribe_align] no audio stream; writing empty transcript.")
        write_json({
            "input": args.input, "has_audio": False, "backend": "none",
            "segments": [], "sections": propose_sections(scenes, [], args.section_target),
        }, args.out)
        return 0

    # Record which backend actually produced the segments — provenance used
    # to claim whisper.cpp whenever a cpp model path was merely configured.
    segments = transcribe_whisper_cpp(args.input, args.whisper_cpp_model, args.lang)
    backend = "whisper.cpp"
    if segments is None:
        segments = transcribe_faster_whisper(args.input, args.model, args.lang)
        backend = "faster-whisper"
    if segments is None:
        segments = transcribe_openai_whisper(args.input, args.model, args.lang)
        backend = "openai-whisper"
    if segments is None:
        sys.stderr.write(
            "[transcribe_align] No Whisper backend available. Install whisper.cpp "
            "or `pip install openai-whisper`. Writing empty transcript.\n"
        )
        segments = []
        backend = "none"

    for s in segments:
        s["timecode"] = hhmmss(s["start_s"])
        s["scene_index"] = scene_for_time(s["start_s"], scenes)
        s["keyframe_ids"] = keyframes_in_range(s["start_s"], s["end_s"], kfs)

    sections = propose_sections(scenes, segments, args.section_target)

    write_json({
        "input": args.input,
        "has_audio": True,
        "backend": backend,
        "model": args.model,
        "language": args.lang,
        "segment_count": len(segments),
        "segments": segments,
        "section_target_s": args.section_target,
        "section_count": len(sections),
        "sections": sections,
    }, args.out)
    print(f"[transcribe_align] {len(segments)} segments, {len(sections)} sections "
          f"-> {args.out} (backend={backend})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
