#!/usr/bin/env python3
"""
render_edl.py - Render a Morphena EDL into a finished video via ffmpeg.

Reads edl.json (the schema emitted by the creative-edit-reason skill) and builds
an ffmpeg invocation that:
  - concatenates `keep` segments in order, dropping `cut`/`trim`-excluded ranges,
  - applies `speed` (setpts + atempo),
  - draws `overlay_text` captions,
  - applies simple `effect`s (punch_in, fade_in, fade_out).

This is a deterministic assemble-cut renderer, not a finishing editor. It favours
clarity and reproducibility over fancy compositing. `broll` ops are reported in
the render log as gaps to fill rather than rendered.

Usage:
    python render_edl.py --edl edl.json --out edit_output.mp4 [--dry-run]
                         [--preview] [--crf 20]
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from lib.common import maybe_reexec_venv, require_binary, probe_video  # noqa: E402

maybe_reexec_venv(__file__)


def tc_to_s(tc) -> float:
    if isinstance(tc, (int, float)):
        return float(tc)
    parts = [float(p) for p in str(tc).split(":")]
    while len(parts) < 3:
        parts.insert(0, 0.0)
    return parts[-3] * 3600 + parts[-2] * 60 + parts[-1]


def esc_text(s: str) -> str:
    # Escape for ffmpeg drawtext.
    return (s.replace("\\", "\\\\").replace(":", "\\:")
             .replace("'", "\\'").replace("%", "\\%"))


def filter_path(path: Path) -> str:
    """Escape a filesystem path for use inside one ffmpeg filter argument."""
    return path.resolve().as_posix().replace(":", "\\:").replace("'", "\\'")


def default_fontfile() -> Path | None:
    candidates = []
    if os.name == "nt":
        windir = Path(os.environ.get("WINDIR", r"C:\Windows"))
        candidates += [
            windir / "Fonts" / "segoeui.ttf",
            windir / "Fonts" / "arial.ttf",
        ]
    candidates += [
        Path("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"),
        Path("/System/Library/Fonts/Supplemental/Arial.ttf"),
        Path("/Library/Fonts/Arial.ttf"),
    ]
    return next((p for p in candidates if p.exists()), None)


def parse_aspect(text: str) -> float:
    if ":" in text:
        left, right = text.split(":", 1)
        return float(left) / float(right)
    return float(text)


def auto_reframe_filter(center_x: float, center_y: float, aspect: str = "9:16") -> str:
    ratio = max(0.05, min(4.0, parse_aspect(aspect)))
    cx = max(0.0, min(1.0, float(center_x)))
    cy = max(0.0, min(1.0, float(center_y)))
    # floor(dim/2)*2 keeps crop dimensions even: 1080p at 9:16 yields
    # ih*0.5625 = 607.5 -> 607, an odd width libx264 rejects for yuv420p.
    return (
        "crop="
        f"'floor(if(gt(iw/ih\\,{ratio:.8f})\\,ih*{ratio:.8f}\\,iw)/2)*2':"
        f"'floor(if(gt(iw/ih\\,{ratio:.8f})\\,ih\\,iw/{ratio:.8f})/2)*2':"
        f"'max(0\\,min(iw-ow\\,{cx:.6f}*iw-ow/2))':"
        f"'max(0\\,min(ih-oh\\,{cy:.6f}*ih-oh/2))'"
    )


def build_segments(edl):
    """Return ordered list of render segments from keep/speed/etc ops.
    Segments are the spans that survive into the output."""
    segs = []
    for op in edl.get("timeline", []):
        kind = op.get("op")
        # `trim` means REMOVE this range (the creative-edit-reason skill's own
        # example is 'trim ... static dead air') — treating it as a keep
        # rendered exactly the footage the model excluded.
        if kind in ("cut", "trim"):
            continue
        if kind in ("keep", "speed", "effect", "overlay_text"):
            seg = {
                "in": tc_to_s(op["in"]),
                "out": tc_to_s(op["out"]),
                "speed": op.get("factor", 1.0) if kind == "speed" else 1.0,
                "effect": op.get("effect") if kind == "effect" else None,
                "amount": op.get("amount", 1.1),
                "text": op.get("text") if kind == "overlay_text" else None,
                "position": op.get("position", "lower-third"),
                "center_x": op.get("center_x", 0.5),
                "center_y": op.get("center_y", 0.5),
                "aspect": op.get("aspect", "9:16"),
            }
            segs.append(seg)
        elif kind == "broll":
            segs.append({"broll": True, "in": tc_to_s(op["in"]),
                         "out": tc_to_s(op["out"]), "note": op.get("note", "")})
    # Sort by in-point so the assemble order is the timeline order.
    segs.sort(key=lambda s: s["in"])
    return segs


def render(edl, source, out_path, crf, preview, dry_run):
    require_binary("ffmpeg")
    has_audio = probe_video(source).has_audio
    segs = build_segments(edl)
    work = Path(tempfile.mkdtemp(prefix="frameforge_edl_"))
    part_files = []
    broll_gaps = []

    scale = "scale=-2:540," if preview else ""

    for i, seg in enumerate(segs):
        if seg.get("broll"):
            broll_gaps.append(seg)
            continue
        dur = max(0.05, seg["out"] - seg["in"])
        part = work / f"part_{i:04d}.mp4"

        vf = []
        if scale:
            vf.append(scale.rstrip(","))
        spd = seg.get("speed", 1.0) or 1.0
        if spd != 1.0:
            vf.append(f"setpts={1.0/spd}*PTS")
        eff = seg.get("effect")
        if eff == "punch_in":
            amt = seg.get("amount", 1.1)
            vf.append(
                f"scale=floor(iw*{amt}/2)*2:floor(ih*{amt}/2)*2,"
                f"crop=floor(iw/{amt}/2)*2:floor(ih/{amt}/2)*2"
            )
        elif eff == "auto_reframe":
            vf.append(auto_reframe_filter(
                seg.get("center_x", 0.5),
                seg.get("center_y", 0.5),
                seg.get("aspect", "9:16"),
            ))
        elif eff == "fade_in":
            vf.append("fade=t=in:st=0:d=0.5")
        elif eff == "fade_out":
            vf.append(f"fade=t=out:st={max(0,dur-0.5)}:d=0.5")
        if seg.get("text"):
            pos = seg["position"]
            y = "h-line_h-40" if pos == "lower-third" else "40"
            font = default_fontfile()
            font_arg = f"fontfile='{filter_path(font)}':" if font else ""
            vf.append(
                f"drawtext={font_arg}text='{esc_text(seg['text'])}':"
                f"fontcolor=white:fontsize=36:box=1:boxcolor=black@0.5:"
                f"boxborderw=12:x=(w-text_w)/2:y={y}"
            )
        vf_str = ",".join(vf) if vf else "null"

        af = []
        if spd != 1.0:
            # atempo only supports 0.5..2.0 per filter; chain if needed.
            t = spd
            chain = []
            while t > 2.0:
                chain.append("atempo=2.0")
                t /= 2.0
            while t < 0.5:
                chain.append("atempo=0.5")
                t /= 0.5
            chain.append(f"atempo={t:.4f}")
            af = chain
        af_str = ",".join(af) if af else "anull"

        cmd = [
            "ffmpeg", "-y", "-ss", f"{seg['in']:.3f}", "-t", f"{dur:.3f}",
            "-i", source,
            "-map", "0:v:0",
        ]
        if has_audio:
            cmd += ["-map", "0:a:0?"]

        cmd += [
            "-vf", vf_str,
        ]
        if has_audio:
            cmd += ["-af", af_str]

        cmd += [
            "-c:v", "libx264", "-crf", str(crf), "-preset", "veryfast",
            "-pix_fmt", "yuv420p",
        ]
        if has_audio:
            cmd += ["-c:a", "aac", "-b:a", "128k"]
        else:
            cmd += ["-an"]
        cmd.append(str(part))

        if dry_run:
            print(" ".join(cmd))
        else:
            try:
                subprocess.run(cmd, capture_output=True, text=True, check=True)
            except subprocess.CalledProcessError as e:
                # The actionable ffmpeg error is at the tail; dumping the full
                # banner+config wall into an agent transcript is pure waste.
                sys.stderr.write(
                    f"[render_edl] segment {i} ({seg['in']:.3f}-{seg['out']:.3f}s) failed:\n"
                )
                tail = "\n".join((e.stderr or "").strip().splitlines()[-15:])
                if tail:
                    sys.stderr.write(tail + "\n")
                raise
        part_files.append(part)

    if dry_run:
        print(f"\n[render_edl] dry run: {len(part_files)} segments would be "
              f"concatenated -> {out_path}")
        if broll_gaps:
            print(f"[render_edl] {len(broll_gaps)} b-roll gaps to fill manually.")
        return

    if not part_files:
        raise RuntimeError("EDL produced no renderable segments.")

    # Concat.
    concat_list = work / "concat.txt"
    def concat_line(path: Path) -> str:
        safe = path.resolve().as_posix().replace("'", "'\\''")
        return f"file '{safe}'\n"

    concat_list.write_text(
        "".join(concat_line(p) for p in part_files), encoding="utf-8"
    )
    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    try:
        subprocess.run(
            ["ffmpeg", "-y", "-f", "concat", "-safe", "0",
             "-i", str(concat_list), "-c", "copy", str(out_path)],
            capture_output=True, text=True, check=True,
        )
    except subprocess.CalledProcessError as e:
        sys.stderr.write("[render_edl] final concat failed:\n")
        tail = "\n".join((e.stderr or "").strip().splitlines()[-15:])
        if tail:
            sys.stderr.write(tail + "\n")
        raise
    print(f"[render_edl] rendered {len(part_files)} segments -> {out_path}")
    if broll_gaps:
        print("[render_edl] b-roll gaps (fill manually):")
        for g in broll_gaps:
            print(f"  - {g['in']:.2f}-{g['out']:.2f}s : {g.get('note','')}")


def main() -> int:
    ap = argparse.ArgumentParser(description="Render a Morphena EDL.")
    ap.add_argument("--edl", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--crf", type=int, default=20)
    ap.add_argument("--preview", action="store_true")
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    with open(args.edl, encoding="utf-8") as f:
        edl = json.load(f)
    source = edl.get("source")
    if not source or not Path(source).exists():
        sys.stderr.write(f"source video not found: {source}\n")
        return 2

    validator = Path(__file__).resolve().parent / "validate_edl.py"
    validation = subprocess.run(
        [sys.executable, str(validator), "--edl", args.edl],
        text=True,
        capture_output=True,
    )
    if validation.stdout:
        print(validation.stdout, end="")
    if validation.stderr:
        print(validation.stderr, end="", file=sys.stderr)
    if validation.returncode != 0:
        return validation.returncode

    render(edl, source, args.out, args.crf, args.preview, args.dry_run)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
