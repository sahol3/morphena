#!/usr/bin/env python3
"""
build_timeline.py - Render a compact SVG timeline of scenes, keyframes, and highlights.
"""

from __future__ import annotations

import argparse
import html
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from lib.common import maybe_reexec_venv, read_json, hhmmss  # noqa: E402

maybe_reexec_venv(__file__)


def esc(value) -> str:
    return html.escape("" if value is None else str(value))


def main() -> int:
    ap = argparse.ArgumentParser(description="Build Morphena timeline SVG.")
    ap.add_argument("--scenes", required=True)
    ap.add_argument("--keyframes", required=True)
    ap.add_argument("--coverage", default="")
    ap.add_argument("--highlights", default="")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    scenes_doc = read_json(args.scenes)
    kf_doc = read_json(args.keyframes)
    coverage = read_json(args.coverage) if args.coverage and Path(args.coverage).exists() else {}
    highlights = read_json(args.highlights) if args.highlights and Path(args.highlights).exists() else {}

    scenes = scenes_doc.get("scenes", [])
    kfs = kf_doc.get("keyframes", [])
    duration = float(kf_doc.get("meta", {}).get("duration_s") or scenes_doc.get("meta", {}).get("duration_s") or 1.0)
    duration = max(duration, 0.001)
    highlight_ids = {m.get("keyframe_id") for m in highlights.get("ranked_moments", [])}

    width = 1200
    height = 250
    left = 64
    right = 24
    top = 42
    track_h = 48
    axis_y = top + track_h + 38
    usable = width - left - right

    def x_for(t: float) -> float:
        return left + max(0.0, min(duration, t)) / duration * usable

    colors = ["#dfe7fd", "#dff2e1", "#fff0cc", "#fce1e4", "#e7e2f8", "#d9f3f5"]
    parts = [
        f"<svg xmlns='http://www.w3.org/2000/svg' width='{width}' height='{height}' viewBox='0 0 {width} {height}'>",
        "<style>text{font-family:Segoe UI,Arial,sans-serif;font-size:13px;fill:#202124}.muted{fill:#5f6368}.small{font-size:11px}.axis{stroke:#5f6368;stroke-width:1}.kf{fill:#202124}.hi{fill:#d93025}.scene{stroke:#fff;stroke-width:1}.flag{fill:#b3261e}</style>",
        "<rect width='100%' height='100%' fill='#f8f8f3'/>",
        f"<text x='{left}' y='24' font-size='18' font-weight='700'>Morphena timeline</text>",
        f"<text x='{width-right-260}' y='24' class='muted'>duration {esc(hhmmss(duration))}</text>",
    ]

    for i, scene in enumerate(scenes):
        x0 = x_for(float(scene.get("start_s", 0.0)))
        x1 = x_for(float(scene.get("end_s", duration)))
        w = max(2.0, x1 - x0)
        color = colors[i % len(colors)]
        parts.append(
            f"<rect class='scene' x='{x0:.2f}' y='{top}' width='{w:.2f}' height='{track_h}' fill='{color}'/>"
        )
        if w > 44:
            parts.append(
                f"<text x='{x0 + 6:.2f}' y='{top + 20}' class='small'>scene {esc(scene.get('index'))}</text>"
            )

    parts.append(f"<line x1='{left}' y1='{axis_y}' x2='{width-right}' y2='{axis_y}' class='axis'/>")
    tick_count = 6
    for i in range(tick_count + 1):
        t = duration * i / tick_count
        x = x_for(t)
        parts.append(f"<line x1='{x:.2f}' y1='{axis_y - 5}' x2='{x:.2f}' y2='{axis_y + 5}' class='axis'/>")
        parts.append(f"<text x='{x - 28:.2f}' y='{axis_y + 22}' class='small muted'>{esc(hhmmss(t))}</text>")

    for kf in kfs:
        x = x_for(float(kf.get("timestamp_s", 0.0)))
        kid = kf.get("id")
        is_hi = kid in highlight_ids
        r = 5 if is_hi else 3
        cls = "hi" if is_hi else "kf"
        y = axis_y - 18 if is_hi else axis_y - 10
        parts.append(f"<circle class='{cls}' cx='{x:.2f}' cy='{y}' r='{r}'/>")
        if is_hi:
            parts.append(f"<text x='{x + 6:.2f}' y='{y - 7}' class='small'>#{esc(kid)}</text>")

    for risk in coverage.get("motion_risks", [])[:8]:
        start = float(risk.get("duration_s", 0.0))
        label = f"risk {risk.get('risk')}"
        x = x_for(float(risk.get("from_s", 0.0))) if "from_s" in risk else left
        parts.append(f"<text x='{x:.2f}' y='{height - 18}' class='small flag'>{esc(label)}</text>")
        _ = start

    score = coverage.get("coverage_score")
    if score is not None:
        parts.append(f"<text x='{left}' y='{height - 18}' class='muted'>coverage {esc(score)}/100</text>")

    parts.append("</svg>")
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("\n".join(parts), encoding="utf-8")
    print(f"[build_timeline] -> {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
