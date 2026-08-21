#!/usr/bin/env python3
"""
validate_edl.py - Validate a Morphena EDL before rendering.

The renderer is deterministic, but an LLM-authored EDL should be audited before
ffmpeg sees it. This script checks schema shape, operation-specific fields,
timecode ordering, source bounds, and overlapping timeline decisions.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from lib.common import maybe_reexec_venv, probe_video, write_json  # noqa: E402

maybe_reexec_venv(__file__)


OPS = {"keep", "cut", "trim", "speed", "overlay_text", "effect", "broll"}
# crossfade is intentionally absent: the renderer has no implementation for
# it, and validating an op that silently renders as a plain segment breaks
# the model's trust in its own capability list.
EFFECTS = {"punch_in", "fade_in", "fade_out", "auto_reframe"}


def tc_to_s(tc) -> float:
    if isinstance(tc, (int, float)):
        return float(tc)
    parts = [float(p) for p in str(tc).split(":")]
    while len(parts) < 3:
        parts.insert(0, 0.0)
    return parts[-3] * 3600 + parts[-2] * 60 + parts[-1]


def main() -> int:
    ap = argparse.ArgumentParser(description="Validate a Morphena EDL.")
    ap.add_argument("--edl", required=True)
    ap.add_argument("--out", default="")
    ap.add_argument("--strict", action="store_true",
                    help="Exit nonzero on warnings as well as errors.")
    args = ap.parse_args()

    with open(args.edl, encoding="utf-8") as f:
        edl = json.load(f)

    errors = []
    warnings = []
    source = edl.get("source")
    source_path = Path(source) if source else None
    duration = None
    if not source:
        errors.append("EDL missing `source`.")
    elif not source_path.exists():
        errors.append(f"source video not found: {source}")
    else:
        try:
            duration = probe_video(source_path).duration_s
        except Exception as exc:  # noqa: BLE001
            errors.append(f"could not probe source: {exc}")

    timeline = edl.get("timeline")
    if not isinstance(timeline, list) or not timeline:
        errors.append("EDL `timeline` must be a non-empty list.")
        timeline = []

    renderable = []
    last_in = -1.0
    for i, op in enumerate(timeline):
        if not isinstance(op, dict):
            errors.append(f"timeline[{i}] is not an object.")
            continue
        kind = op.get("op")
        if kind not in OPS:
            errors.append(f"timeline[{i}] unknown op: {kind}")
            continue
        if "in" not in op or "out" not in op:
            errors.append(f"timeline[{i}] missing `in` or `out`.")
            continue
        try:
            in_s = tc_to_s(op["in"])
            out_s = tc_to_s(op["out"])
        except Exception as exc:  # noqa: BLE001
            errors.append(f"timeline[{i}] invalid timecode: {exc}")
            continue
        if out_s <= in_s:
            errors.append(f"timeline[{i}] out <= in ({op['in']} -> {op['out']}).")
        if in_s < 0:
            errors.append(f"timeline[{i}] negative in-point.")
        if duration is not None and out_s > duration + 0.05:
            errors.append(
                f"timeline[{i}] out-point {out_s:.3f}s exceeds source duration {duration:.3f}s."
            )
        if in_s < last_in:
            warnings.append(f"timeline[{i}] starts before a previous op; render will sort by in-point.")
        last_in = max(last_in, in_s)

        if kind == "speed":
            factor = float(op.get("factor", 0))
            if factor <= 0:
                errors.append(f"timeline[{i}] speed factor must be > 0.")
            elif factor < 0.25 or factor > 8:
                warnings.append(f"timeline[{i}] speed factor {factor} is extreme.")
        elif kind == "overlay_text":
            text = str(op.get("text", "")).strip()
            if not text:
                errors.append(f"timeline[{i}] overlay_text missing non-empty text.")
            if len(text) > 120:
                warnings.append(f"timeline[{i}] overlay_text is long and may overflow.")
        elif kind == "effect":
            effect = op.get("effect")
            if effect not in EFFECTS:
                errors.append(f"timeline[{i}] unsupported effect: {effect}")
            if effect == "punch_in":
                amount = float(op.get("amount", 1.0))
                if not (1.0 <= amount <= 2.0):
                    warnings.append(f"timeline[{i}] punch_in amount {amount} may be impractical.")
            elif effect == "auto_reframe":
                aspect = str(op.get("aspect", "9:16"))
                if aspect != "9:16":
                    warnings.append(f"timeline[{i}] auto_reframe aspect {aspect} is not the 9:16 default.")
                for key in ("center_x", "center_y"):
                    value = float(op.get(key, 0.5))
                    if not (0.0 <= value <= 1.0):
                        errors.append(f"timeline[{i}] auto_reframe {key} must be in [0, 1].")

        if kind not in {"cut", "trim", "broll"}:
            renderable.append({"index": i, "op": kind, "in_s": in_s, "out_s": out_s})

    if not errors and timeline and not renderable:
        errors.append(
            "EDL has no renderable segments (only cut/trim/broll ops); "
            "nothing would be rendered."
        )

    # Sweep in in-point order with a running max end so a span containing
    # several later spans is caught too; adjacent-pair checks on file order
    # both missed real overlaps and flagged non-overlapping pairs.
    max_end = None
    max_end_index = None
    for cur in sorted(renderable, key=lambda r: (r["in_s"], r["out_s"])):
        if max_end is not None and cur["in_s"] < max_end - 0.001:
            warnings.append(
                f"renderable ops overlap: timeline[{max_end_index}] and "
                f"timeline[{cur['index']}] duplicate "
                f"{min(max_end, cur['out_s']) - cur['in_s']:.3f}s of footage."
            )
        if max_end is None or cur["out_s"] > max_end:
            max_end = cur["out_s"]
            max_end_index = cur["index"]

    report = {
        "edl": args.edl,
        "source": source,
        "source_duration_s": duration,
        "timeline_count": len(timeline),
        "renderable_count": len(renderable),
        "valid": not errors and not (args.strict and warnings),
        "errors": errors,
        "warnings": warnings,
    }
    if args.out:
        write_json(report, args.out)

    if errors:
        print(f"[validate_edl] FAIL: {len(errors)} error(s), {len(warnings)} warning(s)")
        for err in errors:
            print(f"  ERROR: {err}")
        for warn in warnings:
            print(f"  WARN : {warn}")
        return 2
    if args.strict and warnings:
        print(f"[validate_edl] FAIL(strict): {len(warnings)} warning(s)")
        for warn in warnings:
            print(f"  WARN : {warn}")
        return 2
    print(f"[validate_edl] PASS: {len(timeline)} ops, {len(warnings)} warning(s)")
    for warn in warnings:
        print(f"  WARN : {warn}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
