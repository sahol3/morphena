#!/usr/bin/env python3
"""
build_adaptive_sheet.py - Water-filling contact sheets (experimental).

Every VLM contact-sheet pipeline gives every frame the same cell area. That
uniform grid is an unexamined assumption: under the 28x28 patch model the
SHEET has a fixed token price, so pixel area is a budget — and spending it
equally on a decisive close-up and a redundant hold is provably wasteful.

Transfer from information theory: water-filling allocates power to channels
by SNR. Here, sheet area is allocated to frames by evidence utility. With
log legibility (doubling a tiny cell helps far more than doubling a big
one), maximizing sum(u_i * log A_i) s.t. sum(A_i) = A gives the closed form

    A_i = u_i / sum(u) * A        (clamped to [A_min, A_max], redistributed)

Same token bill as a uniform sheet of equal canvas; legibility goes where
the information lives. Emitted as package/adaptive_sheet.jpg + .json with
full cell/content boxes — an additional artifact, the classic grid remains.

Usage:
    python build_adaptive_sheet.py --keyframes keyframes.json \
        --kf-root RUN_DIR --out-dir RUN_DIR/package [--canvas-w 1456]
"""

from __future__ import annotations

import argparse
import math
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from lib.common import (  # noqa: E402
    maybe_reexec_venv, read_json, write_json, image_tokens,
)

maybe_reexec_venv(__file__)

LABEL_H = 16
CELL_ASPECT = 16.0 / 9.0


def frame_utility(kf: dict) -> float:
    """Evidence utility from signals the selector already computed: how much
    changed here, how information-dense the still is, plus a floor so no
    frame vanishes."""
    signals = kf.get("signals", {})
    return (0.15
            + min(1.0, float(kf.get("change_score", 0.0)) * 8.0)
            + float(signals.get("statefulness", 0.0)))


def waterfill_areas(utilities: list[float], total_area: float,
                    min_area: float, max_area: float) -> list[float]:
    """Clamped proportional allocation (water-filling with per-channel caps).

    Unclamped frames share the remaining water proportionally to utility;
    clamped frames are fixed and the pool redistributes. Converges in a few
    passes because each pass only moves frames onto a clamp."""
    n = len(utilities)
    if n == 0:
        return []
    areas = [0.0] * n
    free = set(range(n))
    budget = total_area
    for _ in range(n):
        weight = sum(utilities[i] for i in free)
        if weight <= 0 or not free:
            break
        moved = False
        for i in list(free):
            share = utilities[i] / weight * budget
            if share < min_area or share > max_area:
                areas[i] = min(max_area, max(min_area, share))
                free.remove(i)
                budget -= areas[i]
                moved = True
        if not moved:
            for i in free:
                areas[i] = utilities[i] / weight * budget
            free.clear()
            break
    for i in free:
        areas[i] = min_area
    return areas


def shelf_pack(areas: list[float], canvas_w: int) -> tuple[list[dict], int]:
    """Shelf packing of 16:9 cells (+label strip) sized from their areas.

    Frames are placed in descending area order so shelf heights are
    monotone-ish and waste stays small. Returns cell boxes (with the
    original frame order preserved via 'index') and the canvas height."""
    order = sorted(range(len(areas)), key=lambda i: areas[i], reverse=True)
    boxes: list[dict] = [None] * len(areas)  # type: ignore[list-item]
    x, y, shelf_h = 0, 0, 0
    for i in order:
        w = max(48, int(round(math.sqrt(areas[i] * CELL_ASPECT))))
        w = min(w, canvas_w)
        h = int(round(w / CELL_ASPECT)) + LABEL_H
        if x + w > canvas_w:
            x, y = 0, y + shelf_h
            shelf_h = 0
        boxes[i] = {"index": i, "x": x, "y": y, "w": w, "h": h}
        x += w
        shelf_h = max(shelf_h, h)
    return boxes, y + shelf_h


def main() -> int:
    ap = argparse.ArgumentParser(description="Water-filling adaptive contact sheet.")
    ap.add_argument("--keyframes", required=True)
    ap.add_argument("--kf-root", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--canvas-w", type=int, default=1456)
    ap.add_argument("--target-h", type=int, default=880,
                    help="Approximate canvas height the area budget assumes.")
    args = ap.parse_args()

    from PIL import Image, ImageDraw, ImageFont

    kf_doc = read_json(args.keyframes)
    kfs = kf_doc.get("keyframes", [])
    if not kfs:
        print("[adaptive_sheet] no keyframes; nothing to do")
        return 0

    utilities = [frame_utility(kf) for kf in kfs]
    total_area = float(args.canvas_w * args.target_h)
    min_area = 48 * (27 + LABEL_H)          # floor: still identifiable
    max_area = total_area / max(4, len(kfs) // 3)  # cap: no frame hogs the sheet
    areas = waterfill_areas(utilities, total_area, min_area, max_area)
    boxes, canvas_h = shelf_pack(areas, args.canvas_w)

    sheet = Image.new("RGB", (args.canvas_w, canvas_h), (16, 16, 18))
    draw = ImageDraw.Draw(sheet)
    try:
        font = ImageFont.truetype(r"C:\Windows\Fonts\arialbd.ttf", 12)
    except Exception:  # noqa: BLE001
        font = ImageFont.load_default()

    records = []
    for kf, utility, area, box in zip(kfs, utilities, areas, boxes):
        inner_w, inner_h = box["w"], box["h"] - LABEL_H
        try:
            im = Image.open(Path(args.kf_root) / kf["file"]).convert("RGB")
            im = im.resize((inner_w, inner_h), Image.LANCZOS)
            sheet.paste(im, (box["x"], box["y"] + LABEL_H))
        except Exception:  # noqa: BLE001
            draw.rectangle([box["x"], box["y"] + LABEL_H,
                            box["x"] + inner_w, box["y"] + box["h"]],
                           fill=(40, 40, 44))
        draw.rectangle([box["x"], box["y"], box["x"] + inner_w,
                        box["y"] + LABEL_H], fill=(0, 0, 0))
        draw.text((box["x"] + 3, box["y"] + 2),
                  f"#{kf['id']} {kf['timecode']}", fill=(235, 235, 235), font=font)
        records.append({
            "keyframe_id": kf["id"],
            "citation": f"#{kf['id']}@{kf['timecode']}",
            "utility": round(utility, 4),
            "area_share": round(area / total_area, 4),
            "cell_bbox_px": [box["x"], box["y"], box["w"], box["h"]],
        })

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    sheet.save(out_dir / "adaptive_sheet.jpg", quality=88)
    tokens = image_tokens(args.canvas_w, canvas_h)
    uniform_share = 1.0 / len(kfs)
    top = max(records, key=lambda r: r["area_share"])
    write_json({
        "method": "waterfill_area_allocation_v1",
        "objective": "maximize sum(u_i*log A_i) s.t. sum(A_i)=A -> A_i ~ u_i",
        "canvas_px": [args.canvas_w, canvas_h],
        "est_tokens": tokens,
        "frame_count": len(records),
        "uniform_share": round(uniform_share, 4),
        "max_amplification": round(top["area_share"] / uniform_share, 2),
        "cells": records,
    }, out_dir / "adaptive_sheet.json")
    print(f"[adaptive_sheet] {len(records)} frames on {args.canvas_w}x{canvas_h} "
          f"({tokens} tok); top frame {top['citation']} gets "
          f"{top['area_share'] / uniform_share:.1f}x uniform area")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
