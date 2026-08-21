#!/usr/bin/env python3
"""
build_package.py - Assemble the token-budgeted package handed to Claude Opus.

Stage 4, the payoff. Takes keyframes + motion summaries + transcript and builds:

  1. contact_sheets/ : labelled grids (contact sheets / mosaics) that tile many
     keyframes into a few images. One grid costs one image's worth of tokens, so
     this is the single biggest token lever. Each cell is captioned with its
     keyframe id and timecode so the model can refer to frames precisely and
     request a full-resolution single frame when it needs to inspect detail.

  2. detail_frames/ : a small reserve of full-resolution single frames for
     moments flagged high-change, kept separate so the model gets crisp detail
     where it matters without paying full-res cost everywhere.

  3. package.json + package.md : the structured brief. package.md is the actual
     text block you paste/inject alongside the images: it interleaves the
     timeline, transcript sections, and per-gap motion sentences, and tells the
     model exactly how to read the contact sheets and how to ask for more.

  4. token_report.json : a concrete budget — naive full-frame cost vs this
     package's cost — so the saving is auditable.

Design choice on grids vs singles: research and practice both show multimodal
LLMs read a moderate grid (e.g. 3x3 or 4x4) well, but accuracy degrades as cells
shrink. We default to 9 cells per sheet at a legible cell size and let the user
trade density for clarity. The model is told the grid is a *map*, and that it
can call out any cell id to receive that frame full-resolution.

Usage:
    python build_package.py --keyframes keyframes.json --motion motion.json \
        --transcript transcript.json --out-dir OUT \
        [--grid-cols 3 --grid-rows 3] [--cell-width 512 --cell-height 288] \
        [--detail-top-k 8] [--label-cells]
"""

from __future__ import annotations

import argparse
import math
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from lib.common import (  # noqa: E402
    maybe_reexec_venv, read_json, write_json, ensure_dir,
    image_tokens, grid_tokens, resized_image_size, hhmmss
)

maybe_reexec_venv(__file__)


def letterbox_fit(src_w: int, src_h: int, cell_w: int, cell_h: int) -> tuple[int, int, int, int]:
    """Aspect-preserving fit of a frame into a cell: (new_w, new_h, off_x, off_y).

    Force-stretching every frame to the cell distorted vertical/4:3 footage in
    the model's primary visual evidence and broke the linear mapping from
    source-frame coordinates to sheet pixels."""
    scale = min(cell_w / max(src_w, 1), cell_h / max(src_h, 1))
    new_w = max(1, int(round(src_w * scale)))
    new_h = max(1, int(round(src_h * scale)))
    return new_w, new_h, (cell_w - new_w) // 2, (cell_h - new_h) // 2


def make_contact_sheets(kfs, kf_root, out_dir, cols, rows, cw, ch, label, vision_tier):
    from PIL import Image, ImageDraw, ImageFont

    # The '#id timecode' label is the citation mechanism inside the sheet, so
    # a legible truetype font matters on every platform, not just Linux.
    font_candidates = [
        r"C:\Windows\Fonts\arialbd.ttf",
        r"C:\Windows\Fonts\segoeuib.ttf",
        r"C:\Windows\Fonts\arial.ttf",
        "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
        "/System/Library/Fonts/Supplemental/Arial Bold.ttf",
        "/System/Library/Fonts/Supplemental/Arial.ttf",
    ]
    font = None
    for candidate in font_candidates:
        try:
            font = ImageFont.truetype(candidate, 16)
            break
        except Exception:
            continue
    if font is None:
        font = ImageFont.load_default()

    per_sheet = cols * rows
    sheets = []
    label_h = 22 if label else 0

    for start in range(0, len(kfs), per_sheet):
        batch = kfs[start:start + per_sheet]
        # A partial final sheet only pays for the rows it actually uses —
        # a 10-keyframe run used to bill a full empty-bottomed grid.
        rows_used = max(1, math.ceil(len(batch) / cols))
        sheet_w = cols * cw
        sheet_h = rows_used * (ch + label_h)
        sheet = Image.new("RGB", (sheet_w, sheet_h), (16, 16, 18))
        draw = ImageDraw.Draw(sheet)

        content_boxes = []
        for j, kf in enumerate(batch):
            r, c = divmod(j, cols)
            x = c * cw
            y = r * (ch + label_h)
            img_path = Path(kf_root) / kf["file"]
            try:
                im = Image.open(img_path).convert("RGB")
                new_w, new_h, off_x, off_y = letterbox_fit(im.width, im.height, cw, ch)
                im = im.resize((new_w, new_h), Image.LANCZOS)
                sheet.paste(im, (x + off_x, y + label_h + off_y))
                content_boxes.append([off_x, off_y, new_w, new_h])
            except Exception:
                draw.rectangle([x, y + label_h, x + cw, y + ch + label_h],
                               fill=(40, 40, 44))
                content_boxes.append(None)
            if label:
                cap = f"#{kf['id']}  {kf['timecode']}"
                draw.rectangle([x, y, x + cw, y + label_h], fill=(0, 0, 0))
                draw.text((x + 4, y + 3), cap, fill=(235, 235, 235), font=font)

        sheet_idx = len(sheets)
        fname = f"sheet_{sheet_idx:03d}.jpg"
        sheet.save(out_dir / fname, quality=88)
        sheets.append({
            "file": f"contact_sheets/{fname}",
            "sheet_index": sheet_idx,
            "keyframe_ids": [k["id"] for k in batch],
            "cols": cols, "rows": rows_used,
            "cell_w": cw, "cell_h": ch,
            "pixel_w": sheet_w, "pixel_h": sheet_h,
            # Cell-relative [x, y, w, h] of the visible frame inside each
            # cell (below the label strip), aligned with keyframe_ids.
            "content_bboxes": content_boxes,
            # The model perceives the tier-resized sheet, not the rendered
            # pixels; spatial pointing must divide by this scale.
            "model_visible_scale": round(
                min(1.0, resized_image_size(sheet_w, sheet_h, tier=vision_tier)[0] / sheet_w), 6
            ),
            "vision_tier": vision_tier,
            "est_tokens": grid_tokens(cols, rows_used, cw, ch + label_h, tier=vision_tier),
        })
    return sheets


def copy_detail_frames(kfs, kf_root, out_dir, top_k, vision_tier):
    """Reserve the highest-change keyframes as full-res detail frames."""
    from PIL import Image

    ranked = sorted(kfs, key=lambda k: k.get("change_score", 0), reverse=True)
    chosen = ranked[:top_k]
    details = []
    for kf in chosen:
        src = Path(kf_root) / kf["file"]
        dst_name = f"detail_{kf['id']:04d}.jpg"
        try:
            im = Image.open(src).convert("RGB")
            im.save(out_dir / dst_name, quality=92)
            details.append({
                "file": f"detail_frames/{dst_name}",
                "keyframe_id": kf["id"],
                "timecode": kf["timecode"],
                "width": im.width, "height": im.height,
                "vision_tier": vision_tier,
                "est_tokens": image_tokens(im.width, im.height, tier=vision_tier),
                "reason": kf.get("reason", ""),
                "change_score": kf.get("change_score", 0),
            })
        except Exception:
            continue
    details.sort(key=lambda d: d["keyframe_id"])
    return details


def detail_summary_lines(detail_dossier, compact: bool = False) -> list[str]:
    if not detail_dossier:
        return []
    summary = detail_dossier.get("summary", {})
    observations = detail_dossier.get("observations", [])
    transitions = detail_dossier.get("transitions", [])
    lines = []
    atoms = summary.get("evidence_atom_count")
    per_kf = summary.get("detail_atoms_per_keyframe")
    text_frames = summary.get("text_like_keyframe_count")
    kf_count = summary.get("keyframe_count")
    motifs = summary.get("recurring_motif_count")
    if compact:
        # Compact mode is a vision-first index. Detail atoms stay in the
        # sidecars; summarizing them here breaks the low-text token contract.
        return []

    lines.append("## Local detail dossier")
    lines.append(
        f"- Evidence atoms: **{atoms}** ({per_kf} per keyframe); "
        f"text-like frames {text_frames}/{kf_count}; recurring motifs {motifs}."
    )
    ocr = summary.get("ocr", {})
    lines.append(
        f"- OCR lane: {ocr.get('status')} "
        f"({ocr.get('frames_with_text', 0)} frames with decoded text)."
    )
    ranked = sorted(observations, key=lambda obs: obs.get("atom_count", 0), reverse=True)[:8]
    if ranked:
        lines.append("- Highest-atom frames:")
        for obs in ranked:
            text = obs.get("features", {}).get("text", {})
            atoms_bits = ", ".join(obs.get("evidence_atoms", [])[:8])
            lines.append(
                f"  - `#{obs.get('keyframe_id')}` {obs.get('timecode')} "
                f"{obs.get('shot_class')}; text regions {text.get('region_count')} "
                f"bands {text.get('band_count')} zone {text.get('zone')}; "
                f"atoms {obs.get('atom_count')}; {atoms_bits}"
            )
    strong = sorted(transitions, key=lambda tr: tr.get("transition_score", 0), reverse=True)[:6]
    if strong:
        lines.append("- Strong local visual transitions:")
        for trans in strong:
            atom_text = ", ".join(trans.get("evidence_atoms", [])[:3]) or "numeric visual delta"
            lines.append(
                f"  - `#{trans.get('from_keyframe')}`->`#{trans.get('to_keyframe')}` "
                f"({trans.get('from_timecode')}-{trans.get('to_timecode')}): "
                f"score {trans.get('transition_score')}; {atom_text}"
            )
    lines.append("")
    return lines


def build_compact_markdown(meta, kfs, motion_gaps, transcript, sheets, details, coverage, highlights, detail_dossier=None):
    """Minimal prompt text for vision-first runs.

    The contact-sheet labels carry frame ids and timecodes; model_context.* carries
    the heavier structured contract. This mode keeps text from dominating the
    visual-token budget on dense storyboard tasks.
    """
    dur = meta.get("duration_s", 0)
    coverage_bits = []
    if coverage:
        tc = coverage.get("temporal_coverage", {})
        sc = coverage.get("scene_coverage", {})
        coverage_bits = [
            f"coverage {coverage.get('coverage_score')}/100",
            f"readiness {coverage.get('evidence_readiness_score', coverage.get('coverage_score'))}/100",
            f"scenes {sc.get('covered_scene_count')}/{sc.get('scene_count')}",
            f"max gap {tc.get('max_gap_s')}s",
        ]

    sheet_bits = []
    for sh in sheets:
        ids = f"#{sh['keyframe_ids'][0]}-#{sh['keyframe_ids'][-1]}" if sh.get("keyframe_ids") else "empty"
        sheet_bits.append(f"{Path(sh['file']).name} {ids}")

    detail_bits = [
        f"{d['file']}=#{d['keyframe_id']}@{d['timecode']}"
        for d in details
    ]

    lines = [
        "# FF",
        "Cite #id/time. Ask full-res by #id.",
    ]
    if coverage_bits and not sheets:
        lines.append("Audit: " + "; ".join(str(bit) for bit in coverage_bits if bit))
    if motion_gaps:
        high_motion = [g for g in motion_gaps if str(g.get("risk", "")).lower() in {"high", "medium"}]
        if high_motion:
            lines.append(
                "Motion risk: "
                + "; ".join(
                    f"#{g['from_keyframe']}->{g['to_keyframe']} {g.get('motion_bucket', '')}"
                    for g in high_motion[:6]
                )
            )
    lines.append("Sheets: " + "; ".join(sheet_bits))
    if detail_bits:
        lines.append("Detail: " + "; ".join(detail_bits))
    for line in detail_summary_lines(detail_dossier, compact=True):
        lines.append(line)
    if (transcript or {}).get("segments"):
        lines.append("Transcript exists in model_context; align visual claims to cited frames.")
    return "\n".join(lines) + "\n"


def build_markdown(meta, kfs, motion_gaps, transcript, sheets, details, coverage, highlights, mode="full", detail_dossier=None):
    """The human/model-readable brief. This is the text the orchestrator
    injects alongside the contact-sheet images."""
    if mode == "compact":
        return build_compact_markdown(meta, kfs, motion_gaps, transcript, sheets, details, coverage, highlights, detail_dossier)

    lines = []
    lines.append("# Morphena visual package")
    lines.append("")

    dur = meta.get("duration_s", 0)
    lines.append(
        f"Source: `{Path(meta.get('path','video')).name}` | "
        f"{hhmmss(dur)} | {meta.get('fps',0):.2f} fps | "
        f"{meta.get('width')}x{meta.get('height')} | "
        f"{len(kfs)} keyframes."
    )
    lines.append("")

    if coverage:
        lines.append("## Coverage audit")
        tc = coverage.get("temporal_coverage", {})
        sc = coverage.get("scene_coverage", {})
        lines.append(
            f"- Coverage score: **{coverage.get('coverage_score')}/100** "
            f"(evidence readiness {coverage.get('evidence_readiness_score', coverage.get('coverage_score'))}/100; "
            f"scenes {sc.get('covered_scene_count')}/{sc.get('scene_count')}, "
            f"max gap {tc.get('max_gap_s')}s, p95 gap {tc.get('p95_gap_s')}s)."
        )
        salience = coverage.get("selection_audit", {}).get("salience", {})
        if salience:
            lines.append(
                f"- Salience capture: recall {salience.get('recall')}, "
                f"mass {salience.get('mass_capture')}, radius {salience.get('capture_radius_s')}s."
            )
        observability = coverage.get("selection_audit", {}).get("observability", {})
        if observability:
            lines.append(
                f"- State observability: score {observability.get('observability_score')}/100, "
                f"signal capture {observability.get('signal_capture')}, "
                f"unobserved signal mass {observability.get('unobserved_signal_mass')}."
            )
        for flag in coverage.get("flags", [])[:4]:
            lines.append(f"- {flag}")
        risks = coverage.get("motion_risks", [])
        if risks:
            lines.append("- Review flagged motion gaps before frame-critical edits:")
            for risk in risks[:5]:
                lines.append(
                    f"  - `#{risk['from_keyframe']}`->`#{risk['to_keyframe']}` "
                    f"({risk['from_timecode']}-{risk['to_timecode']}): "
                    f"{risk['motion_bucket']} motion, risk {risk['risk']}"
                )
        lines.append("")

    moments = (highlights or {}).get("ranked_moments", [])
    if moments:
        lines.append("## Ranked edit/inspection moments")
        for moment in moments[:10]:
            lines.append(
                f"- `#{moment['keyframe_id']}` {moment['timecode']} "
                f"(scene {moment['scene_index']}, salience {moment['salience']}): "
                f"{moment['suggested_use']}"
            )
        lines.append("")

    lines.extend(detail_summary_lines(detail_dossier, compact=False))

    lines.append("## How to read this package")
    lines.append(
        "- The **contact sheets** are a visual map of the whole video. Each cell "
        "is a keyframe labelled `#id  timecode`. Cells are sampled adaptively: "
        "more where the footage changes, fewer where it is static, so every "
        "meaningful state is represented."
    )
    lines.append(
        "- **Motion between keyframes** is described in text below, because the "
        "movement that happens between two cells is not visible in the stills."
    )
    lines.append(
        "- A few **detail frames** are provided full-resolution for the highest-"
        "change moments. If you need any other cell at full resolution to inspect "
        "fine detail (text, faces, artifacts), ask for it by `#id` and the "
        "orchestrator will supply it."
    )
    lines.append(
        "- The package is sampled evidence, not complete coverage: do not "
        "invent content for unsampled intervals (the coverage audit flags the "
        "risky gaps). Make creative and editing decisions against keyframe "
        "ids and timecodes, and request full-res frames where evidence is thin."
    )
    lines.append("")

    # Timeline of keyframes.
    lines.append("## Keyframe timeline")
    for kf in kfs:
        lines.append(
            f"- `#{kf['id']}` {kf['timecode']} "
            f"(scene {kf['scene_index']}, {kf['reason']}, "
            f"change {kf['change_score']})"
        )
    lines.append("")

    # Motion sentences.
    if motion_gaps:
        lines.append("## Motion between keyframes")
        for g in motion_gaps:
            lines.append(
                f"- `#{g['from_keyframe']}`->`#{g['to_keyframe']}` "
                f"({g['from_timecode']}-{g['to_timecode']}): {g['summary']}"
            )
        lines.append("")

    # Transcript by section.
    secs = (transcript or {}).get("sections", [])
    segs = (transcript or {}).get("segments", [])
    if segs:
        lines.append("## Transcript")
        if secs and len(secs) > 1:
            for sec in secs:
                lines.append(
                    f"\n### Section {sec['section_id']} "
                    f"({sec['from_timecode']}-{sec['to_timecode']}, "
                    f"scenes {sec['scenes']})"
                )
                lines.append(sec.get("transcript", "") or "(no speech)")
        else:
            for s in segs:
                lines.append(f"- [{s['timecode']}] {s['text']}")
        lines.append("")
    else:
        lines.append("## Transcript")
        lines.append("(no speech detected or no transcript available)")
        lines.append("")

    # Sheet index.
    lines.append("## Contact sheet index")
    for sh in sheets:
        ids = ", ".join(f"#{i}" for i in sh["keyframe_ids"])
        lines.append(
            f"- `{sh['file']}` ({sh['cols']}x{sh['rows']}): cells {ids}"
        )
    if details:
        lines.append("")
        lines.append("## Detail frames (full resolution)")
        for d in details:
            lines.append(f"- `{d['file']}` = keyframe `#{d['keyframe_id']}` ({d['timecode']})")
    lines.append("")
    return "\n".join(lines)


def main() -> int:
    ap = argparse.ArgumentParser(description="Build the Opus visual package.")
    ap.add_argument("--keyframes", required=True)
    ap.add_argument("--motion", default="")
    ap.add_argument("--transcript", default="")
    ap.add_argument("--coverage", default="")
    ap.add_argument("--highlights", default="")
    ap.add_argument("--detail-dossier", default="")
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--grid-cols", type=int, default=3)
    ap.add_argument("--grid-rows", type=int, default=3)
    ap.add_argument("--cell-width", type=int, default=512)
    ap.add_argument("--cell-height", type=int, default=288)
    ap.add_argument("--detail-top-k", type=int, default=8)
    ap.add_argument("--brief-mode", default="full", choices=["full", "compact"],
                    help="full = explanatory package.md; compact = vision-first low-text brief.")
    ap.add_argument("--label-cells", action="store_true", default=True)
    ap.add_argument("--vision-tier", default="standard", choices=["standard", "high"],
                    help="Claude vision resolution tier used for token accounting.")
    args = ap.parse_args()

    kf_doc = read_json(args.keyframes)
    kf_root = Path(args.keyframes).parent
    kfs = kf_doc["keyframes"]
    meta = kf_doc["meta"]

    motion = read_json(args.motion)["gaps"] if args.motion and Path(args.motion).exists() else []
    transcript = read_json(args.transcript) if args.transcript and Path(args.transcript).exists() else {}
    coverage = read_json(args.coverage) if args.coverage and Path(args.coverage).exists() else {}
    highlights = read_json(args.highlights) if args.highlights and Path(args.highlights).exists() else {}
    detail_dossier = read_json(args.detail_dossier) if args.detail_dossier and Path(args.detail_dossier).exists() else {}

    out_dir = ensure_dir(args.out_dir)
    sheets_dir = ensure_dir(out_dir / "contact_sheets")
    detail_dir = ensure_dir(out_dir / "detail_frames")

    sheets = make_contact_sheets(
        kfs, kf_root, sheets_dir,
        args.grid_cols, args.grid_rows,
        args.cell_width, args.cell_height, args.label_cells,
        args.vision_tier,
    )
    details = copy_detail_frames(kfs, kf_root, detail_dir, args.detail_top_k, args.vision_tier)

    md = build_markdown(
        meta, kfs, motion, transcript, sheets, details, coverage, highlights, args.brief_mode, detail_dossier
    )
    (out_dir / "package.md").write_text(md, encoding="utf-8")

    # Token budget report.
    sheet_tokens = sum(s["est_tokens"] for s in sheets)
    detail_tokens = sum(d["est_tokens"] for d in details)
    # Rough text token estimate: ~1 token per 4 chars.
    text_tokens = int(len(md) / 4)
    package_total = sheet_tokens + detail_tokens + text_tokens

    fps = meta.get("fps", 30) or 30
    dur = meta.get("duration_s", 0) or 0
    full_frame_count = int(fps * dur)
    source_w = meta.get("width", 1280)
    source_h = meta.get("height", 720)
    naive_per_frame = image_tokens(source_w, source_h, tier=args.vision_tier)
    visible_w, visible_h = resized_image_size(source_w, source_h, tier=args.vision_tier)
    naive_total = full_frame_count * naive_per_frame
    one_fps_total = int(dur) * naive_per_frame

    token_report = {
        "vision_model": {
            "tier": args.vision_tier,
            "patch_size": 28,
            "source_visible_size": [visible_w, visible_h],
            "source_frame_tokens": naive_per_frame,
        },
        "package": {
            "brief_mode": args.brief_mode,
            "grid_cols": args.grid_cols,
            "grid_rows": args.grid_rows,
            "cell_width": args.cell_width,
            "cell_height": args.cell_height,
            "sheet_capacity": args.grid_cols * args.grid_rows,
            "contact_sheets": len(sheets),
            "sheet_tokens": sheet_tokens,
            "detail_frames": len(details),
            "detail_tokens": detail_tokens,
            "text_tokens": text_tokens,
            "package_total_tokens": package_total,
        },
        "baselines": {
            "every_frame": {
                "frames": full_frame_count,
                "tokens": naive_total,
            },
            "one_fps": {
                "frames": int(dur),
                "tokens": one_fps_total,
            },
        },
        "reduction_vs_every_frame": (
            round(naive_total / package_total, 1) if package_total else None
        ),
        "reduction_vs_one_fps": (
            round(one_fps_total / package_total, 1) if package_total else None
        ),
    }
    write_json(token_report, out_dir / "token_report.json")

    write_json({
        "meta": meta,
        "keyframe_count": len(kfs),
        "contact_sheets": sheets,
        "detail_frames": details,
        "has_motion": bool(motion),
        "has_transcript": bool(transcript.get("segments")),
        "has_detail_dossier": bool(detail_dossier),
        "detail_dossier": {
            "file": "../detail_dossier.json" if detail_dossier else None,
            "markdown": "../detail_dossier.md" if detail_dossier else None,
            "summary": detail_dossier.get("summary", {}) if detail_dossier else {},
        },
        "coverage": coverage,
        "highlights": highlights,
        "vision_tier": args.vision_tier,
        "brief_mode": args.brief_mode,
        "files": {
            "brief_markdown": "package.md",
            "token_report": "token_report.json",
            "coverage_report": "../coverage.json" if coverage else None,
            "highlights_report": "../highlights.json" if highlights else None,
            "html_report": "report.html",
            "timeline": "timeline.svg",
        },
    }, out_dir / "package.json")

    print(f"[build_package] {len(sheets)} contact sheets, {len(details)} detail frames")
    print(f"[build_package] package ~{package_total} tokens "
          f"vs every-frame ~{naive_total} tokens "
          f"({token_report['reduction_vs_every_frame']}x reduction)")
    print(f"[build_package] -> {out_dir}/package.md")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
