#!/usr/bin/env python3
"""
build_agent_memory.py - Persist edit-agent spatial memory for a Morphena run.

Morphena already gives an LLM evidence. This stage gives a future agent a
durable coordinate ledger: stable handles, source-frame boxes, contact-sheet
cell coordinates, detail-region refs, motifs, transitions, and a short
rehydration brief that can be pasted into a fresh context.
"""

from __future__ import annotations

import argparse
import hashlib
import sys
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parent))
from lib.common import maybe_reexec_venv, read_json, write_json  # noqa: E402

maybe_reexec_venv(__file__)


def r3(value: float) -> float:
    return round(float(value), 3)


def make_run_id(input_path: str, meta: dict[str, Any], keyframe_count: int) -> str:
    source = "|".join([
        str(Path(input_path or meta.get("path", "video")).name),
        str(meta.get("duration_s", "")),
        str(meta.get("fps", "")),
        str(meta.get("width", "")),
        str(meta.get("height", "")),
        str(keyframe_count),
    ])
    return "ff-" + hashlib.sha1(source.encode("utf-8")).hexdigest()[:12]


def bbox_norm_to_px(norm: list[float], width: int, height: int) -> list[int]:
    x, y, w, h = [float(v) for v in norm]
    return [
        int(round(x * width)),
        int(round(y * height)),
        int(round(w * width)),
        int(round(h * height)),
    ]


def obs_by_keyframe(detail_dossier: dict[str, Any]) -> dict[int, dict[str, Any]]:
    out = {}
    for obs in detail_dossier.get("observations", []):
        if obs.get("keyframe_id") is not None:
            out[int(obs["keyframe_id"])] = obs
    return out


def build_contact_sheet_cells(package: dict[str, Any], keyframes: list[dict[str, Any]], run_id: str) -> dict[int, dict[str, Any]]:
    keyframe_by_id = {int(kf["id"]): kf for kf in keyframes}
    cells: dict[int, dict[str, Any]] = {}
    for sheet in package.get("contact_sheets", []):
        cols = int(sheet.get("cols") or 1)
        cell_w = int(sheet.get("cell_w") or 0)
        cell_h = int(sheet.get("cell_h") or 0)
        sheet_file = sheet.get("file")
        sheet_index = int(sheet.get("sheet_index") or 0)
        label_h = max(0, int(sheet.get("pixel_h", 0) / max(int(sheet.get("rows") or 1), 1)) - cell_h)
        if label_h == 0:
            label_h = 22
        for offset, kf_id in enumerate(sheet.get("keyframe_ids", [])):
            kid = int(kf_id)
            row, col = divmod(offset, cols)
            x = col * cell_w
            y = row * (cell_h + label_h)
            handle = f"ff://{run_id}/sheet/{sheet_index}/cell/{kid}"
            cells[kid] = {
                "handle": handle,
                "sheet_file": sheet_file,
                "sheet_index": sheet_index,
                "row": row,
                "col": col,
                "cell_bbox_px": [x, y, cell_w, cell_h + label_h],
                "label_bbox_px": [x, y, cell_w, label_h],
                "visible_frame_bbox_px": [x, y + label_h, cell_w, cell_h],
                "source_keyframe": {
                    "id": kid,
                    "timecode": keyframe_by_id.get(kid, {}).get("timecode"),
                    "file": keyframe_by_id.get(kid, {}).get("file"),
                },
            }
    return cells


def build_region_refs(obs: dict[str, Any], run_id: str, source_w: int, source_h: int) -> list[dict[str, Any]]:
    refs = []
    text = obs.get("features", {}).get("text", {})
    for idx, region in enumerate(text.get("regions", [])):
        norm = region.get("norm", [])
        px = region.get("pixel")
        if not px and len(norm) == 4:
            px = bbox_norm_to_px(norm, source_w, source_h)
        refs.append({
            "handle": f"ff://{run_id}/kf/{obs.get('keyframe_id')}/region/{idx}",
            "kind": "text_like_region",
            "source_bbox_px": px,
            "source_bbox_norm": norm,
            "area_ratio": region.get("area_ratio"),
            "aspect": region.get("aspect"),
            "note": "layout evidence unless OCR text is present",
        })
    return refs


def build_keyframe_memories(
    keyframes: list[dict[str, Any]],
    detail_dossier: dict[str, Any],
    contact_cells: dict[int, dict[str, Any]],
    run_id: str,
    meta: dict[str, Any],
) -> list[dict[str, Any]]:
    detail_by_kf = obs_by_keyframe(detail_dossier)
    source_w = int(meta.get("width") or 0)
    source_h = int(meta.get("height") or 0)
    memories = []
    for kf in keyframes:
        kid = int(kf["id"])
        obs = detail_by_kf.get(kid, {})
        text = obs.get("features", {}).get("text", {})
        ocr = obs.get("ocr") or {}
        memories.append({
            "handle": f"ff://{run_id}/kf/{kid}",
            "keyframe_id": kid,
            "timecode": kf.get("timecode"),
            "timestamp_s": kf.get("timestamp_s"),
            "frame_index": kf.get("frame_index"),
            "scene_index": kf.get("scene_index"),
            "source_frame_file": kf.get("file"),
            "source_frame_size": [kf.get("width", source_w), kf.get("height", source_h)],
            "selector": {
                "reason": kf.get("reason"),
                "change_score": kf.get("change_score"),
                "signals": kf.get("signals", {}),
            },
            "contact_sheet_cell": contact_cells.get(kid),
            "detail": {
                "shot_class": obs.get("shot_class"),
                "motif_id": obs.get("motif_id"),
                "atom_count": obs.get("atom_count", 0),
                "evidence_atoms": obs.get("evidence_atoms", [])[:12],
                "text": {
                    "region_count": text.get("region_count", 0),
                    "band_count": text.get("band_count", 0),
                    "zone": text.get("zone", "none"),
                    "score": text.get("score", 0),
                },
                "exposure": obs.get("features", {}).get("exposure"),
                "palette": obs.get("features", {}).get("palette", [])[:5],
                "ocr_text": ocr.get("text", ""),
                "ocr_status": ocr.get("status") if ocr else None,
            },
            "source_region_refs": build_region_refs(obs, run_id, source_w, source_h) if obs else [],
        })
    return memories


def build_scene_memories(scenes: list[dict[str, Any]], keyframe_memories: list[dict[str, Any]], detail_dossier: dict[str, Any], run_id: str) -> list[dict[str, Any]]:
    by_scene: dict[int, list[dict[str, Any]]] = {}
    for memory in keyframe_memories:
        by_scene.setdefault(int(memory.get("scene_index", -1)), []).append(memory)
    detail_scene = {
        int(scene.get("scene_index", -1)): scene
        for scene in detail_dossier.get("scene_summaries", [])
    }
    out = []
    for scene in scenes:
        sid = int(scene.get("index", -1))
        frames = sorted(by_scene.get(sid, []), key=lambda item: float(item.get("timestamp_s") or 0.0))
        detail = detail_scene.get(sid, {})
        out.append({
            "handle": f"ff://{run_id}/scene/{sid}",
            "scene_index": sid,
            "time_range_s": [scene.get("start_s"), scene.get("end_s")],
            "frame_range": [scene.get("start_frame"), scene.get("end_frame")],
            "keyframe_handles": [item["handle"] for item in frames],
            "dominant_shot_class": detail.get("dominant_shot_class"),
            "text_frame_count": detail.get("text_frame_count", 0),
            "atom_count": detail.get("atom_count", 0),
            "top_text_keyframe": detail.get("top_text_keyframe"),
        })
    return out


def build_motif_memories(detail_dossier: dict[str, Any], run_id: str) -> list[dict[str, Any]]:
    motifs = []
    for motif in detail_dossier.get("motifs", []):
        mid = motif.get("motif_id")
        motifs.append({
            "handle": f"ff://{run_id}/motif/{mid}",
            "motif_id": mid,
            "label": motif.get("label"),
            "shot_class": motif.get("shot_class"),
            "recurs": motif.get("recurs"),
            "count": motif.get("count"),
            "keyframe_handles": [f"ff://{run_id}/kf/{kid}" for kid in motif.get("members", [])],
            "timecodes": motif.get("timecodes", []),
            "scene_indices": motif.get("scene_indices", []),
        })
    return motifs


def build_transition_memories(detail_dossier: dict[str, Any], motion: dict[str, Any], run_id: str) -> list[dict[str, Any]]:
    motion_by_pair = {
        (int(g.get("from_keyframe", -1)), int(g.get("to_keyframe", -1))): g
        for g in motion.get("gaps", [])
    }
    transitions = []
    for trans in detail_dossier.get("transitions", []):
        frm = int(trans.get("from_keyframe", -1))
        to = int(trans.get("to_keyframe", -1))
        motion_gap = motion_by_pair.get((frm, to), {})
        transitions.append({
            "handle": f"ff://{run_id}/transition/{frm}-{to}",
            "from_keyframe": frm,
            "to_keyframe": to,
            "from_handle": f"ff://{run_id}/kf/{frm}",
            "to_handle": f"ff://{run_id}/kf/{to}",
            "time_range": [trans.get("from_timecode"), trans.get("to_timecode")],
            "transition_score": trans.get("transition_score"),
            "detail_atoms": trans.get("evidence_atoms", [])[:8],
            "metrics": trans.get("metrics", {}),
            "motion_summary": motion_gap.get("summary"),
            "motion_bucket": motion_gap.get("overall_bucket") or motion_gap.get("motion_bucket"),
        })
    return transitions


def build_edit_anchors(
    highlights: dict[str, Any],
    keyframe_memories: list[dict[str, Any]],
    transitions: list[dict[str, Any]],
    run_id: str,
) -> list[dict[str, Any]]:
    by_kf = {int(memory["keyframe_id"]): memory for memory in keyframe_memories}
    anchors = []
    for idx, moment in enumerate(highlights.get("ranked_moments", [])[:20]):
        kid = int(moment.get("keyframe_id", -1))
        memory = by_kf.get(kid, {})
        anchors.append({
            "handle": f"ff://{run_id}/anchor/{idx}",
            "kind": "ranked_moment",
            "keyframe_handle": memory.get("handle", f"ff://{run_id}/kf/{kid}"),
            "keyframe_id": kid,
            "timecode": moment.get("timecode"),
            "scene_index": moment.get("scene_index"),
            "salience": moment.get("salience"),
            "suggested_use": moment.get("suggested_use"),
            "shot_class": memory.get("detail", {}).get("shot_class"),
            "contact_sheet_cell": memory.get("contact_sheet_cell"),
        })
    for trans in sorted(transitions, key=lambda item: item.get("transition_score") or 0, reverse=True)[:12]:
        anchors.append({
            "handle": f"{trans['handle']}/anchor",
            "kind": "strong_transition",
            "from_handle": trans.get("from_handle"),
            "to_handle": trans.get("to_handle"),
            "time_range": trans.get("time_range"),
            "score": trans.get("transition_score"),
            "detail_atoms": trans.get("detail_atoms", [])[:5],
        })
    return anchors


def rehydration_prompt(memory: dict[str, Any]) -> str:
    paths = memory.get("artifact_paths", {})
    summary = memory.get("summary", {})
    return "\n".join([
        "Rehydration prompt for a fresh editing-agent context.",
        "Morphena persistent editing memory is available.",
        f"Run id: {memory.get('run_id')}",
        f"Load JSON: {paths.get('agent_memory_json')}",
        f"Load human brief: {paths.get('agent_memory_md')}",
        f"Source: {memory.get('source', {}).get('path')} at {memory.get('source', {}).get('width')}x{memory.get('source', {}).get('height')}.",
        f"Keyframes: {summary.get('keyframe_count')}; scenes: {summary.get('scene_count')}; edit anchors: {summary.get('edit_anchor_count')}.",
        "Use ff:// handles as long-term references. For fine visual claims, cite keyframe ids/timecodes and region handles.",
        "Source region boxes are [x,y,w,h] in source-frame pixels plus normalized coordinates.",
        "Contact-sheet boxes are [x,y,w,h] in sheet pixels; visible_frame_bbox_px excludes the label strip.",
        "If OCR text is absent, text-like regions are layout evidence only. Request a full-res frame when decoded words matter.",
    ])


def package_agent_memory_index(memory: dict[str, Any]) -> dict[str, Any]:
    summary = memory.get("summary", {})
    return {
        "schema": memory.get("schema"),
        "run_id": memory.get("run_id"),
        "load_first": "agent_memory.md",
        "files": {
            "human_brief": "agent_memory.md",
            "coordinate_ledger": "agent_memory.json",
        },
        "stable_handle_prefix": f"ff://{memory.get('run_id')}/",
        "coordinate_contract": memory.get("coordinate_contract", {}),
        "summary": {
            "keyframe_count": summary.get("keyframe_count"),
            "scene_count": summary.get("scene_count"),
            "edit_anchor_count": summary.get("edit_anchor_count"),
            "region_ref_count": summary.get("region_ref_count"),
            "motif_count": summary.get("motif_count"),
            "recurring_motif_count": summary.get("recurring_motif_count"),
        },
        "rehydration_prompt": memory.get("rehydration_prompt", ""),
    }


def update_package_manifest(package_json: str | Path, memory: dict[str, Any]) -> None:
    package_path = Path(package_json)
    package = read_json(package_path)
    package["agent_memory"] = package_agent_memory_index(memory)
    write_json(package, package_path)


def build_memory(args: argparse.Namespace) -> dict[str, Any]:
    scenes_doc = read_json(args.scenes)
    keyframes_doc = read_json(args.keyframes)
    package = read_json(args.package_json)
    motion = read_json(args.motion) if args.motion and Path(args.motion).exists() else {"gaps": []}
    coverage = read_json(args.coverage) if args.coverage and Path(args.coverage).exists() else {}
    highlights = read_json(args.highlights) if args.highlights and Path(args.highlights).exists() else {}
    detail = read_json(args.detail_dossier) if args.detail_dossier and Path(args.detail_dossier).exists() else {}
    token_report = read_json(args.token_report) if args.token_report and Path(args.token_report).exists() else {}
    control = read_json(args.control) if args.control and Path(args.control).exists() else {}

    keyframes = keyframes_doc.get("keyframes", [])
    meta = keyframes_doc.get("meta", {})
    run_id = args.run_id or make_run_id(keyframes_doc.get("input", ""), meta, len(keyframes))
    contact_cells = build_contact_sheet_cells(package, keyframes, run_id)
    keyframe_memories = build_keyframe_memories(keyframes, detail, contact_cells, run_id, meta)
    scene_memories = build_scene_memories(scenes_doc.get("scenes", []), keyframe_memories, detail, run_id)
    motif_memories = build_motif_memories(detail, run_id)
    transition_memories = build_transition_memories(detail, motion, run_id)
    edit_anchors = build_edit_anchors(highlights, keyframe_memories, transition_memories, run_id)

    package_root = Path(args.package_json).parent
    out_json = Path(args.out_json)
    out_md = Path(args.out_md)
    memory = {
        "schema": "frameforge.agent_memory.v1",
        "run_id": run_id,
        "source": {
            "path": keyframes_doc.get("input") or meta.get("path"),
            "duration_s": meta.get("duration_s"),
            "fps": meta.get("fps"),
            "width": meta.get("width"),
            "height": meta.get("height"),
            "n_frames": meta.get("n_frames"),
        },
        "coordinate_contract": {
            "source_bbox_px": "[x,y,w,h] in original source-frame pixels",
            "source_bbox_norm": "[x,y,w,h] normalized to source width/height",
            "contact_sheet_bbox_px": "[x,y,w,h] in rendered contact-sheet pixels",
            "visible_frame_bbox_px": "contact-sheet frame image area excluding label strip",
            "time_reference": "timecodes and keyframe ids are canonical",
            "handle_reference": "ff:// handles are stable within this run artifact",
        },
        "artifact_paths": {
            "agent_memory_json": str(out_json),
            "agent_memory_md": str(out_md),
            "package_md": str(package_root / "package.md"),
            "model_context_md": str(package_root / "model_context.md"),
            "model_context_json": str(package_root / "model_context.json"),
            "detail_dossier_json": str(Path(args.detail_dossier)) if args.detail_dossier else None,
            "detail_dossier_md": str(Path(args.detail_dossier).with_suffix(".md")) if args.detail_dossier else None,
            "report_html": str(package_root / "report.html"),
            "timeline_svg": str(package_root / "timeline.svg"),
        },
        "summary": {
            "scene_count": len(scene_memories),
            "keyframe_count": len(keyframe_memories),
            "contact_sheet_count": len(package.get("contact_sheets", [])),
            "detail_frame_count": len(package.get("detail_frames", [])),
            "motif_count": len(motif_memories),
            "recurring_motif_count": len([m for m in motif_memories if m.get("recurs")]),
            "transition_count": len(transition_memories),
            "edit_anchor_count": len(edit_anchors),
            "region_ref_count": sum(len(memory.get("source_region_refs", [])) for memory in keyframe_memories),
            "coverage_score": coverage.get("coverage_score"),
            "evidence_readiness_score": coverage.get("evidence_readiness_score"),
            "detail_atom_count": detail.get("summary", {}).get("evidence_atom_count"),
            "package_total_tokens": token_report.get("package", {}).get("package_total_tokens"),
            "reduction_vs_every_frame": token_report.get("reduction_vs_every_frame"),
        },
        "control": {
            "preset": control.get("preset"),
            "expected_results": control.get("expected_results", {}),
        },
        "scene_memory": scene_memories,
        "keyframe_memory": keyframe_memories,
        "motif_memory": motif_memories,
        "transition_memory": transition_memories,
        "edit_anchors": edit_anchors,
    }
    memory["rehydration_prompt"] = rehydration_prompt(memory)
    return memory


def write_markdown(memory: dict[str, Any], path: Path, max_keyframes: int = 24) -> None:
    summary = memory["summary"]
    lines = [
        "# Morphena Agent Memory",
        "",
        "## Rehydrate",
        "Paste this into a fresh editing-agent context:",
        "",
        "```text",
        memory["rehydration_prompt"],
        "```",
        "",
        "## Summary",
        f"- Run id: `{memory['run_id']}`",
        f"- Keyframes: {summary['keyframe_count']}; scenes: {summary['scene_count']}; edit anchors: {summary['edit_anchor_count']}.",
        f"- Region refs: {summary['region_ref_count']}; motifs: {summary['motif_count']} ({summary['recurring_motif_count']} recurring).",
        f"- Coverage: {summary.get('coverage_score')}/100; readiness: {summary.get('evidence_readiness_score')}/100.",
        f"- Detail atoms: {summary.get('detail_atom_count')}; package tokens: {summary.get('package_total_tokens')}; reduction: {summary.get('reduction_vs_every_frame')}x.",
        "",
        "## Coordinate Contract",
        "- `source_bbox_px` is `[x,y,w,h]` in original source-frame pixels.",
        "- `source_bbox_norm` is normalized to source width/height.",
        "- `visible_frame_bbox_px` is the rendered image area inside the contact sheet, excluding the label strip.",
        "- Use `ff://...` handles as durable references across sessions.",
        "",
        "## Edit Anchors",
    ]
    for anchor in memory.get("edit_anchors", [])[:24]:
        if anchor.get("kind") == "ranked_moment":
            cell = anchor.get("contact_sheet_cell") or {}
            lines.append(
                f"- `{anchor['handle']}` {anchor.get('timecode')} -> "
                f"`{anchor.get('keyframe_handle')}` {anchor.get('suggested_use')} "
                f"sheet={cell.get('sheet_file')} row={cell.get('row')} col={cell.get('col')}"
            )
        else:
            lines.append(
                f"- `{anchor['handle']}` transition {anchor.get('time_range')} "
                f"score={anchor.get('score')} atoms={', '.join(anchor.get('detail_atoms', [])[:3])}"
            )

    lines += ["", "## Keyframe Coordinate Index"]
    for memory_item in memory.get("keyframe_memory", [])[:max_keyframes]:
        cell = memory_item.get("contact_sheet_cell") or {}
        detail = memory_item.get("detail", {})
        text = detail.get("text", {})
        lines.append(
            f"- `{memory_item['handle']}` #{memory_item['keyframe_id']} {memory_item.get('timecode')} "
            f"scene {memory_item.get('scene_index')} {detail.get('shot_class')} "
            f"regions={len(memory_item.get('source_region_refs', []))} "
            f"sheet={cell.get('sheet_file')} cell={cell.get('visible_frame_bbox_px')}"
        )
        if text.get("region_count"):
            lines.append(
                f"  text-like: {text.get('region_count')} regions, "
                f"{text.get('band_count')} bands, zone {text.get('zone')}"
            )
    if len(memory.get("keyframe_memory", [])) > max_keyframes:
        lines.append(f"- ... {len(memory['keyframe_memory']) - max_keyframes} more keyframes in JSON.")

    lines += ["", "## Recurring Motifs"]
    for motif in [m for m in memory.get("motif_memory", []) if m.get("recurs")][:18]:
        lines.append(
            f"- `{motif['handle']}` {motif.get('label')} scenes={motif.get('scene_indices')} "
            f"members={', '.join(motif.get('keyframe_handles', [])[:10])}"
        )

    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> int:
    ap = argparse.ArgumentParser(description="Build persistent coordinate memory for editing agents.")
    ap.add_argument("--scenes", required=True)
    ap.add_argument("--keyframes", required=True)
    ap.add_argument("--motion", default="")
    ap.add_argument("--coverage", default="")
    ap.add_argument("--highlights", default="")
    ap.add_argument("--detail-dossier", default="")
    ap.add_argument("--package-json", required=True)
    ap.add_argument("--token-report", default="")
    ap.add_argument("--control", default="")
    ap.add_argument("--out-json", required=True)
    ap.add_argument("--out-md", required=True)
    ap.add_argument("--run-id", default="")
    args = ap.parse_args()

    memory = build_memory(args)
    out_json = Path(args.out_json)
    out_md = Path(args.out_md)
    write_json(memory, out_json)
    write_markdown(memory, out_md)
    update_package_manifest(args.package_json, memory)
    print(
        "[build_agent_memory] "
        f"run_id={memory['run_id']} "
        f"keyframes={memory['summary']['keyframe_count']} "
        f"regions={memory['summary']['region_ref_count']} "
        f"anchors={memory['summary']['edit_anchor_count']} -> {out_json}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
