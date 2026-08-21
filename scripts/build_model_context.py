#!/usr/bin/env python3
"""
build_model_context.py - Create the LLM-facing evidence contract.

Contact sheets help a multimodal model see. The model context tells it how to
think: cite evidence, respect coverage limits, ask for full-res frames when
uncertain, and emit only valid EDL operations. This script creates a structured
scene packet file in both JSON and Markdown so Claude Code has a compact,
grounded reasoning substrate instead of a loose pile of artifacts.
"""

from __future__ import annotations

import argparse
import math
import sys
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from lib.common import maybe_reexec_venv, read_json, write_json, hhmmss  # noqa: E402

maybe_reexec_venv(__file__)


def motion_by_scene(gaps: list[dict], keyframe_scene: dict[int, int]) -> dict[int, list[dict]]:
    grouped = defaultdict(list)
    for gap in gaps:
        sid = keyframe_scene.get(gap.get("from_keyframe"))
        if sid is not None:
            grouped[sid].append(gap)
    return grouped


def highlights_by_scene(moments: list[dict]) -> dict[int, list[dict]]:
    grouped = defaultdict(list)
    for moment in moments:
        grouped[int(moment.get("scene_index", -1))].append(moment)
    return grouped


def detail_by_scene(detail_dossier: dict) -> tuple[dict[int, list[dict]], dict[int, list[dict]]]:
    observations = defaultdict(list)
    transitions = defaultdict(list)
    for obs in detail_dossier.get("observations", []):
        observations[int(obs.get("scene_index", -1))].append(obs)
    obs_scene = {
        int(obs.get("keyframe_id")): int(obs.get("scene_index", -1))
        for obs in detail_dossier.get("observations", [])
        if obs.get("keyframe_id") is not None
    }
    for trans in detail_dossier.get("transitions", []):
        sid = obs_scene.get(int(trans.get("from_keyframe", -1)), -1)
        transitions[sid].append(trans)
    return observations, transitions


def confidence_from_coverage(coverage: dict, scene_index: int) -> str:
    uncovered = set(coverage.get("scene_coverage", {}).get("uncovered_scene_ids", []))
    if scene_index in uncovered:
        return "low"
    score = max(
        float(coverage.get("coverage_score") or 0.0),
        float(coverage.get("evidence_readiness_score") or 0.0),
    )
    if score >= 90:
        return "high"
    if score >= 70:
        return "medium"
    return "low"


_CONFIDENCE_RANK = {"low": 0, "medium": 1, "high": 2}
_MOTION_PRESSURE = {
    "negligible": 0.0,
    "mild": 0.25,
    "moderate": 0.55,
    "strong": 0.8,
    "very strong": 1.0,
}


def scene_evidence_confidence(scene: dict, scene_kfs: list[dict],
                              scene_motion: list[dict],
                              run_confidence: str) -> tuple[str, dict]:
    """Per-scene confidence from evidence density, capped by the run level.

    The run-level label used to be stamped on every covered scene, telling
    the model a 40-second single-keyframe scene was exactly as trustworthy
    as a densely sampled one. Here the label comes from the scene's own
    largest unobserved span, stretched by its motion pressure — a static
    scene tolerates long gaps, a busy one does not:

        g_eff = max_scene_gap * (0.6 + 0.8 * motion_pressure)
        score = 100 * exp(-max(0, g_eff - 2.5) / 2.0)

    with the run-level 90/70 cuts, never rated above the run itself. The
    basis dict is emitted alongside so the label is auditable evidence, not
    an oracle.

    Knee and decay are calibrated against a vision model reading the actual
    contact sheets of a budget-starved real-world run: a 3.44s unobserved
    span under moderate motion between two dissimilar frames was judged
    unbridgeable (must rate low; the previous 3.0/3.0 constants gave it
    82.5/medium), while ~1s gaps under heavy motion and a single frame
    covering a 1s scene were judged trustworthy (stay high before the
    run-level cap).
    """
    start = float(scene.get("start_s", 0.0))
    end = max(start, float(scene.get("end_s", start)))
    times = sorted(float(kf.get("timestamp_s", start)) for kf in scene_kfs)
    if not times:
        return "low", {
            "max_scene_gap_s": round(end - start, 3),
            "motion_pressure": 0.0,
            "scene_evidence_score": 0.0,
            "run_confidence": run_confidence,
        }

    spans = ([times[0] - start]
             + [b - a for a, b in zip(times, times[1:])]
             + [end - times[-1]])
    max_gap = max(0.0, max(spans))
    pressure = 0.0
    for gap in scene_motion:
        pressure = max(pressure, _MOTION_PRESSURE.get(
            str(gap.get("overall_bucket", "negligible")), 0.0))

    effective_gap = max_gap * (0.6 + 0.8 * pressure)
    score = 100.0 * math.exp(-max(0.0, effective_gap - 2.5) / 2.0)
    label = "high" if score >= 90 else ("medium" if score >= 70 else "low")
    if _CONFIDENCE_RANK[label] > _CONFIDENCE_RANK.get(run_confidence, 0):
        label = run_confidence
    return label, {
        "max_scene_gap_s": round(max_gap, 3),
        "motion_pressure": pressure,
        "scene_evidence_score": round(score, 1),
        "run_confidence": run_confidence,
    }


def build_packets(scenes, keyframes, gaps, highlights, coverage, transcript, detail_dossier=None):
    detail_dossier = detail_dossier or {}
    kfs_by_scene = defaultdict(list)
    keyframe_scene = {}
    for kf in keyframes:
        sid = int(kf.get("scene_index", -1))
        kfs_by_scene[sid].append(kf)
        keyframe_scene[kf["id"]] = sid

    motion_groups = motion_by_scene(gaps, keyframe_scene)
    highlight_groups = highlights_by_scene(highlights.get("ranked_moments", []))
    detail_obs_groups, detail_transition_groups = detail_by_scene(detail_dossier)
    transcript_segments = transcript.get("segments", []) if transcript else []
    segments_by_scene = defaultdict(list)
    for seg in transcript_segments:
        segments_by_scene[int(seg.get("scene_index", -1))].append(seg)

    packets = []
    for scene in scenes:
        sid = int(scene.get("index", -1))
        scene_kfs = sorted(kfs_by_scene.get(sid, []), key=lambda k: k["timestamp_s"])
        scene_highlights = sorted(
            highlight_groups.get(sid, []), key=lambda m: m.get("salience", 0), reverse=True
        )
        scene_motion = motion_groups.get(sid, [])
        scene_transcript = segments_by_scene.get(sid, [])
        scene_details = sorted(
            detail_obs_groups.get(sid, []), key=lambda obs: obs.get("atom_count", 0), reverse=True
        )
        scene_detail_transitions = sorted(
            detail_transition_groups.get(sid, []), key=lambda trans: trans.get("transition_score", 0), reverse=True
        )

        run_confidence = confidence_from_coverage(coverage, sid)
        confidence, confidence_basis = scene_evidence_confidence(
            scene, scene_kfs, scene_motion, run_confidence
        )
        packets.append({
            "scene_index": sid,
            "time_range": {
                "start_s": scene.get("start_s"),
                "end_s": scene.get("end_s"),
                "from_timecode": hhmmss(float(scene.get("start_s", 0.0))),
                "to_timecode": hhmmss(float(scene.get("end_s", 0.0))),
            },
            "confidence": confidence,
            "confidence_basis": confidence_basis,
            "keyframes": [
                {
                    "id": kf["id"],
                    "timecode": kf["timecode"],
                    "reason": kf.get("reason"),
                    "change_score": kf.get("change_score"),
                    "signals": kf.get("signals", {}),
                    "citation": f"#{kf['id']}@{kf['timecode']}",
                }
                for kf in scene_kfs
            ],
            "motion": [
                {
                    "from": gap.get("from_keyframe"),
                    "to": gap.get("to_keyframe"),
                    "time_range": f"{gap.get('from_timecode')}-{gap.get('to_timecode')}",
                    "bucket": gap.get("overall_bucket"),
                    "summary": gap.get("summary"),
                }
                for gap in scene_motion
            ],
            "ranked_moments": [
                {
                    "keyframe_id": moment.get("keyframe_id"),
                    "timecode": moment.get("timecode"),
                    "salience": moment.get("salience"),
                    "suggested_use": moment.get("suggested_use"),
                }
                for moment in scene_highlights[:5]
            ],
            "detail_observations": [
                {
                    "keyframe_id": obs.get("keyframe_id"),
                    "timecode": obs.get("timecode"),
                    "shot_class": obs.get("shot_class"),
                    "motif_id": obs.get("motif_id"),
                    "atom_count": obs.get("atom_count"),
                    "text": {
                        "region_count": obs.get("features", {}).get("text", {}).get("region_count"),
                        "band_count": obs.get("features", {}).get("text", {}).get("band_count"),
                        "zone": obs.get("features", {}).get("text", {}).get("zone"),
                        "score": obs.get("features", {}).get("text", {}).get("score"),
                    },
                    "exposure": obs.get("features", {}).get("exposure"),
                    "palette": obs.get("features", {}).get("palette", [])[:3],
                    "evidence_atoms": obs.get("evidence_atoms", [])[:8],
                    "ocr_text": (obs.get("ocr") or {}).get("text", ""),
                }
                for obs in scene_details[:8]
            ],
            "detail_transitions": [
                {
                    "from": trans.get("from_keyframe"),
                    "to": trans.get("to_keyframe"),
                    "time_range": f"{trans.get('from_timecode')}-{trans.get('to_timecode')}",
                    "score": trans.get("transition_score"),
                    "evidence_atoms": trans.get("evidence_atoms", [])[:6],
                }
                for trans in scene_detail_transitions[:5]
            ],
            "transcript": [
                {
                    "timecode": seg.get("timecode"),
                    "text": seg.get("text"),
                    "keyframe_ids": seg.get("keyframe_ids", []),
                }
                for seg in scene_transcript
            ],
        })
    return packets


def write_markdown(context: dict, path: Path) -> None:
    lines = [
        "# Morphena Model Context",
        "",
        "## Reasoning Contract",
        "- Treat keyframes, motion summaries, transcript segments, coverage flags, and highlights as the only grounded evidence.",
        "- Cite concrete keyframe ids and timecodes for visual claims, e.g. `#12@00:01:03.250`.",
        "- Do not invent unseen content between sampled frames. Use motion summaries for between-frame movement and state uncertainty when needed.",
        "- If fine detail matters, request a full-resolution frame with `/frame-forge:get-frame <video> #id` or a precise timecode.",
        "- Before rendering an edit, emit an EDL that validates with `scripts/validate_edl.py`.",
        "",
        "## Coverage And Risk",
    ]
    coverage = context.get("coverage", {})
    temporal = coverage.get("temporal_coverage", {})
    scene_cov = coverage.get("scene_coverage", {})
    token = context.get("token_report", {})
    package = token.get("package", {})
    detail = context.get("detail_dossier", {})
    detail_summary = detail.get("summary", {})
    lines.append(
        f"- Coverage: {coverage.get('coverage_score')}/100; "
        f"evidence readiness: {coverage.get('evidence_readiness_score', coverage.get('coverage_score'))}/100; "
        f"scenes {scene_cov.get('covered_scene_count')}/{scene_cov.get('scene_count')}; "
        f"max gap {temporal.get('max_gap_s')}s; p95 gap {temporal.get('p95_gap_s')}s."
    )
    salience = coverage.get("selection_audit", {}).get("salience", {})
    if salience:
        lines.append(
            f"- Salience capture: recall {salience.get('recall')}, "
            f"mass {salience.get('mass_capture')}, "
            f"radius {salience.get('capture_radius_s')}s."
        )
    observability = coverage.get("selection_audit", {}).get("observability", {})
    if observability:
        lines.append(
            f"- State observability: score {observability.get('observability_score')}/100, "
            f"signal capture {observability.get('signal_capture')}, "
            f"unobserved signal mass {observability.get('unobserved_signal_mass')}."
        )
    lines.append(
        f"- Package tokens: {package.get('package_total_tokens')}; "
        f"reduction vs every-frame: {token.get('reduction_vs_every_frame')}x."
    )
    if detail_summary:
        lines.append(
            f"- Local detail atoms: {detail_summary.get('evidence_atom_count')} "
            f"({detail_summary.get('detail_atoms_per_keyframe')} per keyframe); "
            f"text-like frames {detail_summary.get('text_like_keyframe_count')}/"
            f"{detail_summary.get('keyframe_count')}; "
            f"recurring motifs {detail_summary.get('recurring_motif_count')}."
        )
    for flag in coverage.get("flags", []):
        lines.append(f"- Coverage flag: {flag}")

    control = context.get("control", {})
    expected = control.get("expected_results", {})
    controls = control.get("controls", {})
    if expected:
        lines += [
            "",
            "## Expected Result Contract",
            f"- Preset: {control.get('preset')}",
            f"- Primary task: {expected.get('primary_task')}",
            f"- Output format: {expected.get('output_format')}",
        ]
        if expected.get("user_expected_result"):
            lines.append(f"- User expected result: {expected.get('user_expected_result')}")
        for criterion in expected.get("success_criteria", [])[:8]:
            lines.append(f"- Success criterion: {criterion}")
        for item in expected.get("must_include", [])[:8]:
            lines.append(f"- Must include: {item}")
        for item in expected.get("must_avoid", [])[:8]:
            lines.append(f"- Must avoid: {item}")
    editing = controls.get("editing", {})
    if editing:
        lines += [
            "",
            "## Edit Controls",
            f"- Allowed ops: {', '.join(editing.get('allowed_ops', []))}",
            f"- Require citations: {editing.get('require_citations')}",
            f"- Require EDL validation: {editing.get('require_edl_validation')}",
            f"- Request full-res for fine detail: {editing.get('request_full_res_for_fine_detail')}",
        ]

    lines += [
        "",
        "## Evidence Packets",
    ]
    for packet in context.get("scene_packets", []):
        lines.append(
            f"### Scene {packet['scene_index']} "
            f"({packet['time_range']['from_timecode']}-{packet['time_range']['to_timecode']}, "
            f"confidence {packet['confidence']})"
        )
        if packet["keyframes"]:
            refs = ", ".join(k["citation"] for k in packet["keyframes"])
            lines.append(f"- Keyframes: {refs}")
        if packet["ranked_moments"]:
            for moment in packet["ranked_moments"]:
                lines.append(
                    f"- Moment: `#{moment['keyframe_id']}` {moment['timecode']} "
                    f"salience {moment['salience']} -> {moment['suggested_use']}"
                )
        if packet.get("detail_observations"):
            for detail_obs in packet["detail_observations"][:5]:
                text = detail_obs.get("text", {})
                atom_text = ", ".join(detail_obs.get("evidence_atoms", [])[:4])
                lines.append(
                    f"- Detail: `#{detail_obs.get('keyframe_id')}` {detail_obs.get('timecode')} "
                    f"{detail_obs.get('shot_class')} motif {detail_obs.get('motif_id')} "
                    f"atoms {detail_obs.get('atom_count')}; text regions "
                    f"{text.get('region_count')} bands {text.get('band_count')} "
                    f"zone {text.get('zone')}; {atom_text}"
                )
        if packet.get("detail_transitions"):
            for trans in packet["detail_transitions"][:3]:
                atom_text = ", ".join(trans.get("evidence_atoms", [])[:4]) or "numeric visual delta"
                lines.append(
                    f"- Detail transition `#{trans.get('from')}`->`#{trans.get('to')}` "
                    f"({trans.get('time_range')}): score {trans.get('score')}; {atom_text}"
                )
        if packet["motion"]:
            for motion in packet["motion"][:5]:
                lines.append(
                    f"- Motion `#{motion['from']}`->`#{motion['to']}` "
                    f"({motion['time_range']}): {motion['summary']}"
                )
        if packet["transcript"]:
            for seg in packet["transcript"][:6]:
                lines.append(f"- Speech [{seg['timecode']}]: {seg['text']}")
        lines.append("")

    lines += [
        "## EDL Contract",
        "- Allowed ops: `keep`, `cut`, `trim`, `speed`, `overlay_text`, `effect`, `broll`.",
        "- Timecodes must be real source timecodes and ordered with `out > in`.",
        "- Unsupported VFX should be represented as `broll` or notes, not hallucinated as renderable effects.",
        "- Run `validate_edl.py --edl <edl.json>` before `render_edl.py`.",
        "",
    ]
    path.write_text("\n".join(lines), encoding="utf-8")


def main() -> int:
    ap = argparse.ArgumentParser(description="Build the LLM model-context artifact.")
    ap.add_argument("input")
    ap.add_argument("--scenes", required=True)
    ap.add_argument("--keyframes", required=True)
    ap.add_argument("--motion", default="")
    ap.add_argument("--coverage", required=True)
    ap.add_argument("--highlights", required=True)
    ap.add_argument("--detail-dossier", default="")
    ap.add_argument("--transcript", default="")
    ap.add_argument("--token-report", required=True)
    ap.add_argument("--control", default="")
    ap.add_argument("--out-json", required=True)
    ap.add_argument("--out-md", required=True)
    args = ap.parse_args()

    scenes_doc = read_json(args.scenes)
    keyframes_doc = read_json(args.keyframes)
    motion = read_json(args.motion) if args.motion and Path(args.motion).exists() else {"gaps": []}
    coverage = read_json(args.coverage)
    highlights = read_json(args.highlights)
    detail_dossier = read_json(args.detail_dossier) if args.detail_dossier and Path(args.detail_dossier).exists() else {}
    transcript = read_json(args.transcript) if args.transcript and Path(args.transcript).exists() else {}
    token_report = read_json(args.token_report)
    control = read_json(args.control) if args.control and Path(args.control).exists() else {}

    packets = build_packets(
        scenes_doc.get("scenes", []),
        keyframes_doc.get("keyframes", []),
        motion.get("gaps", []),
        highlights,
        coverage,
        transcript,
        detail_dossier,
    )
    compact_detail = {}
    if detail_dossier:
        compact_detail = {
            "summary": detail_dossier.get("summary", {}),
            "scene_summaries": detail_dossier.get("scene_summaries", []),
            "recurring_motifs": [
                motif for motif in detail_dossier.get("motifs", [])
                if motif.get("recurs")
            ][:20],
            "file": "../detail_dossier.json",
            "markdown": "../detail_dossier.md",
        }
    context = {
        "input": args.input,
        "meta": keyframes_doc.get("meta", {}),
        "reasoning_contract": {
            "cite_keyframes": True,
            "cite_timecodes": True,
            "request_full_res_when_uncertain": True,
            "validate_edl_before_render": True,
            "do_not_infer_unseen_visual_detail": True,
        },
        "coverage": coverage,
        "token_report": token_report,
        "control": control,
        "detail_dossier": compact_detail,
        "scene_packets": packets,
    }

    out_json = Path(args.out_json)
    out_md = Path(args.out_md)
    out_json.parent.mkdir(parents=True, exist_ok=True)
    write_json(context, out_json)
    write_markdown(context, out_md)
    print(f"[build_model_context] -> {out_json} + {out_md}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
