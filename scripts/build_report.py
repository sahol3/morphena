#!/usr/bin/env python3
"""
build_report.py - Write a browsable local HTML report for a package run.

The markdown brief is for the model. This report is for humans: a compact local
dashboard with coverage, token math, ranked highlights, contact sheets, detail
frames, and a keyframe table.
"""

from __future__ import annotations

import argparse
import html
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from lib.common import maybe_reexec_venv, read_json  # noqa: E402

maybe_reexec_venv(__file__)


CSS = """
:root { color-scheme: light dark; font-family: Inter, Segoe UI, Arial, sans-serif; }
body { margin: 0; background: #f5f5f2; color: #202124; }
main { max-width: 1180px; margin: 0 auto; padding: 28px; }
h1, h2 { margin: 0 0 12px; letter-spacing: 0; }
h1 { font-size: 28px; }
h2 { font-size: 18px; margin-top: 28px; }
.meta { color: #5f6368; margin-bottom: 18px; }
.metrics { display: grid; grid-template-columns: repeat(auto-fit, minmax(160px, 1fr)); gap: 10px; }
.metric, .panel { background: #fff; border: 1px solid #d9d9d2; border-radius: 8px; padding: 12px; }
.metric strong { display: block; font-size: 24px; }
.metric span { color: #5f6368; font-size: 13px; }
.grid { display: grid; grid-template-columns: repeat(auto-fit, minmax(260px, 1fr)); gap: 12px; }
img { max-width: 100%; height: auto; border-radius: 6px; border: 1px solid #ddd; background: #111; }
table { width: 100%; border-collapse: collapse; background: #fff; border: 1px solid #d9d9d2; }
th, td { padding: 8px 10px; border-bottom: 1px solid #e7e7df; text-align: left; font-size: 13px; }
th { background: #ecece4; position: sticky; top: 0; }
.flags li { margin: 6px 0; }
.moment { display: flex; justify-content: space-between; gap: 8px; border-bottom: 1px solid #eee; padding: 8px 0; }
.moment:last-child { border-bottom: 0; }
.tag { display: inline-block; padding: 2px 7px; border-radius: 999px; background: #e7f0ff; color: #174ea6; font-size: 12px; }
.links a { display: inline-block; margin-right: 12px; color: #174ea6; }
@media (prefers-color-scheme: dark) {
  body { background: #171717; color: #f1f3f4; }
  .meta { color: #bdc1c6; }
  .metric, .panel, table { background: #202124; border-color: #3c4043; }
  th { background: #2b2c2f; }
  th, td { border-color: #333; }
  .tag { background: #263850; color: #d2e3fc; }
  .links a { color: #8ab4f8; }
}
"""


def esc(value) -> str:
    return html.escape("" if value is None else str(value))


def rel(path: str) -> str:
    return Path(path).as_posix()


def main() -> int:
    ap = argparse.ArgumentParser(description="Build a Morphena HTML report.")
    ap.add_argument("--keyframes", required=True)
    ap.add_argument("--package-json", required=True)
    ap.add_argument("--token-report", required=True)
    ap.add_argument("--coverage", default="")
    ap.add_argument("--highlights", default="")
    ap.add_argument("--detail-dossier", default="")
    ap.add_argument("--agent-memory", default="")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    kf_doc = read_json(args.keyframes)
    package = read_json(args.package_json)
    tokens = read_json(args.token_report)
    coverage = read_json(args.coverage) if args.coverage and Path(args.coverage).exists() else {}
    highlights = read_json(args.highlights) if args.highlights and Path(args.highlights).exists() else {}
    detail = read_json(args.detail_dossier) if args.detail_dossier and Path(args.detail_dossier).exists() else {}
    agent_memory = read_json(args.agent_memory) if args.agent_memory and Path(args.agent_memory).exists() else {}

    meta = kf_doc.get("meta", {})
    keyframes = kf_doc.get("keyframes", [])
    package_root = Path(args.package_json).parent
    out = Path(args.out)

    token_pkg = tokens.get("package", {})
    token_baseline = tokens.get("baselines", {}).get("every_frame", {})
    cov_temporal = coverage.get("temporal_coverage", {})
    cov_scene = coverage.get("scene_coverage", {})
    salience = coverage.get("selection_audit", {}).get("salience", {})
    observability = coverage.get("selection_audit", {}).get("observability", {})
    detail_summary = detail.get("summary", {})
    memory_summary = agent_memory.get("summary", {})

    parts = [
        "<!doctype html><html><head><meta charset='utf-8'>",
        "<meta name='viewport' content='width=device-width,initial-scale=1'>",
        f"<title>Morphena Report - {esc(Path(meta.get('path', 'video')).name)}</title>",
        f"<style>{CSS}</style></head><body><main>",
        "<h1>Morphena Report</h1>",
        (
            f"<div class='meta'>{esc(Path(meta.get('path', 'video')).name)} | "
            f"{esc(meta.get('duration_s'))}s | {esc(meta.get('fps'))} fps | "
            f"{esc(meta.get('width'))}x{esc(meta.get('height'))}</div>"
        ),
        "<section class='metrics'>",
        f"<div class='metric'><strong>{esc(coverage.get('coverage_score', 'n/a'))}</strong><span>coverage score</span></div>",
        f"<div class='metric'><strong>{esc(coverage.get('evidence_readiness_score', coverage.get('coverage_score', 'n/a')))}</strong><span>evidence readiness</span></div>",
        f"<div class='metric'><strong>{esc(salience.get('recall', 'n/a'))}</strong><span>salience recall</span></div>",
        f"<div class='metric'><strong>{esc(observability.get('observability_score', 'n/a'))}</strong><span>state observability</span></div>",
        f"<div class='metric'><strong>{esc(detail_summary.get('evidence_atom_count', 'n/a'))}</strong><span>detail atoms</span></div>",
        f"<div class='metric'><strong>{esc(detail_summary.get('text_like_keyframe_count', 'n/a'))}</strong><span>text-like frames</span></div>",
        f"<div class='metric'><strong>{esc(memory_summary.get('edit_anchor_count', 'n/a'))}</strong><span>edit anchors</span></div>",
        f"<div class='metric'><strong>{esc(memory_summary.get('region_ref_count', 'n/a'))}</strong><span>memory regions</span></div>",
        f"<div class='metric'><strong>{esc(token_pkg.get('package_total_tokens'))}</strong><span>package tokens</span></div>",
        f"<div class='metric'><strong>{esc(tokens.get('reduction_vs_every_frame'))}x</strong><span>vs every-frame</span></div>",
        f"<div class='metric'><strong>{esc(len(keyframes))}</strong><span>keyframes</span></div>",
        "</section>",
    ]

    parts += [
        "<h2>Coverage</h2><div class='panel'>",
        (
            f"<p>Scenes covered: {esc(cov_scene.get('covered_scene_count'))}/"
            f"{esc(cov_scene.get('scene_count'))}. Max gap: "
            f"{esc(cov_temporal.get('max_gap_s'))}s. P95 gap: "
            f"{esc(cov_temporal.get('p95_gap_s'))}s.</p>"
        ),
        (
            f"<p>State observability: {esc(observability.get('observability_score', 'n/a'))}/100; "
            f"signal capture {esc(observability.get('signal_capture', 'n/a'))}; "
            f"unobserved signal mass {esc(observability.get('unobserved_signal_mass', 'n/a'))}.</p>"
        ),
        "<ul class='flags'>",
    ]
    for flag in coverage.get("flags", []):
        parts.append(f"<li>{esc(flag)}</li>")
    parts += ["</ul></div>"]

    timeline = package_root / "timeline.svg"
    model_context_md = package_root / "model_context.md"
    model_context_json = package_root / "model_context.json"
    if model_context_md.exists() or model_context_json.exists():
        parts.append("<h2>Model Context</h2><div class='panel links'>")
        if model_context_md.exists():
            parts.append("<a href='model_context.md'>LLM reasoning contract</a>")
        if model_context_json.exists():
            parts.append("<a href='model_context.json'>Structured evidence packets</a>")
        parts.append("</div>")

    if agent_memory:
        parts.append("<h2>Agent Memory</h2><div class='panel links'>")
        parts.append("<a href='agent_memory.md'>Rehydration brief</a>")
        parts.append("<a href='agent_memory.json'>Coordinate memory JSON</a>")
        parts.append(
            f"<p>Run id: {esc(agent_memory.get('run_id'))}. "
            f"Edit anchors: {esc(memory_summary.get('edit_anchor_count'))}; "
            f"region refs: {esc(memory_summary.get('region_ref_count'))}; "
            f"motifs: {esc(memory_summary.get('motif_count'))}.</p>"
        )
        parts.append("</div>")

    if detail:
        parts.append("<h2>Detail Dossier</h2><div class='panel links'>")
        parts.append("<a href='../detail_dossier.json'>Structured detail atoms</a>")
        if (package_root.parent / "detail_dossier.md").exists():
            parts.append("<a href='../detail_dossier.md'>Detail dossier markdown</a>")
        parts.append(
            f"<p>Atoms: {esc(detail_summary.get('evidence_atom_count'))}; "
            f"per keyframe: {esc(detail_summary.get('detail_atoms_per_keyframe'))}; "
            f"text-like frames: {esc(detail_summary.get('text_like_keyframe_count'))}/"
            f"{esc(detail_summary.get('keyframe_count'))}; recurring motifs: "
            f"{esc(detail_summary.get('recurring_motif_count'))}.</p>"
        )
        parts.append("<div class='grid'>")
        top_obs = sorted(detail.get("observations", []), key=lambda obs: obs.get("atom_count", 0), reverse=True)[:6]
        for obs in top_obs:
            text = obs.get("features", {}).get("text", {})
            atoms = ", ".join(obs.get("evidence_atoms", [])[:4])
            parts.append(
                "<div class='moment'>"
                f"<strong>#{esc(obs.get('keyframe_id'))}</strong> {esc(obs.get('timecode'))}<br>"
                f"{esc(obs.get('shot_class'))}; atoms {esc(obs.get('atom_count'))}<br>"
                f"text regions {esc(text.get('region_count'))}, bands {esc(text.get('band_count'))}, zone {esc(text.get('zone'))}<br>"
                f"<span class='tag'>{esc(atoms)}</span>"
                "</div>"
            )
        parts.append("</div></div>")

    if timeline.exists():
        parts.append("<h2>Timeline</h2><div class='panel'>")
        parts.append("<img src='timeline.svg' alt='Morphena timeline'>")
        parts.append("</div>")

    parts.append("<h2>Ranked Moments</h2><div class='panel'>")
    for moment in highlights.get("ranked_moments", [])[:12]:
        parts.append(
            "<div class='moment'>"
            f"<div><strong>#{esc(moment.get('keyframe_id'))}</strong> "
            f"{esc(moment.get('timecode'))} | scene {esc(moment.get('scene_index'))}<br>"
            f"<span class='tag'>{esc(moment.get('suggested_use'))}</span></div>"
            f"<div>salience {esc(moment.get('salience'))}</div>"
            "</div>"
        )
    if not highlights.get("ranked_moments"):
        parts.append("<p>No highlights generated.</p>")
    parts.append("</div>")

    parts.append("<h2>Contact Sheets</h2><div class='grid'>")
    for sheet in package.get("contact_sheets", []):
        parts.append(
            f"<figure><img src='{esc(rel(sheet.get('file')))}' alt='contact sheet'>"
            f"<figcaption>{esc(sheet.get('file'))}</figcaption></figure>"
        )
    parts.append("</div>")

    parts.append("<h2>Detail Frames</h2><div class='grid'>")
    for detail in package.get("detail_frames", []):
        parts.append(
            f"<figure><img src='{esc(rel(detail.get('file')))}' alt='detail frame'>"
            f"<figcaption>#{esc(detail.get('keyframe_id'))} {esc(detail.get('timecode'))}</figcaption></figure>"
        )
    parts.append("</div>")

    parts.append("<h2>Keyframes</h2><table><thead><tr>")
    for head in ["id", "timecode", "scene", "reason", "change", "signals"]:
        parts.append(f"<th>{head}</th>")
    parts.append("</tr></thead><tbody>")
    for kf in keyframes:
        sig = kf.get("signals", {})
        sig_text = ", ".join(f"{k}:{v}" for k, v in sig.items())
        parts.append(
            "<tr>"
            f"<td>#{esc(kf.get('id'))}</td>"
            f"<td>{esc(kf.get('timecode'))}</td>"
            f"<td>{esc(kf.get('scene_index'))}</td>"
            f"<td>{esc(kf.get('reason'))}</td>"
            f"<td>{esc(kf.get('change_score'))}</td>"
            f"<td>{esc(sig_text)}</td>"
            "</tr>"
        )
    parts.append("</tbody></table>")

    parts.append(
        f"<h2>Token Baseline</h2><div class='panel'><p>Every-frame baseline: "
        f"{esc(token_baseline.get('frames'))} frames, "
        f"{esc(token_baseline.get('tokens'))} tokens. Package total: "
        f"{esc(token_pkg.get('package_total_tokens'))} tokens.</p></div>"
    )
    parts.append("</main></body></html>")

    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("\n".join(parts), encoding="utf-8")
    print(f"[build_report] -> {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
