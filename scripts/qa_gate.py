#!/usr/bin/env python3
"""
qa_gate.py - Validate a completed Morphena run directory.

This is the practical quality gate used by smoke tests and useful in real runs:
it checks that the pipeline did not merely finish, but produced usable analysis
artifacts above quality thresholds.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from lib.common import maybe_reexec_venv, read_json, write_json  # noqa: E402

maybe_reexec_venv(__file__)


def exists(path: Path, min_bytes: int = 1) -> bool:
    return path.exists() and path.stat().st_size >= min_bytes


def main() -> int:
    ap = argparse.ArgumentParser(description="Quality gate a Morphena run.")
    ap.add_argument("--run-dir", required=True)
    ap.add_argument("--out", default="")
    ap.add_argument("--min-coverage", type=float, default=75.0)
    ap.add_argument("--min-readiness", type=float, default=0.0)
    ap.add_argument("--min-observability", type=float, default=0.0)
    ap.add_argument("--min-reduction", type=float, default=1.0)
    ap.add_argument("--min-highlights", type=int, default=1)
    ap.add_argument("--min-detail-atoms", type=int, default=0)
    ap.add_argument("--min-agent-memory-anchors", type=int, default=0)
    args = ap.parse_args()

    run_dir = Path(args.run_dir)
    package_dir = run_dir / "package"
    checks = []

    def add(name: str, ok: bool, detail: str):
        checks.append({"name": name, "ok": bool(ok), "detail": detail})

    required_files = [
        run_dir / "control.json",
        run_dir / "scenes.json",
        run_dir / "keyframes.json",
        run_dir / "motion.json",
        run_dir / "coverage.json",
        run_dir / "highlights.json",
        package_dir / "package.md",
        package_dir / "package.json",
        package_dir / "token_report.json",
        package_dir / "model_context.md",
        package_dir / "model_context.json",
        package_dir / "agent_memory.md",
        package_dir / "agent_memory.json",
        package_dir / "report.html",
        package_dir / "timeline.svg",
    ]
    for path in required_files:
        add(f"file:{path.name}", exists(path), str(path))

    coverage = read_json(run_dir / "coverage.json") if (run_dir / "coverage.json").exists() else {}
    highlights = read_json(run_dir / "highlights.json") if (run_dir / "highlights.json").exists() else {}
    tokens = read_json(package_dir / "token_report.json") if (package_dir / "token_report.json").exists() else {}
    model_context = read_json(package_dir / "model_context.json") if (package_dir / "model_context.json").exists() else {}
    agent_memory = read_json(package_dir / "agent_memory.json") if (package_dir / "agent_memory.json").exists() else {}
    detail = read_json(run_dir / "detail_dossier.json") if (run_dir / "detail_dossier.json").exists() else {}
    control = read_json(run_dir / "control.json") if (run_dir / "control.json").exists() else {}
    kfs = read_json(run_dir / "keyframes.json") if (run_dir / "keyframes.json").exists() else {}

    coverage_score = float(coverage.get("coverage_score") or 0.0)
    evidence_readiness_score = float(coverage.get("evidence_readiness_score") or coverage_score)
    state_observability_score = float(
        coverage.get("component_scores", {}).get("state_observability_score")
        or coverage.get("selection_audit", {}).get("observability", {}).get("observability_score")
        or 0.0
    )
    reduction = float(tokens.get("reduction_vs_every_frame") or 0.0)
    moment_count = int(highlights.get("moment_count") or 0)
    keyframe_count = int(kfs.get("keyframe_count") or 0)
    sheet_count = len(list((package_dir / "contact_sheets").glob("*.jpg"))) if package_dir.exists() else 0
    packet_count = len(model_context.get("scene_packets", []))
    contract = model_context.get("reasoning_contract", {})
    expected = control.get("expected_results", {})
    detail_atoms = int(detail.get("summary", {}).get("evidence_atom_count") or 0)
    text_like_keyframes = int(detail.get("summary", {}).get("text_like_keyframe_count") or 0)
    agent_anchor_count = int(agent_memory.get("summary", {}).get("edit_anchor_count") or 0)
    agent_region_count = int(agent_memory.get("summary", {}).get("region_ref_count") or 0)

    add("coverage_score", coverage_score >= args.min_coverage,
        f"{coverage_score} >= {args.min_coverage}")
    if args.min_readiness > 0:
        add("evidence_readiness_score", evidence_readiness_score >= args.min_readiness,
            f"{evidence_readiness_score} >= {args.min_readiness}")
    if args.min_observability > 0:
        add("state_observability_score", state_observability_score >= args.min_observability,
            f"{state_observability_score} >= {args.min_observability}")
    add("token_reduction", reduction >= args.min_reduction,
        f"{reduction} >= {args.min_reduction}")
    add("highlights", moment_count >= args.min_highlights,
        f"{moment_count} >= {args.min_highlights}")
    add("keyframes", keyframe_count > 0, f"{keyframe_count} > 0")
    add("contact_sheets", sheet_count > 0, f"{sheet_count} > 0")
    add("model_context_packets", packet_count > 0, f"{packet_count} > 0")
    add("model_context_contract", bool(contract.get("cite_keyframes")) and bool(contract.get("validate_edl_before_render")),
        "cite_keyframes and validate_edl_before_render must be true")
    add("expected_results_contract", bool(expected.get("primary_task")),
        "control.expected_results.primary_task must be present")
    if args.min_detail_atoms > 0:
        add("detail_dossier_file", exists(run_dir / "detail_dossier.json"),
            str(run_dir / "detail_dossier.json"))
        add("detail_atoms", detail_atoms >= args.min_detail_atoms,
            f"{detail_atoms} >= {args.min_detail_atoms}")
    if args.min_agent_memory_anchors > 0:
        add("agent_memory_file", exists(package_dir / "agent_memory.json"),
            str(package_dir / "agent_memory.json"))
        add("agent_memory_anchors", agent_anchor_count >= args.min_agent_memory_anchors,
            f"{agent_anchor_count} >= {args.min_agent_memory_anchors}")
        add("agent_memory_rehydration", bool(agent_memory.get("rehydration_prompt")),
            "agent_memory.rehydration_prompt must be present")

    ok = all(c["ok"] for c in checks)
    report = {
        "run_dir": str(run_dir),
        "ok": ok,
        "metrics": {
            "coverage_score": coverage_score,
            "evidence_readiness_score": evidence_readiness_score,
            "state_observability_score": state_observability_score,
            "reduction_vs_every_frame": reduction,
            "moment_count": moment_count,
            "keyframe_count": keyframe_count,
            "contact_sheet_count": sheet_count,
            "model_context_packet_count": packet_count,
            "detail_atom_count": detail_atoms,
            "text_like_keyframe_count": text_like_keyframes,
            "agent_memory_anchor_count": agent_anchor_count,
            "agent_memory_region_count": agent_region_count,
            "expected_primary_task": expected.get("primary_task"),
        },
        "checks": checks,
    }
    if args.out:
        write_json(report, args.out)

    if ok:
        print(
            f"[qa_gate] PASS coverage={coverage_score}/100 "
            f"readiness={evidence_readiness_score}/100 "
            f"observability={state_observability_score}/100 "
            f"reduction={reduction}x highlights={moment_count} "
            f"detail_atoms={detail_atoms} memory_anchors={agent_anchor_count}"
        )
        return 0

    print("[qa_gate] FAIL")
    for check in checks:
        if not check["ok"]:
            print(f"  - {check['name']}: {check['detail']}")
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
