#!/usr/bin/env python3
"""
smoke_test.py - Practical end-to-end regression test for Morphena.

The test generates a small synthetic video with deliberate hard cuts, runs the
full pipeline, validates coverage/token artifacts, pulls one full-res frame, and
renders a minimal EDL. It intentionally avoids optional ML dependencies.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from lib.common import maybe_reexec_venv, require_binary, write_json  # noqa: E402

maybe_reexec_venv(__file__)


def run(cmd: list[str]) -> None:
    print(f"$ {' '.join(cmd)}")
    result = subprocess.run(cmd, text=True, capture_output=True)
    if result.stdout:
        print(result.stdout, end="")
    if result.stderr:
        print(result.stderr, end="", file=sys.stderr)
    if result.returncode != 0:
        raise subprocess.CalledProcessError(
            result.returncode, cmd, output=result.stdout, stderr=result.stderr
        )


def load_json(path: Path):
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def assert_true(condition: bool, message: str) -> None:
    if not condition:
        raise AssertionError(message)


def make_test_video(path: Path) -> None:
    require_binary("ffmpeg")
    path.parent.mkdir(parents=True, exist_ok=True)
    run([
        "ffmpeg", "-hide_banner", "-loglevel", "error", "-y",
        "-f", "lavfi", "-i", "color=c=black:s=640x360:d=2:r=12",
        "-f", "lavfi", "-i", "testsrc2=s=640x360:d=2:r=12",
        "-f", "lavfi", "-i", "color=c=white:s=640x360:d=2:r=12",
        "-f", "lavfi", "-i", "aevalsrc=if(between(t\\,1.0\\,1.12)\\,0.9\\,0.02*sin(2*PI*220*t)):s=8000:d=6",
        "-filter_complex", "[0:v][1:v][2:v]concat=n=3:v=1:a=0,format=yuv420p[v]",
        "-map", "[v]", "-map", "3:a:0",
        "-c:a", "aac", "-b:a", "64k",
        str(path),
    ])


def main() -> int:
    ap = argparse.ArgumentParser(description="Run Morphena smoke regression.")
    ap.add_argument("--work-dir", default="frame-forge-runs/regression-smoke")
    ap.add_argument("--keep", action="store_true",
                    help="Reserved for compatibility; artifacts are kept by default.")
    args = ap.parse_args()

    work = Path(args.work_dir)
    video = work / "synthetic_cuts.mp4"
    run_dir = work / "run"
    frame_out = work / "requested_kf_0.jpg"
    edit_out = work / "smoke_edit.mp4"
    edl_path = work / "edl.json"

    make_test_video(video)
    run([
        sys.executable, str(HERE / "run_pipeline.py"), str(video),
        "--run-dir", str(run_dir),
        "--embed", "none",
        "--budget", "18",
        "--detail-top-k", "3",
        "--coverage-max-gap", "2.5",
        "--audio-profile", "auto",
        "--no-transcript",
    ])

    scenes = load_json(run_dir / "scenes.json")
    keyframes = load_json(run_dir / "keyframes.json")
    coverage = load_json(run_dir / "coverage.json")
    highlights = load_json(run_dir / "highlights.json")
    token_report = load_json(run_dir / "package" / "token_report.json")
    model_context = load_json(run_dir / "package" / "model_context.json")
    audio = load_json(run_dir / "audio.json")

    scene_count = scenes["scene_count"]
    kf_count = keyframes["keyframe_count"]
    reduction = token_report["reduction_vs_every_frame"]
    score = coverage["coverage_score"]
    uncovered = coverage["scene_coverage"]["uncovered_scene_ids"]

    assert_true(scene_count >= 2, f"expected at least 2 scenes, got {scene_count}")
    assert_true(kf_count >= scene_count, "keyframes should cover every scene")
    assert_true(kf_count <= 18, f"manual budget exceeded: {kf_count} > 18")
    assert_true(not uncovered, f"uncovered scenes: {uncovered}")
    assert_true(score >= 55, f"coverage score too low: {score}")
    assert_true(reduction and reduction > 1.0, f"token reduction too low: {reduction}")
    assert_true((run_dir / "package" / "package.md").exists(), "package.md missing")
    assert_true((run_dir / "package" / "report.html").exists(), "report.html missing")
    assert_true((run_dir / "package" / "timeline.svg").exists(), "timeline.svg missing")
    assert_true((run_dir / "package" / "model_context.md").exists(), "model_context.md missing")
    assert_true((run_dir / "package" / "model_context.json").exists(), "model_context.json missing")
    assert_true((run_dir / "qa_report.json").exists(), "qa_report.json missing")
    assert_true(highlights["moment_count"] > 0, "highlights missing")
    assert_true(len(model_context.get("scene_packets", [])) == scene_count,
                "model context should include one packet per scene")
    assert_true(model_context.get("reasoning_contract", {}).get("cite_keyframes"),
                "model context contract missing keyframe citation rule")
    assert_true(any((run_dir / "package" / "contact_sheets").glob("*.jpg")),
                "contact sheets missing")
    assert_true(audio.get("has_audio"), "audio profile should see the synthetic audio stream")
    assert_true(audio.get("profile_version") == "streaming_rms_v1", "audio profile should use streaming RMS")
    assert_true(audio.get("peaks") or audio.get("transients"), "audio profile should catch the synthetic pulse")

    run([
        sys.executable, str(HERE / "get_frame.py"), str(video),
        "--keyframes", str(run_dir / "keyframes.json"),
        "--id", "0",
        "--out", str(frame_out),
    ])
    assert_true(frame_out.exists() and frame_out.stat().st_size > 0,
                "get_frame output missing")

    write_json({
        "source": str(video),
        "timeline": [
            {"op": "keep", "in": "00:00:00.000", "out": "00:00:01.250"},
            {"op": "speed", "in": "00:00:02.000", "out": "00:00:03.500", "factor": 1.5},
            {
                "op": "overlay_text",
                "in": "00:00:04.000",
                "out": "00:00:05.500",
                "text": "Morphena smoke",
                "position": "lower-third",
            },
        ],
    }, edl_path)
    run([
        sys.executable, str(HERE / "validate_edl.py"),
        "--edl", str(edl_path),
    ])
    run([
        sys.executable, str(HERE / "render_edl.py"),
        "--edl", str(edl_path),
        "--out", str(edit_out),
    ])
    assert_true(edit_out.exists() and edit_out.stat().st_size > 0,
                "rendered edit missing")

    # Forced-refinement scenario: a tiny budget with strict coverage targets
    # so the gap-targeted refinement path actually executes. No other check
    # exercises refinement (the main scenario reaches its target on pass 1).
    refine_dir = work / "run_refine"
    run([
        sys.executable, str(HERE / "run_pipeline.py"), str(video),
        "--run-dir", str(refine_dir),
        "--embed", "none",
        "--budget", "4",
        "--detail-top-k", "2",
        "--coverage-max-gap", "1.0",
        "--coverage-target", "97",
        "--max-refine-passes", "2",
        "--qa-min-coverage", "40",
        "--audio-profile", "off",
        "--no-transcript",
    ])
    refine_run = load_json(refine_dir / "run.json")
    passes = refine_run["refinement"]["passes"]
    assert_true(len(passes) >= 2,
                f"strict targets should force refinement, got {len(passes)} pass(es)")
    assert_true(any(p.get("gap_hints_count", 0) > 0 for p in passes[1:]),
                "refinement passes should target audited gaps")
    first_cov = float(passes[0].get("coverage_score") or 0.0)
    final_cov = float(passes[-1].get("coverage_score") or 0.0)
    assert_true(final_cov >= first_cov - 1e-9,
                f"refinement ended worse than it started: {first_cov} -> {final_cov}")
    assert_true(refine_run.get("qa_passed") is True, "refinement scenario QA failed")

    print("[smoke_test] PASS")
    print(
        f"[smoke_test] scenes={scene_count} keyframes={kf_count} "
        f"coverage={score}/100 reduction={reduction}x"
    )
    print(f"[smoke_test] artifacts -> {work}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
