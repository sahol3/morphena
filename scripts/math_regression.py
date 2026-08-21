#!/usr/bin/env python3
"""
math_regression.py - Invariant checks for Morphena's core math.

The smoke test proves the whole pipeline can run. This file checks the smaller
contracts the pipeline relies on: image-token estimates, contact-sheet savings,
coverage math, keyframe selection invariants, EDL timecode parsing, and the
LLM-facing model-context packet shape.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

from lib.common import maybe_reexec_venv, image_tokens, grid_tokens, read_json, write_json  # noqa: E402
from lib.control import load_control  # noqa: E402

maybe_reexec_venv(__file__)
os.environ["FRAMEFORGE_NO_VENV_REEXEC"] = "1"

from coverage_audit import bucket_to_weight, percentile  # noqa: E402
from extract_keyframes import build_selection_audit, select_frame_indices, _flash_context_candidates  # noqa: E402
from validate_edl import tc_to_s  # noqa: E402
from build_model_context import build_packets  # noqa: E402
from benchmark_answerability import classify_pil_region, classify_state_rgb, score_answer_method  # noqa: E402
from audio_profile import _local_events, _silence_ranges, empty_profile  # noqa: E402
from detail_dossier import analyze_frame, build_transitions, cluster_motifs, summarize_dossier  # noqa: E402
from render_edl import auto_reframe_filter  # noqa: E402
from build_agent_memory import build_memory, package_agent_memory_index, update_package_manifest  # noqa: E402


def assert_eq(actual, expected, label: str) -> None:
    if actual != expected:
        raise AssertionError(f"{label}: expected {expected!r}, got {actual!r}")


def assert_true(condition: bool, label: str) -> None:
    if not condition:
        raise AssertionError(label)


def test_token_math() -> None:
    assert_eq(image_tokens(1280, 720), 1196, "720p standard-tier visual-token estimate")
    assert_true(image_tokens(3840, 2160) <= 1568, "4k standard-tier image should resize under cap")
    assert_true(image_tokens(3840, 2160, tier="high") > image_tokens(3840, 2160),
                "high tier should preserve more visual tokens than standard")
    assert_true(grid_tokens(3, 3, 512, 310) <= 1568, "3x3 contact sheet should fit standard cap")
    assert_true(
        grid_tokens(8, 3, 72, 62) < grid_tokens(8, 3, 512, 310),
        "compact storyboard sheet should cost fewer tokens than full-size dense sheet",
    )
    naive = 90 * image_tokens(640, 360)
    package = grid_tokens(3, 3, 512, 310) + 3 * image_tokens(640, 360)
    assert_true(naive / package > 10.0, "contact-sheet package should beat frame-by-frame")


def test_selection_invariants() -> None:
    import numpy as np

    scores = np.zeros(90, dtype=np.float32)
    scores[[12, 20, 33, 48, 60, 76]] = [0.6, 0.2, 0.7, 0.9, 0.3, 0.8]
    scenes = [
        {"index": 0, "start_frame": 0, "end_frame": 45},
        {"index": 1, "start_frame": 45, "end_frame": 90},
    ]
    selected = select_frame_indices(scores, scenes, fps=15.0, budget=6, min_gap_s=0.25, max_per_scene=4)
    frame_ids = [item[0] for item in selected]
    reasons = {(item[0], item[1]): item[3] for item in selected}
    assert_true(len(selected) <= 6, "selection must respect global budget")
    assert_eq(frame_ids, sorted(frame_ids), "selection must be timestamp ordered")
    assert_eq(reasons[(0, 0)], "scene_start", "scene 0 start retained")
    assert_eq(reasons[(45, 1)], "scene_start", "scene 1 start retained")
    assert_true(any(reason in {"change_peak", "local_peak", "interval", "scene_end"} for _, _, _, reason in selected),
                "selection should include evidence beyond starts")


def test_frontier_selector_retains_needle_peak() -> None:
    import numpy as np

    scores = np.zeros(180, dtype=np.float32)
    # Two scenes carry low continuous drift. The decisive evidence is a short,
    # isolated spike inside the second scene.
    scores[20:80] = 0.002
    scores[100:160] = 0.002
    scores[132] = 0.85
    scores[133] = 0.12
    scenes = [
        {"index": 0, "start_frame": 0, "end_frame": 90},
        {"index": 1, "start_frame": 90, "end_frame": 180},
    ]
    selected = select_frame_indices(
        scores, scenes, fps=30.0, budget=5, min_gap_s=0.20, max_per_scene=4
    )
    frame_ids = [item[0] for item in selected]
    reasons = {item[0]: item[3] for item in selected}
    assert_true(132 in frame_ids, "frontier selector must retain isolated high-salience spike")
    assert_eq(reasons[132], "local_peak", "isolated spike should be tagged as local_peak")
    manifest = [
        {"id": rank, "frame_index": item[0], "reason": item[3]}
        for rank, item in enumerate(selected)
    ]
    audit = build_selection_audit(scores, scenes, fps=30.0, manifest=manifest, min_gap_s=0.20)
    assert_true(audit["salience"]["recall"] >= 0.85, "selection audit should capture salient peaks")
    assert_true(audit["salience_capture_score"] >= 85.0, "salience capture score should be high")
    assert_true(
        audit["observability"]["observability_score"] >= 70.0,
        "observability score should be reported for salient selections",
    )


def test_forensic_selector_reaches_full_observability() -> None:
    import numpy as np

    scores = np.asarray([0.0, 0.1, 0.02, 0.4, 0.03, 0.8, 0.05, 0.2], dtype=np.float32)
    scenes = [{"index": 0, "start_frame": 0, "end_frame": len(scores)}]
    selected = select_frame_indices(
        scores, scenes, fps=8.0, budget=len(scores), min_gap_s=0.0,
        max_per_scene=999, selection_profile="forensic"
    )
    frame_ids = [item[0] for item in selected]
    assert_eq(frame_ids, list(range(len(scores))), "forensic stride-one selector should retain every frame")
    manifest = [
        {"id": idx, "frame_index": frame_idx, "reason": reason}
        for idx, (frame_idx, _scene_idx, _score, reason) in enumerate(selected)
    ]
    audit = build_selection_audit(scores, scenes, fps=8.0, manifest=manifest, min_gap_s=0.0)
    observability = audit["observability"]
    assert_eq(observability["signal_capture"], 1.0, "forensic selector should capture all signal mass")
    assert_eq(observability["unobserved_signal_mass"], 0.0, "forensic selector should leave no signal mass unobserved")
    assert_eq(observability["observability_score"], 100.0, "forensic selector should reach 100 observability")


def test_audio_profile_contract_and_selector_boost() -> None:
    import numpy as np

    empty = empty_profile("silent.mp4", fps=10.0, sample_rate=8000, has_audio=False)
    assert_eq(empty["has_audio"], False, "empty audio profile no-audio flag")
    assert_eq(empty["peaks"], [], "empty audio profile peaks")

    rms = [0.0] * 8 + [30.0] * 6 + [0.0] * 8 + [900.0] + [35.0] * 8
    silence = _silence_ranges(rms, threshold=1.0, fps=10.0, min_silence_s=0.5)
    assert_true(len(silence) >= 2, "audio silence ranges should compress contiguous quiet frames")
    peaks, transients = _local_events(
        rms, fps=10.0, median=30.0, mad=5.0,
        peak_threshold=120.0, transient_threshold=0.5, max_events=8,
    )
    assert_true(peaks and peaks[0]["frame_index"] == 22, "audio pulse should become a peak")
    assert_true(transients and transients[0]["frame_index"] == 22, "audio pulse should become a transient")

    scores = np.zeros(80, dtype=np.float32)
    scenes = [{"index": 0, "start_frame": 0, "end_frame": 80}]
    selected = select_frame_indices(
        scores, scenes, fps=10.0, budget=2, min_gap_s=0.20, max_per_scene=4,
        audio_peaks=[{"frame_index": 44, "timestamp_s": 4.4, "z_score": 9.0, "energy_norm": 1.0}],
    )
    reasons = {item[0]: item[3] for item in selected}
    assert_eq(reasons.get(44), "audio_peak", "audio peak should survive selector budget pressure")


def test_flash_context_probe_emits_neighbors() -> None:
    import numpy as np

    scores = np.zeros(80, dtype=np.float32)
    scores[40] = 1.0
    scenes = [{"index": 0, "start_frame": 0, "end_frame": 80}]
    candidates = _flash_context_candidates(scores, scenes, fps=10.0, min_gap_frames=1, limit=8)
    frames = [item[0] for item in candidates]
    reasons = {item[3] for item in candidates}
    assert_true(any(frame < 40 for frame in frames), "flash context should probe before flash")
    assert_true(any(frame > 40 for frame in frames), "flash context should probe after flash")
    assert_eq(reasons, {"context_probe"}, "flash context reason")


def test_observability_rewards_nearby_evidence() -> None:
    import numpy as np

    scores = np.zeros(120, dtype=np.float32)
    scores[60] = 1.0
    scores[61] = 0.35
    scenes = [{"index": 0, "start_frame": 0, "end_frame": 120}]
    near_manifest = [{"id": 0, "frame_index": 60, "reason": "local_peak"}]
    far_manifest = [{"id": 0, "frame_index": 0, "reason": "scene_start"}]
    near = build_selection_audit(
        scores, scenes, fps=10.0, manifest=near_manifest, min_gap_s=0.20
    )
    far = build_selection_audit(
        scores, scenes, fps=10.0, manifest=far_manifest, min_gap_s=0.20
    )
    assert_true(
        near["observability"]["signal_capture"] > 0.90,
        "selected peak should explain almost all signal mass",
    )
    assert_true(
        far["observability"]["signal_capture"] < 0.05,
        "far selection should not explain isolated signal mass",
    )
    assert_true(
        near["observability"]["observability_score"] > far["observability"]["observability_score"],
        "near evidence should score above far evidence",
    )


def test_coverage_cli() -> None:
    with tempfile.TemporaryDirectory() as td:
        root = Path(td)
        scenes = {
            "scene_count": 2,
            "scenes": [
                {"index": 0, "start_s": 0, "end_s": 2, "start_frame": 0, "end_frame": 20},
                {"index": 1, "start_s": 2, "end_s": 4, "start_frame": 20, "end_frame": 40},
            ],
        }
        keyframes = {
            "meta": {"duration_s": 4.0},
            "keyframe_count": 4,
            "keyframes": [
                {"id": 0, "timestamp_s": 0.0, "timecode": "00:00:00.000", "scene_index": 0},
                {"id": 1, "timestamp_s": 1.0, "timecode": "00:00:01.000", "scene_index": 0},
                {"id": 2, "timestamp_s": 2.0, "timecode": "00:00:02.000", "scene_index": 1},
                {"id": 3, "timestamp_s": 3.0, "timecode": "00:00:03.000", "scene_index": 1},
            ],
        }
        motion = {"gaps": []}
        write_json(scenes, root / "scenes.json")
        write_json(keyframes, root / "keyframes.json")
        write_json(motion, root / "motion.json")
        out = root / "coverage.json"
        subprocess.run([
            sys.executable, str(HERE / "coverage_audit.py"), "synthetic.mp4",
            "--scenes", str(root / "scenes.json"),
            "--keyframes", str(root / "keyframes.json"),
            "--motion", str(root / "motion.json"),
            "--out", str(out),
            "--max-gap", "1.5",
        ], check=True)
        coverage = read_json(out)
        assert_eq(coverage["coverage_score"], 100.0, "full synthetic coverage score")
        assert_eq(coverage["evidence_readiness_score"], 100.0, "readiness falls back to coverage")
        assert_eq(coverage["component_scores"]["scene_score"], 100.0, "scene score")
        assert_true("passed" in coverage["flags"][0].lower(), "coverage pass flag")


def test_helpers_and_model_context() -> None:
    assert_eq(round(percentile([1, 2, 3, 4], 0.5), 3), 2.5, "percentile interpolation")
    assert_eq(bucket_to_weight("very strong"), 1.0, "motion bucket weight")
    assert_eq(tc_to_s("01:02:03.500"), 3723.5, "EDL timecode parser")

    scenes = [{"index": 0, "start_s": 0.0, "end_s": 2.0}]
    keyframes = [
        {
            "id": 0,
            "timestamp_s": 0.0,
            "timecode": "00:00:00.000",
            "scene_index": 0,
            "reason": "scene_start",
            "change_score": 0.0,
            "signals": {"pixel": 0.0},
        }
    ]
    coverage = {
        "coverage_score": 68.0,
        "evidence_readiness_score": 92.0,
        "scene_coverage": {"uncovered_scene_ids": []},
    }
    packets = build_packets(scenes, keyframes, [], {"ranked_moments": []}, coverage, {})
    assert_eq(len(packets), 1, "one model packet per scene")
    assert_eq(packets[0]["confidence"], "high", "high-confidence model packet")
    assert_eq(packets[0]["keyframes"][0]["citation"], "#0@00:00:00.000", "keyframe citation")
    crop = auto_reframe_filter(0.3, 0.7, "9:16")
    assert_true("max(0" in crop and "min(iw-ow" in crop and "min(ih-oh" in crop,
                "auto_reframe filter should bound crop coordinates")


def test_control_contract() -> None:
    control = load_control("", "creative-edit", "make a tight launch teaser")
    assert_eq(control["expected_results"]["primary_task"], "creative_edit", "preset primary task")
    assert_eq(control["expected_results"]["user_expected_result"], "make a tight launch teaser", "user expected result")
    assert_true(control["controls"]["editing"]["require_edl_validation"], "control requires EDL validation")
    assert_true(control["controls"]["sampling"]["coverage_target"] >= 90, "creative preset raises coverage target")

    storyboard = load_control(
        "", "auto", "recover quiet mid-scene state changes as an ordered storyboard"
    )
    assert_eq(storyboard["preset"], "storyboard", "expected-result routes to storyboard")
    assert_eq(
        storyboard["controls"]["sampling"]["selection_profile"],
        "storyboard",
        "storyboard route applies storyboard selector",
    )
    assert_eq(storyboard["controls"]["sampling"]["brief_mode"], "compact", "storyboard route uses compact brief")
    assert_eq(storyboard["controls"]["sampling"]["cell_width"], 72, "storyboard route uses compact cell width")
    assert_eq(storyboard["controls"]["sampling"]["cell_height"], 40, "storyboard route uses compact cell height")
    assert_eq(storyboard["routing"]["source"], "expected_result", "routing source")

    defect = load_control("", "", "find rare defects, scratches, and visual anomalies")
    assert_eq(defect["preset"], "defect-search", "expected-result routes to defect search")
    assert_eq(defect["controls"]["sampling"]["selection_profile"], "event", "defect route uses event selector")
    assert_eq(defect["controls"]["sampling"]["vision_tier"], "high", "defect route requests high vision tier")

    forensic = load_control("", "", "push to 100 readiness with maximum observability, every frame")
    assert_eq(forensic["preset"], "forensic", "expected-result routes to forensic")
    assert_eq(forensic["controls"]["sampling"]["selection_profile"], "forensic", "forensic route uses forensic selector")
    assert_eq(forensic["controls"]["sampling"]["readiness_target"], 100.0, "forensic route requires 100 readiness")
    assert_eq(forensic["controls"]["sampling"]["observability_target"], 100.0, "forensic route requires 100 observability")

    explicit = load_control("", "analysis", "find rare defects and anomalies")
    assert_eq(explicit["preset"], "analysis", "explicit preset beats inferred route")
    assert_eq(explicit["routing"]["source"], "explicit_preset", "explicit routing source")


def test_answerability_math_contract() -> None:
    from PIL import Image, ImageDraw

    alpha, alpha_margin = classify_state_rgb((135.0, 210.0, 65.0))
    beta, beta_margin = classify_state_rgb((65.0, 150.0, 210.0))
    none, none_margin = classify_state_rgb((245.0, 245.0, 245.0))
    assert_eq(alpha, "state_alpha", "answerability decoder should identify alpha panel")
    assert_true(alpha_margin >= 70.0, "alpha confidence margin should be strong")
    assert_eq(beta, "state_beta", "answerability decoder should identify beta panel")
    assert_true(beta_margin >= 55.0, "beta confidence margin should be strong")
    assert_eq(none, None, "answerability decoder should reject non-state flashes")
    assert_eq(none_margin, 0.0, "non-state confidence margin")

    score = score_answer_method("probe", 0.5, [1, 2], frame_count=4, tokens=250)
    assert_eq(score["answerability_per_10k_tokens"], 20.0, "answerability/token score")

    cell = Image.new("RGB", (72, 40), (78, 45, 34))
    draw = ImageDraw.Draw(cell)
    draw.rectangle((25, 16, 44, 24), fill=(135, 210, 65))
    role, confidence, _mean = classify_pil_region(cell)
    assert_eq(role, "state_alpha", "contact-sheet cell decoder should preserve small alpha panel")
    assert_true(confidence > 20.0, "contact-sheet cell alpha confidence")

    cell = Image.new("RGB", (72, 40), (126, 75, 70))
    draw = ImageDraw.Draw(cell)
    draw.rectangle((25, 16, 44, 24), fill=(65, 150, 210))
    role, confidence, _mean = classify_pil_region(cell)
    assert_eq(role, "state_beta", "contact-sheet cell decoder should preserve small beta panel")
    assert_true(confidence > 20.0, "contact-sheet cell beta confidence")


def test_detail_dossier_atoms_and_motifs() -> None:
    import cv2
    import numpy as np

    with tempfile.TemporaryDirectory() as td:
        root = Path(td)
        kf_dir = root / "keyframes"
        kf_dir.mkdir()

        dark_card = np.zeros((180, 320, 3), dtype=np.uint8)
        cv2.putText(dark_card, "TODAY", (42, 74), cv2.FONT_HERSHEY_SIMPLEX, 1.35, (245, 245, 245), 3, cv2.LINE_AA)
        cv2.putText(dark_card, "LOOP", (64, 128), cv2.FONT_HERSHEY_SIMPLEX, 1.25, (245, 245, 245), 3, cv2.LINE_AA)
        light_scene = np.full((180, 320, 3), (215, 205, 186), dtype=np.uint8)
        cv2.rectangle(light_scene, (22, 60), (298, 142), (80, 130, 205), -1)
        cv2.line(light_scene, (30, 88), (288, 88), (20, 20, 20), 2)
        cv2.line(light_scene, (30, 116), (288, 116), (20, 20, 20), 2)

        cv2.imwrite(str(kf_dir / "kf_0000.jpg"), dark_card)
        cv2.imwrite(str(kf_dir / "kf_0001.jpg"), dark_card)
        cv2.imwrite(str(kf_dir / "kf_0002.jpg"), light_scene)

        kfs = [
            {"id": 0, "file": "keyframes/kf_0000.jpg", "timestamp_s": 0.0, "timecode": "00:00:00.000", "frame_index": 0, "scene_index": 0, "reason": "scene_start", "change_score": 0.0},
            {"id": 1, "file": "keyframes/kf_0001.jpg", "timestamp_s": 1.0, "timecode": "00:00:01.000", "frame_index": 30, "scene_index": 0, "reason": "interval", "change_score": 0.0},
            {"id": 2, "file": "keyframes/kf_0002.jpg", "timestamp_s": 2.0, "timecode": "00:00:02.000", "frame_index": 60, "scene_index": 0, "reason": "change_peak", "change_score": 0.8},
        ]
        observations = [analyze_frame(kf, root) for kf in kfs]
        observations = [obs for obs in observations if obs is not None]

        assert_eq(len(observations), 3, "detail dossier should analyze synthetic keyframes")
        assert_eq(observations[0]["shot_class"], "text_card_dark", "dark title card shot class")
        assert_true(
            observations[0]["features"]["text"]["region_count"] > 0,
            "dark title card should expose text-like regions",
        )
        motifs = cluster_motifs(observations)
        assert_true(any(motif.get("recurs") and len(motif["members"]) >= 2 for motif in motifs),
                    "repeated dark cards should form a recurring motif")
        transitions = build_transitions(observations)
        assert_true(
            max(trans["transition_score"] for trans in transitions) > 0.2,
            "dark card to light scene should produce a meaningful transition score",
        )
        summary = summarize_dossier(observations, transitions, motifs, {"ranked_moments": [{}]}, {"status": "disabled"})
        assert_true(summary["evidence_atom_count"] >= 12, "detail dossier should count concrete evidence atoms")
        assert_true(summary["detail_atoms_per_keyframe"] >= 4.0, "detail atoms per keyframe should be nontrivial")
        probe_obs = analyze_frame(kfs[0], root, net=None, class_names=[], run_object_probe=True)
        assert_eq(probe_obs["object_probe"]["status"], "disabled", "ONNX-absent object probe should degrade cleanly")
        assert_true(probe_obs["evidence_atoms"], "deterministic atoms should remain without ONNX")


def test_agent_memory_coordinate_contract() -> None:
    with tempfile.TemporaryDirectory() as td:
        root = Path(td)
        package_dir = root / "package"
        package_dir.mkdir()
        scenes = {
            "scenes": [
                {"index": 0, "start_s": 0.0, "end_s": 2.0, "start_frame": 0, "end_frame": 60}
            ]
        }
        keyframes = {
            "input": "synthetic.mp4",
            "meta": {"path": "synthetic.mp4", "duration_s": 2.0, "fps": 30.0, "width": 320, "height": 180, "n_frames": 60},
            "keyframe_count": 2,
            "keyframes": [
                {"id": 0, "file": "keyframes/kf_0000.jpg", "timestamp_s": 0.0, "timecode": "00:00:00.000", "frame_index": 0, "scene_index": 0, "reason": "scene_start", "change_score": 0.0, "width": 320, "height": 180, "signals": {}},
                {"id": 1, "file": "keyframes/kf_0001.jpg", "timestamp_s": 1.0, "timecode": "00:00:01.000", "frame_index": 30, "scene_index": 0, "reason": "local_peak", "change_score": 0.8, "width": 320, "height": 180, "signals": {}},
            ],
        }
        package = {
            "contact_sheets": [
                {
                    "file": "contact_sheets/sheet_000.jpg",
                    "sheet_index": 0,
                    "keyframe_ids": [0, 1],
                    "cols": 2,
                    "rows": 1,
                    "cell_w": 160,
                    "cell_h": 90,
                    "pixel_w": 320,
                    "pixel_h": 112,
                }
            ],
            "detail_frames": [],
        }
        detail = {
            "summary": {"evidence_atom_count": 10},
            "observations": [
                {
                    "keyframe_id": 1,
                    "shot_class": "text_card_dark",
                    "motif_id": 0,
                    "atom_count": 7,
                    "evidence_atoms": ["shot:text_card_dark"],
                    "features": {
                        "text": {
                            "region_count": 1,
                            "band_count": 1,
                            "zone": "middle",
                            "score": 0.7,
                            "regions": [
                                {"pixel": [32, 36, 80, 20], "norm": [0.1, 0.2, 0.25, 0.111], "area_ratio": 0.028, "aspect": 4.0}
                            ],
                        },
                        "exposure": "very_dark",
                        "palette": [{"hex": "#101010", "share": 0.8}],
                    },
                    "ocr": None,
                }
            ],
            "transitions": [
                {
                    "from_keyframe": 0,
                    "to_keyframe": 1,
                    "from_timecode": "00:00:00.000",
                    "to_timecode": "00:00:01.000",
                    "transition_score": 0.9,
                    "evidence_atoms": ["shot_transition:mixed_scene->text_card_dark"],
                    "metrics": {"shot_changed": True},
                }
            ],
            "motifs": [
                {"motif_id": 0, "label": "text_card_dark x1", "shot_class": "text_card_dark", "recurs": False, "count": 1, "members": [1], "timecodes": ["00:00:01.000"], "scene_indices": [0]}
            ],
            "scene_summaries": [
                {"scene_index": 0, "dominant_shot_class": "text_card_dark", "text_frame_count": 1, "atom_count": 7, "top_text_keyframe": 1}
            ],
        }
        highlights = {
            "moment_count": 1,
            "ranked_moments": [
                {"keyframe_id": 1, "timecode": "00:00:01.000", "scene_index": 0, "salience": 0.9, "suggested_use": "action beat"}
            ],
        }
        write_json(scenes, root / "scenes.json")
        write_json(keyframes, root / "keyframes.json")
        write_json({"gaps": []}, root / "motion.json")
        write_json({"coverage_score": 100.0, "evidence_readiness_score": 100.0}, root / "coverage.json")
        write_json(highlights, root / "highlights.json")
        write_json(detail, root / "detail_dossier.json")
        write_json(package, package_dir / "package.json")
        write_json({"package": {"package_total_tokens": 100}, "reduction_vs_every_frame": 10.0}, package_dir / "token_report.json")
        write_json({"preset": "analysis", "expected_results": {"primary_task": "understand_video"}}, root / "control.json")

        class Args:
            scenes = str(root / "scenes.json")
            keyframes = str(root / "keyframes.json")
            motion = str(root / "motion.json")
            coverage = str(root / "coverage.json")
            highlights = str(root / "highlights.json")
            detail_dossier = str(root / "detail_dossier.json")
            package_json = str(package_dir / "package.json")
            token_report = str(package_dir / "token_report.json")
            control = str(root / "control.json")
            out_json = str(package_dir / "agent_memory.json")
            out_md = str(package_dir / "agent_memory.md")
            run_id = "ff-test"

        memory = build_memory(Args)
        assert_eq(memory["run_id"], "ff-test", "agent memory run id override")
        assert_eq(memory["summary"]["keyframe_count"], 2, "agent memory keyframe count")
        assert_eq(memory["summary"]["edit_anchor_count"], 2, "moment plus transition anchors")
        assert_eq(memory["summary"]["region_ref_count"], 1, "agent memory region ref count")
        kf1 = memory["keyframe_memory"][1]
        assert_eq(kf1["contact_sheet_cell"]["visible_frame_bbox_px"], [160, 22, 160, 90], "contact sheet visible frame bbox")
        assert_eq(kf1["source_region_refs"][0]["source_bbox_px"], [32, 36, 80, 20], "source region bbox")
        assert_true("ff://ff-test/kf/1/region/0" in kf1["source_region_refs"][0]["handle"], "stable region handle")
        assert_true("rehydration" in memory["rehydration_prompt"].lower(), "rehydration prompt is present")
        index = package_agent_memory_index(memory)
        assert_eq(index["load_first"], "agent_memory.md", "package memory load-first hint")
        assert_eq(index["files"]["coordinate_ledger"], "agent_memory.json", "package memory coordinate ledger file")
        assert_eq(index["stable_handle_prefix"], "ff://ff-test/", "package memory stable handle prefix")
        update_package_manifest(package_dir / "package.json", memory)
        patched_package = read_json(package_dir / "package.json")
        assert_eq(patched_package["agent_memory"]["summary"]["region_ref_count"], 1, "package manifest region refs")
        assert_true("rehydration" in patched_package["agent_memory"]["rehydration_prompt"].lower(), "package manifest rehydration prompt")


def test_routing_word_boundaries() -> None:
    from lib.control import route_expected_result

    creative = route_expected_result("cut it down to 100 seconds")
    assert_eq(creative["preset"], "creative-edit",
              "a duration mention must not route to the every-frame forensic preset")

    analysis = route_expected_result("execute the plan and describe the result")
    assert_true("cut" not in analysis["matched_terms"].get("creative-edit", []),
                "'execute' must not match the 'cut' rule")

    forensic = route_expected_result("maximum observability 100")
    assert_eq(forensic["preset"], "forensic", "contextual 100 still routes to forensic")

    defect = route_expected_result("find rare defects and scratches")
    assert_eq(defect["preset"], "defect-search",
              "inflected terms still match (defects/scratches)")


def test_dedup_checks_all_kept_frames() -> None:
    import numpy as np
    from extract_keyframes import dedup_by_embedding

    a = np.array([1.0, 0.0], dtype=np.float32)
    b = np.array([0.0, 1.0], dtype=np.float32)

    def embed(_frames):
        return np.stack([a, b, a])

    keep, _ = dedup_by_embedding(["A", "B", "A2"], embed, threshold=0.92)
    assert_eq(keep, [0, 1], "A-B-A shot pattern must drop the duplicate A frame")


def test_dp_sections_prefer_speech_pauses() -> None:
    from transcribe_align import propose_sections

    scenes = [
        {"index": i, "start_s": i * 30.0, "end_s": (i + 1) * 30.0}
        for i in range(6)
    ]
    # Speech runs straight through the 90s boundary but pauses cleanly at 60s.
    segments = [
        {"start_s": 0.0, "end_s": 58.0, "text": "first block"},
        {"start_s": 62.0, "end_s": 130.0, "text": "second block crossing 90"},
        {"start_s": 131.0, "end_s": 178.0, "text": "tail"},
    ]
    sections = propose_sections(scenes, segments, 90.0)
    assert_eq(len(sections), 2, "180s at target 90 splits into two sections")
    assert_eq(sections[0]["end_s"], 60.0,
              "section boundary lands on the speech pause, not mid-sentence")
    assert_true(sections[0]["transcript"].startswith("first block"),
                "section transcript follows the boundary")


def test_lazy_greedy_matches_exhaustive_greedy() -> None:
    import numpy as np
    from extract_keyframes import _greedy_budget_fill, _candidate_utility

    scores = (np.abs(np.sin(np.arange(400, dtype=np.float64) * 0.37)) * 0.05).astype(np.float32)
    fps = 20.0
    min_gap_s = 0.25
    min_gap_frames = 10
    salience_scale = max(float(np.percentile(scores, 95)), 1e-6)
    reasons = ["local_peak", "change_peak", "interval", "coverage_anchor"] * 15
    candidates = [
        (idx, 0, float(scores[idx]), reason)
        for idx, reason in zip(range(3, 396, 7), reasons)
    ]

    def exhaustive(kept, remaining, budget):
        kept = list(kept)
        remaining = list(remaining)
        while len(kept) < budget and remaining:
            eligible = [item for item in remaining
                        if all(abs(item[0] - e[0]) >= min_gap_frames for e in kept)]
            if not eligible:
                eligible = remaining
            best = max(eligible, key=lambda item: _candidate_utility(
                item, kept, salience_scale, fps, scores, min_gap_s, "balanced"))
            kept.append(best)
            remaining.remove(best)
        return kept

    seed = [(0, 0, float(scores[0]), "scene_start")]
    expected = exhaustive(seed, candidates, 32)
    actual = list(seed)
    _greedy_budget_fill(actual, list(candidates), 32, fps, scores, min_gap_s,
                        "balanced", salience_scale, min_gap_frames=min_gap_frames)
    assert_eq([item[0] for item in actual], [item[0] for item in expected],
              "lazy greedy must reproduce the exhaustive greedy selection exactly")


def test_camera_motion_decomposition() -> None:
    import numpy as np
    from motion_summary import decompose_flow

    # Global pan of (3, -1) px/frame with a small fast subject in one corner.
    fx = np.full((60, 90), 3.0, dtype=np.float32)
    fy = np.full((60, 90), -1.0, dtype=np.float32)
    fx[5:15, 5:20] = 9.0
    fy[5:15, 5:20] = 4.0

    cam_dx, cam_dy, rx, ry = decompose_flow(fx, fy)
    assert_true(abs(cam_dx - 3.0) < 1e-6, "median recovers the pan dx")
    assert_true(abs(cam_dy + 1.0) < 1e-6, "median recovers the pan dy")
    assert_true(abs(float(rx[30, 60])) < 1e-6, "background residual is zero after compensation")
    assert_true(float(rx[10, 10]) > 5.0, "subject residual survives compensation")


def test_letterbox_fit_preserves_aspect() -> None:
    from build_package import letterbox_fit

    # 16:9 frame into the default 512x288 cell: exact fit, no bars.
    assert_eq(letterbox_fit(1280, 720, 512, 288), (512, 288, 0, 0),
              "16:9 source fills a 16:9 cell exactly")
    # Vertical 9:16 frame: pillarboxed, aspect preserved (no stretching).
    new_w, new_h, off_x, off_y = letterbox_fit(1080, 1920, 512, 288)
    assert_eq(new_h, 288, "vertical frame fills cell height")
    assert_eq(new_w, 162, "vertical frame width preserves 9:16 aspect")
    assert_true(off_x > 0 and off_y == 0, "vertical frame is pillarboxed, centered")
    aspect_in = 1080 / 1920
    aspect_out = new_w / new_h
    assert_true(abs(aspect_in - aspect_out) < 0.01, "aspect ratio preserved within rounding")


def test_reframe_smoothing_holds_subject() -> None:
    from spatial_reframe import smooth_centers

    # Subject at x=0.2 with motion evidence, then five no-evidence gaps: the
    # crop must HOLD 0.2, not drift back to frame center like the old EMA.
    centers = [0.2] * 5 + [0.5] * 5
    weights = [0.6] * 5 + [0.0] * 5
    durations = [1.0] * 10
    smoothed = smooth_centers(centers, weights, durations, tau_s=3.0)
    assert_true(abs(smoothed[0] - 0.2) < 0.05, "first evidence snaps to the subject")
    assert_true(abs(smoothed[-1] - smoothed[4]) < 1e-9,
                "no-evidence gaps hold position instead of resetting to center")

    # Duration awareness: one 30s gap converges further than one 0.3s gap.
    short = smooth_centers([0.2, 0.9], [0.6, 0.6], [1.0, 0.3], tau_s=3.0)
    long = smooth_centers([0.2, 0.9], [0.6, 0.6], [1.0, 30.0], tau_s=3.0)
    assert_true(long[-1] > short[-1] + 0.1,
                "a long gap moves the crop further than a blip")


def test_rank_normalization_robustness() -> None:
    from suggest_highlights import normalize

    constant = normalize([0.3, 0.3, 0.3, 0.3])
    assert_true(all(abs(v - 0.5) < 1e-9 for v in constant),
                "constant channel contributes 0.5, not zero")

    outlier = normalize([0.01, 0.02, 0.03, 5.0])
    assert_true(outlier[2] >= 0.6,
                "one hard-cut outlier must not crush the other scores to ~0")
    assert_eq(outlier[3], 1.0, "max keeps rank 1.0")
    assert_eq(sorted(outlier), outlier, "ranks preserve order")


def test_scene_confidence_calibration() -> None:
    def kf(kid, t, scene):
        return {"id": kid, "timestamp_s": t, "timecode": "00:00:00.000",
                "scene_index": scene, "reason": "local_peak",
                "change_score": 0.2, "signals": {}}

    scenes = [
        {"index": 0, "start_s": 0.0, "end_s": 4.0},   # 3.44s hole under motion
        {"index": 1, "start_s": 4.0, "end_s": 6.5},   # ~1.1s gaps, heavy motion
        {"index": 2, "start_s": 6.5, "end_s": 8.0},   # uncovered
    ]
    keyframes = [kf(0, 0.2, 0), kf(1, 3.64, 0),
                 kf(2, 4.1, 1), kf(3, 5.2, 1), kf(4, 6.3, 1)]
    gaps = [
        {"from_keyframe": 0, "to_keyframe": 1, "overall_bucket": "moderate"},
        {"from_keyframe": 2, "to_keyframe": 3, "overall_bucket": "very strong"},
        {"from_keyframe": 3, "to_keyframe": 4, "overall_bucket": "very strong"},
    ]
    run_high = {"coverage_score": 95.0, "evidence_readiness_score": 96.0,
                "scene_coverage": {"uncovered_scene_ids": [2]}}

    packets = build_packets(scenes, keyframes, gaps, {"ranked_moments": []}, run_high, {})
    # Calibrated against a vision model reading the sparse real-world sheets:
    # a 3.44s unobserved span under moderate motion is unbridgeable.
    assert_eq(packets[0]["confidence"], "low", "multi-second gap under motion rates low")
    assert_true(packets[0]["confidence_basis"]["scene_evidence_score"] < 70,
                "thin-scene evidence score below the medium cut")
    assert_eq(packets[1]["confidence"], "high", "dense scene in a high run stays high")
    assert_eq(packets[2]["confidence"], "low", "uncovered scene rates low")
    assert_true("max_scene_gap_s" in packets[0]["confidence_basis"],
                "confidence carries its auditable basis")

    run_medium = {"coverage_score": 78.0, "evidence_readiness_score": 75.0,
                  "scene_coverage": {"uncovered_scene_ids": [2]}}
    capped = build_packets(scenes, keyframes, gaps, {"ranked_moments": []}, run_medium, {})
    assert_eq(capped[1]["confidence"], "medium",
              "scene confidence is capped by the run-level label")
    assert_eq(capped[1]["confidence_basis"]["scene_evidence_score"], 100.0,
              "the basis still shows the uncapped scene evidence")


def test_onnx_layout_dispatch() -> None:
    import numpy as np
    from detail_dossier import detect_objects_onnx

    classes = ["person", "car", "dog", "cat"]

    class FakeNet:
        def __init__(self, out):
            self._out = out

        def setInput(self, blob):
            pass

        def getUnconnectedOutLayersNames(self):
            return ["out"]

        def forward(self, names):
            return [self._out]

    frame = np.zeros((32, 32, 3), dtype=np.uint8)

    # YOLOv8 layout (1, 4+nc, N): class scores start at index 4, no
    # objectness. The old dispatch shifted ids by one and lost class 0.
    v8 = np.zeros((1, 4 + 4, 300), dtype=np.float32)
    v8[0, 4, 2] = 0.9  # class 0 = person
    tags, status = detect_objects_onnx(frame, FakeNet(v8), classes)
    assert_eq(status, "ok", "v8 layout parses")
    assert_eq(tags, ["person"], "v8 class ids must not shift")

    # YOLOv5 layout (1, N, 5+nc): objectness at 4, class scores after.
    v5 = np.zeros((1, 300, 5 + 4), dtype=np.float32)
    v5[0, 3, 4] = 0.9       # objectness
    v5[0, 3, 5 + 2] = 0.8   # class 2 = dog
    tags, status = detect_objects_onnx(frame, FakeNet(v5), classes)
    assert_eq(tags, ["dog"], "v5 layout multiplies objectness and keeps ids")


def test_semantic_index_and_slice_math() -> None:
    import numpy as np
    from PIL import Image
    from build_semantic_index import build_index
    from search_context import search
    from run_long import map_slice_time

    assert_eq(map_slice_time(300.5, 2.25), 302.75, "slice-relative -> absolute time")

    with tempfile.TemporaryDirectory() as td:
        root = Path(td)
        (root / "keyframes").mkdir()
        for i in range(2):
            Image.new("RGB", (8, 8), (i * 90, 40, 40)).save(root / "keyframes" / f"kf_{i}.jpg")

        keyframes_doc = {"keyframes": [
            {"id": 0, "file": "keyframes/kf_0.jpg", "timestamp_s": 0.0},
            {"id": 1, "file": "keyframes/kf_1.jpg", "timestamp_s": 5.0},
        ]}
        transcript_doc = {
            "segments": [{"start_s": 1.0, "end_s": 2.0, "text": "hello world"}],
            "sections": [{"start_s": 0.0, "end_s": 6.0, "transcript": "hello section"}],
        }

        def unit(seed, dim=4):
            vec = np.zeros(dim, dtype=np.float32)
            vec[seed % dim] = 1.0
            return vec

        def embed_images(paths):
            return np.stack([unit(i) for i in range(len(paths))])

        def embed_texts(texts):
            return np.stack([unit(2 + i) for i in range(len(texts))])

        matrix, entries = build_index(keyframes_doc, transcript_doc, root,
                                      embed_images, embed_texts,
                                      time_offset=100.0, handle_prefix="s01:")
        assert_eq(matrix.shape, (4, 4), "index matrix aligned with entries")
        assert_eq(matrix.dtype, np.float16, "vectors stored fp16")
        assert_eq(entries[0]["citation"], "s01:#0@00:01:40.000",
                  "slice-qualified absolute-time citation")
        assert_eq(entries[2]["kind"], "transcript_segment", "images precede texts")
        assert_eq(entries[3]["end_s"], 106.0, "section span shifted by offset")

        package = root / "package"
        package.mkdir()
        np.savez_compressed(package / "semantic_index.npz", vectors=matrix)
        write_json({"entries": entries}, package / "semantic_index.json")
        pairs = [(package / "semantic_index.npz", package / "semantic_index.json")]
        hits = search(unit(2), pairs, top_k=2, kinds=set())
        assert_eq(hits[0][2]["kind"], "transcript_segment",
                  "search returns the nearest entry first (z-fused)")


def test_waterfill_sheet_math() -> None:
    from build_adaptive_sheet import waterfill_areas, shelf_pack

    # Proportionality: unclamped allocation follows utility exactly.
    areas = waterfill_areas([1.0, 2.0, 4.0], 7000.0, 100.0, 6000.0)
    assert_true(abs(areas[1] / areas[0] - 2.0) < 0.01, "area tracks utility 2x")
    assert_true(abs(areas[2] / areas[0] - 4.0) < 0.01, "area tracks utility 4x")
    assert_true(abs(sum(areas) - 7000.0) < 1.0, "budget fully spent")

    # Clamps: a dominant frame hits the cap and the pool redistributes.
    capped = waterfill_areas([100.0, 1.0, 1.0], 9000.0, 500.0, 4000.0)
    assert_true(abs(capped[0] - 4000.0) < 1.0, "dominant frame capped")
    assert_true(capped[1] >= 500.0 and capped[2] >= 500.0, "floor holds")

    # Packing: every cell inside the canvas width, no overlaps.
    boxes, canvas_h = shelf_pack(capped, 800)
    assert_true(canvas_h > 0, "canvas has height")
    for a_idx in range(len(boxes)):
        a = boxes[a_idx]
        assert_true(a["x"] + a["w"] <= 800, "cell inside canvas width")
        for b in boxes[a_idx + 1:]:
            overlap = not (a["x"] + a["w"] <= b["x"] or b["x"] + b["w"] <= a["x"]
                           or a["y"] + a["h"] <= b["y"] or b["y"] + b["h"] <= a["y"])
            assert_true(not overlap, f"cells overlap: {a} vs {b}")


def test_patch_heatmap_math() -> None:
    import numpy as np
    from search_context import patch_cell_box, ascii_heatmap, temporal_novelty

    # Cell 24 of a 7x7 grid is the center cell; on 1280x720 it must map to
    # the middle of the frame.
    box = patch_cell_box(24, 7, 1280, 720)
    assert_true(box[0] <= 640 <= box[0] + box[2] and box[1] <= 360 <= box[1] + box[3],
                f"center cell maps to frame center, got {box}")

    sims = np.zeros(49, dtype=np.float32)
    sims[24] = 1.0
    lines = ascii_heatmap(sims, 7)
    assert_eq(len(lines), 7, "heatmap has grid rows")
    assert_eq(lines[3][3], "@", "hot cell renders at the top of the ramp")
    assert_eq(lines[0][0], " ", "cold cells render blank")

    a = np.array([1.0, 0.0], dtype=np.float32)
    b = np.array([0.0, 1.0], dtype=np.float32)
    novelty = temporal_novelty([a, a, b])
    assert_true(abs(novelty[0]) < 1e-6 and abs(novelty[1] - 1.0) < 1e-6,
                "identical frames score 0 novelty, orthogonal frames score 1")


def test_spectral_saliency_locates_detail() -> None:
    import numpy as np
    from detail_dossier import spectral_saliency_box

    # Flat gray field with one high-frequency textured patch: the spectral
    # residual must localize the patch, not the field.
    frame = np.full((360, 640, 3), 96, dtype=np.uint8)
    rng_y, rng_x = np.mgrid[150:230, 420:560]
    frame[150:230, 420:560] = ((rng_x + rng_y) % 2 * 255)[..., None]
    result = spectral_saliency_box(frame)
    assert_true(result["box_px"] is not None, "saliency finds a region")
    x, y, w, h = result["box_px"]
    cx, cy = x + w / 2, y + h / 2
    assert_true(400 <= cx <= 580 and 130 <= cy <= 250,
                f"salient box centers on the textured patch, got {result['box_px']}")
    assert_true(result["score"] >= 0.35, "patch saliency clears the atom floor")


def main() -> int:
    tests = [
        test_token_math,
        test_selection_invariants,
        test_frontier_selector_retains_needle_peak,
        test_forensic_selector_reaches_full_observability,
        test_audio_profile_contract_and_selector_boost,
        test_flash_context_probe_emits_neighbors,
        test_observability_rewards_nearby_evidence,
        test_coverage_cli,
        test_helpers_and_model_context,
        test_control_contract,
        test_answerability_math_contract,
        test_detail_dossier_atoms_and_motifs,
        test_agent_memory_coordinate_contract,
        test_routing_word_boundaries,
        test_dedup_checks_all_kept_frames,
        test_dp_sections_prefer_speech_pauses,
        test_lazy_greedy_matches_exhaustive_greedy,
        test_camera_motion_decomposition,
        test_letterbox_fit_preserves_aspect,
        test_reframe_smoothing_holds_subject,
        test_rank_normalization_robustness,
        test_onnx_layout_dispatch,
        test_scene_confidence_calibration,
        test_semantic_index_and_slice_math,
        test_spectral_saliency_locates_detail,
        test_patch_heatmap_math,
        test_waterfill_sheet_math,
    ]
    # Collect all failures instead of failing fast: one broken contract must
    # not hide the state of the other sixteen.
    failures = []
    for test in tests:
        try:
            test()
        except Exception as exc:  # noqa: BLE001
            failures.append({"test": test.__name__, "error": str(exc)})
            print(f"[math_regression] FAIL {test.__name__}: {exc}")
        else:
            print(f"[math_regression] PASS {test.__name__}")
    print(json.dumps({
        "ok": not failures,
        "tests": [test.__name__ for test in tests],
        "failures": failures,
    }, indent=2))
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
