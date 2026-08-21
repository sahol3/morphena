#!/usr/bin/env python3
"""
extract_keyframes.py - Content-aware adaptive keyframe selection.

Stage 2, and the core of Morphena. The whole premise of the project: instead
of sending every frame to the model (ruinous token cost) or sampling uniformly
(misses fast action, wastes budget on static stretches), select frames where the
*content actually changes*, sampling densely through motion and sparsely through
stillness. The result is a small set of frames that, taken together, lets the
model perceive every meaningful state of the footage.

Two signals drive selection, combined:
  1. A cheap per-frame "change score" from downscaled-frame absolute difference
     plus an edge/structure term. This runs on every frame and is fast.
  2. Optional deep-embedding similarity (CLIP / SigLIP / DINOv2 via open_clip or
     timm). When two candidate frames are near-duplicates in embedding space we
     drop one even if pixels differ (e.g. lighting flicker). This is the
     "semantic dedup" pass and is what stops us shipping redundant frames.

IMPORTANT (and this is the correction to the naive mental model): the embeddings
are NOT fed to Claude. Claude takes images + text, not vectors. Embeddings here
are used purely to *decide which frames to keep* and to build a retrieval index.
The kept frames are emitted as actual image files for the visual-package stage.

Output:
  - keyframes/ directory of JPEGs
  - keyframes.json manifest: per-frame timestamp, scene index, change score,
    why-kept reason, and (if computed) an embedding reference id.
  - optional embeddings.npy + embeddings_index.json for retrieval.

Usage:
    python extract_keyframes.py INPUT.mp4 --scenes scenes.json --out-dir OUT \
        [--budget 120] [--min-gap 0.25] [--embed none|clip|siglip|dino] \
        [--dedup-threshold 0.92] [--max-per-scene 24]
"""

from __future__ import annotations

import argparse
from collections import Counter
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from lib.common import (  # noqa: E402
    maybe_reexec_venv, probe_video, read_json, write_json, ensure_dir, hhmmss
)

maybe_reexec_venv(__file__)


# ----------------------------------------------------------------------------
# Cheap per-frame change signal
# ----------------------------------------------------------------------------
def compute_frame_signals(path: str, small=(64, 36)):
    """Return per-frame visual change signals and one composite score.

    We downscale hard (64x36 by default) so this is fast even on long clips.
    The composite blends four bounded signals:

      pixel:     normalized gray absolute difference
      laplacian: edge/structure delta
      histogram: HSV distribution change
      entropy:   texture/information delta

    The point is practical robustness: cuts, subject movement, slides/screens,
    lighting shifts, and texture changes do not all announce themselves through
    the same scalar.
    """
    import cv2
    import numpy as np

    cap = cv2.VideoCapture(path)
    composite = []
    pix_scores = []
    lap_scores = []
    hist_scores = []
    entropy_scores = []
    edge_density_scores = []
    contrast_scores = []
    frame_entropy_scores = []
    color_presence_scores = []
    color_spread_scores = []
    center_information_scores = []
    prev_gray = None
    prev_lap = None
    prev_hist = None
    prev_entropy = None

    while True:
        ok, frame = cap.read()
        if not ok:
            break
        small_f = cv2.resize(frame, small, interpolation=cv2.INTER_AREA)
        gray = cv2.cvtColor(small_f, cv2.COLOR_BGR2GRAY).astype(np.float32)
        lap = cv2.Laplacian(gray, cv2.CV_32F)
        hsv = cv2.cvtColor(small_f, cv2.COLOR_BGR2HSV)
        hist = cv2.calcHist([hsv], [0, 1], None, [24, 16], [0, 180, 0, 256])
        cv2.normalize(hist, hist, 0, 1, cv2.NORM_MINMAX)

        bins = cv2.calcHist([gray.astype(np.uint8)], [0], None, [32], [0, 256])
        probs = bins.flatten().astype(np.float32)
        total = float(probs.sum()) or 1.0
        probs = probs / total
        probs = probs[probs > 0]
        entropy = float(-(probs * np.log2(probs)).sum() / 5.0)  # 32 bins -> max 5
        edge_density = float(np.mean(np.abs(lap))) / 255.0
        contrast = float(np.std(gray)) / 255.0
        color_presence = float(np.mean(hsv[:, :, 1].astype(np.float32))) / 255.0
        color_spread = float(np.std(hsv[:, :, 1].astype(np.float32))) / 255.0
        h, w = gray.shape
        y0, y1 = int(h * 0.28), max(int(h * 0.72), int(h * 0.28) + 1)
        x0, x1 = int(w * 0.22), max(int(w * 0.78), int(w * 0.22) + 1)
        center_gray = gray[y0:y1, x0:x1]
        center_lap = lap[y0:y1, x0:x1]
        center_hsv = hsv[y0:y1, x0:x1]
        center_bins = cv2.calcHist(
            [center_gray.astype(np.uint8)], [0], None, [32], [0, 256]
        )
        center_probs = center_bins.flatten().astype(np.float32)
        center_total = float(center_probs.sum()) or 1.0
        center_probs = center_probs / center_total
        center_probs = center_probs[center_probs > 0]
        center_entropy = float(-(center_probs * np.log2(center_probs)).sum() / 5.0)
        center_edge = float(np.mean(np.abs(center_lap))) / 255.0
        center_contrast = float(np.std(center_gray)) / 255.0
        center_color = float(np.mean(center_hsv[:, :, 1].astype(np.float32))) / 255.0
        center_information = (
            0.38 * center_edge +
            0.30 * center_contrast +
            0.20 * center_entropy +
            0.12 * center_color
        )

        if prev_gray is None:
            pix_diff = 0.0
            lap_diff = 0.0
            hist_diff = 0.0
            entropy_diff = 0.0
        else:
            pix_diff = float(np.mean(np.abs(gray - prev_gray))) / 255.0
            lap_diff = float(np.mean(np.abs(lap - prev_lap))) / 255.0
            corr = cv2.compareHist(prev_hist, hist, cv2.HISTCMP_CORREL)
            hist_diff = float(max(0.0, min(1.0, 1.0 - corr)))
            entropy_diff = float(abs(entropy - prev_entropy))

        score = (
            0.55 * pix_diff +
            0.25 * lap_diff +
            0.15 * hist_diff +
            0.05 * entropy_diff
        )
        pix_scores.append(pix_diff)
        lap_scores.append(lap_diff)
        hist_scores.append(hist_diff)
        entropy_scores.append(entropy_diff)
        edge_density_scores.append(edge_density)
        contrast_scores.append(contrast)
        frame_entropy_scores.append(entropy)
        color_presence_scores.append(color_presence)
        color_spread_scores.append(color_spread)
        center_information_scores.append(center_information)
        composite.append(score)

        prev_gray = gray
        prev_lap = lap
        prev_hist = hist
        prev_entropy = entropy

    cap.release()
    frame_information = (
        0.58 * np.asarray(center_information_scores, dtype=np.float32) +
        0.18 * np.asarray(edge_density_scores, dtype=np.float32) +
        0.12 * np.asarray(contrast_scores, dtype=np.float32) +
        0.07 * np.asarray(frame_entropy_scores, dtype=np.float32) +
        0.05 * np.asarray(color_presence_scores, dtype=np.float32)
    )
    if len(frame_information):
        lo = float(np.percentile(frame_information, 50))
        hi = float(np.percentile(frame_information, 99))
        span = max(hi - lo, 1e-6)
        statefulness = np.clip((frame_information - lo) / span, 0.0, 1.0)
    else:
        statefulness = frame_information

    return {
        "composite": np.asarray(composite, dtype=np.float32),
        "pixel": np.asarray(pix_scores, dtype=np.float32),
        "laplacian": np.asarray(lap_scores, dtype=np.float32),
        "histogram": np.asarray(hist_scores, dtype=np.float32),
        "entropy": np.asarray(entropy_scores, dtype=np.float32),
        "edge_density": np.asarray(edge_density_scores, dtype=np.float32),
        "contrast": np.asarray(contrast_scores, dtype=np.float32),
        "frame_entropy": np.asarray(frame_entropy_scores, dtype=np.float32),
        "color_presence": np.asarray(color_presence_scores, dtype=np.float32),
        "color_spread": np.asarray(color_spread_scores, dtype=np.float32),
        "center_information": np.asarray(center_information_scores, dtype=np.float32),
        "statefulness": statefulness.astype(np.float32),
        "weights": {
            "pixel": 0.55,
            "laplacian": 0.25,
            "histogram": 0.15,
            "entropy": 0.05,
            "statefulness": "frame self-information; storyboard-only candidate source",
        },
    }


def compute_change_scores(path: str, small=(64, 36)):
    """Compatibility wrapper returning the composite score only."""
    return compute_frame_signals(path, small)["composite"]


# ----------------------------------------------------------------------------
# Adaptive selection
# ----------------------------------------------------------------------------
def _candidate_reason_rank(reason: str) -> int:
    return {
        "forensic_frame": 8,
        "gap_anchor": 7,
        "state_probe": 7,
        "context_probe": 6,
        "local_peak": 6,
        "audio_peak": 6,
        "change_peak": 5,
        "interval": 4,
        "coverage_anchor": 3,
        "scene_end": 2,
        "scene_start": 1,
    }.get(reason, 0)


def _selection_profile_params(profile: str) -> dict:
    profiles = {
        "event": {
            "salience_weight": 2.45,
            "temporal_weight": 0.45,
            "observability_weight": 1.15,
            "reason_bonus": {
                "gap_anchor": 3.0,
                "local_peak": 3.1,
                "audio_peak": 3.1,
                "change_peak": 2.6,
                "interval": 0.75,
                "coverage_anchor": 0.55,
                "scene_end": 0.45,
                "scene_start": 0.35,
            },
            "structural_fraction": 0.30,
        },
        "storyboard": {
            "salience_weight": 0.35,
            "temporal_weight": 1.40,
            "observability_weight": 1.20,
            "reason_bonus": {
                "state_probe": 5.2,
                "context_probe": 4.8,
                "gap_anchor": 4.6,
                "coverage_anchor": 4.0,
                "scene_end": 3.0,
                "scene_start": 2.4,
                "interval": 2.0,
                "audio_peak": 1.0,
                "change_peak": 0.5,
                "local_peak": 0.2,
            },
            "structural_fraction": 0.20,
        },
        "balanced": {
            "salience_weight": 2.0,
            "temporal_weight": 0.65,
            "observability_weight": 1.35,
            "reason_bonus": {
                "gap_anchor": 3.0,
                "local_peak": 2.4,
                "audio_peak": 2.4,
                "change_peak": 2.0,
                "state_probe": 1.4,
                "context_probe": 1.2,
                "interval": 0.95,
                "coverage_anchor": 0.8,
                "scene_end": 0.55,
                "scene_start": 0.4,
            },
            "structural_fraction": 0.35,
        },
        "forensic": {
            "salience_weight": 1.0,
            "temporal_weight": 1.0,
            "observability_weight": 4.0,
            "reason_bonus": {
                "forensic_frame": 5.0,
                "scene_start": 3.0,
                "gap_anchor": 2.5,
                "local_peak": 2.5,
                "audio_peak": 2.5,
                "change_peak": 2.2,
                "coverage_anchor": 1.8,
                "scene_end": 1.5,
                "interval": 1.0,
            },
            "structural_fraction": 0.10,
        },
    }
    return profiles.get(profile, profiles["balanced"])


def _merge_candidate(pool: dict[int, tuple[int, int, float, str]],
                     frame_idx: int, scene_idx: int, score: float, reason: str) -> None:
    """Merge duplicate policy emissions for the same frame.

    Multiple policies often point to the same decisive frame. Keep one manifest
    row, but preserve the most informative reason and the strongest score.
    """
    existing = pool.get(frame_idx)
    item = (frame_idx, scene_idx, float(score), reason)
    if existing is None:
        pool[frame_idx] = item
        return
    new_rank = _candidate_reason_rank(reason)
    old_rank = _candidate_reason_rank(existing[3])
    # Most informative reason wins; the strongest score always survives so a
    # high-salience change_peak overwritten by a weak state_probe keeps its
    # true salience for the greedy ranking.
    best_reason = reason if new_rank > old_rank else existing[3]
    best_score = max(float(score), float(existing[2]))
    pool[frame_idx] = (
        frame_idx,
        scene_idx if scene_idx >= 0 else existing[1],
        best_score,
        best_reason,
    )


def _ranked_local_peaks(seg, offset: int, scene_idx: int,
                        min_gap_frames: int, limit: int) -> list[tuple[int, int, float, str]]:
    """Return salient local maxima from one scene with non-max suppression."""
    import numpy as np

    if len(seg) <= 2 or limit <= 0:
        return []

    values = np.asarray(seg, dtype=np.float32)
    mean = float(values.mean())
    std = float(values.std())
    p85 = float(np.percentile(values, 85))
    threshold = max(mean + 0.75 * std, p85, 1e-6)

    raw = []
    for i in range(1, len(values) - 1):
        val = float(values[i])
        if val < threshold:
            continue
        if val >= float(values[i - 1]) and val >= float(values[i + 1]):
            raw.append((offset + i, scene_idx, val, "local_peak"))

    # Plateaus or one-frame scenes can defeat a strict local-max test. Fall back
    # to the strongest scene samples above the same robust threshold.
    if not raw:
        ranked = sorted(
            [i for i, val in enumerate(values) if float(val) >= threshold],
            key=lambda i: float(values[i]),
            reverse=True,
        )
        raw = [(offset + i, scene_idx, float(values[i]), "local_peak") for i in ranked]

    raw.sort(key=lambda item: (item[2], -item[0]), reverse=True)
    kept = []
    gap = max(1, min_gap_frames)
    for item in raw:
        if all(abs(item[0] - existing[0]) >= gap for existing in kept):
            kept.append(item)
        if len(kept) >= limit:
            break
    return kept


def _coverage_anchor_candidates(seg, offset: int, scene_idx: int, fps: float,
                                scene_budget: int,
                                selection_profile: str = "balanced") -> list[tuple[int, int, float, str]]:
    """Low-priority temporal anchors that keep long scenes legible."""
    if len(seg) <= 2 or scene_budget <= 2:
        return []

    import numpy as np

    duration_s = len(seg) / max(fps, 0.001)
    anchor_count = min(max(0, scene_budget - 2), max(0, int(duration_s // 2.5)))
    if anchor_count <= 0:
        return []

    values = np.asarray(seg, dtype=np.float32)
    anchors = []
    step = len(seg) / (anchor_count + 1)
    window = max(1, int(round(step / 2)))
    for n in range(1, anchor_count + 1):
        center = int(round(step * n))
        lo = max(1, center - window)
        hi = min(len(values) - 1, center + window)
        if hi <= lo:
            continue
        if selection_profile == "storyboard":
            local = max(1, min(len(values) - 1, center))
        else:
            local = max(range(lo, hi), key=lambda i: float(values[i]))
        anchors.append((offset + local, scene_idx, float(values[local]), "coverage_anchor"))
    return anchors


def _scene_index_for_frame(scenes: list[dict], frame_idx: int) -> int:
    for scene in scenes:
        if int(scene["start_frame"]) <= frame_idx < int(scene["end_frame"]):
            return int(scene.get("index", -1))
    return -1


def _audio_peak_frame_and_score(peak: dict, fps: float, scores) -> tuple[int | None, float]:
    frame = peak.get("frame_index", peak.get("frame"))
    if frame is None and peak.get("timestamp_s") is not None:
        frame = int(round(float(peak["timestamp_s"]) * max(fps, 0.001)))
    if frame is None:
        return None, 0.0
    try:
        frame_idx = int(round(float(frame)))
    except (TypeError, ValueError):
        return None, 0.0

    import numpy as np

    z_score = max(0.0, float(peak.get("z_score", 0.0) or 0.0))
    energy_norm = max(0.0, float(peak.get("energy_norm", 0.0) or 0.0))
    if len(scores):
        salience_ref = max(
            float(np.percentile(scores, 95)),
            float(np.mean(scores) + np.std(scores)),
            float(np.max(scores)) * 0.35,
            1e-6,
        )
    else:
        salience_ref = 1.0
    audio_boost = salience_ref * (1.0 + min(4.0, z_score) * 0.35 + min(1.0, energy_norm) * 0.65)
    return frame_idx, float(audio_boost)


def _forensic_frame_candidates(scores, scenes: list[dict], stride_frames: int) -> list[tuple[int, int, float, str]]:
    """Return direct frame-stream candidates for maximal observability.

    This is intentionally less clever than the normal frontier selector. If the
    user asks for forensic evidence, the honest route to 100 observability is to
    observe the frame stream itself at the requested stride. With stride one and
    a budget at least as large as the frame count, every frame with signal mass
    can be directly explained by a selected frame.
    """
    import numpy as np

    values = np.asarray(scores, dtype=np.float32)
    if len(values) == 0:
        return []

    stride = max(1, int(stride_frames))
    frame_indices = set(range(0, len(values), stride))
    scene_starts = {
        min(max(0, int(scene.get("start_frame", 0))), len(values) - 1)
        for scene in scenes
    }
    frame_indices.update(scene_starts)
    frame_indices.add(len(values) - 1)

    out = []
    for frame_idx in sorted(frame_indices):
        reason = "scene_start" if frame_idx in scene_starts else "forensic_frame"
        out.append((
            frame_idx,
            _scene_index_for_frame(scenes, frame_idx),
            float(values[frame_idx]),
            reason,
        ))
    return out


def _trim_forensic_candidates(
    candidates: list[tuple[int, int, float, str]],
    scores,
    budget: int,
    fps: float,
    min_gap_s: float,
) -> list[tuple[int, int, float, str]]:
    if len(candidates) <= budget:
        return sorted(candidates, key=lambda item: item[0])

    import numpy as np

    starts = [item for item in candidates if item[3] == "scene_start"]
    kept: list[tuple[int, int, float, str]] = []
    used: set[int] = set()

    for item in sorted(starts, key=lambda row: row[0]):
        if len(kept) >= budget:
            break
        kept.append(item)
        used.add(item[0])

    salience_scale = max(
        float(np.percentile(scores, 95)) if len(scores) else 0.0,
        float(np.mean(scores) + np.std(scores)) if len(scores) else 0.0,
        1e-6,
    )
    remaining = [item for item in candidates if item[0] not in used]
    _greedy_budget_fill(kept, remaining, budget, fps, scores, min_gap_s,
                        "forensic", salience_scale)

    return sorted(kept, key=lambda item: item[0])


def _state_plateau_candidates(scores, scenes: list[dict], fps: float,
                              min_gap_frames: int, limit: int) -> list[tuple[int, int, float, str]]:
    """Return midpoints between paired quiet transitions.

    Storyboard reasoning often needs the state *between* two edges: a label,
    overlay, pose, cursor state, or UI panel that persists briefly. Pure
    top-change sampling catches the edge or a flash; this policy probes the
    plateau between two modest peaks while rejecting full-frame flashes.
    """
    if scores is None or len(scores) < 3 or limit <= 0:
        return []

    import numpy as np

    values = np.asarray(scores, dtype=np.float32)
    p92 = float(np.percentile(values, 92)) if len(values) else 0.0
    p95 = float(np.percentile(values, 95)) if len(values) else 0.0
    low_cut = max(0.0035, min(0.020, p92 * 0.25))
    high_cut = max(low_cut * 1.8, min(0.120, max(p92 * 3.0, p95 * 0.25)))

    peaks: list[tuple[int, float]] = []
    for idx in range(1, len(values) - 1):
        value = float(values[idx])
        if value < low_cut or value > high_cut:
            continue
        if value >= float(values[idx - 1]) and value >= float(values[idx + 1]):
            peaks.append((idx, value))

    if len(peaks) < 2:
        return []

    min_width = max(1, int(round(0.12 * max(fps, 0.001))))
    max_width = max(min_width + 1, int(round(1.10 * max(fps, 0.001))))
    candidates: list[tuple[int, int, float, str]] = []
    used_midpoints: list[int] = []
    for left_pos, (left_idx, left_score) in enumerate(peaks):
        for right_idx, right_score in peaks[left_pos + 1:left_pos + 5]:
            width = right_idx - left_idx
            if width < min_width:
                continue
            if width > max_width:
                break
            valley = values[left_idx + 1:right_idx]
            if len(valley) and float(np.percentile(valley, 75)) > min(left_score, right_score) * 0.45:
                continue
            midpoint = int(round((left_idx + right_idx) / 2.0))
            if any(abs(midpoint - existing) < min_gap_frames for existing in used_midpoints):
                continue
            scene_idx = _scene_index_for_frame(scenes, midpoint)
            strength = (min(left_score, right_score) * 3.0) + (width / max(fps, 0.001)) * 0.01
            strength = min(0.060, strength)
            candidates.append((midpoint, scene_idx, float(strength), "state_probe"))
            used_midpoints.append(midpoint)
            break

    candidates.sort(key=lambda item: (item[2], -item[0]), reverse=True)
    return candidates[:limit]


def _frame_information_candidates(state_scores, scenes: list[dict], fps: float,
                                  min_gap_frames: int, limit: int,
                                  change_scores=None,
                                  color_scores=None) -> list[tuple[int, int, float, str]]:
    """Return visually information-rich still frames for storyboard tasks.

    Transition scores answer "what just changed?" Storyboard QA often also
    needs "what is visibly present right now?" A stable panel, label, pose, or
    cursor state can have almost no frame-to-frame diff after its first frame.
    This policy scans a normalized frame self-information signal and emits
    midpoint probes from high-information runs.
    """
    if state_scores is None or len(state_scores) < 3 or limit <= 0:
        return []

    import numpy as np

    values = np.asarray(state_scores, dtype=np.float32)
    if not len(values):
        return []
    transitions = None
    quiet_ceiling = float("inf")
    flash_floor = float("inf")
    if change_scores is not None and len(change_scores):
        transitions = np.asarray(change_scores, dtype=np.float32)
        quiet_ceiling = max(
            0.050,
            min(
                0.120,
                float(np.percentile(transitions, 92)) * 2.5,
                float(np.percentile(transitions, 95)) * 0.35,
            ),
        )
        flash_floor = max(
            float(np.percentile(transitions, 95)),
            float(transitions.mean() + transitions.std()),
            float(transitions.max()) * 0.45,
            1e-6,
        )
    colors = np.asarray(color_scores, dtype=np.float32) if color_scores is not None and len(color_scores) else None
    flash_radius = max(1, int(round(0.45 * max(fps, 0.001))))
    threshold = max(
        float(np.percentile(values, 88)),
        float(values.mean() + 0.40 * values.std()),
        0.10,
    )
    runs: list[tuple[int, int, float]] = []
    start: int | None = None
    for idx, value in enumerate(values):
        if float(value) >= threshold:
            if start is None:
                start = idx
        elif start is not None:
            end = idx - 1
            peak = float(np.max(values[start:end + 1]))
            runs.append((start, end, peak))
            start = None
    if start is not None:
        end = len(values) - 1
        runs.append((start, end, float(np.max(values[start:end + 1]))))

    candidates: list[tuple[int, int, float, str]] = []
    used: list[int] = []
    for start, end, peak in sorted(runs, key=lambda item: (item[2], item[1] - item[0]), reverse=True):
        window = values[start:end + 1]
        eligible = []
        for local_idx, value in enumerate(window):
            frame_idx = start + local_idx
            if transitions is not None and frame_idx < len(transitions):
                if float(transitions[frame_idx]) > quiet_ceiling:
                    continue
                if colors is not None and frame_idx < len(colors):
                    lo = max(0, frame_idx - flash_radius)
                    hi = min(len(transitions), frame_idx + flash_radius + 1)
                    near_flash = hi > lo and float(np.max(transitions[lo:hi])) >= flash_floor
                    if near_flash and float(colors[frame_idx]) < 0.08:
                        continue
            eligible.append((frame_idx, float(value)))
        if not eligible:
            continue
        quiet_peak = max(score for _frame_idx, score in eligible)
        strong = [
            frame_idx for frame_idx, score in eligible
            if score >= max(threshold, quiet_peak * 0.92)
        ]
        frame_idx = strong[len(strong) // 2] if strong else max(eligible, key=lambda item: item[1])[0]
        if any(abs(frame_idx - existing) < min_gap_frames for existing in used):
            continue
        scene_idx = _scene_index_for_frame(scenes, frame_idx)
        strength = 0.040 + 0.055 * min(1.0, max(0.0, float(quiet_peak)))
        candidates.append((frame_idx, scene_idx, strength, "state_probe"))
        used.append(frame_idx)
        if len(candidates) >= limit:
            break

    candidates.sort(key=lambda item: (item[2], -item[0]), reverse=True)
    return candidates


def _flash_context_candidates(scores, scenes: list[dict], fps: float,
                              min_gap_frames: int, limit: int) -> list[tuple[int, int, float, str]]:
    """Probe quiet frames immediately around full-frame flashes.

    Referred storyboard evidence often sits beside a distractor: a state appears
    shortly before or after a big flash, cut, or overlay. The high-change frame
    itself is not the answer, but its neighbors can be. This policy emits those
    neighbors as context probes and lets the greedy selector decide whether they
    beat generic interval anchors.
    """
    if scores is None or len(scores) < 3 or limit <= 0:
        return []

    import numpy as np

    values = np.asarray(scores, dtype=np.float32)
    high_floor = max(
        float(np.percentile(values, 95)),
        float(values.mean() + values.std()),
        float(values.max()) * 0.45,
        1e-6,
    )
    quiet_ceiling = max(float(np.percentile(values, 75)), high_floor * 0.20)
    offsets = sorted({
        max(1, int(round(0.16 * max(fps, 0.001)))),
        max(1, int(round(0.24 * max(fps, 0.001)))),
        max(1, int(round(0.36 * max(fps, 0.001)))),
    })

    peaks: list[tuple[int, float]] = []
    for idx in range(1, len(values) - 1):
        value = float(values[idx])
        if value < high_floor:
            continue
        if value >= float(values[idx - 1]) and value >= float(values[idx + 1]):
            peaks.append((idx, value))

    candidates: list[tuple[int, int, float, str]] = []
    used: list[int] = []
    for peak_idx, peak_score in sorted(peaks, key=lambda item: item[1], reverse=True):
        for direction in (-1, 1):
            for offset in offsets:
                frame_idx = peak_idx + direction * offset
                if frame_idx <= 0 or frame_idx >= len(values):
                    continue
                if float(values[frame_idx]) > quiet_ceiling:
                    continue
                if any(abs(frame_idx - existing) < min_gap_frames for existing in used):
                    continue
                scene_idx = _scene_index_for_frame(scenes, frame_idx)
                strength = float(peak_score) * 0.20 + (offset / max(fps, 0.001)) * 0.01
                candidates.append((frame_idx, scene_idx, strength, "context_probe"))
                used.append(frame_idx)
                break
            if len(candidates) >= limit:
                break
        if len(candidates) >= limit:
            break

    candidates.sort(key=lambda item: (item[2], -item[0]), reverse=True)
    return candidates[:limit]


def _signal_observability_gain(item: tuple[int, int, float, str],
                               kept: list[tuple[int, int, float, str]],
                               scores,
                               fps: float,
                               min_gap_s: float) -> float:
    """Approximate marginal gain for explaining nearby visual-change mass.

    Treat selected frames as sensors over the timeline. A candidate earns gain
    when it increases the exponential coverage of nearby score mass beyond what
    already-selected frames explain. This is a small submodular coverage term:
    each additional frame has diminishing returns near existing evidence.
    """
    if scores is None or len(scores) == 0:
        return 0.0

    import numpy as np

    frame_idx = int(item[0])
    tau_s = max(0.18, min(1.25, max(min_gap_s, 0.001) * 2.0))
    tau_frames = max(1, int(round(tau_s * max(fps, 0.001))))
    radius = max(tau_frames * 4, int(round(max(fps, 0.001))))
    lo = max(0, frame_idx - radius)
    hi = min(len(scores), frame_idx + radius + 1)
    if hi <= lo:
        return 0.0

    weights = np.maximum(np.asarray(scores[lo:hi], dtype=np.float64), 0.0)
    total = float(weights.sum())
    if total <= 0.0:
        return 0.0

    # max over kept of exp(-|t-s|/tau) is exp(-nearest_distance/tau), so the
    # nearest kept frame found by binary search replaces the per-frame max
    # over the whole kept set — same value, O(W log k) instead of O(W*k).
    idxs = np.arange(lo, hi)
    candidate = np.exp(-np.abs(idxs - frame_idx) / tau_frames)
    if kept:
        selected = np.sort(np.asarray([int(existing[0]) for existing in kept]))
        pos = np.searchsorted(selected, idxs)
        big = np.iinfo(np.int64).max
        right = np.where(pos < len(selected),
                         np.abs(selected[np.minimum(pos, len(selected) - 1)] - idxs), big)
        left = np.where(pos > 0,
                        np.abs(idxs - selected[np.maximum(pos - 1, 0)]), big)
        nearest = np.minimum(left, right)
        current = np.exp(-nearest.astype(np.float64) / tau_frames)
    else:
        current = np.zeros_like(candidate)

    gain = float((weights * np.maximum(candidate - current, 0.0)).sum())
    return min(1.0, gain / total)


def _candidate_utility(item: tuple[int, int, float, str],
                       kept: list[tuple[int, int, float, str]],
                       salience_scale: float,
                       fps: float,
                       scores=None,
                       min_gap_s: float = 0.25,
                       selection_profile: str = "balanced") -> float:
    frame_idx, _scene_idx, score, reason = item
    profile = _selection_profile_params(selection_profile)
    salience = min(4.0, max(0.0, float(score) / max(salience_scale, 1e-6)))
    reason_bonus = profile["reason_bonus"].get(reason, 0.0)
    if not kept:
        temporal_gain = 1.0
    else:
        nearest = min(abs(frame_idx - existing[0]) for existing in kept)
        temporal_gain = min(1.0, nearest / max(1.0, 2.0 * fps))
    observability_gain = _signal_observability_gain(
        item, kept, scores, fps, min_gap_s
    )
    return (
        profile["salience_weight"] * salience +
        reason_bonus +
        profile["temporal_weight"] * temporal_gain +
        profile["observability_weight"] * observability_gain
    )


def _greedy_budget_fill(kept: list[tuple[int, int, float, str]],
                        remaining: list[tuple[int, int, float, str]],
                        budget: int,
                        fps: float,
                        scores,
                        min_gap_s: float,
                        selection_profile: str,
                        salience_scale: float,
                        min_gap_frames: int | None = None) -> None:
    """Lazy-greedy (CELF / Minoux accelerated greedy) budget fill, in place.

    Exactly equivalent to re-scoring every remaining candidate each round and
    taking the argmax — but with far fewer utility evaluations. The exactness
    argument: every component of _candidate_utility is non-increasing as
    `kept` grows (salience and reason bonus are constant; temporal and
    observability gains are diminishing-returns coverage terms that only
    shrink when evidence is added). Marginal utilities therefore only decay,
    so a candidate whose refreshed utility still tops the heap is the true
    argmax. Ties break on original candidate order, matching the previous
    linear max() scan.

    min-gap feasibility only shrinks as frames are added, so candidates that
    violate the gap are parked and recycled once no feasible candidate
    remains — the same relaxation the previous loop applied per round.
    """
    import heapq

    heap = [
        (-_candidate_utility(item, kept, salience_scale, fps, scores,
                             min_gap_s, selection_profile),
         order, len(kept), item)
        for order, item in enumerate(remaining)
    ]
    heapq.heapify(heap)
    parked: list = []

    while len(kept) < budget and (heap or parked):
        if not heap:
            # Every remaining candidate violates min-gap; feasibility cannot
            # recover as kept only grows, so relax permanently.
            heap = parked
            parked = []
            heapq.heapify(heap)
            min_gap_frames = None
        neg_utility, order, kept_size, item = heapq.heappop(heap)
        if min_gap_frames is not None and any(
            abs(item[0] - existing[0]) < min_gap_frames for existing in kept
        ):
            parked.append((neg_utility, order, kept_size, item))
            continue
        if kept_size != len(kept):
            utility = _candidate_utility(item, kept, salience_scale, fps,
                                         scores, min_gap_s, selection_profile)
            heapq.heappush(heap, (-utility, order, len(kept), item))
            continue
        kept.append(item)


def _capture_summary(candidates: list[tuple[int, float]],
                     selected: list[tuple[int, int]],
                     fps: float,
                     radius_s: float) -> dict:
    radius_frames = max(1, int(round(radius_s * max(fps, 0.001))))
    total_mass = sum(max(0.0, float(score)) for _, score in candidates)
    captured = []
    exposed = []
    for frame_idx, score in candidates:
        nearest = None
        nearest_dist = None
        for kf_id, selected_idx in selected:
            dist = abs(frame_idx - selected_idx)
            if nearest_dist is None or dist < nearest_dist:
                nearest = kf_id
                nearest_dist = dist
        ok = nearest_dist is not None and nearest_dist <= radius_frames
        row = {
            "frame_index": int(frame_idx),
            "timestamp_s": round(frame_idx / max(fps, 0.001), 3),
            "score": round(float(score), 6),
            "captured": bool(ok),
            "nearest_keyframe_id": nearest,
            "nearest_distance_frames": int(nearest_dist) if nearest_dist is not None else None,
        }
        captured.append((ok, max(0.0, float(score))))
        exposed.append(row)

    captured_count = sum(1 for ok, _score in captured if ok)
    captured_mass = sum(score for ok, score in captured if ok)
    return {
        "candidate_count": len(candidates),
        "captured_count": captured_count,
        "recall": round(captured_count / len(candidates), 4) if candidates else 1.0,
        "mass_capture": round(captured_mass / total_mass, 4) if total_mass else 1.0,
        "capture_radius_s": radius_s,
        "capture_radius_frames": radius_frames,
        "top_candidates": exposed[:12],
    }


def _observability_summary(scores,
                           selected: list[tuple[int, int]],
                           fps: float,
                           min_gap_s: float) -> dict:
    """Measure how much visual-change mass is observable from selected frames."""
    import math
    import numpy as np

    if len(scores) == 0:
        return {
            "signal_capture": 1.0,
            "temporal_state_coverage": 1.0,
            "unobserved_signal_mass": 0.0,
            "observability_score": 100.0,
            "blindspot_windows": [],
        }
    if not selected:
        return {
            "signal_capture": 0.0,
            "temporal_state_coverage": 0.0,
            "unobserved_signal_mass": 1.0,
            "observability_score": 0.0,
            "blindspot_windows": [],
        }

    selected_frames = np.asarray(sorted(int(frame_idx) for _kf_id, frame_idx in selected))
    frame_indices = np.arange(len(scores))
    positions = np.searchsorted(selected_frames, frame_indices)
    nearest = np.full(len(scores), len(scores), dtype=np.float32)

    right_mask = positions < len(selected_frames)
    nearest[right_mask] = np.minimum(
        nearest[right_mask],
        np.abs(selected_frames[positions[right_mask]] - frame_indices[right_mask]),
    )
    left_mask = positions > 0
    nearest[left_mask] = np.minimum(
        nearest[left_mask],
        np.abs(frame_indices[left_mask] - selected_frames[positions[left_mask] - 1]),
    )

    fps_safe = max(fps, 0.001)
    distance_s = nearest / fps_safe
    signal_tau_s = max(0.18, min(1.25, max(min_gap_s, 0.001) * 2.0))
    temporal_tau_s = max(1.0, min(4.0, max(min_gap_s, 0.001) * 12.0))
    signal_kernel = np.exp(-distance_s / signal_tau_s)
    temporal_kernel = np.exp(-distance_s / temporal_tau_s)

    weights = np.maximum(np.asarray(scores, dtype=np.float32), 0.0)
    total_mass = float(weights.sum())
    if total_mass > 0.0:
        signal_capture = float((weights * signal_kernel).sum() / total_mass)
        risk = weights * (1.0 - signal_kernel)
    else:
        signal_capture = 1.0
        risk = np.zeros_like(weights)
    temporal_state_coverage = float(temporal_kernel.mean()) if len(temporal_kernel) else 1.0
    observability_score = 100.0 * (0.80 * signal_capture + 0.20 * temporal_state_coverage)

    risk_max = float(risk.max()) if len(risk) else 0.0
    risk_floor = max(
        float(np.percentile(risk, 95)) if len(risk) else 0.0,
        float(risk.mean() + risk.std()) if len(risk) else 0.0,
        risk_max * 0.03,
        1e-9,
    )
    windows = []
    start = None
    for idx, value in enumerate(risk):
        active = bool(value >= risk_floor and weights[idx] > 0.0)
        if active and start is None:
            start = idx
        if (not active or idx == len(risk) - 1) and start is not None:
            end = idx if active and idx == len(risk) - 1 else idx - 1
            span = risk[start:end + 1]
            if len(span):
                peak_local = int(np.argmax(span))
                peak_idx = start + peak_local
                windows.append({
                    "start_s": round(start / fps_safe, 3),
                    "end_s": round(end / fps_safe, 3),
                    "duration_s": round((end - start + 1) / fps_safe, 3),
                    "risk_mass": round(float(span.sum()), 6),
                    "peak_frame_index": int(peak_idx),
                    "peak_timestamp_s": round(peak_idx / fps_safe, 3),
                    "peak_score": round(float(weights[peak_idx]), 6),
                    "nearest_distance_s": round(float(distance_s[peak_idx]), 3),
                })
            start = None

    windows.sort(key=lambda row: row["risk_mass"], reverse=True)
    return {
        "kernel": "exp(-nearest_selected_distance_s/tau_s)",
        "signal_tau_s": round(signal_tau_s, 3),
        "temporal_tau_s": round(temporal_tau_s, 3),
        "signal_capture": round(signal_capture, 4),
        "temporal_state_coverage": round(temporal_state_coverage, 4),
        "unobserved_signal_mass": round(max(0.0, 1.0 - signal_capture), 4),
        "max_nearest_distance_s": round(float(distance_s.max()), 3),
        "p95_nearest_distance_s": round(float(np.percentile(distance_s, 95)), 3),
        "observability_score": round(observability_score, 1),
        "blindspot_windows": windows[:8],
    }


def build_selection_audit(scores, scenes, fps, manifest, min_gap_s: float) -> dict:
    """Quantify how much high-salience evidence survived final selection."""
    import numpy as np

    selected = [(int(kf["id"]), int(kf["frame_index"])) for kf in manifest]
    reason_counts = Counter(kf.get("reason", "unknown") for kf in manifest)
    if len(scores) == 0:
        return {
            "selector": "frontier_policy_ensemble_v1",
            "reason_counts": dict(reason_counts),
            "salience": {
                "candidate_count": 0,
                "captured_count": 0,
                "recall": 1.0,
                "mass_capture": 1.0,
            },
        }

    nonmax_gap = max(1, int(round(max(min_gap_s, 0.35) * max(fps, 0.001))))
    ranked = sorted(range(len(scores)), key=lambda idx: float(scores[idx]), reverse=True)
    top_global: list[tuple[int, float]] = []
    for idx in ranked:
        if all(abs(idx - existing_idx) >= nonmax_gap for existing_idx, _score in top_global):
            top_global.append((idx, float(scores[idx])))
        if len(top_global) >= min(32, max(8, len(manifest))):
            break

    local_pool: dict[int, float] = {}
    for sc in scenes:
        s0 = int(sc["start_frame"])
        s1 = min(max(s0 + 1, int(sc["end_frame"])), len(scores))
        if s0 >= len(scores):
            continue
        seg = scores[s0:s1]
        for frame_idx, _scene_idx, score, _reason in _ranked_local_peaks(
            seg, s0, int(sc.get("index", -1)), nonmax_gap, limit=8
        ):
            local_pool[frame_idx] = max(float(score), local_pool.get(frame_idx, 0.0))
    top_local = sorted(local_pool.items(), key=lambda item: item[1], reverse=True)[:32]

    max_score = float(np.max(scores)) if len(scores) else 0.0
    salience_floor = max(
        float(np.percentile(scores, 95)) if len(scores) else 0.0,
        float(np.mean(scores) + np.std(scores)) if len(scores) else 0.0,
        max_score * 0.03,
        1e-6,
    )
    top_global = [(idx, score) for idx, score in top_global if score >= salience_floor]
    top_local = [(idx, score) for idx, score in top_local if score >= salience_floor]

    union = {idx: score for idx, score in top_global}
    for idx, score in top_local:
        union[idx] = max(float(score), union.get(idx, 0.0))
    top_salience = sorted(union.items(), key=lambda item: item[1], reverse=True)[:32]
    radius_s = max(0.12, min(0.35, min_gap_s * 1.5))
    summary = _capture_summary(top_salience, selected, fps, radius_s)
    score = 100.0 * (0.55 * summary["recall"] + 0.45 * summary["mass_capture"])
    observability = _observability_summary(scores, selected, fps, min_gap_s)

    return {
        "selector": "frontier_policy_ensemble_v1",
        "selected_frame_count": len(manifest),
        "reason_counts": dict(reason_counts),
        "salience": summary,
        "salience_capture_score": round(score, 1),
        "observability": observability,
        "salience_floor": round(salience_floor, 6),
        "global_top_candidate_count": len(top_global),
        "local_peak_candidate_count": len(top_local),
    }


def select_frame_indices(scores, scenes, fps, budget, min_gap_s, max_per_scene,
                         selection_profile: str = "balanced", state_scores=None,
                         state_color_scores=None, audio_peaks=None,
                         gap_hints=None):
    """Pick frame indices with a policy frontier and greedy convergence.

    The selector now builds a deliberately broad candidate pool before cutting:
      - scene starts for structure;
      - accumulated-energy crossings for sustained visual change;
      - explicit local peaks for rare, short events;
      - low-priority temporal anchors for long scenes;
      - scene ends when they add state.

    It then spends the fixed frame budget with a salience-aware greedy objective.
    This is the same generate-then-select shape as the altered-states loop, but
    grounded in executable video math rather than subjective preference.
    """
    import numpy as np

    selection_profile = selection_profile or "balanced"
    profile = _selection_profile_params(selection_profile)
    min_gap_frames = max(1, int(min_gap_s * fps))
    if selection_profile == "forensic":
        candidates = _forensic_frame_candidates(scores, scenes, min_gap_frames)
        return _trim_forensic_candidates(candidates, scores, budget, fps, min_gap_s)

    candidates: dict[int, tuple[int, int, float, str]] = {}
    scene_weights = {}

    for sc in scenes:
        s0 = int(sc["start_frame"])
        s1 = max(s0 + 1, int(sc["end_frame"]))
        s1 = min(s1, len(scores))
        if s0 >= len(scores):
            continue
        seg = scores[s0:s1]
        duration_frames = max(1, s1 - s0)
        energy = float(seg.sum())
        scene_weights[sc["index"]] = (energy + 0.002 * duration_frames) ** 0.5

    total_weight = sum(scene_weights.values()) or 1.0
    starts_reserved = len(scene_weights)
    extra_budget = max(0, budget - starts_reserved)
    scene_caps = {}
    for sc in scenes:
        weight = scene_weights.get(sc["index"], 0.0)
        cap = 1 + int(round(extra_budget * weight / total_weight))
        scene_caps[sc["index"]] = max(1, min(max_per_scene, cap))

    for sc in scenes:
        s0 = int(sc["start_frame"])
        s1 = max(s0 + 1, int(sc["end_frame"]))
        s1 = min(s1, len(scores))
        if s0 >= len(scores):
            continue

        seg = scores[s0:s1]
        if len(seg) == 0:
            continue

        # Adaptive threshold: mean + 0.5*std of this scene's change scores,
        # floored so a perfectly static scene still emits only its first frame.
        thr = float(seg.mean() + 0.5 * seg.std())
        thr = max(thr, 1e-4)
        scene_budget = scene_caps.get(sc["index"], max_per_scene)

        # Max-interval safeguard: if a scene carries sustained motion (its mean
        # change is non-trivial) but the change is smooth enough that the
        # accumulator rarely crosses thr, we still want periodic coverage so a
        # long moving shot never collapses to one frame. Cap the interval at
        # ~2s when the scene is genuinely dynamic; disable it for static scenes.
        scene_is_dynamic = float(seg.mean()) > 5e-3
        max_interval = int(2.0 * fps) if scene_is_dynamic else None

        _merge_candidate(candidates, s0, sc["index"], float(seg[0]), "scene_start")
        last_emit = s0
        accum = 0.0
        scene_emits = 1

        for i in range(1, len(seg)):
            accum += float(seg[i])
            fidx = s0 + i
            cross = accum >= thr
            interval_hit = (
                max_interval is not None and (fidx - last_emit) >= max_interval
            )
            if (cross or interval_hit) and (fidx - last_emit) >= min_gap_frames:
                reason = "change_peak" if cross else "interval"
                _merge_candidate(candidates, fidx, sc["index"], float(seg[i]), reason)
                last_emit = fidx
                accum = 0.0
                scene_emits += 1
                if scene_emits >= scene_budget:
                    break

        peak_limit = max(2, min(max_per_scene, scene_budget * 2))
        for item in _ranked_local_peaks(seg, s0, sc["index"], min_gap_frames, peak_limit):
            _merge_candidate(candidates, item[0], item[1], item[2], item[3])

        for item in _coverage_anchor_candidates(
            seg, s0, sc["index"], fps, scene_budget, selection_profile
        ):
            _merge_candidate(candidates, item[0], item[1], item[2], item[3])

        end_idx = s1 - 1
        if (
            scene_emits < scene_budget and
            end_idx > s0 and
            (end_idx - last_emit) >= min_gap_frames and
            (end_idx - s0) >= int(1.5 * fps)
        ):
            _merge_candidate(candidates, end_idx, sc["index"], float(seg[-1]), "scene_end")

    if selection_profile == "storyboard":
        for item in _frame_information_candidates(
            state_scores, scenes, fps, min_gap_frames, max(32, budget * 4),
            change_scores=scores,
            color_scores=state_color_scores,
        ):
            _merge_candidate(candidates, item[0], item[1], item[2], item[3])
        for item in _state_plateau_candidates(
            scores, scenes, fps, min_gap_frames, max(32, budget * 4)
        ):
            _merge_candidate(candidates, item[0], item[1], item[2], item[3])
        for item in _flash_context_candidates(
            scores, scenes, fps, min_gap_frames, max(32, budget * 4)
        ):
            _merge_candidate(candidates, item[0], item[1], item[2], item[3])

    if audio_peaks:
        for peak in audio_peaks:
            fidx, audio_score = _audio_peak_frame_and_score(peak, fps, scores)
            if fidx is None:
                continue
            if 0 <= fidx < len(scores):
                sidx = _scene_index_for_frame(scenes, fidx)
                _merge_candidate(candidates, fidx, sidx, max(audio_score, float(scores[fidx])), "audio_peak")

    # Refinement hints from the coverage audit: uncovered scenes, largest
    # gaps, and observability blindspots. These let a refine pass target the
    # exact evidence holes instead of hoping a bigger budget lands there.
    if gap_hints:
        for hint in gap_hints:
            hint = int(hint)
            if 0 <= hint < len(scores):
                sidx = _scene_index_for_frame(scenes, hint)
                _merge_candidate(candidates, hint, sidx, float(scores[hint]), "gap_anchor")

    selected = sorted(candidates.values(), key=lambda x: x[0])
    if len(selected) > budget:
        starts = [s for s in selected if s[3] == "scene_start"]
        non_starts = [s for s in selected if s[3] != "scene_start"]
        starts_by_score = sorted(
            starts,
            key=lambda x: (scene_weights.get(x[1], 0.0), x[2], -x[0]),
            reverse=True,
        )

        if selection_profile == "storyboard":
            salience_scale = max(
                float(np.percentile(scores, 95)) if len(scores) else 0.0,
                float(np.mean(scores) + np.std(scores)) if len(scores) else 0.0,
                1e-6,
            )
            kept: list[tuple[int, int, float, str]] = []
            used_frames: set[int] = set()

            def add_item(item: tuple[int, int, float, str], enforce_gap: bool = True) -> bool:
                if len(kept) >= budget or item[0] in used_frames:
                    return False
                if enforce_gap and any(abs(item[0] - existing[0]) < min_gap_frames for existing in kept):
                    return False
                kept.append(item)
                used_frames.add(item[0])
                return True

            if starts:
                add_item(min(starts, key=lambda x: x[0]), enforce_gap=False)

            state_items = sorted(
                [item for item in non_starts if item[3] == "state_probe"],
                key=lambda item: (item[2], -item[0]),
                reverse=True,
            )
            tail_reserve = max(2, int(round(budget * 0.15)))
            if len(state_items) <= max(0, budget - len(kept) - 1):
                state_limit = len(state_items)
            else:
                state_limit = max(0, budget - len(kept) - tail_reserve)
            for item in state_items[:state_limit]:
                add_item(item)

            remaining = [
                item for item in (non_starts + starts_by_score)
                if item[0] not in used_frames
            ]
            _greedy_budget_fill(kept, remaining, budget, fps, scores,
                                min_gap_s, selection_profile, salience_scale,
                                min_gap_frames=min_gap_frames)

            kept.sort(key=lambda x: x[0])
            return kept


        if len(starts) <= max(1, int(round(budget * 0.50))):
            structural_quota = len(starts)
        else:
            structural_quota = min(
                len(starts),
                max(1, int(round(budget * profile["structural_fraction"]))),
            )
        if starts:
            first_start = min(starts, key=lambda x: x[0])
            kept_starts = [first_start]
            start_cluster_gap = max(min_gap_frames, int(round(0.35 * fps)))
            for start in starts_by_score:
                if start == first_start:
                    continue
                if any(abs(start[0] - kept[0]) < start_cluster_gap for kept in kept_starts):
                    continue
                kept_starts.append(start)
                if len(kept_starts) >= structural_quota:
                    break
        else:
            kept_starts = []

        salience_scale = max(
            float(np.percentile(scores, 95)) if len(scores) else 0.0,
            float(np.mean(scores) + np.std(scores)) if len(scores) else 0.0,
            1e-6,
        )
        kept = list(kept_starts)
        remaining = list(non_starts)
        _greedy_budget_fill(kept, remaining, budget, fps, scores, min_gap_s,
                            selection_profile, salience_scale,
                            min_gap_frames=min_gap_frames)

        if len(kept) < budget:
            used = {item[0] for item in kept}
            for item in starts_by_score + non_starts:
                if item[0] in used:
                    continue
                kept.append(item)
                used.add(item[0])
                if len(kept) >= budget:
                    break
        kept.sort(key=lambda x: x[0])
        selected = kept

    return selected


# ----------------------------------------------------------------------------
# Embedding-based semantic dedup (optional)
# ----------------------------------------------------------------------------
def load_embedder(kind: str):
    """Return a callable img_bgr_list -> (N, D) float32 normalised embeddings.

    Lazily imports the heavy stack so 'none' costs nothing. Falls back to a
    perceptual-hash pseudo-embedding if the deep stack isn't installed, so the
    dedup pass still functions (just more coarsely).
    """
    if kind == "none":
        return None

    try:
        import torch  # noqa: F401
        import open_clip
        import numpy as np
        import cv2

        model_map = {
            "clip": ("ViT-B-32", "openai"),
            "siglip": ("ViT-B-16-SigLIP", "webli"),
        }
        if kind in model_map:
            arch, pretrained = model_map[kind]
            model, _, preprocess = open_clip.create_model_and_transforms(
                arch, pretrained=pretrained
            )
            model.eval()
            from PIL import Image

            def embed(frames_bgr):
                ims = []
                for f in frames_bgr:
                    rgb = cv2.cvtColor(f, cv2.COLOR_BGR2RGB)
                    ims.append(preprocess(Image.fromarray(rgb)))
                batch = torch.stack(ims)
                with torch.no_grad():
                    feats = model.encode_image(batch)
                    feats = feats / feats.norm(dim=-1, keepdim=True)
                return feats.cpu().numpy().astype(np.float32)

            return embed
    except Exception as e:  # noqa: BLE001
        sys.stderr.write(
            f"[extract_keyframes] deep embedder '{kind}' unavailable ({e}); "
            f"using perceptual-hash dedup instead.\n"
        )

    if kind == "dino":
        try:
            import torch
            import timm
            import numpy as np
            import cv2
            from PIL import Image

            model = timm.create_model("vit_small_patch14_dinov2.lvd142m",
                                      pretrained=True, num_classes=0)
            model.eval()
            cfg = timm.data.resolve_model_data_config(model)
            tf = timm.data.create_transform(**cfg, is_training=False)

            def embed(frames_bgr):
                ims = []
                for f in frames_bgr:
                    rgb = cv2.cvtColor(f, cv2.COLOR_BGR2RGB)
                    ims.append(tf(Image.fromarray(rgb)))
                batch = torch.stack(ims)
                with torch.no_grad():
                    feats = model(batch)
                    feats = feats / feats.norm(dim=-1, keepdim=True)
                return feats.cpu().numpy().astype(np.float32)

            return embed
        except Exception as e:  # noqa: BLE001
            sys.stderr.write(f"[extract_keyframes] DINOv2 unavailable ({e}).\n")

    # Perceptual-hash fallback embedding.
    import numpy as np
    import cv2

    def phash_embed(frames_bgr):
        vecs = []
        for f in frames_bgr:
            g = cv2.cvtColor(f, cv2.COLOR_BGR2GRAY)
            g = cv2.resize(g, (32, 32), interpolation=cv2.INTER_AREA).astype(np.float32)
            dct = cv2.dct(g)
            block = dct[:8, :8].flatten()
            v = (block - block.mean())
            n = np.linalg.norm(v) or 1.0
            vecs.append((v / n).astype(np.float32))
        return np.asarray(vecs, dtype=np.float32)

    return phash_embed


def dedup_by_embedding(frames_bgr, embed_fn, threshold):
    """Greedy near-duplicate removal in embedding space.

    Keep a frame only if its maximum cosine similarity to EVERY kept frame is
    below threshold. Comparing only against the last kept frame let A-B-A
    shot patterns (cutaways, interviews) ship duplicate A frames — each one
    costing hundreds of visual-patch tokens. Higher threshold = stricter
    (keeps more). Returns the indices (into frames_bgr) that survive, plus
    the embedding matrix.
    """
    import numpy as np

    if embed_fn is None or len(frames_bgr) == 0:
        return list(range(len(frames_bgr))), None

    embs = embed_fn(frames_bgr)
    keep = [0]
    for i in range(1, len(embs)):
        sims = np.asarray(embs[keep]) @ embs[i]
        if float(np.max(sims)) < threshold:
            keep.append(i)
    return keep, embs


def main() -> int:
    ap = argparse.ArgumentParser(description="Adaptive keyframe extraction.")
    ap.add_argument("input")
    ap.add_argument("--scenes", required=True, help="scenes.json from detect_scenes")
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--budget", type=int, default=120,
                    help="Max keyframes to emit across the whole video.")
    ap.add_argument("--min-gap", type=float, default=0.25,
                    help="Minimum seconds between two kept frames.")
    ap.add_argument("--max-per-scene", type=int, default=24)
    ap.add_argument("--embed", default="none",
                    choices=["none", "clip", "siglip", "dino"])
    ap.add_argument("--dedup-threshold", type=float, default=0.92)
    ap.add_argument("--jpeg-quality", type=int, default=90)
    ap.add_argument("--save-embeddings", action="store_true")
    ap.add_argument("--selection-profile", default="balanced",
                    choices=["balanced", "event", "storyboard", "forensic"],
                    help="Budget convergence objective tuned to the expected result.")
    ap.add_argument("--audio", default="", help="Path to audio.json from audio_profile.py")
    ap.add_argument("--gap-hints", default="",
                    help="Comma-separated frame indices from the coverage audit "
                         "that a refinement pass should target.")
    args = ap.parse_args()

    import cv2
    import numpy as np

    meta = probe_video(args.input)
    scenes_doc = read_json(args.scenes)
    scenes = scenes_doc["scenes"]
    fps = meta.fps or 30.0
    
    audio_peaks = []
    if args.audio:
        try:
            audio_data = read_json(args.audio)
            audio_peaks = audio_data.get("peaks", [])
        except Exception:
            pass

    out_dir = ensure_dir(args.out_dir)
    kf_dir = ensure_dir(out_dir / "keyframes")
    for old in kf_dir.glob("*.jpg"):
        old.unlink()

    print(f"[extract_keyframes] scoring {meta.n_frames} frames ...")
    signals = compute_frame_signals(args.input)
    scores = signals["composite"]

    gap_hints = [int(tok) for tok in args.gap_hints.split(",") if tok.strip().lstrip("-").isdigit()]

    selected = select_frame_indices(
        scores, scenes, fps, args.budget, args.min_gap, args.max_per_scene,
        args.selection_profile,
        state_scores=signals.get("statefulness") if args.selection_profile == "storyboard" else None,
        state_color_scores=signals.get("color_presence") if args.selection_profile == "storyboard" else None,
        audio_peaks=audio_peaks,
        gap_hints=gap_hints,
    )
    sel_indices = [s[0] for s in selected]
    print(f"[extract_keyframes] adaptive selection -> {len(sel_indices)} candidate frames")

    # Pull the selected frames one at a time, writing each JPEG immediately.
    # Holding every full-res frame in memory scales O(budget x frame bytes):
    # 611 forensic frames at 1080p is ~3.8 GB, an out-of-memory on low-RAM
    # machines. Small thumbnails are kept only when a dedup embedder is
    # active (every embedder resizes to <=256px internally anyway). Dense
    # selections (forensic) decode sequentially with grab() instead of paying
    # a random seek per frame.
    embed_fn = load_embedder(args.embed)
    cap = cv2.VideoCapture(args.input)
    valid: list[int] = []
    sizes: dict[int, tuple[int, int]] = {}
    tmp_paths: dict[int, Path] = {}
    thumbs: list = []

    def _stash(fidx: int, frame) -> None:
        tmp = kf_dir / f"tmp_f{fidx:07d}.jpg"
        cv2.imwrite(str(tmp), frame,
                    [int(cv2.IMWRITE_JPEG_QUALITY), args.jpeg_quality])
        tmp_paths[fidx] = tmp
        sizes[fidx] = (frame.shape[1], frame.shape[0])
        if embed_fn is not None:
            h, w = frame.shape[:2]
            scale = 256.0 / max(w, h)
            if scale < 1.0:
                thumbs.append(cv2.resize(
                    frame, (max(1, int(w * scale)), max(1, int(h * scale))),
                    interpolation=cv2.INTER_AREA))
            else:
                thumbs.append(frame.copy())
        valid.append(fidx)

    wanted = set(sel_indices)
    dense = meta.n_frames > 0 and len(sel_indices) / meta.n_frames > 0.2
    if dense and sel_indices:
        fidx = 0
        last = sel_indices[-1]
        while fidx <= last:
            if fidx in wanted:
                ok, frame = cap.read()
                if not ok:
                    break
                _stash(fidx, frame)
            elif not cap.grab():
                break
            fidx += 1
    else:
        for fidx in sel_indices:
            cap.set(cv2.CAP_PROP_POS_FRAMES, fidx)
            ok, frame = cap.read()
            if ok:
                _stash(fidx, frame)
    cap.release()

    # Semantic dedup (no-op when --embed none; thumbs list is empty then).
    keep_local, embs = dedup_by_embedding(thumbs if embed_fn is not None else valid,
                                          embed_fn, args.dedup_threshold)
    print(f"[extract_keyframes] after dedup ({args.embed}) -> {len(keep_local)} frames")

    # Emit kept frames + manifest.
    manifest = []
    kept_embs = []
    sel_lookup = {s[0]: s for s in selected}

    for rank, li in enumerate(keep_local):
        fidx = valid[li]
        ts = fidx / fps
        fname = f"kf_{rank:04d}_f{fidx:07d}.jpg"
        fpath = kf_dir / fname
        tmp_paths.pop(fidx).replace(fpath)
        width, height = sizes[fidx]

        meta_s = sel_lookup.get(fidx, (fidx, -1, 0.0, "unknown"))
        manifest.append({
            "id": rank,
            "file": f"keyframes/{fname}",
            "frame_index": fidx,
            "timestamp_s": round(ts, 3),
            "timecode": hhmmss(ts),
            "scene_index": meta_s[1],
            "change_score": round(meta_s[2], 5),
            "signals": {
                "pixel": round(float(signals["pixel"][fidx]), 5),
                "laplacian": round(float(signals["laplacian"][fidx]), 5),
                "histogram": round(float(signals["histogram"][fidx]), 5),
                "entropy": round(float(signals["entropy"][fidx]), 5),
                "statefulness": round(float(signals.get("statefulness", [0.0])[fidx]), 5),
            },
            "reason": meta_s[3],
            "width": width,
            "height": height,
            "embedding_id": rank if (embs is not None) else None,
        })
        if embs is not None:
            kept_embs.append(embs[li])

    # Frames dropped by dedup never got a final name; remove their temp files.
    for tmp in tmp_paths.values():
        tmp.unlink(missing_ok=True)

    doc = {
        "input": args.input,
        "meta": meta.to_dict(),
        "params": {
            "budget": args.budget,
            "min_gap_s": args.min_gap,
            "max_per_scene": args.max_per_scene,
            "selector": "frontier_policy_ensemble_v1",
            "selection_profile": args.selection_profile,
            "selection_policies": [
                "scene_start",
                "accumulated_change_peak",
                "local_peak",
                "frame_information_probe",
                "paired_state_probe",
                "flash_context_probe",
                "coverage_anchor",
                "scene_end",
                "salience_coverage_greedy_budget",
            ] + (["forensic_frame_stream"] if args.selection_profile == "forensic" else [])
              + (["gap_anchor_refinement"] if gap_hints else []),
            "embed": args.embed,
            "dedup_threshold": args.dedup_threshold,
            "signal_weights": signals["weights"],
        },
        "signal_stats": {
            "mean": round(float(scores.mean()), 6) if len(scores) else 0.0,
            "std": round(float(scores.std()), 6) if len(scores) else 0.0,
            "p95": round(float(np.percentile(scores, 95)), 6) if len(scores) else 0.0,
            "total_energy": round(float(scores.sum()), 6) if len(scores) else 0.0,
        },
        "selection_audit": build_selection_audit(scores, scenes, fps, manifest, args.min_gap),
        "keyframe_count": len(manifest),
        "keyframes": manifest,
    }
    write_json(doc, out_dir / "keyframes.json")

    if args.save_embeddings and kept_embs:
        np.save(str(out_dir / "embeddings.npy"), np.asarray(kept_embs, dtype=np.float32))
        write_json(
            {"embedding_dim": int(kept_embs[0].shape[0]),
             "count": len(kept_embs),
             "model": args.embed,
             "order": "matches keyframes.json id field"},
            out_dir / "embeddings_index.json",
        )
        print(f"[extract_keyframes] saved embeddings.npy ({len(kept_embs)} vectors)")

    print(f"[extract_keyframes] wrote {len(manifest)} keyframes -> {out_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
