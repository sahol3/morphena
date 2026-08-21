#!/usr/bin/env python3
"""
detail_dossier.py - Build local visual evidence atoms for Morphena runs.

This stage is deliberately specialist and dependency-honest. It uses OpenCV and
NumPy already required by Morphena to measure what a local machine can verify:
shot grammar, text-like regions, exposure, palette, edge density, skin-tone
regions, motif recurrence, and transition deltas. Optional Tesseract CLI OCR can
decode text when installed, but the dossier remains useful without it.
"""

from __future__ import annotations

import argparse
import math
import shutil
import subprocess
import sys
import tempfile
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from lib.common import maybe_reexec_venv, read_json, write_json  # noqa: E402

maybe_reexec_venv(__file__)


def r3(value: float) -> float:
    return round(float(value), 3)


def clamp(value: float, lo: float, hi: float) -> float:
    return max(lo, min(hi, value))


def safe_ratio(num: float, den: float) -> float:
    return float(num) / float(den) if den else 0.0


def image_entropy(gray: np.ndarray) -> float:
    hist = cv2.calcHist([gray], [0], None, [256], [0, 256]).ravel()
    total = float(hist.sum())
    if total <= 0:
        return 0.0
    probs = hist[hist > 0] / total
    return float(-(probs * np.log2(probs)).sum())


def coarse_palette(bgr: np.ndarray, top_k: int = 5) -> list[dict[str, Any]]:
    small = cv2.resize(bgr, (48, 27), interpolation=cv2.INTER_AREA)
    rgb = cv2.cvtColor(small, cv2.COLOR_BGR2RGB).reshape(-1, 3)
    quant = (rgb // 32) * 32 + 16
    colors, counts = np.unique(quant, axis=0, return_counts=True)
    order = np.argsort(counts)[::-1][:top_k]
    total = float(counts.sum()) or 1.0
    out = []
    for idx in order:
        color = colors[idx]
        out.append({
            "hex": f"#{int(color[0]):02x}{int(color[1]):02x}{int(color[2]):02x}",
            "share": r3(float(counts[idx]) / total),
        })
    return out


def color_temperature_label(hsv: np.ndarray) -> tuple[str, float, float]:
    hue = hsv[:, :, 0]
    sat = hsv[:, :, 1]
    val = hsv[:, :, 2]
    active = (sat > 45) & (val > 45)
    active_total = int(active.sum())
    if active_total <= 0:
        return "neutral", 0.0, 0.0
    warm = active & ((hue <= 35) | (hue >= 165))
    cool = active & (hue >= 85) & (hue <= 135)
    warm_ratio = safe_ratio(int(warm.sum()), active_total)
    cool_ratio = safe_ratio(int(cool.sum()), active_total)
    if warm_ratio > cool_ratio + 0.12:
        return "warm", warm_ratio, cool_ratio
    if cool_ratio > warm_ratio + 0.12:
        return "cool", warm_ratio, cool_ratio
    return "balanced", warm_ratio, cool_ratio


def skin_ratio(bgr: np.ndarray) -> float:
    ycrcb = cv2.cvtColor(bgr, cv2.COLOR_BGR2YCrCb)
    y, cr, cb = cv2.split(ycrcb)
    mask = (
        (y > 45)
        & (cr >= 133) & (cr <= 173)
        & (cb >= 77) & (cb <= 127)
    )
    return safe_ratio(int(mask.sum()), mask.size)


def edge_density(gray: np.ndarray) -> float:
    median = float(np.median(gray))
    lo = int(max(0, 0.66 * median))
    hi = int(min(255, 1.33 * median + 20))
    edges = cv2.Canny(gray, lo, hi)
    return safe_ratio(int((edges > 0).sum()), edges.size)


def dominant_zone(boxes: list[dict[str, Any]]) -> str:
    if not boxes:
        return "none"
    centers = [box["norm"][1] + box["norm"][3] / 2.0 for box in boxes]
    mean_y = sum(centers) / len(centers)
    if len(boxes) >= 4 and max(centers) - min(centers) > 0.55:
        return "full_frame"
    if mean_y < 0.33:
        return "upper"
    if mean_y > 0.66:
        return "lower"
    return "middle"


def merge_text_boxes(boxes: list[tuple[int, int, int, int]], img_w: int, img_h: int) -> list[dict[str, Any]]:
    if not boxes:
        return []
    boxes = sorted(boxes, key=lambda b: (b[1], b[0]))
    merged: list[tuple[int, int, int, int]] = []
    for x, y, w, h in boxes:
        candidate = (x, y, w, h)
        did_merge = False
        for idx, (mx, my, mw, mh) in enumerate(merged):
            y_overlap = min(y + h, my + mh) - max(y, my)
            same_band = y_overlap >= 0.45 * min(h, mh) or abs((y + h / 2) - (my + mh / 2)) < max(8, img_h * 0.025)
            horizontal_gap = max(mx - (x + w), x - (mx + mw), 0)
            if same_band and horizontal_gap < max(18, img_w * 0.035):
                nx = min(x, mx)
                ny = min(y, my)
                nr = max(x + w, mx + mw)
                nb = max(y + h, my + mh)
                merged[idx] = (nx, ny, nr - nx, nb - ny)
                did_merge = True
                break
        if not did_merge:
            merged.append(candidate)

    out = []
    for x, y, w, h in merged:
        area_ratio = safe_ratio(w * h, img_w * img_h)
        out.append({
            "pixel": [int(x), int(y), int(w), int(h)],
            "norm": [r3(x / img_w), r3(y / img_h), r3(w / img_w), r3(h / img_h)],
            "area_ratio": r3(area_ratio),
            "aspect": r3(w / max(h, 1)),
        })
    return out


def spectral_saliency_box(bgr: np.ndarray) -> dict[str, Any]:
    """Salient-region box via spectral residual (Hou & Zhang, CVPR 2007).

    L = log|FFT(gray)|; the residual R = L - boxfilter(L) keeps the spectrum's
    innovations; S = |IFFT(exp(R + i*phase))|^2 blurred is the saliency map.
    Pure FFT + box filter: feature-free, prior-free, and real-time on a plain
    CPU — the right micro-detail locator for the low-RAM lane. Computed at
    64px wide (the original paper's scale insight: saliency lives at coarse
    scale), boxes mapped back to source pixels.
    """
    img_h, img_w = bgr.shape[:2]
    small_w = 64
    small_h = max(8, int(round(img_h * small_w / max(img_w, 1))))
    gray = cv2.cvtColor(cv2.resize(bgr, (small_w, small_h),
                                   interpolation=cv2.INTER_AREA),
                        cv2.COLOR_BGR2GRAY).astype(np.float32)

    spectrum = np.fft.fft2(gray)
    log_amp = np.log1p(np.abs(spectrum))
    phase = np.angle(spectrum)
    residual = log_amp - cv2.blur(log_amp, (3, 3))
    saliency = np.abs(np.fft.ifft2(np.exp(residual + 1j * phase))) ** 2
    saliency = cv2.GaussianBlur(saliency.astype(np.float32), (9, 9), 2.5)
    peak = float(saliency.max())
    if peak <= 1e-12:
        return {"score": 0.0, "box_px": None, "box_norm": None}
    saliency /= peak

    mask = (saliency >= 0.5).astype(np.uint8)
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return {"score": 0.0, "box_px": None, "box_norm": None}
    best = max(contours, key=lambda c: float(saliency[
        cv2.boundingRect(c)[1]:cv2.boundingRect(c)[1] + cv2.boundingRect(c)[3],
        cv2.boundingRect(c)[0]:cv2.boundingRect(c)[0] + cv2.boundingRect(c)[2]].sum()))
    x, y, w, h = cv2.boundingRect(best)
    scale_x = img_w / small_w
    scale_y = img_h / small_h
    box = [int(x * scale_x), int(y * scale_y),
           max(1, int(w * scale_x)), max(1, int(h * scale_y))]
    strength = float(saliency[y:y + h, x:x + w].mean())
    return {
        "score": r3(strength),
        "box_px": box,
        "box_norm": [r3(box[0] / img_w), r3(box[1] / img_h),
                     r3(box[2] / img_w), r3(box[3] / img_h)],
    }


def detect_text_regions(bgr: np.ndarray) -> dict[str, Any]:
    img_h, img_w = bgr.shape[:2]
    scale = min(1.0, 960.0 / max(img_w, 1))
    if scale < 1.0:
        small = cv2.resize(bgr, (int(img_w * scale), int(img_h * scale)), interpolation=cv2.INTER_AREA)
    else:
        small = bgr
    h, w = small.shape[:2]
    gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
    blur = cv2.GaussianBlur(gray, (3, 3), 0)
    grad = cv2.morphologyEx(blur, cv2.MORPH_GRADIENT, np.ones((3, 3), np.uint8))
    _, grad_bw = cv2.threshold(grad, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)

    bright = cv2.inRange(gray, 218, 255)
    dark = cv2.inRange(gray, 0, 45)
    contrast_bw = cv2.bitwise_or(grad_bw, cv2.bitwise_and(bright, cv2.bitwise_not(dark)))

    close = cv2.morphologyEx(
        contrast_bw,
        cv2.MORPH_CLOSE,
        cv2.getStructuringElement(cv2.MORPH_RECT, (13, 3)),
        iterations=1,
    )
    close = cv2.dilate(close, cv2.getStructuringElement(cv2.MORPH_RECT, (3, 2)), iterations=1)
    contours, _ = cv2.findContours(close, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    raw_boxes: list[tuple[int, int, int, int]] = []
    img_area = float(w * h) or 1.0
    for contour in contours:
        x, y, bw, bh = cv2.boundingRect(contour)
        area = bw * bh
        if area < max(18, img_area * 0.00008):
            continue
        if area > img_area * 0.35:
            continue
        if bw < 5 or bh < 4 or bh > h * 0.38:
            continue
        aspect = bw / max(bh, 1)
        if aspect < 0.35 or aspect > 48:
            continue
        fill = safe_ratio(cv2.countNonZero(close[y:y + bh, x:x + bw]), area)
        if fill < 0.04:
            continue
        ox = int(round(x / scale))
        oy = int(round(y / scale))
        ow = int(round(bw / scale))
        oh = int(round(bh / scale))
        raw_boxes.append((ox, oy, ow, oh))

    boxes = merge_text_boxes(raw_boxes[:80], img_w, img_h)
    area_ratio = r3(sum(box["area_ratio"] for box in boxes))
    centers = sorted(box["norm"][1] + box["norm"][3] / 2.0 for box in boxes)
    bands: list[float] = []
    for cy in centers:
        if not bands or abs(cy - bands[-1]) > 0.055:
            bands.append(cy)
        else:
            bands[-1] = (bands[-1] + cy) / 2.0

    score = clamp(area_ratio * 12.0 + min(len(boxes), 12) * 0.035 + len(bands) * 0.045, 0.0, 1.0)
    return {
        "regions": boxes[:24],
        "region_count": len(boxes),
        "band_count": len(bands),
        "area_ratio": area_ratio,
        "zone": dominant_zone(boxes),
        "score": r3(score),
    }


def image_signature(bgr: np.ndarray, features: dict[str, Any]) -> list[float]:
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    small = cv2.resize(gray, (8, 8), interpolation=cv2.INTER_AREA).astype(np.float32).ravel() / 255.0
    stats = np.array([
        features["luma_mean"] / 255.0,
        features["luma_std"] / 128.0,
        features["saturation_mean"] / 255.0,
        features["edge_density"],
        features["text"]["area_ratio"],
        features["black_ratio"],
        features["white_ratio"],
        features["skin_ratio"],
    ], dtype=np.float32)
    vec = np.concatenate([small, stats])
    norm = float(np.linalg.norm(vec))
    if norm > 0:
        vec = vec / norm
    return [r3(v) for v in vec.tolist()]


def classify_shot(features: dict[str, Any]) -> str:
    text = features["text"]
    black = features["black_ratio"]
    white = features["white_ratio"]
    edge = features["edge_density"]
    skin = features["skin_ratio"]
    sat = features["saturation_mean"]
    val = features["value_mean"]
    text_area = text["area_ratio"]

    if black > 0.55 and (text_area > 0.0035 or text["region_count"] >= 2):
        return "text_card_dark"
    if (white > 0.40 or val > 205) and (text_area > 0.0045 or text["region_count"] >= 2):
        return "text_card_light"
    if text_area > 0.018 and edge > 0.045:
        return "text_overlay_or_screen"
    if skin > 0.18 and edge < 0.18:
        return "human_or_skin_closeup"
    if black > 0.62:
        return "dark_hold"
    if edge > 0.14 and sat < 70:
        return "high_texture_monochrome"
    if edge > 0.12:
        return "detail_texture"
    if sat < 35 and val > 180:
        return "plain_light_hold"
    return "mixed_scene"


def exposure_label(luma_mean: float, black_ratio: float, white_ratio: float) -> str:
    if black_ratio > 0.62 or luma_mean < 45:
        return "very_dark"
    if luma_mean < 82:
        return "dark"
    if white_ratio > 0.42 or luma_mean > 205:
        return "very_bright"
    if luma_mean > 170:
        return "bright"
    return "balanced"


def detect_objects_onnx(bgr: np.ndarray, net, classes: list[str]) -> tuple[list[str], str]:
    if net is None:
        return [], "disabled"
    if not classes:
        return [], "no_classes"
    
    try:
        blob = cv2.dnn.blobFromImage(bgr, 1/255.0, (320, 320), swapRB=True, crop=False)
        net.setInput(blob)
        outs = net.forward(net.getUnconnectedOutLayersNames())
    except Exception as exc:  # noqa: BLE001
        return [], f"forward_failed:{str(exc)[:80]}"
    
    tags = set()
    saw_supported = False
    for out in outs:
        arr = np.asarray(out)
        if arr.ndim == 3 and arr.shape[0] == 1:
            arr = arr[0]
        if arr.ndim == 2 and arr.shape[0] <= 256 and arr.shape[1] > 256:
            arr = arr.T
        if arr.ndim > 2:
            arr = arr.reshape((-1, arr.shape[-1]))
        if arr.ndim != 2:
            continue
        n_classes = len(classes)
        for detection in arr:
            det = np.asarray(detection).astype(np.float32).ravel()
            if len(det) == 7:
                saw_supported = True
                confidence = float(det[2])
                class_id = int(det[1])
                if confidence > 0.35 and 0 <= class_id < len(classes):
                    tags.add(classes[class_id])
                continue
            if n_classes and len(det) == 4 + n_classes:
                # YOLOv8/v9/v11 layout: 4 box coords + class scores, NO
                # objectness column. The old length-based dispatch sent these
                # rows into the v5 branch, treating class-0's score as
                # objectness — every class id shifted by one and class 0
                # (usually 'person') became undetectable.
                saw_supported = True
                scores = det[4:]
                class_id = int(np.argmax(scores))
                confidence = float(scores[class_id])
                if confidence > 0.35:
                    tags.add(classes[class_id])
                continue
            if n_classes and len(det) == 5 + n_classes:
                # YOLOv5 layout: objectness at det[4], class scores after.
                saw_supported = True
                obj_conf = float(det[4])
                scores = det[5:]
                class_id = int(np.argmax(scores))
                confidence = obj_conf * float(scores[class_id])
                if confidence > 0.35:
                    tags.add(classes[class_id])
                continue
            if len(det) >= 6:
                saw_supported = True
                obj_conf = float(det[4])
                scores = det[5:]
                if len(scores):
                    class_id = int(np.argmax(scores))
                    confidence = max(float(scores[class_id]), obj_conf * float(scores[class_id]))
                    if confidence > 0.35 and class_id < len(classes):
                        tags.add(classes[class_id])
                continue
            if len(det) >= 5:
                saw_supported = True
                scores = det[4:]
                class_id = int(np.argmax(scores))
                confidence = float(scores[class_id])
                if confidence > 0.35 and class_id < len(classes):
                    tags.add(classes[class_id])

    if not saw_supported:
        return [], "unsupported_output_shape"
    return sorted(tags), "ok" if tags else "no_detections"


def emit_detail_crops(observations: list[dict[str, Any]], kf_root: Path,
                      out_dir: Path, limit: int = 8) -> dict[str, Any]:
    """Full-res micro-detail crops as ON-DEMAND assets (zero package tokens).

    Per top frame (by saliency + text score): crop the union of the salient
    box and the strongest text box at source resolution. A ~300x200 crop the
    model chooses to Read costs ~90 visual tokens under the 28x28 patch model
    vs ~1200 for the whole frame — micro detail at a tenth of the price,
    with exact source coordinates preserved for the ledger.
    """
    ranked = sorted(
        observations,
        key=lambda obs: ((obs["features"].get("saliency") or {}).get("score", 0.0)
                         + obs["features"]["text"]["score"]),
        reverse=True,
    )[:max(0, limit)]

    items = []
    for obs in ranked:
        img = cv2.imread(str(kf_root / str(obs["file"])), cv2.IMREAD_COLOR)
        if img is None:
            continue
        img_h, img_w = img.shape[:2]
        boxes = []
        salient = (obs["features"].get("saliency") or {}).get("box_px")
        if salient:
            boxes.append(salient)
        regions = obs["features"]["text"].get("regions") or []
        if regions:
            boxes.append(regions[0]["pixel"])
        if not boxes:
            continue
        x0 = max(0, min(b[0] for b in boxes) - 12)
        y0 = max(0, min(b[1] for b in boxes) - 12)
        x1 = min(img_w, max(b[0] + b[2] for b in boxes) + 12)
        y1 = min(img_h, max(b[1] + b[3] for b in boxes) + 12)
        if x1 - x0 < 16 or y1 - y0 < 16:
            continue
        out_dir.mkdir(parents=True, exist_ok=True)
        name = f"crop_kf{int(obs['keyframe_id']):04d}.jpg"
        cv2.imwrite(str(out_dir / name), img[y0:y1, x0:x1],
                    [int(cv2.IMWRITE_JPEG_QUALITY), 92])
        items.append({
            "keyframe_id": obs["keyframe_id"],
            "file": f"detail_crops/{name}",
            "source_bbox_px": [x0, y0, x1 - x0, y1 - y0],
        })
        obs["evidence_atoms"].append(
            f"detail_crop:{name}@{x0},{y0},{x1 - x0},{y1 - y0}"
        )
        obs["atom_count"] += 1
    return {"count": len(items), "dir": "detail_crops/", "items": items}


def build_frame_atoms(kf: dict[str, Any], features: dict[str, Any], shot_class: str) -> list[str]:
    atoms = [f"shot:{shot_class}"]
    text = features["text"]
    if text["region_count"]:
        atoms.append(
            f"text_regions:{text['region_count']} bands:{text['band_count']} zone:{text['zone']}"
        )
    exposure = features["exposure"]
    if exposure != "balanced":
        atoms.append(f"exposure:{exposure}")
    temp = features["color_temperature"]
    if temp != "balanced":
        atoms.append(f"palette_temperature:{temp}")
    if features["edge_density"] > 0.12:
        atoms.append("texture:edge_dense")
    saliency = features.get("saliency") or {}
    if saliency.get("box_px") and saliency.get("score", 0) >= 0.35:
        x, y, w, h = saliency["box_px"]
        atoms.append(f"salient_region@{x},{y},{w},{h}:{saliency['score']}")
    if features["skin_ratio"] > 0.12:
        atoms.append(f"skin_tone_regions:{r3(features['skin_ratio'])}")
    if features["black_ratio"] > 0.45:
        atoms.append(f"dark_field:{r3(features['black_ratio'])}")
    if kf.get("reason"):
        atoms.append(f"selector_reason:{kf.get('reason')}")
    if kf.get("change_score", 0) and float(kf.get("change_score", 0)) > 0.25:
        atoms.append(f"selector_change:{r3(float(kf.get('change_score', 0)))}")
    for tag in features.get("semantic_tags", []):
        atoms.append(f"semantic_tag:{tag}")
    return atoms


def analyze_frame(
    kf: dict[str, Any],
    kf_root: Path,
    net=None,
    class_names=None,
    run_object_probe: bool = False,
) -> dict[str, Any] | None:
    img_path = kf_root / kf["file"]
    bgr = cv2.imread(str(img_path), cv2.IMREAD_COLOR)
    if bgr is None:
        return None

    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
    luma_mean = float(gray.mean())
    luma_std = float(gray.std())
    sat_mean = float(hsv[:, :, 1].mean())
    val_mean = float(hsv[:, :, 2].mean())
    black = safe_ratio(int((gray < 35).sum()), gray.size)
    white = safe_ratio(int((gray > 220).sum()), gray.size)
    text = detect_text_regions(bgr)
    saliency = spectral_saliency_box(bgr)
    temp_label, warm, cool = color_temperature_label(hsv)

    semantic_tags: list[str] = []
    object_status = "disabled"
    if net is not None and run_object_probe:
        semantic_tags, object_status = detect_objects_onnx(bgr, net, class_names or [])

    features = {
        "luma_mean": r3(luma_mean),
        "luma_std": r3(luma_std),
        "saturation_mean": r3(sat_mean),
        "value_mean": r3(val_mean),
        "entropy": r3(image_entropy(gray)),
        "edge_density": r3(edge_density(gray)),
        "black_ratio": r3(black),
        "white_ratio": r3(white),
        "skin_ratio": r3(skin_ratio(bgr)),
        "saliency": saliency,
        "color_temperature": temp_label,
        "warm_ratio": r3(warm),
        "cool_ratio": r3(cool),
        "exposure": exposure_label(luma_mean, black, white),
        "palette": coarse_palette(bgr),
        "text": text,
        "semantic_tags": semantic_tags,
        "object_probe": {
            "attempted": bool(net is not None and run_object_probe),
            "status": object_status,
            "tag_count": len(semantic_tags),
        },
    }
    shot_class = classify_shot(features)
    atoms = build_frame_atoms(kf, features, shot_class)
    features["signature"] = image_signature(bgr, features)
    atom_count = len(atoms) + min(text["region_count"], 8) + min(text["band_count"], 4)

    return {
        "keyframe_id": kf["id"],
        "file": kf.get("file"),
        "timecode": kf.get("timecode"),
        "timestamp_s": kf.get("timestamp_s"),
        "frame_index": kf.get("frame_index"),
        "scene_index": kf.get("scene_index"),
        "shot_class": shot_class,
        "features": features,
        "evidence_atoms": atoms,
        "atom_count": int(atom_count),
        "object_probe": features["object_probe"],
        "ocr": None,
    }


def cosine_similarity(a: list[float], b: list[float]) -> float:
    va = np.asarray(a, dtype=np.float32)
    vb = np.asarray(b, dtype=np.float32)
    den = float(np.linalg.norm(va) * np.linalg.norm(vb))
    return float(np.dot(va, vb) / den) if den else 0.0


def cluster_motifs(observations: list[dict[str, Any]]) -> list[dict[str, Any]]:
    clusters: list[dict[str, Any]] = []
    for obs in observations:
        sig = obs["features"]["signature"]
        best_idx = None
        best_score = -1.0
        for idx, cluster in enumerate(clusters):
            sim = cosine_similarity(sig, cluster["centroid"])
            threshold = 0.955 if obs["shot_class"] == cluster["shot_class"] else 0.985
            if sim >= threshold and sim > best_score:
                best_idx = idx
                best_score = sim
        if best_idx is None:
            clusters.append({
                "motif_id": len(clusters),
                "shot_class": obs["shot_class"],
                "centroid": sig,
                "members": [obs["keyframe_id"]],
                "timecodes": [obs["timecode"]],
                "scene_indices": [obs.get("scene_index")],
                "mean_similarity": 1.0,
            })
            obs["motif_id"] = len(clusters) - 1
        else:
            cluster = clusters[best_idx]
            n = len(cluster["members"])
            centroid = np.asarray(cluster["centroid"], dtype=np.float32)
            sig_arr = np.asarray(sig, dtype=np.float32)
            new_centroid = ((centroid * n) + sig_arr) / (n + 1)
            norm = float(np.linalg.norm(new_centroid))
            if norm:
                new_centroid = new_centroid / norm
            cluster["centroid"] = [r3(v) for v in new_centroid.tolist()]
            cluster["members"].append(obs["keyframe_id"])
            cluster["timecodes"].append(obs["timecode"])
            cluster["scene_indices"].append(obs.get("scene_index"))
            cluster["mean_similarity"] = r3((cluster["mean_similarity"] * n + best_score) / (n + 1))
            obs["motif_id"] = cluster["motif_id"]

    for cluster in clusters:
        cluster["count"] = len(cluster["members"])
        cluster["recurs"] = cluster["count"] > 1
        cluster["label"] = f"{cluster['shot_class']} x{cluster['count']}"
        cluster["scene_indices"] = sorted({int(s) for s in cluster["scene_indices"] if s is not None})
        cluster.pop("centroid", None)
    return clusters


def transition_atoms(prev: dict[str, Any], cur: dict[str, Any]) -> tuple[list[str], float, dict[str, Any]]:
    pf = prev["features"]
    cf = cur["features"]
    atoms = []
    shot_changed = prev["shot_class"] != cur["shot_class"]
    if shot_changed:
        atoms.append(f"shot_transition:{prev['shot_class']}->{cur['shot_class']}")
    if prev.get("motif_id") != cur.get("motif_id"):
        atoms.append(f"motif_transition:{prev.get('motif_id')}->{cur.get('motif_id')}")

    text_delta = abs(cf["text"]["area_ratio"] - pf["text"]["area_ratio"])
    text_count_delta = abs(cf["text"]["region_count"] - pf["text"]["region_count"])
    luma_delta = abs(cf["luma_mean"] - pf["luma_mean"])
    edge_delta = abs(cf["edge_density"] - pf["edge_density"])
    sat_delta = abs(cf["saturation_mean"] - pf["saturation_mean"])
    sig_distance = 1.0 - cosine_similarity(pf["signature"], cf["signature"])

    if text_delta > 0.015 or text_count_delta >= 3:
        atoms.append(
            f"text_geometry_delta:{pf['text']['region_count']}->{cf['text']['region_count']}"
        )
    if luma_delta > 45:
        atoms.append(f"luminance_jump:{r3(luma_delta)}")
    if edge_delta > 0.055:
        atoms.append(f"texture_jump:{r3(edge_delta)}")
    if sat_delta > 55:
        atoms.append(f"saturation_jump:{r3(sat_delta)}")

    score = (
        (0.24 if shot_changed else 0.0)
        + min(0.24, text_delta * 4.0 + text_count_delta * 0.018)
        + min(0.18, luma_delta / 255.0)
        + min(0.16, edge_delta * 1.6)
        + min(0.12, sat_delta / 255.0)
        + min(0.18, max(0.0, sig_distance))
    )
    metrics = {
        "signature_distance": r3(sig_distance),
        "luma_delta": r3(luma_delta),
        "edge_delta": r3(edge_delta),
        "saturation_delta": r3(sat_delta),
        "text_area_delta": r3(text_delta),
        "text_region_delta": int(text_count_delta),
        "shot_changed": shot_changed,
    }
    return atoms, r3(clamp(score, 0.0, 1.0)), metrics


def build_transitions(observations: list[dict[str, Any]]) -> list[dict[str, Any]]:
    transitions = []
    ordered = sorted(observations, key=lambda o: (float(o.get("timestamp_s") or 0.0), int(o["keyframe_id"])))
    for prev, cur in zip(ordered, ordered[1:]):
        atoms, score, metrics = transition_atoms(prev, cur)
        transitions.append({
            "from_keyframe": prev["keyframe_id"],
            "to_keyframe": cur["keyframe_id"],
            "from_timecode": prev["timecode"],
            "to_timecode": cur["timecode"],
            "transition_score": score,
            "metrics": metrics,
            "evidence_atoms": atoms,
            "atom_count": len(atoms),
        })
    return transitions


def _ocr_image(exe: str, image: np.ndarray, psm: int, timeout_s: float) -> tuple[str, str]:
    with tempfile.TemporaryDirectory() as td:
        prepped = Path(td) / "ocr.png"
        cv2.imwrite(str(prepped), image)
        cmd = [exe, str(prepped), "stdout", "--psm", str(psm), "--oem", "1"]
        try:
            # Tesseract emits UTF-8; text=True alone decodes with the locale
            # codepage on Windows (cp1252), which dies in subprocess's reader
            # thread on the first curly quote and returns stdout=None.
            result = subprocess.run(cmd, capture_output=True, timeout=timeout_s,
                                    encoding="utf-8", errors="replace")
        except subprocess.TimeoutExpired:
            return "", "timeout"
    stdout = result.stdout or ""
    if result.returncode != 0 and not stdout:
        return "", (result.stderr or "ocr_failed").strip()[:160]
    text = " ".join(stdout.split())
    return text, "ok" if text else "empty"


def run_tesseract(img_path: Path, timeout_s: float,
                  regions: list[dict[str, Any]] | None = None) -> tuple[str, str, list[dict[str, Any]]]:
    """OCR a keyframe, cropping to its detected text regions when available.

    Whole-frame global Otsu destroys overlay text on video frames (text over
    photos and gradients); per-region crops with a LOCAL adaptive threshold,
    polarity normalization, and an upscale to a readable x-height recover it,
    and each decoded string stays attached to its source box so the text is
    spatially citable. Falls back to the whole-frame pass when no regions
    were detected or none of them decode.
    """
    exe = shutil.which("tesseract")
    if not exe:
        return "", "tesseract_not_found", []
    bgr = cv2.imread(str(img_path), cv2.IMREAD_COLOR)
    if bgr is None:
        return "", "image_read_failed", []
    gray_full = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    img_h, img_w = gray_full.shape[:2]

    boxes: list[list[int]] = []
    for region in (regions or [])[:8]:
        px = region.get("pixel") if isinstance(region, dict) else None
        if px and len(px) == 4 and int(px[2]) > 4 and int(px[3]) > 4:
            boxes.append([int(v) for v in px])

    region_hits: list[dict[str, Any]] = []
    for x, y, w, h in boxes:
        pad = max(3, h // 5)
        x0, y0 = max(0, x - pad), max(0, y - pad)
        x1, y1 = min(img_w, x + w + pad), min(img_h, y + h + pad)
        crop = gray_full[y0:y1, x0:x1]
        if crop.size == 0:
            continue
        scale = clamp(48.0 / max(h, 1), 1.0, 5.0)
        if scale > 1.01:
            crop = cv2.resize(crop, (max(1, int(crop.shape[1] * scale)),
                                     max(1, int(crop.shape[0] * scale))),
                              interpolation=cv2.INTER_CUBIC)
        if float(crop.mean()) < 127:
            crop = cv2.bitwise_not(crop)  # tesseract expects dark-on-light
        block = max(15, (min(crop.shape[:2]) // 2) * 2 + 1)
        binary = cv2.adaptiveThreshold(crop, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
                                       cv2.THRESH_BINARY, block, 10)
        psm = 7 if (w / max(h, 1)) >= 3.0 else 6
        text, _status = _ocr_image(exe, binary, psm, timeout_s)
        if text:
            region_hits.append({"text": text[:200], "bbox_px": [x, y, w, h]})

    # Whole-frame pass always runs too: the region detector caps at 8 merged
    # boxes, so on text-dense frames (screen recordings) region-only OCR reads
    # a subset. Measured on real-world.mp4: whole-frame 138 words vs
    # region-only 97 — so keep the richer transcript for recall while the
    # region hits carry the spatial citations.
    gray = gray_full
    scale = clamp(1300.0 / max(img_w, 1), 1.0, 3.0)
    if scale > 1.01:
        gray = cv2.resize(gray, (int(img_w * scale), int(img_h * scale)),
                          interpolation=cv2.INTER_CUBIC)
    gray = cv2.GaussianBlur(gray, (3, 3), 0)
    _, thresh = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    whole_text, whole_status = _ocr_image(exe, thresh, 6, timeout_s)

    region_text = " ".join(hit["text"] for hit in region_hits)
    text = whole_text if len(whole_text.split()) > len(region_text.split()) else region_text
    if text:
        return text[:500], "ok", region_hits
    return "", whole_status if not region_hits else "empty", region_hits


def attach_ocr(
    observations: list[dict[str, Any]],
    kf_root: Path,
    mode: str,
    max_frames: int,
    timeout_s: float,
) -> dict[str, Any]:
    exe = shutil.which("tesseract")
    if mode == "off":
        return {"enabled": False, "engine": None, "status": "disabled", "frames_attempted": 0, "frames_with_text": 0}
    if mode in {"auto", "tesseract"} and not exe:
        status = "unavailable"
        if mode == "tesseract":
            status = "requested_but_missing"
        return {"enabled": False, "engine": "tesseract", "status": status, "frames_attempted": 0, "frames_with_text": 0}

    # Per-scene round-robin allocation: the text score saturates at 1.0 on
    # any text-bearing frame, so a global sort spent the whole OCR budget on
    # near-duplicate frames of one busy screen while large typography in
    # other scenes never got read (verified against a vision model reading
    # the actual sheets). Rank within scene by (score, text area, region
    # count), then deal one frame per scene per round.
    def _text_rank(obs):
        text = obs["features"]["text"]
        return (text["score"], text.get("area_ratio", 0.0),
                text["region_count"], obs["atom_count"])

    by_scene: dict = {}
    for obs in observations:
        by_scene.setdefault(obs.get("scene_index", -1), []).append(obs)
    for scene_obs in by_scene.values():
        scene_obs.sort(key=_text_rank, reverse=True)
    scene_order = sorted(by_scene, key=lambda s: _text_rank(by_scene[s][0]), reverse=True)

    budget = max(0, max_frames)
    candidates = []
    round_idx = 0
    while len(candidates) < budget and any(round_idx < len(by_scene[s]) for s in scene_order):
        for scene_id in scene_order:
            if round_idx < len(by_scene[scene_id]) and len(candidates) < budget:
                candidates.append(by_scene[scene_id][round_idx])
        round_idx += 1

    attempted = 0
    with_text = 0
    for obs in candidates:
        attempted += 1
        img_path = kf_root / str(obs["file"])
        text, status, region_hits = run_tesseract(
            img_path, timeout_s, obs["features"]["text"].get("regions")
        )
        obs["ocr"] = {
            "engine": "tesseract",
            "status": status,
            "text": text,
            "regions": region_hits,
        }
        if text:
            with_text += 1
            if region_hits:
                for hit in region_hits[:6]:
                    x, y, w, h = hit["bbox_px"]
                    obs["evidence_atoms"].append(
                        f"ocr_text@{x},{y},{w},{h}:{hit['text'][:80]}"
                    )
            else:
                obs["evidence_atoms"].append(f"ocr_text:{text[:120]}")
            obs["atom_count"] += max(1, min(12, len(text.split())))

    return {
        "enabled": True,
        "engine": "tesseract",
        "status": "ok",
        "frames_attempted": attempted,
        "frames_with_text": with_text,
    }


def build_scene_summaries(observations: list[dict[str, Any]], transitions: list[dict[str, Any]]) -> list[dict[str, Any]]:
    by_scene: dict[int, list[dict[str, Any]]] = defaultdict(list)
    for obs in observations:
        by_scene[int(obs.get("scene_index", -1))].append(obs)
    trans_by_scene: dict[int, list[dict[str, Any]]] = defaultdict(list)
    obs_scene = {obs["keyframe_id"]: int(obs.get("scene_index", -1)) for obs in observations}
    for trans in transitions:
        sid = obs_scene.get(trans["from_keyframe"], -1)
        trans_by_scene[sid].append(trans)

    summaries = []
    for sid in sorted(by_scene):
        frames = sorted(by_scene[sid], key=lambda o: float(o.get("timestamp_s") or 0.0))
        classes = Counter(obs["shot_class"] for obs in frames)
        roles = Counter(atom.split(":", 1)[0] for obs in frames for atom in obs["evidence_atoms"])
        text_frames = [obs for obs in frames if obs["features"]["text"]["region_count"]]
        top_text = max(text_frames, key=lambda o: o["features"]["text"]["score"], default=None)
        summaries.append({
            "scene_index": sid,
            "keyframe_ids": [obs["keyframe_id"] for obs in frames],
            "time_range": [frames[0]["timecode"], frames[-1]["timecode"]] if frames else None,
            "dominant_shot_class": classes.most_common(1)[0][0] if classes else None,
            "shot_class_counts": dict(classes),
            "top_roles": [{"role": role, "count": count} for role, count in roles.most_common(6)],
            "text_frame_count": len(text_frames),
            "top_text_keyframe": top_text["keyframe_id"] if top_text else None,
            "transition_count": len(trans_by_scene.get(sid, [])),
            "atom_count": int(sum(obs["atom_count"] for obs in frames) + sum(t["atom_count"] for t in trans_by_scene.get(sid, []))),
        })
    return summaries


def summarize_dossier(
    observations: list[dict[str, Any]],
    transitions: list[dict[str, Any]],
    motifs: list[dict[str, Any]],
    highlights: dict[str, Any],
    ocr: dict[str, Any],
    object_probe: dict[str, Any] | None = None,
) -> dict[str, Any]:
    frame_atoms = sum(obs["atom_count"] for obs in observations)
    transition_atoms_total = sum(t["atom_count"] for t in transitions)
    recurring = [m for m in motifs if m.get("recurs")]
    evidence_atoms = frame_atoms + transition_atoms_total + len(recurring)
    moment_count = int(highlights.get("moment_count") or len(highlights.get("ranked_moments", [])) or 0)
    if moment_count <= 0:
        moment_count = max(1, min(len(observations), 10))
    text_frames = [obs for obs in observations if obs["features"]["text"]["region_count"]]
    shot_counts = Counter(obs["shot_class"] for obs in observations)
    return {
        "keyframe_count": len(observations),
        "evidence_atom_count": int(evidence_atoms),
        "frame_atom_count": int(frame_atoms),
        "transition_atom_count": int(transition_atoms_total),
        "detail_atoms_per_keyframe": r3(safe_ratio(evidence_atoms, len(observations))),
        "detail_atoms_per_ranked_moment": r3(safe_ratio(evidence_atoms, moment_count)),
        "text_like_keyframe_count": len(text_frames),
        "text_like_keyframe_ratio": r3(safe_ratio(len(text_frames), len(observations))),
        "recurring_motif_count": len(recurring),
        "shot_class_counts": dict(shot_counts),
        "ocr": ocr,
        "object_probe": object_probe or {"enabled": False, "status": "disabled", "frames_attempted": 0},
        "objective": (
            "maximize atoms = frame_atoms + transition_atoms + recurring_motifs "
            "under local compute; atoms include text geometry, shot class, "
            "palette/exposure, texture, skin-region, selector, OCR, and motif evidence"
        ),
    }


def compact_observation(obs: dict[str, Any]) -> str:
    text = obs["features"]["text"]
    roles = ", ".join(obs["evidence_atoms"][:5])
    ocr_text = ""
    if obs.get("ocr") and obs["ocr"].get("text"):
        ocr_text = f" OCR=`{obs['ocr']['text'][:90]}`"
    return (
        f"- `#{obs['keyframe_id']}` {obs['timecode']} scene {obs.get('scene_index')}: "
        f"{obs['shot_class']}; text regions {text['region_count']} bands {text['band_count']} "
        f"zone {text['zone']}; atoms {obs['atom_count']}; {roles}{ocr_text}"
    )


def write_markdown(dossier: dict[str, Any], path: Path, max_frames: int = 18) -> None:
    summary = dossier["summary"]
    observations = dossier["observations"]
    transitions = dossier["transitions"]
    motifs = dossier["motifs"]
    scene_summaries = dossier["scene_summaries"]

    lines = [
        "# Morphena Detail Dossier",
        "",
        "## Summary",
        f"- Evidence atoms: {summary['evidence_atom_count']} "
        f"({summary['detail_atoms_per_keyframe']} per keyframe).",
        f"- Detail atoms per ranked moment: {summary['detail_atoms_per_ranked_moment']}.",
        f"- Text-like keyframes: {summary['text_like_keyframe_count']}/"
        f"{summary['keyframe_count']} ({summary['text_like_keyframe_ratio']}).",
        f"- Recurring motifs: {summary['recurring_motif_count']}.",
        f"- OCR: {summary['ocr']['status']} ({summary['ocr'].get('frames_with_text', 0)} frames with text).",
        f"- Object probe: {summary.get('object_probe', {}).get('status', 'disabled')} "
        f"({summary.get('object_probe', {}).get('frames_attempted', 0)} frames attempted).",
        "",
        "## Reasoning Use",
        "- Treat these as local, checkable visual evidence atoms, not final semantic captions.",
        "- Use OCR text only when present; otherwise text regions mean layout/typography evidence, not decoded words.",
        "- Prefer frame ids and timecodes when citing visual details.",
        "",
        "## Highest Atom Frames",
    ]
    ranked_frames = sorted(observations, key=lambda obs: obs["atom_count"], reverse=True)
    for obs in ranked_frames[:max_frames]:
        lines.append(compact_observation(obs))

    strong_transitions = sorted(transitions, key=lambda tr: tr["transition_score"], reverse=True)
    lines += ["", "## Strong Transitions"]
    for trans in strong_transitions[:12]:
        atoms = ", ".join(trans["evidence_atoms"]) or "numeric visual delta"
        lines.append(
            f"- `#{trans['from_keyframe']}`->{trans['to_keyframe']} "
            f"({trans['from_timecode']}-{trans['to_timecode']}): "
            f"score {trans['transition_score']}; {atoms}"
        )

    lines += ["", "## Recurring Motifs"]
    for motif in [m for m in motifs if m.get("recurs")][:12]:
        ids = ", ".join(f"#{item}" for item in motif["members"][:12])
        lines.append(
            f"- Motif {motif['motif_id']} `{motif['label']}` scenes "
            f"{motif['scene_indices']}: {ids}"
        )
    if not any(m.get("recurs") for m in motifs):
        lines.append("- No recurring visual motifs above the similarity threshold.")

    lines += ["", "## Scene Summaries"]
    for scene in scene_summaries:
        lines.append(
            f"- Scene {scene['scene_index']} {scene.get('time_range')}: "
            f"{scene['dominant_shot_class']}, text frames {scene['text_frame_count']}, "
            f"atoms {scene['atom_count']}"
        )

    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def build_dossier(args: argparse.Namespace) -> dict[str, Any]:
    keyframes_doc = read_json(args.keyframes)
    kf_root = Path(args.keyframes).parent
    highlights = read_json(args.highlights) if args.highlights and Path(args.highlights).exists() else {}
    motion = read_json(args.motion) if args.motion and Path(args.motion).exists() else {"gaps": []}
    coverage = read_json(args.coverage) if args.coverage and Path(args.coverage).exists() else {}
    
    net = None
    class_names = []
    object_probe = {"enabled": False, "status": "disabled", "frames_attempted": 0, "frames_with_tags": 0}
    if args.onnx_model and Path(args.onnx_model).exists():
        try:
            net = cv2.dnn.readNetFromONNX(args.onnx_model)
            if args.onnx_classes and Path(args.onnx_classes).exists():
                class_names = [
                    line.strip()
                    for line in Path(args.onnx_classes).read_text(encoding="utf-8").splitlines()
                    if line.strip()
                ]
            object_probe = {
                "enabled": True,
                "status": "loaded" if class_names else "loaded_without_classes",
                "model": str(Path(args.onnx_model)),
                "classes": str(Path(args.onnx_classes)) if args.onnx_classes else "",
                "frames_attempted": 0,
                "frames_with_tags": 0,
            }
        except Exception as e:
            object_probe = {
                "enabled": False,
                "status": "model_load_failed",
                "error": str(e)[:160],
                "frames_attempted": 0,
                "frames_with_tags": 0,
            }
            sys.stderr.write(f"[detail_dossier] ONNX model unavailable: {e}\n")
    elif args.onnx_model:
        object_probe = {
            "enabled": False,
            "status": "model_missing",
            "model": str(Path(args.onnx_model)),
            "frames_attempted": 0,
            "frames_with_tags": 0,
        }

    highlight_ids = [
        int(moment.get("keyframe_id"))
        for moment in highlights.get("ranked_moments", [])
        if moment.get("keyframe_id") is not None
    ]
    keyframes = keyframes_doc.get("keyframes", [])
    fallback_ids = [
        int(kf.get("id"))
        for kf in sorted(
            keyframes,
            key=lambda row: (
                float(row.get("change_score", 0.0) or 0.0),
                1 if row.get("reason") in {"local_peak", "audio_peak", "change_peak"} else 0,
            ),
            reverse=True,
        )
        if kf.get("id") is not None
    ]
    object_limit = max(0, int(getattr(args, "object_max_frames", 8)))
    object_ids: set[int] = set()
    if net is not None and object_limit > 0:
        for keyframe_id in highlight_ids + fallback_ids:
            object_ids.add(keyframe_id)
            if len(object_ids) >= object_limit:
                break

    observations = []
    failed = []
    object_statuses = Counter()
    for kf in keyframes:
        run_object = int(kf.get("id", -1)) in object_ids
        obs = analyze_frame(kf, kf_root, net, class_names, run_object_probe=run_object)
        if obs is None:
            failed.append(kf.get("id"))
            continue
        probe = obs.get("object_probe", {})
        if probe.get("attempted"):
            object_probe["frames_attempted"] += 1
            if probe.get("tag_count", 0):
                object_probe["frames_with_tags"] += 1
            object_statuses[str(probe.get("status", "unknown"))] += 1
        observations.append(obs)

    if object_probe.get("enabled"):
        if object_statuses:
            object_probe["status_counts"] = dict(object_statuses)
            if object_statuses.get("ok"):
                object_probe["status"] = "ok"
            elif object_statuses.get("unsupported_output_shape"):
                object_probe["status"] = "unsupported_output_shape"
            elif object_statuses.get("no_detections"):
                object_probe["status"] = "no_detections"
        elif object_limit <= 0:
            object_probe["status"] = "disabled_by_limit"

    observations.sort(key=lambda obs: (float(obs.get("timestamp_s") or 0.0), int(obs["keyframe_id"])))
    motifs = cluster_motifs(observations)
    transitions = build_transitions(observations)
    ocr = attach_ocr(observations, kf_root, args.ocr, args.ocr_max_frames, args.ocr_timeout)
    detail_crops = emit_detail_crops(
        observations, kf_root, Path(args.out_json).parent / "detail_crops"
    )
    scene_summaries = build_scene_summaries(observations, transitions)
    summary = summarize_dossier(observations, transitions, motifs, highlights, ocr, object_probe)
    if failed:
        summary["failed_keyframe_ids"] = failed

    return {
        "input": keyframes_doc.get("input"),
        "meta": keyframes_doc.get("meta", {}),
        "params": {
            "ocr": args.ocr,
            "ocr_max_frames": args.ocr_max_frames,
            "object_max_frames": args.object_max_frames,
            "text_detector": "opencv_gradient_morphology",
            "motif_similarity": "cosine_signature_greedy",
        },
        "capabilities": {
            "opencv": cv2.__version__,
            "numpy": np.__version__,
            "tesseract_cli": bool(shutil.which("tesseract")),
            "opencv_dnn_onnx": object_probe,
        },
        "summary": summary,
        "detail_crops": detail_crops,
        "observations": observations,
        "transitions": transitions,
        "motifs": motifs,
        "scene_summaries": scene_summaries,
        "source_context": {
            "coverage_score": coverage.get("coverage_score"),
            "evidence_readiness_score": coverage.get("evidence_readiness_score"),
            "motion_gap_count": len(motion.get("gaps", [])),
            "ranked_moment_count": highlights.get("moment_count", len(highlights.get("ranked_moments", []))),
        },
    }


def main() -> int:
    ap = argparse.ArgumentParser(description="Build local visual detail evidence atoms.")
    ap.add_argument("--keyframes", required=True)
    ap.add_argument("--motion", default="")
    ap.add_argument("--coverage", default="")
    ap.add_argument("--highlights", default="")
    ap.add_argument("--out-json", required=True)
    ap.add_argument("--out-md", default="")
    ap.add_argument("--ocr", default="auto", choices=["auto", "off", "tesseract"])
    ap.add_argument("--ocr-max-frames", type=int, default=24)
    ap.add_argument("--ocr-timeout", type=float, default=8.0)
    ap.add_argument("--md-max-frames", type=int, default=18)
    ap.add_argument("--onnx-model", default="", help="Path to ONNX object detection model")
    ap.add_argument("--onnx-classes", default="", help="Path to classes.txt for ONNX model")
    ap.add_argument("--object-max-frames", type=int, default=8)
    args = ap.parse_args()

    dossier = build_dossier(args)
    out_json = Path(args.out_json)
    write_json(dossier, out_json)
    if args.out_md:
        write_markdown(dossier, Path(args.out_md), max_frames=args.md_max_frames)

    summary = dossier["summary"]
    print(
        "[detail_dossier] "
        f"atoms={summary['evidence_atom_count']} "
        f"per_keyframe={summary['detail_atoms_per_keyframe']} "
        f"text_frames={summary['text_like_keyframe_count']}/{summary['keyframe_count']} "
        f"motifs={summary['recurring_motif_count']} "
        f"ocr={summary['ocr']['status']}"
    )
    print(f"[detail_dossier] -> {out_json}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
