"""Morphena run-control helpers.

The control file is the user's pre-flight contract: what result they expect,
what editing choices are allowed, and which quantitative knobs the pipeline
should optimize before Claude reasons over the package.
"""

from __future__ import annotations

import copy
import re
from pathlib import Path
from typing import Any

from .common import read_json


ROUTING_RULES: dict[str, dict[str, float]] = {
    "forensic": {
        "forensic": 3.5,
        "exhaustive": 3.4,
        "frame-by-frame": 3.4,
        "frame by frame": 3.4,
        "every frame": 3.2,
        "100/100": 2.8,
        "observability 100": 2.8,
        "100 observability": 2.8,
        "readiness 100": 2.8,
        "100 readiness": 2.8,
        "coverage 100": 2.8,
        "100 coverage": 2.8,
        "perfect": 2.6,
        "maximum observability": 2.6,
        "absolute readiness": 2.4,
        "no blindspots": 2.4,
        "zero blindspots": 2.4,
    },
    "defect-search": {
        "defect": 3.0,
        "anomaly": 3.0,
        "artifact": 2.4,
        "glitch": 2.4,
        "scratch": 2.2,
        "damage": 2.2,
        "quality control": 2.2,
        "inspect": 1.4,
        "rare": 1.2,
        "error": 1.2,
    },
    "storyboard": {
        "storyboard": 3.0,
        "state map": 3.0,
        "scene state": 2.8,
        "mid-scene": 2.8,
        "ordered scene": 2.4,
        "recurring visual": 2.2,
        "quiet state": 2.2,
        "timeline state": 2.0,
        "state changes": 2.0,
    },
    "shorts": {
        "shorts": 3.0,
        "tiktok": 2.8,
        "reel": 2.8,
        "vertical": 2.4,
        "hook": 2.2,
        "retention": 2.0,
        "social": 1.8,
        "viral": 1.6,
    },
    "creative-edit": {
        "edit plan": 2.8,
        "edl": 2.8,
        "cut": 2.0,
        "trailer": 2.0,
        "teaser": 2.0,
        "montage": 1.8,
        "b-roll": 1.8,
        "vfx": 1.8,
        "effect": 1.5,
        "transition": 1.4,
    },
    "analysis": {
        "summarize": 2.0,
        "understand": 2.0,
        "explain": 1.8,
        "describe": 1.6,
        "overview": 1.4,
    },
}


PRESETS: dict[str, dict[str, Any]] = {
    "forensic": {
        "expected_results": {
            "primary_task": "forensic_video_memory",
            "output_format": "exhaustive_coordinate_evidence_package",
            "success_criteria": [
                "coverage, readiness, and observability reach 100 when source metadata allows every-frame sampling",
                "every frame-level visual-change signal is directly explained by selected evidence",
                "future agents can resume from agent_memory with exact source and sheet coordinates",
            ],
            "must_include": ["agent memory", "coordinate ledger", "all-frame observability audit"],
            "must_avoid": ["pretending sampled evidence is exhaustive", "optimizing token savings over evidence completeness"],
        },
        "controls": {
            "sampling": {
                "coverage_target": 100.0,
                "readiness_target": 100.0,
                "observability_target": 100.0,
                "qa_min_coverage": 100.0,
                "max_refine_passes": 0,
                "refine_multiplier": 1.0,
                "min_gap_s": 0.0,
                "coverage_max_gap_s": 0.0,
                "budget": 0,
                "target_package_tokens": 0,
                "grid_cols": 3,
                "grid_rows": 3,
                "cell_width": 512,
                "cell_height": 288,
                "detail_top_k": 16,
                "brief_mode": "full",
                "vision_tier": "standard",
                "selection_profile": "forensic",
                "detector": "auto",
                "scene_threshold": 27.0,
                "min_scene_len_s": 0.4,
                "embed": "none",
            },
            "transcript": {
                "enabled": "auto",
                "section_target_s": 90.0,
            },
            "quality": {
                "min_token_reduction": 0.0,
                "min_benchmark_lift": 0.0,
                "min_event_recall": 1.0,
            },
            "editing": {
                "allowed_ops": ["keep", "cut", "trim", "speed", "overlay_text", "effect", "broll"],
                "require_edl_validation": True,
                "require_citations": True,
                "request_full_res_for_fine_detail": True,
            },
        },
    },
    "analysis": {
        "expected_results": {
            "primary_task": "understand_video",
            "output_format": "concise_scene_evidence",
            "success_criteria": [
                "all detected scenes have grounded keyframe evidence",
                "claims cite keyframe ids and timecodes",
                "uncertain fine detail triggers a full-resolution frame request",
            ],
            "must_include": [],
            "must_avoid": ["inventing content not visible in evidence packets"],
        },
        "controls": {
            "sampling": {
                "coverage_target": 90.0,
                "qa_min_coverage": 70.0,
                "max_refine_passes": 3,
                "refine_multiplier": 1.55,
                "min_gap_s": 0.20,
                "coverage_max_gap_s": 0.0,
                "budget": 0,
                "target_package_tokens": 0,
                "grid_cols": 3,
                "grid_rows": 3,
                "cell_width": 512,
                "cell_height": 288,
                "detail_top_k": 8,
                "brief_mode": "full",
                "vision_tier": "standard",
                "selection_profile": "balanced",
                "detector": "auto",
                "scene_threshold": 27.0,
                "min_scene_len_s": 0.4,
            },
            "transcript": {
                "enabled": "auto",
                "section_target_s": 90.0,
            },
            "quality": {
                "min_token_reduction": 1.0,
                "min_benchmark_lift": 5.0,
                "min_event_recall": 0.85,
            },
            "editing": {
                "allowed_ops": ["keep", "cut", "trim", "speed", "overlay_text", "effect", "broll"],
                "require_edl_validation": True,
                "require_citations": True,
                "request_full_res_for_fine_detail": True,
            },
        },
    },
    "creative-edit": {
        "expected_results": {
            "primary_task": "creative_edit",
            "output_format": "validated_edl",
            "success_criteria": [
                "edit decisions cite grounded evidence",
                "EDL validates before rendering",
                "static/dead-air sections are cut or justified",
            ],
            "must_include": ["ranked highlight moments", "EDL validation report"],
            "must_avoid": ["unsupported render effects", "uncited visual claims"],
        },
        "controls": {
            "sampling": {
                "coverage_target": 93.0,
                "qa_min_coverage": 75.0,
                "max_refine_passes": 4,
                "refine_multiplier": 1.65,
                "min_gap_s": 0.16,
                "coverage_max_gap_s": 0.0,
                "budget": 0,
                "target_package_tokens": 0,
                "grid_cols": 3,
                "grid_rows": 3,
                "cell_width": 512,
                "cell_height": 288,
                "detail_top_k": 12,
                "brief_mode": "full",
                "vision_tier": "standard",
                "selection_profile": "balanced",
                "detector": "auto",
                "scene_threshold": 27.0,
                "min_scene_len_s": 0.4,
            },
            "quality": {
                "min_token_reduction": 1.0,
                "min_benchmark_lift": 5.0,
                "min_event_recall": 0.90,
            },
            "editing": {
                "allowed_ops": ["keep", "cut", "trim", "speed", "overlay_text", "effect", "broll"],
                "require_edl_validation": True,
                "require_citations": True,
                "request_full_res_for_fine_detail": True,
            },
        },
    },
    "shorts": {
        "expected_results": {
            "primary_task": "short_form_edit",
            "output_format": "tight_social_cut_plan",
            "success_criteria": [
                "strong opening moment identified",
                "dead air removed",
                "vertical/social constraints are recorded if requested",
            ],
            "must_include": ["hook candidate", "retention moments"],
            "must_avoid": ["slow intro unless explicitly requested"],
        },
        "controls": {
            "sampling": {
                "coverage_target": 94.0,
                "qa_min_coverage": 78.0,
                "max_refine_passes": 4,
                "refine_multiplier": 1.75,
                "min_gap_s": 0.12,
                "coverage_max_gap_s": 2.0,
                "budget": 0,
                "target_package_tokens": 36000,
                "grid_cols": 3,
                "grid_rows": 3,
                "cell_width": 512,
                "cell_height": 288,
                "detail_top_k": 14,
                "brief_mode": "full",
                "vision_tier": "high",
                "selection_profile": "event",
                "detector": "auto",
                "scene_threshold": 24.0,
                "min_scene_len_s": 0.35,
            },
            "quality": {
                "min_token_reduction": 1.0,
                "min_benchmark_lift": 5.0,
                "min_event_recall": 0.92,
            },
        },
    },
    "storyboard": {
        "expected_results": {
            "primary_task": "storyboard_understanding",
            "output_format": "ordered_scene_state_map",
            "success_criteria": [
                "mid-scene state changes are represented, not only cuts",
                "scene ordering and recurring visual state are grounded",
                "claims cite keyframe ids and timecodes",
            ],
            "must_include": ["ordered scene states", "coverage and observability audit"],
            "must_avoid": ["answering only from high-change flashes", "dropping quiet state changes"],
        },
        "controls": {
            "sampling": {
                "coverage_target": 92.0,
                "qa_min_coverage": 72.0,
                "max_refine_passes": 3,
                "refine_multiplier": 1.50,
                "min_gap_s": 0.18,
                "coverage_max_gap_s": 3.0,
                "budget": 0,
                "target_package_tokens": 36000,
                "grid_cols": 4,
                "grid_rows": 4,
                "cell_width": 72,
                "cell_height": 40,
                "detail_top_k": 6,
                "brief_mode": "compact",
                "vision_tier": "standard",
                "selection_profile": "storyboard",
                "detector": "auto",
                "scene_threshold": 30.0,
                "min_scene_len_s": 0.4,
            },
            "transcript": {
                "enabled": "auto",
                "section_target_s": 75.0,
            },
            "quality": {
                "min_token_reduction": 1.0,
                "min_benchmark_lift": 50.0,
                "min_event_recall": 0.85,
            },
            "editing": {
                "allowed_ops": ["keep", "cut", "trim", "speed", "overlay_text", "effect", "broll"],
                "require_edl_validation": True,
                "require_citations": True,
                "request_full_res_for_fine_detail": True,
            },
        },
    },
    "defect-search": {
        "expected_results": {
            "primary_task": "defect_search",
            "output_format": "ranked_defect_evidence",
            "success_criteria": [
                "short anomalies are retained even if they occupy few frames",
                "defect candidates cite keyframe ids and timecodes",
                "uncertain fine detail triggers a full-resolution frame request",
            ],
            "must_include": ["ranked anomaly moments", "full-resolution frame requests when needed"],
            "must_avoid": ["averaging away rare defects", "uncited defect claims"],
        },
        "controls": {
            "sampling": {
                "coverage_target": 88.0,
                "qa_min_coverage": 68.0,
                "max_refine_passes": 4,
                "refine_multiplier": 1.70,
                "min_gap_s": 0.10,
                "coverage_max_gap_s": 2.0,
                "budget": 0,
                "target_package_tokens": 42000,
                "grid_cols": 4,
                "grid_rows": 4,
                "cell_width": 512,
                "cell_height": 288,
                "detail_top_k": 16,
                "brief_mode": "full",
                "vision_tier": "high",
                "selection_profile": "event",
                "detector": "auto",
                "scene_threshold": 22.0,
                "min_scene_len_s": 0.25,
            },
            "quality": {
                "min_token_reduction": 1.0,
                "min_benchmark_lift": 50.0,
                "min_event_recall": 0.95,
            },
        },
    },
}


_COMPILED_RULES: dict[str, list[tuple[str, float, "re.Pattern[str]"]]] = {}


def _compiled_routing_rules() -> dict[str, list[tuple[str, float, "re.Pattern[str]"]]]:
    """Compile routing terms as prefix-of-word patterns, once.

    A bare substring test misroutes badly: 'cut' matches 'execute', 'rare'
    matches 'infrared', 'error' matches 'terror'. Anchoring the term start at a
    word boundary kills those, while leaving the suffix open keeps natural
    inflections working ('defect' still matches 'defects').
    """
    if not _COMPILED_RULES:
        for preset, terms in ROUTING_RULES.items():
            _COMPILED_RULES[preset] = [
                (term, float(weight), re.compile(r"\b" + re.escape(term)))
                for term, weight in terms.items()
            ]
    return _COMPILED_RULES


def route_expected_result(expected_result: str = "") -> dict[str, Any]:
    """Route free-form expected-result text to a sampling preset.

    This is deliberately deterministic and inspectable. It does not pretend to
    understand arbitrary language; it catches high-impact task words so a plain
    Claude Code command can still pick the right evidence strategy.
    """
    text = " ".join(str(expected_result or "").lower().split())
    scores: dict[str, float] = {name: 0.0 for name in PRESETS}
    matched: dict[str, list[str]] = {name: [] for name in PRESETS}

    if text:
        for preset, terms in _compiled_routing_rules().items():
            for term, weight, pattern in terms:
                if pattern.search(text):
                    scores[preset] += weight
                    matched[preset].append(term)

    priority = ["forensic", "defect-search", "storyboard", "shorts", "creative-edit", "analysis"]
    best = max(priority, key=lambda name: (scores.get(name, 0.0), -priority.index(name)))
    if scores.get(best, 0.0) <= 0.0:
        best = "analysis"
    total = sum(scores.values())
    confidence = (scores[best] / total) if total > 0 else 0.0
    return {
        "method": "keyword_weighted_v1",
        "preset": best,
        "confidence": round(confidence, 4),
        "scores": {key: round(value, 3) for key, value in scores.items() if value > 0.0},
        "matched_terms": {key: value for key, value in matched.items() if value},
    }


def deep_merge(base: dict[str, Any], override: dict[str, Any]) -> dict[str, Any]:
    """Return base recursively merged with override."""
    out = copy.deepcopy(base)
    for key, value in (override or {}).items():
        if isinstance(value, dict) and isinstance(out.get(key), dict):
            out[key] = deep_merge(out[key], value)
        else:
            out[key] = copy.deepcopy(value)
    return out


def load_control(path: str = "", preset: str = "", expected_result: str = "") -> dict[str, Any]:
    """Load and normalize a Morphena control file."""
    file_doc: dict[str, Any] = {}
    if path:
        file_doc = read_json(path)

    file_expected = (
        file_doc.get("expected_results", {}).get("user_expected_result", "")
        if file_doc else ""
    )
    routing_text = expected_result or file_expected
    route = route_expected_result(routing_text)

    requested_preset = preset or ""
    file_preset = file_doc.get("preset", "") if file_doc else ""
    if file_preset and file_preset != "auto":
        preset_key = file_preset
        routing_source = "control_file"
    elif requested_preset and requested_preset != "auto":
        preset_key = requested_preset
        routing_source = "explicit_preset"
    elif routing_text:
        preset_key = route["preset"]
        routing_source = "expected_result"
    else:
        preset_key = "analysis"
        routing_source = "default"

    unknown_preset = None
    if preset_key not in PRESETS:
        # A typo'd preset used to silently carry analysis knobs while the doc
        # still claimed the requested name — record the downgrade instead.
        unknown_preset = preset_key
        preset_key = "analysis"

    base = {
        "schema_version": "1.0",
        "preset": preset_key,
        "routing": {
            "source": routing_source,
            "requested_preset": requested_preset or None,
            "file_preset": file_preset or None,
            "suggested": route,
            "applied_preset": preset_key,
            "unknown_preset": unknown_preset,
        },
        "expected_results": {},
        "controls": {},
        "research_basis": {
            "claude_vision": "28x28 visual-token patches with standard/high resolution tiers",
            "claude_code": "small command files plus progressively-loaded skills/resources",
            "benchmarking": "compare evidence utility per token against uniform, scene-start, 1fps, and every-frame baselines",
        },
    }
    preset_doc = PRESETS.get(preset_key, PRESETS["analysis"])
    control = deep_merge(base, preset_doc)
    if file_doc:
        control = deep_merge(control, file_doc)
    if expected_result:
        control["expected_results"]["user_expected_result"] = expected_result
    return control


def control_value(control: dict[str, Any], section: str, name: str, default=None):
    return control.get("controls", {}).get(section, {}).get(name, default)


def write_control_template(path: str | Path, preset: str = "auto", expected_result: str = "") -> dict[str, Any]:
    control = load_control("", preset, expected_result)
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    from .common import write_json

    write_json(control, target)
    return control
