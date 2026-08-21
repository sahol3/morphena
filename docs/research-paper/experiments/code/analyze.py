#!/usr/bin/env python3
"""Turn the Morphena paper experiment runs into tables and figures.

Reads every report under experiments/raw/, builds pandas frames, writes CSV and
Markdown tables to experiments/tables/, and renders the paper figure set to
experiments/results/figures/ as 300dpi PNG plus SVG for web publishing.

Usage:
    python analyze.py [--raw DIR] [--out DIR]
"""

from __future__ import annotations

import argparse
import json
import math
import re
import shutil
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D
from matplotlib.ticker import FuncFormatter

sys.path.insert(0, str(Path(__file__).resolve().parent))
from ffviz.palette import (  # noqa: E402
    BLACK,
    BLUE,
    GREEN,
    GRID,
    INK,
    INK_MUTED,
    INK_SOFT,
    MARKERS,
    ORANGE,
    RED,
    TINT,
    WHITE,
    YELLOW,
    apply_style,
    family_of,
    role_color,
)

apply_style()

FIG_W = 7.2  # single-column full width in inches for a letter-page PDF

# Figures ship without their own title or footnote because the paper and the web
# gallery both print a caption beneath them. Flip this to preview them standalone.
IN_FIGURE_TITLES = False


# --------------------------------------------------------------------------
# loading
# --------------------------------------------------------------------------


def load_json(path: Path):
    if not path.exists():
        return None
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError:
        return None


class Runs:
    """Every artifact the figure set needs, loaded once."""

    def __init__(self, raw: Path):
        self.raw = raw
        self.event = load_json(raw / "event_selector" / "benchmark_report.json")
        self.event_gt = load_json(raw / "event_selector" / "ground_truth.json")
        self.event_kf = load_json(raw / "event_selector" / "frameforge_run" / "keyframes.json")
        self.task_short = load_json(raw / "task_short" / "task_benchmark_report.json")
        self.task_short_gt = load_json(raw / "task_short" / "ground_truth.json")
        self.task_long = load_json(raw / "task_long" / "task_benchmark_report.json")
        self.task_long_gt = load_json(raw / "task_long" / "ground_truth.json")
        self.answer = load_json(raw / "answerability" / "answerability_report.json")
        self.portfolio = load_json(raw / "portfolio" / "portfolio_report.json")
        self.math = load_json(raw / "math_regression.json")
        self.rw_balanced = self._run(raw / "real_world_balanced")
        self.rw_forensic = self._run(raw / "real_world_forensic")

    @staticmethod
    def _run(d: Path) -> dict:
        return {
            "dir": d,
            "keyframes": load_json(d / "keyframes.json"),
            "coverage": load_json(d / "coverage.json"),
            "audio": load_json(d / "audio.json"),
            "scenes": load_json(d / "scenes.json"),
            "tokens": load_json(d / "package" / "token_report.json"),
            "qa": load_json(d / "qa_report.json"),
        }


# --------------------------------------------------------------------------
# tables
# --------------------------------------------------------------------------


def write_table(df: pd.DataFrame, out: Path, name: str, caption: str) -> None:
    out.mkdir(parents=True, exist_ok=True)
    df.to_csv(out / f"{name}.csv", index=False)
    md = [f"**{caption}**", ""]
    md.append("| " + " | ".join(str(c) for c in df.columns) + " |")
    md.append("| " + " | ".join("---" for _ in df.columns) + " |")
    for _, row in df.iterrows():
        md.append("| " + " | ".join(fmt_cell(v) for v in row) + " |")
    (out / f"{name}.md").write_text("\n".join(md) + "\n", encoding="utf-8")


def fmt_cell(v) -> str:
    if isinstance(v, float):
        if v != v:
            return ""
        if v >= 1000:
            return f"{v:,.0f}"
        if v >= 10:
            return f"{v:.2f}".rstrip("0").rstrip(".")
        return f"{v:.4f}".rstrip("0").rstrip(".")
    if isinstance(v, bool):
        return "yes" if v else "no"
    return str(v)


def pretty(name: str) -> str:
    return (name.replace("frameforge_storyboard", "Morphena")
                .replace("frameforge", "Morphena")
                .replace("one_fps", "1 fps")
                .replace("_", " "))


def selector_frame(report: dict, recall_key: str) -> pd.DataFrame:
    rows = []
    for r in report["results"]:
        rows.append(
            {
                "method": r["name"],
                "family": family_of(r["name"]),
                "frames": r["frame_count"],
                "tokens": r["tokens"],
                "recall": r.get(recall_key, float("nan")),
                "scene_coverage": r.get("scene_coverage", float("nan")),
                "cadence": r.get("cadence_score", float("nan")),
                "utility": r.get("evidence_utility", float("nan")),
                "utility_per_10k": r.get("utility_per_10k_tokens", float("nan")),
            }
        )
    return pd.DataFrame(rows)


def gates_frame(report: dict) -> pd.DataFrame:
    return pd.DataFrame(
        [
            {
                "gate": g["name"],
                "value": g["value"],
                "target": g["target"],
                "margin": round(g["value"] - g["target"], 3),
                "passed": g["ok"],
            }
            for g in report.get("gates", [])
        ]
    )


# --------------------------------------------------------------------------
# figure helpers
# --------------------------------------------------------------------------


def save(fig, figs: Path, name: str) -> None:
    # The paper and the web gallery both print a caption under every figure, so
    # the figure itself carries no repeated title or note. Panel titles stay:
    # those label sub-plots rather than the figure.
    if not IN_FIGURE_TITLES:
        if getattr(fig, "_suptitle", None) is not None:
            fig._suptitle.set_visible(False)
        for ax in fig.axes:
            if ax.get_title().startswith("Figure "):
                ax.set_title("")
    figs.mkdir(parents=True, exist_ok=True)
    fig.savefig(figs / f"{name}.png")
    fig.savefig(figs / f"{name}.svg")
    plt.close(fig)
    print(f"  wrote {name}.png / .svg")


def log_ticks(ax, axis="x"):
    f = FuncFormatter(lambda v, _: human(v))
    (ax.xaxis if axis == "x" else ax.yaxis).set_major_formatter(f)


def human(v: float) -> str:
    if v <= 0:
        return "0"
    for div, suf in ((1e6, "M"), (1e3, "k")):
        if v >= div:
            s = f"{v / div:.1f}".rstrip("0").rstrip(".")
            return f"{s}{suf}"
    return f"{v:g}"


def note(ax, text: str, y: float = -0.19) -> None:
    if not IN_FIGURE_TITLES:
        return
    ax.text(
        0.0,
        y,
        text,
        transform=ax.transAxes,
        fontsize=8.9,
        color=INK_MUTED,
        va="top",
        ha="left",
        wrap=True,
    )


def uniform_times(duration: float, count: int) -> list[float]:
    if count <= 0:
        return []
    if count == 1:
        return [0.0]
    return [(duration * i) / (count - 1) for i in range(count)]


# --------------------------------------------------------------------------
# figures
# --------------------------------------------------------------------------


def fig01_sampling_problem(runs: Runs, figs: Path) -> None:
    """Where each strategy actually spends its frames, against known events."""
    if not (runs.event_gt and runs.event_kf):
        return
    gt = runs.event_gt
    dur = gt["duration_s"]
    events = gt["events"]
    ff_times = [k["timestamp_s"] for k in runs.event_kf["keyframes"]]
    one_fps = [float(i) for i in range(int(dur))]
    uni = uniform_times(dur, len(ff_times))

    fig, ax = plt.subplots(figsize=(FIG_W, 3.15))
    rows = [
        ("Dense uniform (1 fps)", one_fps, RED, MARKERS[1]),
        (f"Sparse uniform ({len(uni)} frames)", uni, ORANGE, MARKERS[2]),
        (f"Morphena ({len(ff_times)} frames)", ff_times, BLUE, MARKERS[0]),
    ]
    for ev in events:
        ax.axvspan(ev["start_s"] - 0.28, ev["end_s"] + 0.28, color=TINT["yellow"], zorder=0)
        ax.plot([ev["center_s"]], [len(rows) - 0.42], marker="v", color=YELLOW,
                markersize=5.0, markeredgecolor=WHITE, markeredgewidth=0.5, zorder=4)
    for i, (label, times, color, mk) in enumerate(rows):
        y = len(rows) - 1 - i
        ax.hlines(y, 0, dur, color=GRID, linewidth=1.0, zorder=1)
        ax.plot(times, [y] * len(times), mk, color=color, markersize=4.6,
                markeredgecolor=WHITE, markeredgewidth=0.5, zorder=3, label=label)
        ax.text(dur * 1.012, y, f"{len(times)}", color=color, fontsize=10.2,
                va="center", ha="left", fontweight="bold")

    hits = {
        "Dense uniform (1 fps)": 0,
        f"Sparse uniform ({len(uni)} frames)": 0,
        f"Morphena ({len(ff_times)} frames)": 0,
    }
    for label, times, _, _ in rows:
        arr = np.array(times)
        for ev in events:
            if arr.size and np.any((arr >= ev["start_s"] - 0.08) & (arr <= ev["end_s"] + 0.08)):
                hits[label] += 1

    ax.set_yticks(range(len(rows)))
    ax.set_yticklabels([f"{lbl}\n{hits[lbl]}/{len(events)} events observed"
                        for lbl, _, _, _ in rows][::-1], fontsize=10.0)
    ax.set_xlim(-1, dur * 1.05)
    ax.set_ylim(-0.6, len(rows) - 0.15)
    ax.set_xlabel("source time (s)")
    ax.grid(axis="y", visible=False)
    ax.grid(axis="x", color=GRID, linewidth=0.6)
    ax.set_title("Figure 1. Uniform samplers spend budget on time, not on evidence")
    handles = [Line2D([0], [0], marker="v", color="none", markerfacecolor=YELLOW,
                      markeredgecolor=WHITE, markersize=7,
                      label=f"{len(events)} annotated sub-second events")]
    ax.legend(handles=handles, loc="lower right", bbox_to_anchor=(1.0, 0.02))
    note(ax, f"Measured on the {dur:.0f}s synthetic event source. Frame counts at right. "
             "Both uniform rows are reconstructed from the benchmark's own baseline definitions.")
    save(fig, figs, "fig01_sampling_problem")


def fig02_architecture(figs: Path) -> None:
    """The dual-channel flow, drawn so the asymmetry is the visible fact."""
    fig, ax = plt.subplots(figsize=(FIG_W, 3.5))
    ax.set_xlim(0, 100)
    ax.set_ylim(-3, 47)
    ax.axis("off")

    def box(x, y, w, h, title, sub, edge, fill):
        ax.add_patch(mpatches.FancyBboxPatch(
            (x, y), w, h, boxstyle="round,pad=0.5,rounding_size=1.1",
            facecolor=fill, edgecolor=edge, linewidth=1.5, zorder=2))
        ax.text(x + w / 2, y + h - 2.6, title, ha="center", va="top",
                fontsize=9.1, fontweight="bold", color=edge, zorder=3, linespacing=1.35)
        if sub:
            ax.text(x + w / 2, y + h - 6.4 - 3.4 * (title.count("\n")), sub,
                    ha="center", va="top", fontsize=7.8, color=INK_SOFT,
                    zorder=3, linespacing=1.55)

    def arrow(x1, y1, x2, y2, color):
        ax.annotate("", xy=(x2, y2), xytext=(x1, y1),
                    arrowprops=dict(arrowstyle="-|>", color=color, linewidth=1.5,
                                    shrinkA=1, shrinkB=1), zorder=1)

    box(0.5, 16.5, 15, 13, "Raw video", "frames + audio\n+ metadata", BLACK, WHITE)
    box(19, 25, 25, 16, "Quantitative channel",
        "all frames, cheap\nchange | statefulness\nscenes | motion | audio",
        BLUE, TINT["blue"])
    box(19, 3, 25, 16, "Candidate frontier",
        "starts | ends | changes\nlocal peaks | state probes\naudio peaks | anchors",
        BLUE, WHITE)
    box(48.5, 14, 18, 17, "Budgeted fusion\nselector",
        "salience\n+ temporal gain\n+ observability", YELLOW, TINT["yellow"])
    box(71, 25, 28.5, 16, "Qualitative channel",
        "selected evidence only\nsheets | detail frames\ntranscript | atoms",
        ORANGE, TINT["orange"])
    box(71, 3, 28.5, 16, "Grounded agent context",
        "cited packets + memory\nvalidated edit plan", GREEN, TINT["green"])

    arrow(16.2, 25.5, 18.6, 30.5, BLUE)
    arrow(16.2, 20.5, 18.6, 14.0, BLUE)
    arrow(44.4, 30.0, 48.1, 27.0, BLUE)
    arrow(44.4, 12.0, 48.1, 18.0, BLUE)
    arrow(66.9, 26.0, 70.6, 31.0, ORANGE)
    arrow(85.2, 24.6, 85.2, 19.4, GREEN)

    ax.text(31.5, 44.6, "every frame, low cost", ha="center", fontsize=8.9,
            color=BLUE, fontweight="bold")
    ax.text(85.2, 44.6, "few frames, high cost", ha="center", fontsize=8.9,
            color=ORANGE, fontweight="bold")
    fig.suptitle("Figure 2. Dual-channel evidence compilation", fontsize=13.8,
                 fontweight="bold", y=1.02)
    save(fig, figs, "fig02_architecture")


def fig06_frontier(runs: Runs, figs: Path) -> None:
    """The measured cost-fidelity frontier for both benchmarks."""
    panels = []
    if runs.event:
        panels.append(("Event needles (90s synthetic)",
                       selector_frame(runs.event, "event_recall")))
    if runs.task_short:
        panels.append(("Referred quiet states (88s synthetic)",
                       selector_frame(runs.task_short, "required_recall")))
    if not panels:
        return

    fig, axes = plt.subplots(1, len(panels), figsize=(FIG_W, 3.4), sharey=True)
    if len(panels) == 1:
        axes = [axes]
    families = (
        ("Raw baseline", RED, MARKERS[1]),
        ("Packaged baseline", GREEN, MARKERS[2]),
        ("Dense packaged stress", ORANGE, MARKERS[3]),
        ("Morphena", BLUE, MARKERS[0]),
    )
    seen = []
    for ax, (title, df) in zip(axes, panels):
        for fam, color, mk in families:
            sub = df[df["family"] == fam]
            if sub.empty:
                continue
            if fam not in seen:
                seen.append(fam)
            if fam == "Morphena":
                # Hollow ring so a coincident baseline underneath stays visible.
                ax.scatter(sub["tokens"], sub["utility"], s=175, facecolors="none",
                           edgecolors=color, marker=mk, linewidth=2.5, zorder=5)
            else:
                ax.scatter(sub["tokens"], sub["utility"], s=48, color=color, marker=mk,
                           edgecolor=WHITE, linewidth=0.9, zorder=3)
        ff = df[df["family"] == "Morphena"].iloc[0]
        ax.annotate("Morphena\n{:,} tokens".format(int(ff["tokens"])),
                    xy=(ff["tokens"], ff["utility"]), xytext=(16, -32),
                    textcoords="offset points", fontsize=9.1, color=BLUE,
                    fontweight="bold",
                    arrowprops=dict(arrowstyle="-", color=BLUE, linewidth=0.9))
        every = df[df["method"] == "every_frame_raw"]
        if not every.empty:
            r = every.iloc[0]
            ax.annotate("every frame\n{:,}".format(int(r["tokens"])),
                        xy=(r["tokens"], r["utility"]), xytext=(-12, -34),
                        textcoords="offset points", fontsize=9.1, color=RED, ha="right",
                        arrowprops=dict(arrowstyle="-", color=RED, linewidth=0.9))
        near = df[(df["family"] == "Packaged baseline")
                  & (abs(df["utility"] - ff["utility"]) < 0.02)
                  & (abs(df["tokens"] - ff["tokens"]) < 1)]
        if not near.empty:
            r = near.iloc[0]
            ax.annotate(pretty(r["method"]) + "\nsits on the same point",
                        xy=(r["tokens"], r["utility"]), xytext=(18, 22),
                        textcoords="offset points", fontsize=8.6, color=GREEN,
                        arrowprops=dict(arrowstyle="-", color=GREEN, linewidth=0.9))
        ax.set_xscale("log")
        log_ticks(ax)
        ax.set_title(title, fontsize=11.2)
        ax.set_ylim(-0.06, 1.24)
    axes[0].set_ylabel("evidence utility (fidelity proxy)")
    fig.supxlabel("representation cost (estimated input tokens, log)",
                  fontsize=11.3, y=0.03)
    handles = [Line2D([0], [0], marker=mk, color="none",
                      markerfacecolor="none" if fam == "Morphena" else color,
                      markeredgecolor=color,
                      markeredgewidth=2.2 if fam == "Morphena" else 0.9,
                      markersize=10 if fam == "Morphena" else 7, label=fam)
               for fam, color, mk in families if fam in seen]
    fig.legend(handles=handles, loc="lower center", bbox_to_anchor=(0.5, -0.08),
               ncol=len(handles), fontsize=9.8)
    fig.subplots_adjust(wspace=0.10, bottom=0.22)
    save(fig, figs, "fig06_frontier")


def fig03_fusion_timeline(runs: Runs, figs: Path) -> None:
    """Signals, audio peaks, and what the selector actually kept."""
    run = runs.rw_balanced
    kf, cov, aud = run["keyframes"], run["coverage"], run["audio"]
    if not (kf and cov):
        return
    frames = kf["keyframes"]
    times = np.array([f["timestamp_s"] for f in frames])
    change = np.array([f.get("change_score", 0.0) for f in frames])
    state = np.array([f.get("signals", {}).get("statefulness", 0.0) for f in frames])
    dur = cov.get("temporal_coverage", {}).get("duration_s") or float(times.max())

    fig, (ax, ax2) = plt.subplots(2, 1, figsize=(FIG_W, 4.3), sharex=True,
                                  gridspec_kw={"height_ratios": [3, 1.15]})
    ax.plot(times, change, "-", color=BLUE, linewidth=1.7, label="visual change score", zorder=3)
    ax.plot(times, state, "-", color=GREEN, linewidth=1.4, alpha=0.95,
            label="stable-state information", zorder=2)
    if aud and aud.get("peaks"):
        pt = [p.get("timestamp_s", p.get("time_s", 0.0)) for p in aud["peaks"]]
        ax.vlines(pt, 0, 1, color=ORANGE, linewidth=1.3, linestyle=(0, (3, 2)),
                  alpha=0.9, zorder=1, label=f"audio peaks ({len(pt)})")
    ax.set_ylabel("normalized score")
    ax.set_ylim(0, 1.42)
    ax.legend(loc="upper center", ncol=3, bbox_to_anchor=(0.5, 1.02))
    ax.set_title("Figure 3. Candidate fusion on the real-world clip")

    reasons = {}
    for f in frames:
        reasons.setdefault(f.get("reason", "other"), []).append(f["timestamp_s"])
    order = ["scene_start", "change_peak", "local_peak", "audio_peak",
             "state_probe", "coverage_anchor"]
    colors = {"scene_start": BLACK, "change_peak": BLUE, "local_peak": RED,
              "audio_peak": ORANGE, "state_probe": GREEN, "coverage_anchor": YELLOW}
    keys = [k for k in order if k in reasons] + [k for k in reasons if k not in order]
    for i, k in enumerate(keys):
        y = len(keys) - 1 - i
        ax2.plot(reasons[k], [y] * len(reasons[k]), MARKERS[i % len(MARKERS)],
                 color=colors.get(k, INK_SOFT), markersize=4.6,
                 markeredgecolor=WHITE, markeredgewidth=0.5)
    ax2.set_yticks(range(len(keys)))
    ax2.set_yticklabels([f"{k.replace('_', ' ')} ({len(reasons[k])})"
                         for k in keys][::-1], fontsize=9.1)
    ax2.set_ylim(-0.7, len(keys) - 0.3)
    ax2.set_xlabel("source time (s)")
    ax2.set_ylabel("selection reason")
    ax2.grid(axis="y", visible=False)
    ax2.set_xlim(-0.2, dur + 0.2)
    obs = cov["component_scores"]["state_observability_score"]
    note(ax2, f"Selector kept {len(frames)} frames. State observability {obs:.1f}/100, "
              f"coverage {cov['coverage_score']:.1f}/100, "
              f"max gap {cov['temporal_coverage']['max_gap_s']:.2f}s.")
    save(fig, figs, "fig03_fusion_timeline")


def fig04_hierarchy(runs: Runs, figs: Path) -> None:
    """Where the token budget goes across the three evidence levels."""
    tok = runs.rw_balanced["tokens"]
    if not tok:
        return
    p = tok["package"]
    fig, (ax, ax2) = plt.subplots(1, 2, figsize=(FIG_W, 3.3),
                                  gridspec_kw={"width_ratios": [1.25, 1]})

    levels = [
        (f"Level 1: contact sheets\n{p['contact_sheets']} sheets, "
         f"{p['grid_cols']}x{p['grid_rows']} cells", p["sheet_tokens"], BLUE),
        (f"Level 2: detail frames\n{p['detail_frames']} full-resolution crops",
         p["detail_tokens"], ORANGE),
        (f"Level 3: grounded text\ntimeline, atoms, citations", p["text_tokens"], GREEN),
    ]
    ys = np.arange(len(levels))[::-1]
    ax.barh(ys, [l[1] for l in levels], height=0.62,
            color=[l[2] for l in levels], edgecolor=WHITE, linewidth=2.0)
    for y, (label, val, color) in zip(ys, levels):
        ax.text(val + max(l[1] for l in levels) * 0.02, y, f"{val:,} tok",
                va="center", fontsize=9.8, color=color, fontweight="bold")
    ax.set_yticks(ys)
    ax.set_yticklabels([l[0] for l in levels], fontsize=9.5)
    ax.set_xlabel("estimated input tokens")
    ax.set_xlim(0, max(l[1] for l in levels) * 1.34)
    ax.grid(axis="y", visible=False)
    ax.set_title("Package composition", fontsize=11.6)

    base = tok["baselines"]
    names = ["every frame\n(raw singles)", "1 fps\n(raw singles)", "Morphena\npackage"]
    vals = [base["every_frame"]["tokens"], base["one_fps"]["tokens"], p["package_total_tokens"]]
    cols = [RED, ORANGE, BLUE]
    bars = ax2.bar(names, vals, color=cols, width=0.6, edgecolor=WHITE, linewidth=2.0)
    ax2.set_yscale("log")
    log_ticks(ax2, "y")
    for b, v in zip(bars, vals):
        ax2.text(b.get_x() + b.get_width() / 2, v * 1.16, f"{v:,}", ha="center",
                 fontsize=9.6, color=INK, fontweight="bold")
    ax2.set_ylabel("estimated input tokens (log)")
    ax2.set_ylim(top=max(vals) * 4)
    ax2.set_title(f"{tok['reduction_vs_every_frame']:.1f}x below the naive every-frame estimate",
                  fontsize=11.6)
    fig.suptitle("Figure 4. The hierarchical evidence package, measured", fontsize=13.8,
                 fontweight="bold", y=1.03)
    note(ax, "Real-world clip, balanced profile. Level 3 retrieval of an exact source frame "
             "costs nothing until an agent asks for it.")
    save(fig, figs, "fig04_hierarchy")


def fig05_protocol(figs: Path) -> None:
    """The evaluation protocol as a four-stage contract."""
    fig, ax = plt.subplots(figsize=(FIG_W, 1.85))
    ax.set_xlim(0, 100)
    ax.set_ylim(7, 25)
    ax.axis("off")
    stages = [
        ("Video + editing\nrequest q", "annotated decisive\nwindows", BLACK),
        ("Competing\nrepresentations", "equal stated\nbudget B", BLUE),
        ("Same agent,\nsame task", "locked prompt\nand model", ORANGE),
        ("Four measured\noutcomes", "cost | evidence recall\ncitation | preference", GREEN),
    ]
    w, gap = 20.0, 6.0
    for i, (title, sub, color) in enumerate(stages):
        x = 1.0 + i * (w + gap)
        ax.add_patch(mpatches.FancyBboxPatch(
            (x, 8), w, 16, boxstyle="round,pad=0.6,rounding_size=1.1",
            facecolor=WHITE, edgecolor=color, linewidth=1.7))
        ax.text(x + w / 2, 21.6, title, ha="center", va="top", fontsize=9.1,
                fontweight="bold", color=color, linespacing=1.35)
        ax.text(x + w / 2, 15.0, sub, ha="center", va="top", fontsize=7.9,
                color=INK_SOFT, linespacing=1.45)
        if i < len(stages) - 1:
            ax.annotate("", xy=(x + w + gap - 1.2, 16), xytext=(x + w + 1.2, 16),
                        arrowprops=dict(arrowstyle="-|>", color=INK_MUTED, linewidth=1.5))
    fig.suptitle("Figure 5. Evaluation protocol", fontsize=13.8, fontweight="bold", y=1.0)
    save(fig, figs, "fig05_protocol")


def fig07_event_benchmark(runs: Runs, figs: Path) -> None:
    if not runs.event:
        return
    df = selector_frame(runs.event, "event_recall").sort_values("utility_per_10k")
    fig, (ax, ax2) = plt.subplots(1, 2, figsize=(FIG_W, 3.9), sharey=True,
                                  gridspec_kw={"width_ratios": [1, 1]})
    ys = np.arange(len(df))
    cols = [role_color(n) for n in df["method"]]
    ax.barh(ys, df["recall"], color=cols, height=0.66, edgecolor=WHITE, linewidth=1.8)
    ax.set_yticks(ys)
    ax.set_yticklabels([pretty(n) for n in df["method"]], fontsize=9.4)
    ax.set_xlim(0, 1.19)
    ax.set_xlabel("event recall (12 sub-second needles)")
    ax.grid(axis="y", visible=False)
    for y, v in zip(ys, df["recall"]):
        ax.text(v + 0.025, y, f"{v:.2f}", va="center", fontsize=9.1, color=INK_SOFT)
    ax.set_title("What each method finds", fontsize=11.6)

    ax2.barh(ys, df["utility_per_10k"], color=cols, height=0.66, edgecolor=WHITE, linewidth=1.8)
    ax2.set_xscale("log")
    ax2.set_xlabel("utility per 10k tokens (log)")
    ax2.grid(axis="y", visible=False)
    for y, v in zip(ys, df["utility_per_10k"]):
        ax2.text(v * 1.12, y, f"{v:.4g}", va="center", fontsize=9.1, color=INK_SOFT)
    ax2.set_xlim(right=df["utility_per_10k"].max() * 6)
    ax2.set_title("What it costs to find it", fontsize=11.6)

    handles = [mpatches.Patch(color=c, label=l) for c, l in
               ((BLUE, "Morphena"), (RED, "Raw baseline"), (GREEN, "Packaged baseline"))]
    fig.legend(handles=handles, loc="lower center", bbox_to_anchor=(0.5, -0.06),
               ncol=3, fontsize=9.6)
    fig.subplots_adjust(bottom=0.16)
    fig.suptitle("Figure 7. Event-needle benchmark, all methods", fontsize=13.8,
                 fontweight="bold", y=1.0)
    note(ax, "Same source, same accounting rules. Recall alone hides cost, which is why the "
             "right panel is the one that decides the comparison.")
    save(fig, figs, "fig07_event_benchmark")


def fig08_task_benchmark(runs: Runs, figs: Path) -> None:
    task = runs.task_short
    if not task:
        return
    df = selector_frame(task, "required_recall")
    fig, ax = plt.subplots(figsize=(FIG_W, 3.9))
    for fam, color, mk in (
        ("Raw baseline", RED, MARKERS[1]),
        ("Packaged baseline", GREEN, MARKERS[2]),
        ("Dense packaged stress", ORANGE, MARKERS[3]),
        ("Morphena", BLUE, MARKERS[0]),
    ):
        sub = df[df["family"] == fam]
        if sub.empty:
            continue
        if fam == "Morphena":
            ax.scatter(sub["tokens"], sub["recall"], s=210, facecolors="none",
                       edgecolors=color, marker=mk, linewidth=2.6, zorder=5,
                       label=f"{fam} (n={len(sub)})")
        else:
            ax.scatter(sub["tokens"], sub["recall"], s=56, color=color, marker=mk,
                       edgecolor=WHITE, linewidth=1.0, zorder=3,
                       label=f"{fam} (n={len(sub)})")
    ff = df[df["family"] == "Morphena"].iloc[0]
    ax.annotate(f"Morphena storyboard\nrecall {ff['recall']:.2f} at {int(ff['tokens'])} tokens",
                xy=(ff["tokens"], ff["recall"]), xytext=(26, -40),
                textcoords="offset points", fontsize=9.4, color=BLUE, fontweight="bold",
                arrowprops=dict(arrowstyle="-|>", color=BLUE, linewidth=1.1))

    # The cheapest baseline that matches Morphena's recall, and by how much it costs more.
    tied = df[(df["family"] != "Morphena") & (df["recall"] >= ff["recall"] - 1e-9)]
    ratio_txt = ""
    if not tied.empty:
        r = tied.sort_values("tokens").iloc[0]
        ratio = r["tokens"] / max(ff["tokens"], 1)
        ax.annotate(f"cheapest baseline that also reaches recall {ff['recall']:.2f}:\n"
                    f"{pretty(r['method'])}, {int(r['tokens']):,} tokens",
                    xy=(r["tokens"], r["recall"]), xytext=(24, -46),
                    textcoords="offset points", fontsize=8.9, color=ORANGE, ha="left",
                    arrowprops=dict(arrowstyle="-|>", color=ORANGE, linewidth=1.0))
        ratio_txt = (f" The cheapest baseline that ties its recall costs {ratio:,.0f}x more "
                     "for the same answer.")
    ax.set_xscale("log")
    log_ticks(ax)
    ax.set_xlabel("representation cost (estimated input tokens, log)")
    ax.set_ylabel("required-state recall")
    ax.set_ylim(-0.08, 1.16)
    ax.set_xlim(ff["tokens"] * 0.55, df["tokens"].max() * 2.6)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.15), ncol=4, fontsize=9.4,
              handletextpad=0.5, columnspacing=1.4)
    ax.set_title("Figure 8. Quiet referred states hide from the biggest pixel change")
    note(ax, f"{len(df) - 1} baselines including phase-swept and dense uniform contact-sheet "
             f"adversaries.{ratio_txt}", y=-0.27)
    save(fig, figs, "fig08_task_benchmark")


def fig09_answerability(runs: Runs, figs: Path) -> None:
    a = runs.answer
    if not a:
        return
    pg = a["package_grounding"]
    fig, (ax, ax2) = plt.subplots(1, 2, figsize=(FIG_W, 3.0),
                                  gridspec_kw={"width_ratios": [1, 1]})
    labels = ["answer\naccuracy", "citation\nintegrity", "index\nintegrity"]
    vals = [pg["answer_accuracy"], pg["citation_integrity"], pg["package_index_integrity"]]
    cols = [BLUE, GREEN, ORANGE]
    bars = ax.bar(labels, vals, color=cols, width=0.56, edgecolor=WHITE, linewidth=2.0)
    targets = {g["name"]: g["target"] for g in a["gates"]}
    tgt = [targets.get("answer_accuracy", 0.95), targets.get("citation_integrity", 1.0),
           targets.get("package_index_integrity", 1.0)]
    for i, (b, v) in enumerate(zip(bars, vals)):
        ax.text(b.get_x() + b.get_width() / 2, v + 0.04, f"{v:.2f}", ha="center",
                fontsize=10.8, fontweight="bold", color=cols[i])
        ax.hlines(tgt[i], i - 0.30, i + 0.30, color=YELLOW, linewidth=2.0,
                  linestyle=(0, (2, 1.6)), zorder=5)
        ax.text(i, tgt[i] - 0.075, f"gate {tgt[i]:.2f}", ha="center", fontsize=7.8,
                color=YELLOW, fontweight="bold", zorder=6)
    ax.set_ylim(0, 1.22)
    ax.set_ylabel("score")
    ax.set_title(f"{pg['question_count']} referred visual questions", fontsize=11.2)

    lifts = [(g["name"].replace("lift_vs_best_", "").replace("_", " ")
              .replace("packaged existing", "best packaged")
              .replace("dense packaged stress", "best dense stress"), g["value"], g["target"])
             for g in a["gates"] if g["name"].startswith("lift_vs")]
    if lifts:
        ys = np.arange(len(lifts))[::-1]
        colors = [GREEN, ORANGE][: len(lifts)]
        ax2.barh(ys, [l[1] for l in lifts], color=colors, height=0.34,
                 edgecolor=WHITE, linewidth=1.6)
        for yy, l, c in zip(ys, lifts, colors):
            ax2.text(l[1] + 1.5, yy, f"{l[1]:.2f}x", va="center", fontsize=10.0,
                     fontweight="bold", color=c)
            ax2.vlines(l[2], yy - 0.22, yy + 0.22, color=YELLOW, linewidth=2.0,
                       linestyle=(0, (2, 1.6)), zorder=5)
            ax2.text(l[2], yy + 0.30, f"gate {l[2]:.0f}x", ha="center", fontsize=8.1,
                     color=YELLOW, fontweight="bold")
        ax2.set_yticks(ys)
        ax2.set_yticklabels([l[0] for l in lifts], fontsize=9.4)
        ax2.set_xlabel("utility-per-token lift (x)")
        ax2.set_xlim(0, max(l[1] for l in lifts) * 1.24)
        ax2.set_ylim(-0.55, len(lifts) - 0.35)
        ax2.grid(axis="y", visible=False)
        ax2.set_title("Lift against the strongest baselines", fontsize=11.2)
    fig.suptitle("Figure 9. The package answers from its own decoded pixels",
                 fontsize=13.8, fontweight="bold", y=1.02)
    fig.subplots_adjust(wspace=0.62)
    save(fig, figs, "fig09_answerability")


def fig10_real_world(runs: Runs, figs: Path) -> None:
    rows = []
    for label, run in (("balanced", runs.rw_balanced), ("forensic", runs.rw_forensic)):
        cov, tok, kf = run["coverage"], run["tokens"], run["keyframes"]
        if not (cov and tok and kf):
            continue
        rows.append({
            "profile": label,
            "keyframes": kf["keyframe_count"],
            "coverage": cov["coverage_score"],
            "readiness": cov["evidence_readiness_score"],
            "observability": cov["component_scores"]["state_observability_score"],
            "tokens": tok["package"]["package_total_tokens"],
            "every_frame_tokens": tok["baselines"]["every_frame"]["tokens"],
            "reduction": tok["reduction_vs_every_frame"],
        })
    if not rows:
        return
    df = pd.DataFrame(rows)

    fig, (ax, ax2) = plt.subplots(1, 2, figsize=(FIG_W, 3.2),
                                  gridspec_kw={"width_ratios": [1.05, 1]})

    # Horizontal bars: the score labels need room that vertical bars do not give.
    metrics = ["coverage", "readiness", "observability"]
    labels = ["coverage", "evidence readiness", "state observability"]
    y = np.arange(len(metrics))[::-1]
    height = 0.34
    for i, (_, r) in enumerate(df.iterrows()):
        off = (i - (len(df) - 1) / 2) * height
        color = BLUE if r["profile"] == "balanced" else ORANGE
        ax.barh(y - off, [r[m] for m in metrics], height=height * 0.9,
                color=color, edgecolor=WHITE, linewidth=1.6,
                label=f"{r['profile']} ({int(r['keyframes'])} keyframes)")
        for yy, m in zip(y - off, metrics):
            ax.text(r[m] + 1.5, yy, f"{r[m]:.1f}", va="center", fontsize=8.9,
                    color=color, fontweight="bold")
    ax.set_yticks(y)
    ax.set_yticklabels(labels, fontsize=10.0)
    ax.set_xlabel("score / 100")
    ax.set_xlim(0, 118)
    ax.grid(axis="y", visible=False)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.2), ncol=1, fontsize=9.6)
    ax.set_title("Fidelity proxies on one real clip", fontsize=11.2)

    offsets = {"balanced": (26, -34), "forensic": (0, 24)}
    for i, (_, r) in enumerate(df.iterrows()):
        color = BLUE if r["profile"] == "balanced" else ORANGE
        ax2.scatter(r["tokens"], r["observability"], s=150, color=color,
                    marker=MARKERS[i], edgecolor=WHITE, linewidth=1.2, zorder=4)
        ax2.annotate("{}\n{:,} tokens, {:.1f}x under raw".format(
                        r["profile"], int(r["tokens"]), r["reduction"]),
                     xy=(r["tokens"], r["observability"]), xytext=offsets[r["profile"]],
                     textcoords="offset points", ha="center", fontsize=8.6,
                     color=color, fontweight="bold")
    ev = df["every_frame_tokens"].iloc[0]
    ax2.axvline(ev, color=RED, linewidth=1.4, linestyle=(0, (4, 2)))
    ax2.text(ev * 0.88, 70, "naive every-frame\n{:,} tokens".format(int(ev)), color=RED,
             fontsize=8.6, ha="right", rotation=90, va="center")
    ax2.set_xscale("log")
    log_ticks(ax2)
    ax2.set_xlabel("package cost (tokens, log)")
    ax2.set_ylabel("state observability / 100")
    ax2.set_ylim(55, 112)
    ax2.set_xlim(df["tokens"].min() * 0.3, ev * 3.0)
    ax2.set_title("Buying observability with budget", fontsize=11.2)
    fig.suptitle("Figure 10. One real-world clip, two deliberate operating points",
                 fontsize=13.8, fontweight="bold", y=1.02)
    fig.subplots_adjust(wspace=0.40)
    save(fig, figs, "fig10_real_world")
    return df


def fig13_gates(runs: Runs, figs: Path) -> None:
    frames = []
    for label, rep in (("event needles", runs.event),
                       ("referred states (short)", runs.task_short),
                       ("referred states (long)", runs.task_long),
                       ("answerability", runs.answer)):
        if not rep:
            continue
        g = gates_frame(rep)
        g = g[g["gate"].str.contains("lift")]
        g["benchmark"] = label
        frames.append(g)
    if not frames:
        return
    df = pd.concat(frames, ignore_index=True).sort_values("value")
    fig, ax = plt.subplots(figsize=(FIG_W, 4.2))
    ys = np.arange(len(df))
    colmap = {"event needles": BLUE, "referred states (short)": GREEN,
              "referred states (long)": ORANGE, "answerability": RED}
    cols = [colmap[b] for b in df["benchmark"]]
    ax.barh(ys, df["value"], color=cols, height=0.62, edgecolor=WHITE, linewidth=1.6)
    for y, (_, r) in zip(ys, df.iterrows()):
        ax.text(r["value"] * 1.08, y, f"{r['value']:,.2f}x", va="center",
                fontsize=9.1, color=INK, fontweight="bold")
        ax.vlines(r["target"], y - 0.34, y + 0.34, color=YELLOW, linewidth=2.2,
                  linestyle=(0, (2, 1.6)), zorder=6)
    ax.set_yticks(ys)
    ax.set_yticklabels([g.replace("lift_vs_", "").replace("efficiency_lift_vs_", "")
                        .replace("_", " ") for g in df["gate"]], fontsize=9.1)
    ax.set_xscale("log")
    log_ticks(ax)
    ax.set_xlabel("reported utility-per-token lift against the named baseline (log)")
    ax.set_xlim(right=df["value"].max() * 5)
    ax.grid(axis="y", visible=False)
    handles = [mpatches.Patch(color=c, label=l) for l, c in colmap.items()
               if l in set(df["benchmark"])]
    handles.append(Line2D([0], [0], color=YELLOW, linewidth=2.2, linestyle=(0, (2, 1.6)),
                          label="regression gate threshold"))
    ax.legend(handles=handles, loc="lower right")
    ax.set_title("Figure 13. Internal lift ratios, with the gate each one has to clear")
    note(ax, "Internal, controlled, synthetic. Each ratio is meaningful only against its named "
             "baseline under that benchmark's accounting rules.")
    save(fig, figs, "fig13_gates")
    return df


def fig11_selection_mix(runs: Runs, figs: Path) -> None:
    run = runs.rw_balanced
    kf, cov = run["keyframes"], run["coverage"]
    if not (kf and cov):
        return
    audit = cov.get("selection_audit", {})
    counts = audit.get("reason_counts", {})
    if not counts:
        return
    fig, (ax, ax2) = plt.subplots(1, 2, figsize=(FIG_W, 2.7),
                                  gridspec_kw={"width_ratios": [1.15, 1]})
    order = ["scene_start", "change_peak", "local_peak", "audio_peak",
             "state_probe", "coverage_anchor"]
    keys = [k for k in order if k in counts] + [k for k in counts if k not in order]
    colors = {"scene_start": BLACK, "change_peak": BLUE, "local_peak": RED,
              "audio_peak": ORANGE, "state_probe": GREEN, "coverage_anchor": YELLOW}
    left = 0.0
    total = sum(counts.values())
    for k in keys:
        v = counts[k]
        ax.barh([0], [v], left=left, height=0.42, color=colors.get(k, INK_MUTED),
                edgecolor=WHITE, linewidth=2.0)
        if v / total > 0.06:
            ax.text(left + v / 2, 0, str(v), ha="center", va="center",
                    color=WHITE, fontsize=10.0, fontweight="bold")
        left += v
    ax.set_xlim(0, total)
    ax.set_ylim(-0.32, 0.42)
    ax.set_yticks([])
    ax.set_xlabel(f"selected frames ({total} total)")
    ax.grid(visible=False)
    ax.legend(handles=[mpatches.Patch(color=colors.get(k, INK_MUTED),
                                      label=f"{k.replace('_', ' ')} ({counts[k]})")
                       for k in keys], loc="upper center",
              bbox_to_anchor=(0.5, -0.32), ncol=3)
    ax.set_title("No single policy carries the selection", fontsize=11.6)

    gaps = np.diff(sorted(f["timestamp_s"] for f in kf["keyframes"]))
    ax2.hist(gaps, bins=min(18, max(6, len(gaps) // 3)), color=BLUE,
             edgecolor=WHITE, linewidth=1.4)
    tc = cov["temporal_coverage"]
    for val, color, label in ((tc["mean_gap_s"], GREEN, f"mean {tc['mean_gap_s']:.2f}s"),
                              (tc["p95_gap_s"], ORANGE, f"p95 {tc['p95_gap_s']:.2f}s"),
                              (tc["max_gap_s"], RED, f"max {tc['max_gap_s']:.2f}s")):
        ax2.axvline(val, color=color, linewidth=1.7, linestyle=(0, (3, 2)), label=label)
    ax2.set_xlabel("gap between selected frames (s)")
    ax2.set_ylabel("count")
    ax2.legend(loc="upper right")
    ax2.set_title("Sampling is uneven on purpose", fontsize=11.6)
    fig.suptitle("Figure 11. How the budget was actually spent", fontsize=13.8,
                 fontweight="bold", y=1.03)
    fig.subplots_adjust(wspace=0.34)
    save(fig, figs, "fig11_selection_mix")


def fig12_math_regression(runs: Runs, figs: Path) -> None:
    m = runs.math
    if not m:
        return
    tests = m.get("tests", [])
    failures = set(m.get("failures", []) or [])
    if not tests:
        return
    # Two columns: the longest check name does not fit in three at a legible size.
    cols = 2
    rows = math.ceil(len(tests) / cols)
    fig, ax = plt.subplots(figsize=(FIG_W, 0.245 * rows + 0.7))
    ax.set_xlim(0, cols)
    ax.set_ylim(0, rows)
    ax.axis("off")
    for i, t in enumerate(tests):
        c, r = i % cols, rows - 1 - i // cols
        ok = t not in failures
        color = GREEN if ok else RED
        ax.add_patch(mpatches.Rectangle((c + 0.015, r + 0.22), 0.075, 0.5,
                                        facecolor=color, edgecolor="none"))
        ax.text(c + 0.115, r + 0.47, t.replace("test_", "").replace("_", " "),
                fontsize=8.1, va="center", color=INK)
    n_ok = len(tests) - len(failures)
    ax.set_title(f"{n_ok} of {len(tests)} closed-form checks pass",
                 fontsize=12.0, pad=10)
    save(fig, figs, "fig12_math_regression")


# --------------------------------------------------------------------------
# web bundle
# --------------------------------------------------------------------------


def build_web(out: Path, figs: Path, tables: Path, summary: dict) -> None:
    web = out / "web"
    (web / "figures").mkdir(parents=True, exist_ok=True)
    (web / "data").mkdir(parents=True, exist_ok=True)
    for f in sorted(figs.glob("*")):
        shutil.copy2(f, web / "figures" / f.name)
    for f in sorted(tables.glob("*.csv")):
        shutil.copy2(f, web / "data" / f.name)
    (web / "data" / "summary.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8")

    names = sorted({f.stem for f in figs.glob("*.svg")})
    caps = paper_captions(out.parent / "morphena-theoretical-paper.md")
    (web / "data" / "captions.json").write_text(
        json.dumps(caps, indent=2), encoding="utf-8")
    cards = "\n".join(
        f"""      <figure class="card">
        <a href="figures/{n}.png" target="_blank" rel="noopener">
          <img src="figures/{n}.svg" alt="{caps.get(n, n)}" loading="lazy">
        </a>
        <figcaption>
          <span class="cap">{caption_html(caps.get(n, n.replace('_', ' ')))}</span>
          <span class="dl"><a href="figures/{n}.svg">SVG</a> &middot; <a href="figures/{n}.png">PNG</a></span>
        </figcaption>
      </figure>"""
        for n in names
    )
    html = f"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Morphena paper figures</title>
<style>
  :root {{
    --blue: {BLUE}; --red: {RED}; --green: {GREEN};
    --orange: {ORANGE}; --yellow: {YELLOW}; --ink: {INK};
    --muted: {INK_MUTED}; --line: {GRID}; --bg: {WHITE};
  }}
  * {{ box-sizing: border-box; }}
  body {{ margin: 0; background: var(--bg); color: var(--ink);
         font: 15px/1.6 "Helvetica Neue", Arial, sans-serif; }}
  .wrap {{ max-width: 1120px; margin: 0 auto; padding: 48px 24px 80px; }}
  header {{ border-bottom: 3px solid var(--ink); padding-bottom: 20px; margin-bottom: 34px; }}
  h1 {{ font-size: 28px; margin: 0 0 8px; letter-spacing: -0.02em; }}
  .sub {{ color: var(--muted); font-size: 14px; margin: 0; }}
  .rule {{ display: flex; height: 6px; margin: 18px 0 0; }}
  .rule i {{ flex: 1; }}
  .stats {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(160px, 1fr));
            gap: 14px; margin: 0 0 40px; }}
  .stat {{ border: 1px solid var(--line); border-left: 4px solid var(--blue);
           padding: 14px 16px; }}
  .stat b {{ display: block; font-size: 24px; letter-spacing: -0.02em; }}
  .stat span {{ color: var(--muted); font-size: 12px; text-transform: uppercase;
                letter-spacing: 0.06em; }}
  .grid {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(440px, 1fr));
           gap: 26px; }}
  .card {{ margin: 0; border: 1px solid var(--line); background: #fff; }}
  .card img {{ width: 100%; height: auto; display: block; }}
  figcaption {{ padding: 11px 15px; border-top: 1px solid var(--line);
                font-size: 12.5px; line-height: 1.45; }}
  .cap {{ display: block; color: var(--ink); }}
  .cap b {{ color: var(--blue); }}
  .dl {{ display: block; margin-top: 7px; font-size: 11.5px; color: var(--muted); }}
  .dl a {{ color: var(--blue); text-decoration: none; }}
  .dl a:hover {{ text-decoration: underline; }}
  h2 {{ font-size: 18px; margin: 46px 0 14px; }}
  ul.files {{ padding-left: 18px; }}
  ul.files a {{ color: var(--blue); }}
  footer {{ margin-top: 54px; padding-top: 18px; border-top: 1px solid var(--line);
            color: var(--muted); font-size: 12.5px; }}
  @media (max-width: 720px) {{ .grid {{ grid-template-columns: 1fr; }} }}
</style>
</head>
<body>
<div class="wrap">
  <header>
    <h1>Morphena: dual-channel evidence compilation</h1>
    <p class="sub">Figure and data bundle for the theoretical paper. All values are internal,
    controlled measurements produced by the runs listed at the bottom of this page.</p>
    <div class="rule">
      <i style="background:var(--blue)"></i><i style="background:var(--red)"></i>
      <i style="background:var(--yellow)"></i><i style="background:var(--green)"></i>
      <i style="background:var(--orange)"></i><i style="background:var(--ink)"></i>
    </div>
  </header>
  <section class="stats">
{stat_cards(summary)}
  </section>
  <div class="grid">
{cards}
  </div>
  <h2>The paper</h2>
  <ul class="files">
    <li><a href="Morphena-theoretical-paper.pdf">Morphena-theoretical-paper.pdf</a>
      &mdash; the full typeset paper, figures and tables included</li>
  </ul>
  <h2>Raw data</h2>
  <ul class="files">
{data_links(tables)}
    <li><a href="data/summary.json">summary.json</a></li>
    <li><a href="data/captions.json">captions.json</a></li>
  </ul>
  <footer>
    Figures are 300dpi PNG and vector SVG on a white background, restricted to blue, red,
    yellow, green, orange, black and white. Regenerate with
    <code>python docs/research-paper/experiments/analyze.py</code>.
  </footer>
</div>
</body>
</html>
"""
    (web / "index.html").write_text(html, encoding="utf-8")
    print(f"  wrote web bundle -> {web}")


def paper_captions(md_path: Path) -> dict[str, str]:
    """Read figure captions straight out of the paper so the two cannot drift."""
    if not md_path.exists():
        return {}
    md = md_path.read_text(encoding="utf-8")
    out = {}
    for m in re.finditer(r"!\[([^\]]+)\]\(experiments/results/figures/([A-Za-z0-9_]+)\.svg\)", md):
        out[m.group(2)] = " ".join(m.group(1).split())
    return out


def caption_html(text: str) -> str:
    m = re.match(r"^(Figure\s+\d+\.)\s*(.*)$", text)
    if m:
        return f"<b>{m.group(1)}</b> {m.group(2)}"
    return text


def stat_cards(summary: dict) -> str:
    mt, mf = summary.get("math_tests"), summary.get("math_failures", 0)
    picks = [
        ("event recall", fmt_stat(summary.get("event_recall"))),
        ("required-state recall", fmt_stat(summary.get("task_required_recall"))),
        ("answer accuracy", fmt_stat(summary.get("answer_accuracy"))),
        ("citation integrity", fmt_stat(summary.get("citation_integrity"))),
        ("package tokens", f"{summary['task_package_tokens']:,}"
         if summary.get("task_package_tokens") else None),
        ("regression checks pass", f"{mt - mf}/{mt}" if mt else None),
    ]
    out = []
    colors = [BLUE, RED, GREEN, ORANGE, YELLOW, INK]
    for i, (label, val) in enumerate(picks):
        if val is None:
            continue
        out.append(f'    <div class="stat" style="border-left-color:{colors[i % len(colors)]}">'
                   f'<b>{val}</b><span>{label}</span></div>')
    return "\n".join(out)


def fmt_stat(v) -> str | None:
    return None if v is None else f"{float(v):.2f}"


def data_links(tables: Path) -> str:
    return "\n".join(f'    <li><a href="data/{f.name}">{f.name}</a></li>'
                     for f in sorted(tables.glob("*.csv")))


# --------------------------------------------------------------------------
# main
# --------------------------------------------------------------------------


def main() -> int:
    ap = argparse.ArgumentParser()
    here = Path(__file__).resolve().parent
    pkg = here.parent  # experiments/ -- analyze.py lives in experiments/code/
    ap.add_argument("--raw", default=str(pkg / "raw"))
    ap.add_argument("--out", default=str(pkg))
    args = ap.parse_args()

    raw = Path(args.raw)
    out = Path(args.out)
    figs = out / "results" / "figures"
    tables = out / "results" / "tables"
    runs = Runs(raw)

    print("[analyze] tables")
    summary: dict = {}

    if runs.event:
        df = selector_frame(runs.event, "event_recall")
        write_table(df, tables, "t1_event_benchmark",
                    "Event-needle benchmark: every method, same source and accounting")
        write_table(gates_frame(runs.event), tables, "t2_event_gates",
                    "Event-needle benchmark regression gates")
        ff = df[df["family"] == "Morphena"].iloc[0]
        summary["event_recall"] = float(ff["recall"])
        summary["event_tokens"] = int(ff["tokens"])
        summary["event_utility_per_10k"] = float(ff["utility_per_10k"])
        q = runs.event["frameforge_quality"]
        summary["event_observability"] = q["state_observability_score"]

    for key, rep, label in (("short", runs.task_short, "short"),
                            ("long", runs.task_long, "long-sparse")):
        if not rep:
            continue
        df = selector_frame(rep, "required_recall")
        write_table(df, tables, f"t3_task_benchmark_{key}",
                    f"Referred-state storyboard benchmark ({label}): all methods")
        write_table(gates_frame(rep), tables, f"t4_task_gates_{key}",
                    f"Referred-state storyboard benchmark ({label}): regression gates")
        if key == "short":
            ff = df[df["family"] == "Morphena"].iloc[0]
            summary["task_required_recall"] = float(ff["recall"])
            summary["task_package_tokens"] = int(ff["tokens"])

    if runs.answer:
        pg = runs.answer["package_grounding"]
        write_table(pd.DataFrame([pg["package_index"] | {
            "answer_accuracy": pg["answer_accuracy"],
            "citation_integrity": pg["citation_integrity"],
            "package_index_integrity": pg["package_index_integrity"],
            "questions": pg["question_count"],
        }]).drop(columns=["missing_ids", "extra_ids", "duplicate_ids", "sheet_errors"],
                 errors="ignore"),
            tables, "t5_answerability",
            "Package-grounded answerability on decoded contact-sheet pixels")
        qdf = pd.DataFrame([{
            "question_id": q["question_id"],
            "scene": q["scene_index"],
            "expected": q["expected_answer"],
            "decoded": (q.get("answer") or {}).get("decoded_role", ""),
            "keyframe": (q.get("answer") or {}).get("keyframe_id", ""),
            "citation": (q.get("answer") or {}).get("citation", ""),
            "cited": bool((q.get("answer") or {}).get("citation_present", False)),
        } for q in runs.answer.get("questions", [])])
        if not qdf.empty:
            write_table(qdf, tables, "t6_answerability_questions",
                        "Every referred visual question, its decoded answer and citation")
        write_table(gates_frame(runs.answer), tables, "t7_answerability_gates",
                    "Answerability regression gates")
        summary["answer_accuracy"] = pg["answer_accuracy"]
        summary["citation_integrity"] = pg["citation_integrity"]
        summary["package_index_integrity"] = pg["package_index_integrity"]
        summary["answer_questions"] = pg["question_count"]

    if runs.math:
        tests = runs.math.get("tests", [])
        fails = runs.math.get("failures", []) or []
        write_table(pd.DataFrame([{"check": t, "passed": t not in set(fails)} for t in tests]),
                    tables, "t8_math_regression",
                    "Closed-form regression checks on the paper's formulas")
        summary["math_tests"] = len(tests)
        summary["math_failures"] = len(fails)
        summary["math_ok"] = bool(runs.math.get("ok"))

    print("[analyze] figures")
    fig01_sampling_problem(runs, figs)
    fig02_architecture(figs)
    fig06_frontier(runs, figs)
    fig03_fusion_timeline(runs, figs)
    fig04_hierarchy(runs, figs)
    fig05_protocol(figs)
    fig07_event_benchmark(runs, figs)
    fig08_task_benchmark(runs, figs)
    fig09_answerability(runs, figs)
    rw = fig10_real_world(runs, figs)
    gates = fig13_gates(runs, figs)
    fig11_selection_mix(runs, figs)
    fig12_math_regression(runs, figs)

    if rw is not None and not rw.empty:
        write_table(rw, tables, "t9_real_world",
                    "Real-world clip under two selection profiles")
        b = rw[rw["profile"] == "balanced"]
        if not b.empty:
            r = b.iloc[0]
            summary["rw_keyframes"] = int(r["keyframes"])
            summary["rw_coverage"] = float(r["coverage"])
            summary["rw_observability"] = float(r["observability"])
            summary["rw_reduction"] = float(r["reduction"])
    if gates is not None and not gates.empty:
        write_table(gates, tables, "t10_all_lift_gates",
                    "Every reported lift ratio and the gate it has to clear")

    (out / "results" / "summary.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8")
    build_web(out, figs, tables, summary)
    print(f"[analyze] done. {len(list(figs.glob('*.png')))} figures, "
          f"{len(list(tables.glob('*.csv')))} tables.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
