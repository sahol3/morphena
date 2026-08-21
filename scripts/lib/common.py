"""
Morphena shared utilities.

Common helpers used across the pipeline scripts: ffprobe metadata,
token math for Claude image inputs, JSON sidecar IO, and path handling.

Nothing in here imports heavy ML libs at module load. Heavy imports
(torch, open_clip, cv2) are done lazily inside the scripts that need them,
so a user who only wants scene detection never pays the torch import cost.
"""

from __future__ import annotations

import json
import math
import os
import shutil
import subprocess
import sys
from dataclasses import dataclass, asdict
from pathlib import Path
from typing import Any


# ----------------------------------------------------------------------------
# Runtime bootstrap
# ----------------------------------------------------------------------------
def maybe_reexec_venv(script_path: str | Path) -> None:
    """Re-run a CLI script with the plugin venv Python when it exists.

    Claude Code slash commands are usually written as simple `python script.py`
    snippets. The installer, however, keeps Morphena's dependencies isolated in
    `.venv`. This helper bridges those two facts: any entry script can import it
    before touching optional/heavy deps, and it will transparently re-exec inside
    the venv on macOS/Linux/Windows.
    """
    if os.environ.get("FRAMEFORGE_NO_VENV_REEXEC"):
        return

    script = Path(script_path).resolve()
    try:
        plugin_root = script.parents[1]
    except IndexError:
        return

    candidates = [
        plugin_root / ".venv" / "Scripts" / "python.exe",
        plugin_root / ".venv" / "Scripts" / "python",
        plugin_root / ".venv" / "bin" / "python",
    ]

    current = Path(sys.executable).resolve()
    for candidate in candidates:
        if not candidate.exists():
            continue
        target = candidate.resolve()
        if current == target:
            return
        env = os.environ.copy()
        env["FRAMEFORGE_VENV"] = str(target.parent.parent)
        completed = subprocess.run(
            [str(target), str(script), *sys.argv[1:]],
            env=env,
        )
        raise SystemExit(completed.returncode)


# ----------------------------------------------------------------------------
# Token math for Claude image inputs
# ----------------------------------------------------------------------------
# Claude counts images as 28x28 visual-token patches. Oversized images are
# downscaled before patching so they fit the model's resolution tier. Defaults
# below match the standard tier; high-resolution Claude Opus/Fable/Mythos models
# can use the "high" tier where fidelity matters.

PATCH_SIZE = 28
VISION_TIERS = {
    "standard": {"max_edge": 1568, "max_tokens": 1568},
    "high": {"max_edge": 2576, "max_tokens": 4784},
}


def vision_tier_limits(tier: str = "standard") -> dict[str, int]:
    """Return Claude vision size/token limits for a named resolution tier."""
    key = str(tier or "standard").lower()
    if key in {"hi", "high-res", "high_resolution", "opus"}:
        key = "high"
    if key not in VISION_TIERS:
        raise ValueError(f"unknown vision tier: {tier}")
    return VISION_TIERS[key]


def count_image_tokens(width: int, height: int) -> int:
    """Visual tokens consumed by an already-sized image."""
    return math.ceil(width / PATCH_SIZE) * math.ceil(height / PATCH_SIZE)


def resized_image_size(width: int, height: int, tier: str = "standard") -> tuple[int, int]:
    """Largest aspect-preserving Claude-visible size for an image.

    Mirrors Anthropic's reference algorithm: satisfy both the edge limit and the
    visual-token budget, then Claude pads to patch boundaries internally.
    """
    limits = vision_tier_limits(tier)
    max_edge = limits["max_edge"]
    max_tokens = limits["max_tokens"]

    def fits(w: int, h: int) -> bool:
        return (
            math.ceil(w / PATCH_SIZE) * PATCH_SIZE <= max_edge
            and math.ceil(h / PATCH_SIZE) * PATCH_SIZE <= max_edge
            and count_image_tokens(w, h) <= max_tokens
        )

    width = max(1, int(width))
    height = max(1, int(height))
    if fits(width, height):
        return width, height
    if height > width:
        resized_h, resized_w = resized_image_size(height, width, tier)
        return resized_w, resized_h

    aspect_ratio = width / height
    lo, hi = 1, width
    while lo + 1 < hi:
        mid = (lo + hi) // 2
        candidate_h = max(round(mid / aspect_ratio), 1)
        if fits(mid, candidate_h):
            lo = mid
        else:
            hi = mid
    return lo, max(round(lo / aspect_ratio), 1)


def image_tokens(width: int, height: int, tier: str = "standard") -> int:
    """Estimate Claude visual tokens for one image at the given pixel size."""
    resized_w, resized_h = resized_image_size(width, height, tier)
    return count_image_tokens(resized_w, resized_h)


def grid_tokens(cols: int, rows: int, cell_w: int, cell_h: int, tier: str = "standard") -> int:
    """Token cost of a single contact-sheet image holding cols*rows frames.

    A grid is just one image, so the whole point is that it costs one image's
    worth of tokens regardless of how many cells it carries. The catch is
    resolution: pack too many cells and each frame loses detail. The planner
    uses this to trade cell count against per-cell legibility.
    """
    return image_tokens(cols * cell_w, rows * cell_h, tier=tier)


# ----------------------------------------------------------------------------
# ffprobe / ffmpeg metadata
# ----------------------------------------------------------------------------
@dataclass
class VideoMeta:
    path: str
    duration_s: float
    fps: float
    width: int
    height: int
    n_frames: int
    has_audio: bool
    codec: str

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def require_binary(name: str) -> str:
    """Return the resolved path to a required binary or raise a clear error."""
    found = shutil.which(name)
    if not found:
        raise RuntimeError(
            f"Required binary '{name}' not found on PATH. "
            f"Install it first (see the plugin install script)."
        )
    return found


def probe_video(path: str | Path) -> VideoMeta:
    """Read video metadata via ffprobe. Raises if the file is unreadable."""
    path = str(path)
    require_binary("ffprobe")

    cmd = [
        "ffprobe", "-v", "error",
        "-print_format", "json",
        "-show_format", "-show_streams",
        path,
    ]
    out = subprocess.run(cmd, capture_output=True, text=True, check=True)
    data = json.loads(out.stdout)

    vstream = next(
        (s for s in data.get("streams", []) if s.get("codec_type") == "video"),
        None,
    )
    if vstream is None:
        raise RuntimeError(f"No video stream found in {path}")

    has_audio = any(
        s.get("codec_type") == "audio" for s in data.get("streams", [])
    )

    # fps comes as a fraction string like "30000/1001". ffprobe reports
    # avg_frame_rate="0/0" on VFR/duration-less streams; that string is truthy,
    # so fall back on the parsed VALUE, not the raw string.
    fps = _parse_fraction(vstream.get("avg_frame_rate") or "0/1")
    if fps <= 0.0:
        fps = _parse_fraction(vstream.get("r_frame_rate") or "0/1")

    duration = float(data.get("format", {}).get("duration", 0.0) or 0.0)
    if duration <= 0.0:
        # Fragmented MP4 / TS / piped inputs often omit format.duration but
        # carry a per-stream duration.
        try:
            duration = float(vstream.get("duration", 0.0) or 0.0)
        except (TypeError, ValueError):
            duration = 0.0
    width = int(vstream.get("width", 0))
    height = int(vstream.get("height", 0))

    n_frames = vstream.get("nb_frames")
    if n_frames in (None, "N/A", "0"):
        n_frames = int(duration * fps) if duration and fps else 0
    else:
        n_frames = int(n_frames)

    if fps <= 0.0 and n_frames and duration > 0.0:
        fps = n_frames / duration

    return VideoMeta(
        path=path,
        duration_s=duration,
        fps=fps,
        width=width,
        height=height,
        n_frames=n_frames,
        has_audio=has_audio,
        codec=vstream.get("codec_name", "unknown"),
    )


def _parse_fraction(frac: str) -> float:
    try:
        if "/" in frac:
            num, den = frac.split("/")
            den_f = float(den)
            return float(num) / den_f if den_f else 0.0
        return float(frac)
    except (ValueError, ZeroDivisionError):
        return 0.0


# ----------------------------------------------------------------------------
# JSON sidecar IO
# ----------------------------------------------------------------------------
def write_json(obj: Any, path: str | Path) -> None:
    """Atomic JSON write: a crash mid-write must never leave a truncated
    sidecar, because agent rehydration reads these files across sessions."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=2, ensure_ascii=False)
    os.replace(tmp, path)


def read_json(path: str | Path) -> Any:
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def ensure_dir(path: str | Path) -> Path:
    p = Path(path)
    p.mkdir(parents=True, exist_ok=True)
    return p


def hhmmss(seconds: float) -> str:
    """Format seconds as HH:MM:SS.mmm for transcript/timeline alignment."""
    total_ms = max(0, int(round(seconds * 1000)))
    s, ms = divmod(total_ms, 1000)
    h, rem = divmod(s, 3600)
    m, sec = divmod(rem, 60)
    return f"{h:02d}:{m:02d}:{sec:02d}.{ms:03d}"
