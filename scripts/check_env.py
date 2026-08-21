#!/usr/bin/env python3
"""
check_env.py - Verify the Morphena runtime and report what is available.

Prints a clear capability table so the orchestrator knows which flags are safe
to use. Exit code 0 if the *required* core (Python + ffmpeg + numpy + opencv) is
present; nonzero only if a hard requirement is missing. Optional layers
(embeddings, Whisper, OCR, local ONNX object models) being absent is reported,
not fatal - the pipeline degrades.
"""

from __future__ import annotations

from pathlib import Path
import shutil
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
from lib.common import maybe_reexec_venv  # noqa: E402

maybe_reexec_venv(__file__)


def have_module(name: str) -> bool:
    try:
        __import__(name)
        return True
    except Exception:
        return False


def main() -> int:
    print("Morphena environment check")
    print("-" * 40)

    required_bins = {"ffmpeg": shutil.which("ffmpeg"), "ffprobe": shutil.which("ffprobe")}
    required_mods = {"numpy": have_module("numpy"), "cv2 (opencv)": have_module("cv2"),
                     "PIL (pillow)": have_module("PIL")}

    optional = {
        "torch": have_module("torch"),
        "open_clip (CLIP/SigLIP)": have_module("open_clip"),
        "timm (DINOv2)": have_module("timm"),
        "openai-whisper": have_module("whisper"),
        "faster-whisper": have_module("faster_whisper"),
        "scenedetect (PySceneDetect)": have_module("scenedetect"),
    }
    whisper_cpp = shutil.which("whisper-cli") or shutil.which("main")
    tesseract = shutil.which("tesseract")

    print("REQUIRED:")
    ok = True
    for k, v in {**required_bins, **required_mods}.items():
        status = "OK" if v else "MISSING"
        if not v:
            ok = False
        print(f"  [{status:7}] {k}")

    print("OPTIONAL (pipeline degrades gracefully if missing):")
    for k, v in optional.items():
        print(f"  [{'OK' if v else 'absent':7}] {k}")
    print(f"  [{'OK' if whisper_cpp else 'absent':7}] whisper.cpp binary")
    print(f"  [{'OK' if tesseract else 'absent':7}] tesseract OCR binary")

    print("-" * 40)
    if not ok:
        print("RESULT: core requirements missing. Run the install script:")
        print("  bash \"${CLAUDE_PLUGIN_ROOT}/scripts/install.sh\"")
        return 1

    caps = []
    caps.append("scene detection: " + ("PySceneDetect" if optional["scenedetect (PySceneDetect)"] else "histogram fallback"))
    if optional["torch"] and optional["open_clip (CLIP/SigLIP)"]:
        caps.append("embeddings: clip/siglip available")
    elif optional["timm (DINOv2)"]:
        caps.append("embeddings: dino available")
    else:
        caps.append("embeddings: perceptual-hash fallback only (use --embed none)")
    if whisper_cpp:
        caps.append("transcript: whisper.cpp")
    elif optional["openai-whisper"] or optional["faster-whisper"]:
        caps.append("transcript: python whisper")
    else:
        caps.append("transcript: unavailable (use --no-transcript)")
    caps.append("detail dossier: OpenCV/NumPy atoms" + (" + Tesseract OCR" if tesseract else " (OCR unavailable)"))
    caps.append("audio profile: ffmpeg streaming PCM")
    caps.append("object probes: optional OpenCV-DNN ONNX via --onnx-model/--onnx-classes")

    print("RESULT: core OK. Capabilities:")
    for c in caps:
        print(f"  - {c}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
