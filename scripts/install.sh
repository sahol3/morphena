#!/usr/bin/env bash
#
# install.sh - Auto-install Morphena as a Claude Code plugin and set up deps.
#
# What it does:
#   1. Resolves this plugin's own directory (works regardless of where it's run).
#   2. Installs it as a local Claude Code skills-directory plugin by symlinking /
#      copying into ~/.claude/plugins/  (no marketplace needed).
#   3. Creates a Python venv and installs required deps; optional deps are
#      attempted but never fatal.
#   4. Checks for ffmpeg and Whisper and prints how to get them if absent.
#   5. Runs check_env.py so the user immediately sees their capability table.
#
# Safe to re-run. Does not require sudo (except optionally for system ffmpeg).
#
set -euo pipefail

# --- resolve paths ----------------------------------------------------------
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PLUGIN_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
PLUGIN_NAME="$(basename "${PLUGIN_ROOT}")"

CLAUDE_HOME="${CLAUDE_CONFIG_DIR:-$HOME/.claude}"
PLUGIN_DEST_BASE="${CLAUDE_HOME}/plugins"
PLUGIN_DEST="${PLUGIN_DEST_BASE}/${PLUGIN_NAME}"

PYTHON_BIN="${PYTHON_BIN:-}"
if [ -z "${PYTHON_BIN}" ]; then
  if command -v python3 >/dev/null 2>&1; then
    PYTHON_BIN="python3"
  elif command -v python >/dev/null 2>&1; then
    PYTHON_BIN="python"
  else
    echo "[install] ERROR: Python 3.10+ not found on PATH." >&2
    exit 1
  fi
fi

echo "==============================================="
echo " Morphena installer"
echo "  plugin root : ${PLUGIN_ROOT}"
echo "  plugin name : ${PLUGIN_NAME}"
echo "  claude home : ${CLAUDE_HOME}"
echo "  python      : ${PYTHON_BIN}"
echo "==============================================="

# --- 1. install plugin into Claude Code -------------------------------------
mkdir -p "${PLUGIN_DEST_BASE}"
if [ -e "${PLUGIN_DEST}" ] || [ -L "${PLUGIN_DEST}" ]; then
  echo "[install] removing existing install at ${PLUGIN_DEST}"
  rm -rf "${PLUGIN_DEST}"
fi

# Prefer a symlink so edits to the source are picked up live; fall back to copy.
if ln -s "${PLUGIN_ROOT}" "${PLUGIN_DEST}" 2>/dev/null; then
  echo "[install] linked plugin -> ${PLUGIN_DEST}"
else
  mkdir -p "${PLUGIN_DEST}"
  (
    cd "${PLUGIN_ROOT}"
    tar --exclude='.venv' --exclude='__pycache__' --exclude='*.pyc' \
      --exclude='frame-forge-runs' --exclude='real-world.mp4' \
      --exclude='frame-forge.zip' --exclude='.git' -cf - .
  ) | (
    cd "${PLUGIN_DEST}"
    tar -xf -
  )
  echo "[install] copied plugin -> ${PLUGIN_DEST}"
fi

# Register in settings.json enabledPlugins so it loads without manual /plugin.
SETTINGS="${CLAUDE_HOME}/settings.json"
"${PYTHON_BIN}" - "$SETTINGS" "$PLUGIN_NAME" <<'PY'
import json, os, sys
settings_path, plugin_name = sys.argv[1], sys.argv[2]
data = {}
if os.path.exists(settings_path):
    try:
        with open(settings_path) as f:
            data = json.load(f)
    except Exception:
        data = {}
ep = data.get("enabledPlugins", {})
# value form accepted by Claude Code for local skills-dir plugins
ep[plugin_name] = True
data["enabledPlugins"] = ep
os.makedirs(os.path.dirname(settings_path), exist_ok=True)
with open(settings_path, "w") as f:
    json.dump(data, f, indent=2)
print(f"[install] enabled '{plugin_name}' in {settings_path}")
PY

# --- 2. python environment ---------------------------------------------------
# Install deps into the plugin path Claude Code will actually load. If
# PLUGIN_DEST is a symlink, this lands in the source tree; if copy fallback was
# used, the copied plugin is self-contained.
INSTALL_ROOT="${PLUGIN_DEST}"
VENV="${INSTALL_ROOT}/.venv"
if [ ! -d "${VENV}" ]; then
  echo "[install] creating venv at ${VENV}"
  "${PYTHON_BIN}" -m venv "${VENV}"
fi

if [ -x "${VENV}/Scripts/python.exe" ]; then
  VENV_PY="${VENV}/Scripts/python.exe"
elif [ -x "${VENV}/bin/python" ]; then
  VENV_PY="${VENV}/bin/python"
else
  echo "[install] ERROR: venv Python was not created where expected." >&2
  exit 1
fi

"${VENV_PY}" -m pip install --upgrade pip -q

echo "[install] installing required Python deps ..."
"${VENV_PY}" -m pip install -q -r "${INSTALL_ROOT}/requirements.txt" || {
  echo "[install] WARNING: a required dep failed to install. Re-run or install manually." >&2
}

echo "[install] attempting optional deps (embeddings + whisper) ..."
set +e
# faster-whisper first: CTranslate2 int8, no torch — the right transcription
# backend for low-RAM machines (peak ~0.6GB with the 'small' model).
"${VENV_PY}" -m pip install -q faster-whisper
# Pin the CPU torch wheel first with --index-url: with --extra-index-url pip
# may resolve the default PyPI wheel, which bundles CUDA (~2.5GB) on Linux.
"${VENV_PY}" -m pip install -q torch --index-url https://download.pytorch.org/whl/cpu
"${VENV_PY}" -m pip install -q open_clip_torch
"${VENV_PY}" -m pip install -q timm
"${VENV_PY}" -m pip install -q openai-whisper
set -e
echo "[install] optional deps step done (failures here are non-fatal)."

# --- 3. ffmpeg check ---------------------------------------------------------
if ! command -v ffmpeg >/dev/null 2>&1; then
  echo ""
  echo "[install] ffmpeg NOT found. Install it (required):"
  echo "  macOS  : brew install ffmpeg"
  echo "  Ubuntu : sudo apt-get update && sudo apt-get install -y ffmpeg"
  echo "  Windows: winget install Gyan.FFmpeg   (or scoop install ffmpeg)"
else
  echo "[install] ffmpeg found: $(command -v ffmpeg)"
fi

# --- 4. whisper.cpp hint -----------------------------------------------------
if ! command -v whisper-cli >/dev/null 2>&1 && ! command -v main >/dev/null 2>&1; then
  echo "[install] whisper.cpp not found (optional). For fastest local transcripts:"
  echo "  git clone https://github.com/ggerganov/whisper.cpp && cd whisper.cpp && make"
  echo "  ./models/download-ggml-model.sh small"
  echo "  then pass --whisper-cpp-model /path/to/ggml-small.bin"
fi

# --- 5. capability report ----------------------------------------------------
echo ""
echo "[install] running environment check ..."
"${VENV_PY}" "${INSTALL_ROOT}/scripts/check_env.py" || true

echo ""
echo "==============================================="
echo " Morphena installed."
echo "  Restart Claude Code (or run /reload-plugins) to load it."
echo "  Then try:   /morphena:analyze path/to/clip.mp4"
echo "  Skills are namespaced under: morphena:*"
echo "  Python venv: ${VENV}"
echo "  Venv Python: ${VENV_PY}"
echo "==============================================="
