# Installing Morphena

## Auto-install (one step)

Unzip, then run the installer. The zip is built so that unzipping gives you a
`frame-forge/` folder with everything in it.

```bash
unzip frame-forge.zip
cd frame-forge
bash scripts/install.sh
```

On Windows PowerShell without Bash/WSL:

```powershell
Expand-Archive frame-forge.zip -Force
cd frame-forge
.\scripts\install.ps1 -SkipOptional
```

Omit `-SkipOptional` if you want the installer to attempt the heavier optional
embedding and Whisper Python packages. v1.9 object probes do not install a
model; pass a local ONNX model/classes file at runtime when you want that lane.

The installer will:
1. Install the plugin into `~/.claude/plugins/frame-forge` (symlink, or copy).
2. Enable it in `~/.claude/settings.json` under `enabledPlugins` so Claude Code
   loads it without a manual `/plugin` step.
3. Create a Python virtualenv at `frame-forge/.venv`.
4. Install the **required** Python deps (numpy, opencv, pillow, scenedetect).
5. Attempt the **optional** deps (torch + open_clip for SigLIP/CLIP, timm for
   DINOv2, openai-whisper) — failures here are non-fatal; the pipeline degrades.
6. Check for `ffmpeg` and `whisper.cpp` and print how to install them if missing.
7. Run `check_env.py` so you immediately see your capability table.

Then restart Claude Code (or reload plugins) and try:

```
/morphena:analyze path/to/clip.mp4
```

## One-liner (unzip + install)

```bash
unzip -o frame-forge.zip && bash frame-forge/scripts/install.sh
```

PowerShell:

```powershell
Expand-Archive frame-forge.zip -Force; .\frame-forge\scripts\install.ps1 -SkipOptional
```

## Requirements

**Hard (required):** Python 3.10+, ffmpeg, and the pip packages numpy,
opencv-python(-headless), pillow. The installer handles the pip packages; you
must have ffmpeg:

- macOS: `brew install ffmpeg`
- Ubuntu/Debian: `sudo apt-get install -y ffmpeg`
- Windows: `winget install Gyan.FFmpeg`

**Optional (better results, installer attempts them):**
- `torch` + `open_clip_torch` → SigLIP/CLIP embeddings for semantic dedup
- `timm` → DINOv2 embeddings
- `whisper.cpp` (fastest) or `openai-whisper` / `faster-whisper` → transcription
- Tesseract CLI → OCR in the detail dossier
- Local ONNX detector + classes file → optional OpenCV-DNN object tags over
  bounded top evidence frames

Without the optional pieces Morphena still runs: it falls back to perceptual-
hash dedup, visual-only transcript behavior, deterministic detail atoms, and
streamed audio profiling when ffmpeg sees an audio stream.

## Uninstall

```bash
rm -rf ~/.claude/plugins/frame-forge
# and remove the "frame-forge" entry from ~/.claude/settings.json enabledPlugins
```

## Verifying

```bash
python "$HOME/.claude/plugins/frame-forge/scripts/check_env.py"
```

PowerShell:

```powershell
python "$env:USERPROFILE\.claude\plugins\frame-forge\scripts\check_env.py"
```

Exit code 0 means the required core is present. The printed table shows which
optional capabilities (embeddings, transcript, OCR) are available.
