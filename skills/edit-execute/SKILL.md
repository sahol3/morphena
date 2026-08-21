---
name: edit-execute
description: >-
  Render a Morphena edit decision list (EDL) into a finished video with ffmpeg —
  applying keeps, cuts, trims, speed changes, text overlays, and basic effects.
  Use when the user wants to actually produce/export the edited video after an edit
  plan exists, or says "render it", "export the edit", "make the final cut". Turns
  the JSON EDL from creative-edit-reason into an ffmpeg filtergraph and runs it.
---

# Rendering the edit

## Input

An `edl.json` produced by `creative-edit-reason` (or hand-written to the same
schema) plus the source video.

## What it does (`scripts/render_edl.py`)

Reads the EDL timeline and builds an ffmpeg command:
- `keep` segments are concatenated in order; `cut` and `trim` segments are
  dropped (both mean REMOVE this range).
- `speed` applies `setpts`/`atempo`.
- `overlay_text` draws a `drawtext` lower-third or positioned caption.
- `effect`: `punch_in` (scale+crop), `fade_in`/`fade_out`, and `auto_reframe`
  bounded crop windows for vertical output. Crossfades are not implemented —
  use `fade_out` + `fade_in` on adjacent segments for a dip transition.
- `broll` segments are left as gaps with a marker in the render log for the user
  to fill, unless a b-roll source is supplied.

## Running it

```bash
python "${CLAUDE_PLUGIN_ROOT}/scripts/render_edl.py" \
    --edl "<RUN_DIR>/edl.json" --out "<RUN_DIR>/edit_output.mp4"
```

Add `--dry-run` to print the ffmpeg command without rendering (useful to inspect
or hand to the user). Add `--preview` to render at lower resolution fast.

## Notes

- This is a deterministic renderer, not a frame-accurate finishing editor. It is
  meant for fast assemble cuts and motivated effects, not finishing-grade
  compositing.
- For VFX beyond these primitives (object removal, generative effects), the EDL
  marks the moment and the user takes it into their VFX tool. Morphena's job is
  to identify *where* and *what*, precisely.
- Always confirm the output path with the user before rendering over an existing
  file. Rendering is the one irreversible step — do not overwrite without a clear
  go-ahead.
