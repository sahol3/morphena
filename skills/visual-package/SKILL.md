---
name: visual-package
description: >-
  Assemble selected keyframes, motion summaries, and transcript into a token-
  budgeted package for Claude Opus — contact sheets, a few full-res detail frames,
  and a structured markdown brief. Use when preparing video material to hand to the
  model, when token cost of attached frames needs cutting, or when building the
  prompt bundle for video understanding/editing. Explains contact-sheet density
  tradeoffs and how the model should request more detail.
---

# Building the Opus visual package

## What the package is

The package is what you actually give Claude. It is built to cost as few tokens as
possible while still letting the model perceive everything that matters
(`scripts/build_package.py`):

- **Contact sheets** — labelled grids tiling many keyframes into one image. One
  grid costs one image's worth of tokens regardless of cell count, so this is the
  biggest token lever. Each cell is captioned `#id  timecode`.
- **Detail frames** — a small reserve of full-resolution single frames for the
  highest-change moments, kept separate so crisp detail is available where it
  matters without paying full-res cost everywhere.
- **package.md** — the text brief. Full mode includes keyframe timeline,
  per-gap motion sentences, transcript by section, and a sheet index. Compact
  mode keeps only the visual contract and sheet index for vision-first tasks.
- **detail_dossier.json/md** — local visual evidence atoms: shot class,
  text-region geometry, text bands/zones, palette/exposure/texture probes,
  motif recurrence, transition deltas, scene summaries, optional OCR, and
  optional OpenCV-DNN ONNX object tags on bounded top evidence frames.
- **model_context.md/json** — expected-result contract, scene evidence packets,
  citation rules, coverage confidence, and the structured evidence index Claude
  should cite from.
- **agent_memory.md/json** — long-lived editing-agent memory: stable `ff://`
  handles, source-frame coordinates, contact-sheet cell coordinates, region
  refs, motif refs, transition refs, edit anchors, and a rehydration prompt for
  future contexts. `package.json.agent_memory` repeats the load-first hint and
  key counts for agents that start from the package manifest.
- **token_report.json** — naive every-frame cost vs this package's cost, so the
  saving is auditable.
- **audio.json** — streamed RMS audio peaks, transients, silence ranges, and
  frame indices. It is a selector and editing clue, not a transcript.
- **reframe.json** — optional smoothed crop-window memory for vertical edits.

## The density tradeoff

Multimodal models read a moderate grid (3x3, 4x4) well, but accuracy drops as
cells shrink. Default analysis mode uses legible 512x288 cells. Storyboard mode
can use compact 72x40 cells plus `--brief-mode compact` when the task is broad
state retrieval and not fine text/OCR. Tell the model the grid is a *map* and
that it can name any cell `#id` to receive that frame full-resolution (via
`scripts/get_frame.py`).

## Running it standalone

```bash
python "${CLAUDE_PLUGIN_ROOT}/scripts/build_package.py" \
    --keyframes "<RUN_DIR>/keyframes.json" \
    --motion "<RUN_DIR>/motion.json" \
    --transcript "<RUN_DIR>/transcript.json" \
    --out-dir "<RUN_DIR>/package" \
    --grid-cols 3 --grid-rows 3 \
    --cell-width 512 --cell-height 288 \
    --detail-top-k 8 --brief-mode full \
    --detail-dossier "<RUN_DIR>/detail_dossier.json"
```

## How to hand it to the model

1. Inject `package/package.md` and `package/model_context.md` as text.
2. Attach `package/contact_sheets/*.jpg` as images.
3. Attach `package/detail_frames/*.jpg` when the task needs fine detail.
4. If the edit may continue later, load `package/agent_memory.md` first in the
   fresh agent context, then keep `package/agent_memory.json` available as the
   coordinate ledger. If starting only from `package/package.json`, read
   `agent_memory.load_first` and `agent_memory.files.coordinate_ledger`.
5. Instruct the model: treat visual claims as grounded only when a contact-sheet
   cell or detail frame supports them and `model_context` contains the matching
   `#id@timecode`; request any cell full-resolution if needed.

## Tuning

| Need | Change |
|------|--------|
| Lower token cost | `--grid-cols 4 --grid-rows 4` (more cells per sheet) |
| Vision-first storyboard | `--grid-cols 8 --grid-rows 3 --cell-width 72 --cell-height 40 --brief-mode compact` |
| Sharper cells | `--cell-width 640 --cell-height 360`, fewer cells per sheet |
| More crisp detail moments | `--detail-top-k 16` |
| OCR / reading text in frames | install Tesseract for `detail_dossier.py --ocr auto`; use bigger cells or get_frame when text is tiny |
| Lightweight object labels | supply `--onnx-model` and `--onnx-classes`; keep `--object-max-frames` small |
| Audio-driven edit beats | keep `--audio-profile auto` and inspect `audio.json` |
