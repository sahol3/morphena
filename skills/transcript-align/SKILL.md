---
name: transcript-align
description: >-
  Transcribe a video with Whisper and align the transcript to scenes and keyframes,
  then propose sections for long-form editing. Use when the user wants captions, a
  transcript, subtitles, to find what is said in a video, or to split a long video
  (over ~5 minutes) into editable sections. Also use as the structural pre-pass for
  long footage before creative editing. Handles whisper.cpp, openai-whisper, and
  faster-whisper backends and degrades to an empty transcript on silent footage.
---

# Transcript alignment and long-form sectioning

## Why align, not just transcribe

A bare transcript timestamp is just text. Aligning each spoken segment to the
scene it falls in and the keyframes around it lets the model reason jointly about
what is *said* and what is *shown* — which is what makes good editing decisions
possible ("cut on the word 'but' as the shot changes at keyframe #14").

## What it does (`scripts/transcribe_align.py`)

1. Transcribes via the best available backend: whisper.cpp (fastest local) >
   faster-whisper > openai-whisper.
2. Tags each segment with `scene_index` and the `keyframe_ids` in its time range.
3. For long videos, groups contiguous scenes into ~`section-target` second
   sections, preferring breaks on scene boundaries — so each section is an
   editable unit with its own transcript.

## Long-form workflow (> 5 min)

For long footage, do not try to edit the whole film in one pass. Instead:

1. Run the full pipeline; it auto-enables transcription and sectioning.
2. Read `transcript.json` -> `sections`. Each section has a timecode range,
   scene list, and transcript.
3. Edit section by section. For a chosen section, you can re-run keyframe
   extraction scoped to that section's scene range for a denser sub-package.

## Running it standalone

```bash
python "${CLAUDE_PLUGIN_ROOT}/scripts/transcribe_align.py" "<INPUT>" \
    --scenes "<RUN_DIR>/scenes.json" --keyframes "<RUN_DIR>/keyframes.json" \
    --out "<RUN_DIR>/transcript.json" --model small --section-target 90
```

For whisper.cpp, pass `--whisper-cpp-model /path/to/ggml-small.bin` (or set the
`WHISPER_CPP_MODEL` env var).

## Notes

- Silent video or no backend installed -> empty transcript, sections still
  proposed from scenes alone. The pipeline continues; use `--no-transcript` to
  skip transcription entirely.
- The `small` model is the recommended balance of speed and accuracy for editing
  decisions; bump to `medium` only if word-level precision matters.
