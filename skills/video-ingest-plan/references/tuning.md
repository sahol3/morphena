# Tuning Morphena for different footage

The defaults aim for general footage. Adjust by content type.

## Talking head / interview / podcast
- Low visual change, high speech value.
- `--budget 60`, `--embed siglip`, `--dedup-threshold 0.90` (drop near-identical).
- Transcript ON; it carries most of the signal. Sectioning at 90s is fine.
- Contact sheets can be dense (`--grid-cols 4 --grid-rows 4`) since stills are
  similar; lean on the transcript.
- Keep `--audio-profile auto`; applause, interruptions, and silence gaps are
  cheap selector/editing signals even if Whisper is disabled.

## Cinematic / action / lots of camera motion
- High visual change, motion matters.
- `--budget 200+`, `--embed dino` (strong on structure), `--min-gap 0.15`.
- Use `--detector adaptive` so camera motion does not trigger false cuts.
- Keep contact sheets less dense (3x3) and bump `--detail-top-k` so fast beats
  get crisp frames. Motion summaries are doing real work here.
- Use `--spatial-reframe 9:16` when the same run should preserve vertical crop
  centers for social cuts.

## Screen recording / tutorial / slides
- Change is small but semantically critical (text appears, cursor moves).
- `--dedup-threshold 0.97` so subtle text changes are kept, not deduped away.
- Bigger cells (`--cell-width 640 --cell-height 360`) so on-screen text is legible,
  or rely on detail frames + get_frame for any frame with text to read.
- `--detector content` with a higher threshold; slide changes are clean cuts.

## Product / e-commerce / short social
- Short, dense, every beat matters.
- short profile auto-applies; `--budget 80-120`.
- Transcript optional (often music only) -> `--no-transcript` if silent.
- Audio transients are useful for beat cuts, so prefer `--audio-profile auto`
  over disabling all audio work.

## Long-form (> 5 min)
- long profile auto-applies: larger budget, transcript ON, sections proposed.
- Edit section by section. For a chosen section, re-run extract_keyframes scoped
  to that section's scene range for a denser sub-package before editing it.

## General levers (what each does)
- `--budget` : global ceiling on kept frames. Up = more detail, more tokens.
- `--min-gap` : floor on time between kept frames. Down = catch faster action.
- `--max-per-scene` : stops one chaotic shot eating the budget.
- `--dedup-threshold` : cosine similarity; up = stricter = keeps more frames.
- `--grid-cols/--grid-rows` : sheet density; up = cheaper, less legible per cell.
- `--detail-top-k` : how many full-res detail frames to reserve.
- `--audio-profile` : `auto` streams RMS events; `off` disables the audio lane.
- `--spatial-reframe` : `9:16` emits low-cost crop-window memory.
- `--onnx-model` / `--onnx-classes` : optional local object tags via OpenCV DNN,
  bounded by `--object-max-frames`.
