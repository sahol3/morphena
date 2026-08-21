---
name: adaptive-keyframes
description: >-
  Select keyframes from video adaptively — densely through motion, sparsely
  through stillness — instead of uniform sampling. Use when the user wants to pull
  frames from a video, reduce how many frames go to the model, dedupe near-identical
  frames, or tune frame selection for busy vs static footage. Also use when the
  video-ingest-plan pipeline's frame selection needs adjusting (too many frames,
  missing fast action, redundant frames). Explains the change-score + embedding
  dedup method and how to tune budget, min-gap, and dedup threshold.
---

# Adaptive keyframe selection

## The idea

Uniform sampling is blind. It wastes budget on a static talking head and skips
the three frames where a fast action actually happens. Adaptive selection spends
frames where the content changes.

Four signal lanes combine (`scripts/extract_keyframes.py`):

1. **Change score** — a cheap per-frame signal from downscaled pixel,
   Laplacian, HSV-histogram, and entropy deltas. Runs on every frame fast.
2. **Embedding dedup** — optional CLIP/SigLIP/DINOv2 similarity that drops
   near-duplicate frames even when pixels differ (lighting flicker, compression).
3. **Frame self-information** — storyboard mode scores center-weighted edge
   density, contrast, entropy, and color presence so stable labels/panels can be
   selected even when the transition delta is small.
4. **Audio events** — optional `audio.json` peaks/transients are mapped to
   frame indices and boosted by robust z-score so off-screen hits, claps, cuts,
   and beat accents can survive budget pressure.

Per scene, the selector now builds a frontier of candidates: scene starts,
accumulated change-energy crossings (`mean + 0.5*std`), explicit local peaks for
short rare events, audio peaks/transients, paired state probes, frame-information probes, flash-context
probes, low-priority coverage anchors for long scenes, and scene ends. Balanced
and event profiles converge with salience plus temporal coverage plus marginal
observability gain over the per-frame change field. Storyboard mode gives state
probes first claim on the budget, then fills leftover slots with structure and
context. This preserves rare events and quiet mid-scene state windows without
letting detector-fragmented starts consume the whole budget.

After selection, `keyframes.json` includes `selection_audit`: high-salience
candidate recall, salience mass capture, capture radius, reason counts, and the
top candidate frames. The audit also reports state observability, unobserved
signal mass, and blindspot windows. `coverage.json` then exposes
`evidence_readiness_score` beside conservative coverage so a sparse but
salience-complete package is visibly different from one that simply missed
important events.

## Embeddings are for selection, not for the model

The embeddings never go to Claude. Claude takes images + text. Embeddings here
only decide which frames to keep and (optionally) build a retrieval index. If the
user expects to "feed embeddings to Opus", correct this and point them at the
contact-sheet package instead.

## Running it standalone

```bash
python "${CLAUDE_PLUGIN_ROOT}/scripts/extract_keyframes.py" "<INPUT>" \
    --scenes "<RUN_DIR>/scenes.json" --out-dir "<RUN_DIR>" \
    --audio "<RUN_DIR>/audio.json" \
    --budget 120 --embed siglip --selection-profile balanced \
    --dedup-threshold 0.92 --save-embeddings
```

## Tuning guide

| Symptom | Change |
|---------|--------|
| Too many near-identical frames | Lower `--dedup-threshold` (e.g. 0.88); ensure `--embed` is not `none` |
| Missing fast action | Raise `--budget`; lower `--min-gap` (e.g. 0.15) |
| One chaotic shot eats the budget | Lower `--max-per-scene` |
| No torch / CPU only | `--embed none` (uses perceptual-hash dedup) |
| Screen recording / slides | Raise `--dedup-threshold` to ~0.97 so subtle text changes are kept |
| Cinematic, lots of motion | `--embed dino` (strong on structure), higher `--budget` |
| Quiet storyboard state is missing | Use `--selection-profile storyboard`; raise `--budget` if state probes compete with scene starts |
| Rare defect/flash is missing | Use `--selection-profile event`; lower `--min-gap` |
| Off-screen beat/hit is missing | Keep `--audio-profile auto`; pass `--audio <RUN_DIR>/audio.json` standalone |

`--dedup-threshold` is cosine similarity: higher = stricter = keeps more frames.

See `references/signals.md` for how the change score is computed and why the
Laplacian term matters for catching structural change over brightness change.
