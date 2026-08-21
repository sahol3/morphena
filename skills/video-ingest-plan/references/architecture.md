# Morphena architecture reference

## The problem in one paragraph

A multimodal LLM perceives a video only through the frames and text you give it.
Give it every frame and you pay for every frame: Claude counts images in 28x28
visual-token patches after resolution-tier resizing, so a 3-minute 1080p clip at
30fps (5,400 frames) is on the order of millions of input tokens — impossible and
pointless, since consecutive frames are nearly identical. Give it uniform 1fps
and you save tokens but go blind to fast action and waste budget on static
stretches. Morphena spends frames where the content changes and describes the
rest as text.

## The hard constraint

**Claude Opus accepts images and text. It does not accept embedding vectors as
input.** This is the single most important fact in the design. The intuitive idea
"compute embeddings of frames and feed those to the model so it costs fewer tokens"
does not work, because there is no input channel for raw vectors and no way for the
model to decode an arbitrary embedding back into perception.

So embeddings earn their place differently here. They are used to:
- **dedupe** near-identical candidate frames (drop a frame whose embedding is too
  similar to the last kept one), and
- optionally **index** frames for retrieval ("find the frame most like X").

The frames that survive are emitted as actual images. That is what the model sees.
This achieves the user's real goal — massive token reduction plus full perceptual
coverage — within what the model can actually consume.

## Data flow

```
                          INPUT VIDEO
                              |
                     [ffprobe metadata]
                              |
              +---------------v----------------+
              |        detect_scenes.py         |   PySceneDetect (content/adaptive)
              |   shots/cuts -> scenes.json     |   or histogram fallback
              +---------------+----------------+
                              |
              +---------------v----------------+
              |        audio_profile.py         |   streamed 8kHz mono PCM
              | peaks/transients -> audio.json  |   no full audio buffer
              +---------------+----------------+
                              |
              +---------------v----------------+
              |     extract_keyframes.py        |   per-frame change score
              | adaptive selection + audio peaks |   (+ optional CLIP/SigLIP/DINOv2
              |   -> keyframes/ + keyframes.json|    embeddings for dedup only)
              +------+-----------------+--------+
                     |                 |
        +------------v----+   +--------v-------------+
        | motion_summary  |   |  transcribe_align    |  Whisper (cpp/py)
        | optical flow    |   |  scenes+keyframes     |  -> transcript.json
        | -> motion.json  |   |  -> sections          |  (long-form pre-pass)
        +------------+----+   +--------+-------------+
                     |                 |
              +------v------+          |
              |detail_dossier|         |   OpenCV atoms + optional OCR
              |-> detail_*   |         |   + optional top-N ONNX object tags
              +------+-------+         |
                     |                 |
              +------v-----------------v--------+
              |        build_package.py          |   contact sheets (grids),
              |  contact_sheets/ + detail_frames |   detail frames, package.md,
              |  + package.md + token_report     |   token_report.json
              +---------------+----------------+
                              |
                    HAND TO CLAUDE OPUS
              (package.md as text + sheets/details as images)
                              |
              +---------------v----------------+
              | creative-edit-reason (skill)    |   reason over package ->
              |   -> edl.json                   |   timecode-accurate EDL
              +---------------+----------------+
                              |
                +-------------+
              +---------------v----------------+
              |        render_edl.py            |   ffmpeg assemble + effects
              |   -> edit_output.mp4            |
              +--------------------------------+
```

## Why each signal exists

- **Scene detection** gives structure: every shot is treated as its own unit so
  selection never blends two unrelated shots, and so the model gets shot-level
  anchors.
- **Change score** (downscaled abs-diff + Laplacian delta) is the cheap signal
  that runs on every frame and drives *where* to sample densely. The Laplacian
  term means a structural change (object enters, hard cut) outweighs a flat
  brightness shift.
- **Embedding dedup** removes redundancy the pixel score misses (compression
  noise, lighting flicker) and is the semantic safety net.
- **Optical flow motion summary** recovers the one thing stills cannot show: the
  movement *between* kept frames, expressed as text the model can read.
- **Audio profile** streams low-rate PCM from ffmpeg and emits peaks,
  transients, and silence ranges with frame indices, so off-screen events can
  influence selection without Whisper or full-buffer audio loading.
- **Whisper transcript** adds the audio channel and, for long video, the section
  structure that makes per-section editing tractable.
- **Detail dossier** adds locally measured evidence atoms: text-like region
  geometry, shot class, motif recurrence, exposure/palette/texture shifts, and
  optional OCR plus optional top-N ONNX object tags. These are checkable probes,
  not captions, so they help the model reason without pretending a tiny local VLM
  saw everything.
- **Contact sheets** are the token lever: N frames in one image cost one image.
- **Detail frames + get_frame** preserve the escape hatch — full resolution where
  detail matters, on demand.

## Token math (worked)

Per-image token estimate:
`tokens = ceil(w/28) * ceil(h/28)` after Claude-visible resizing. Standard tier
uses max edge 1568px and max 1568 visual tokens; high tier uses max edge 2576px
and max 4784 visual tokens.

For a 3-minute 1280x720 clip at 30fps:
- every frame: 5,400 frames x 1196 tok = ~6.46M tokens. Infeasible.
- 1fps: 180 frames x 1196 tok = ~215k tokens. Feasible but blind.
- Morphena: say 120 keyframes tiled 9-per-sheet = ~14 sheets. Each sheet at
  3x512 wide by 3x(288+22) tall is ~1536x930 -> ~1550 tok. 14 sheets
  ~22k tok, + 8 detail frames ~10k tok, + ~3k text = ~35k tokens for full
  coverage, and most of the detail-frame budget is optional. That is ~184x less
  than every-frame and meaningfully richer than 1fps because motion is described
  and sampling is adaptive.

`token_report.json` computes these numbers for the actual input so the saving is
auditable rather than asserted.

## Failure modes and honesty

- **Very fast, very subtle change** (a single-frame flash, one-frame text) can
  still be missed if it falls between samples. Mitigation: raise budget, lower
  min-gap, raise dedup threshold; or rely on the transcript/known timestamps and
  pull that frame with get_frame.
- **Contact-sheet density vs legibility**: pack too tight and the model misreads
  small detail. Mitigation: detail frames + on-demand get_frame.
- **Hallucination**: the model may over-infer from sparse coverage. Mitigation:
  the brief explicitly tells it to request frames it cannot see clearly, and
  editing decisions must cite real keyframe ids/timecodes.
- **Embedding stack absent**: dedup falls back to perceptual hash — coarser but
  functional. Whisper absent -> no transcript, visual-only still works.
- **ONNX object model absent or incompatible**: object_probe records the status
  and deterministic detail atoms still run.
