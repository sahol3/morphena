---
name: video-ingest-plan
description: >-
  Plan and run token-efficient video ingestion before any AI video understanding
  or creative editing. Use this skill WHENEVER the user wants Claude to understand,
  analyse, edit, caption, find moments in, or apply effects to a video or video
  clip, ESPECIALLY when they mention token cost, "the clip is too big", feeding
  video to the model, frame extraction, keyframes, or editing footage. This is the
  entry point: it probes the video, chooses a short vs long-form profile, and runs
  the Morphena pipeline (scene detect, adaptive keyframes, motion summary,
  streamed audio profile, Whisper transcript, optional spatial reframe, optional
  bounded object probes, contact-sheet package) so the model perceives every
  meaningful detail at a fraction of the naive token cost. Trigger it even if the
  user does not say the word "keyframe" — any request to work from a video file
  should start here.
---

# Video ingest planning (Morphena)

## Why this exists

Feeding raw video frames to a multimodal model is ruinously expensive: a 3-minute
clip at 30fps is 5,400 frames, and Claude counts each image in 28x28 visual-token
patches after resolution-tier resizing. Every-frame transfer lands in the
millions of input tokens. Uniform 1fps sampling is cheaper but blind — it
oversamples static stretches and misses fast action.

Morphena instead selects frames where the content actually changes (dense
through motion, sparse through stillness), profiles audio peaks/transients from a
streamed low-rate PCM lane, describes the motion *between* frames as text, tiles
frames into contact sheets so many frames cost one image's worth of tokens,
audits scene/gap/motion coverage, and reserves a few full-resolution frames for
high-detail moments. It self-refines when coverage is weak, ranks
practical edit/inspection moments, creates an LLM reasoning contract, creates a
local HTML/timeline report, and runs a final QA gate. The model is told what is
grounded, what is uncertain, and when to request any frame at full resolution on
demand.

## The one constraint to respect

Claude Opus takes **images and text**, not embedding vectors. So embeddings are
used here only to *decide which frames to keep* and to build a retrieval index —
never as direct model input. If the user asks to "feed embeddings to the model",
gently explain this and point them at the package approach, which achieves their
actual goal (huge token reduction + full perceptual coverage). See
`references/architecture.md`.

## Workflow

1. **Locate the video.** Confirm the input path. If the user dropped a file, use
   it; otherwise ask for the path or URL.

2. **Check the environment once.** Run the dependency check so you fail loud and
   early rather than midway:
   ```bash
   python "${CLAUDE_PLUGIN_ROOT}/scripts/check_env.py"
   ```
   If ffmpeg is missing, stop and tell the user to run the install script. The
   deep-embedding and Whisper layers are optional — the pipeline degrades
   gracefully without them (perceptual-hash dedup, no transcript).

3. **Optionally configure expected results.** If the user has a clear target
   before ingesting, create or use a control file:
   ```bash
   python "${CLAUDE_PLUGIN_ROOT}/scripts/init_control.py" \
       --out "<CONTROL_JSON>" --preset creative-edit \
       --expected-result "<EXPECTED_RESULT>"
   ```
   The control file is editable and can set expected output, allowed edit ops,
   sampling density, QA floors, token target, transcript behavior, vision tier,
   and selector profile. Presets include `analysis`, `creative-edit`, `shorts`,
   `storyboard`, and `defect-search`; `--preset auto` routes from the
   expected-result text.

4. **Run the pipeline.** Let it auto-pick the profile (short vs long-form at the
   5-minute threshold) unless the user specified one:
   ```bash
   python "${CLAUDE_PLUGIN_ROOT}/scripts/run_pipeline.py" "<INPUT>" \
       --run-dir "<RUN_DIR>" --embed siglip
   ```
   Add `--control "<CONTROL_JSON>"` when a control file exists. If the user does
   not need an editable file, `--expected-result "<EXPECTED_RESULT>"` is enough
   to route sampling automatically. `--preset storyboard` or
   `--preset defect-search` can still force a route; explicit CLI flags such as
   `--budget` still win.
   Use `--embed none` if torch/open_clip are not installed. Use `--no-transcript`
   for silent footage or when the user only wants visual analysis; keep
   `--audio-profile auto` for audio event evidence unless explicitly disabled.
   Add `--spatial-reframe 9:16` when the user wants vertical crop windows, and
   only add `--onnx-model`/`--onnx-classes` when a local lightweight detector is
   already available.

5. **Read the budget and coverage.** Open `<RUN_DIR>/package/token_report.json`,
   `<RUN_DIR>/coverage.json`, and `<RUN_DIR>/package/model_context.json`. Tell
   the user the concrete reduction and
   coverage score (e.g. "~180x fewer tokens than every-frame, coverage 94/100").
   This is the proof the approach worked.

6. **Hand off to understanding/editing.** The artifacts to use are:
   - `<RUN_DIR>/package/package.md` — the brief. In full mode it includes
     timeline, motion sentences, transcript by section, and sheet index; in
     compact mode it is a minimal visual contract plus sheet index. Inject this
     as text.
   - `<RUN_DIR>/package/model_context.md` — LLM reasoning contract,
     scene-indexed evidence packets, and required `#id@timecode` citation map.
     Inject this as text with the brief.
   - `<RUN_DIR>/package/contact_sheets/*.jpg` — attach these as images.
   - `<RUN_DIR>/package/detail_frames/*.jpg` — attach when fine detail matters.
   - `<RUN_DIR>/coverage.json` — check flags before making frame-critical edits.
   - `<RUN_DIR>/audio.json` — streamed RMS peaks/transients/silence, useful for
     off-screen events and beat-matched edits.
   - `<RUN_DIR>/reframe.json` — optional smoothed 9:16 crop windows.
   - `<RUN_DIR>/highlights.json` — ranked edit/inspection moments.
   - `<RUN_DIR>/package/report.html` — local human inspection dashboard.
   - `<RUN_DIR>/package/timeline.svg` — scene/keyframe/highlight timeline.
   - `<RUN_DIR>/qa_report.json` — final quality gate result.

   Then proceed with whatever the user actually wanted: invoke the
   `creative-edit-reason` skill for editing/VFX decisions, or just answer their
   understanding question against the package. If the model needs a frame it does
   not have clearly enough, it can name the keyframe `#id` and you extract that
   single frame full-resolution with `scripts/get_frame.py`.

## Profiles

- **short** (<= ~3.5 min): full creative-editing density. Higher per-second
  keyframe budget, transcript optional.
- **long** (> 5 min): structural pre-pass. Larger budget, transcript ON,
  Whisper sections proposed so the video can be edited section by section. Edit
  each section's sub-package rather than the whole film at once.

## Knobs worth knowing

| Need | Flag |
|------|------|
| No GPU / no torch | `--embed none` |
| Sharper semantic dedup | `--embed siglip` or `--embed dino` |
| More frames (busy footage) | `--budget 240` |
| Denser contact sheets (cheaper) | `--grid-cols 4 --grid-rows 4` |
| Silent video | `--no-transcript` |
| Ordered quiet state/storyboard evidence | `--preset storyboard` or `--selection-profile storyboard` |
| Rare anomaly/defect search | `--preset defect-search` or `--selection-profile event` |
| Absolute 100 readiness/observability | `--preset forensic` |
| Disable audio event lane | `--audio-profile off` |
| Vertical crop memory | `--spatial-reframe 9:16` |
| Optional local object tags | `--onnx-model model.onnx --onnx-classes classes.txt --object-max-frames 8` |
| whisper.cpp model | `--whisper-cpp-model /path/ggml-small.bin` |

## Reference files

- `references/architecture.md` — the full data flow, the embeddings-can't-feed-the-
  model constraint, and the token math. Read it if the user asks how/why.
- `references/tuning.md` — how to tune thresholds, budgets, and grid density for
  different footage (talking head vs cinematic vs screen recording).

Detailed build docs (PRD, technical spec, logic + math flow) live in the plugin's
top-level `docs/` directory.
