# Morphena — Technical Specification

**Version:** 1.9.1
**Companion to:** 01_PRD.md, 03_LOGIC_FLOW.md, 04_MATH_FLOW.md

---

## 1. System overview

Morphena is a Claude Code plugin: a set of skills and slash commands backed by
Python scripts that orchestrate ffmpeg, PySceneDetect, OpenCV, an optional
embedding model, and Whisper. It transforms a video into a token-budgeted package
(contact sheets + detail frames + structured brief) for Claude Opus, then turns
the model's edit decisions into a rendered video.

```
frame-forge/
├── .claude-plugin/plugin.json      # plugin manifest
├── commands/
│   ├── analyze.md                  # /morphena:analyze
│   ├── configure.md                # /morphena:configure
│   └── get-frame.md                # /morphena:get-frame
├── skills/
│   ├── video-ingest-plan/          # entry point; orchestration
│   │   ├── SKILL.md
│   │   └── references/{architecture.md,tuning.md}
│   ├── adaptive-keyframes/
│   │   ├── SKILL.md
│   │   └── references/signals.md
│   ├── transcript-align/SKILL.md
│   ├── visual-package/SKILL.md
│   ├── creative-edit-reason/SKILL.md
│   └── edit-execute/SKILL.md
├── scripts/
│   ├── lib/common.py               # token math, ffprobe, IO
│   ├── detect_scenes.py            # stage 1
│   ├── audio_profile.py            # streamed RMS audio events
│   ├── extract_keyframes.py        # stage 2 (core)
│   ├── motion_summary.py           # stage 3a
│   ├── spatial_reframe.py          # optional low-cost 9:16 crop windows
│   ├── transcribe_align.py         # stage 3b
│   ├── coverage_audit.py           # stage 3c
│   ├── suggest_highlights.py        # stage 3d
│   ├── detail_dossier.py            # local detail evidence atoms
│   ├── build_package.py            # stage 4
│   ├── build_model_context.py      # stage 4b, LLM evidence contract
│   ├── build_agent_memory.py        # persistent coordinates/handles
│   ├── build_report.py             # stage 4b
│   ├── build_timeline.py           # stage 4c
│   ├── qa_gate.py                  # final artifact quality gate
│   ├── smoke_test.py               # end-to-end regression
│   ├── math_regression.py          # formula/invariant regression
│   ├── benchmark_selectors.py      # selector-vs-baseline benchmark
│   ├── benchmark_task_suite.py     # expected-result/task benchmark
│   ├── benchmark_answerability.py  # package-grounded visual QA benchmark
│   ├── benchmark_portfolio.py      # aggregate evidence/claim-boundary report
│   ├── validate_edl.py             # EDL preflight
│   ├── run_pipeline.py             # orchestrator
│   ├── get_frame.py                # on-demand frame
│   ├── render_edl.py               # EDL -> video
│   ├── check_env.py                # capability report
│   └── install.sh                  # auto-installer
├── docs/                           # PRD, tech spec, logic, math
├── config/defaults.json            # default knobs
└── README.md
```

## 2. Dependencies

**Hard (pipeline fails without):** Python 3.10+, ffmpeg/ffprobe, numpy,
opencv-python(-headless), pillow.

**Soft (graceful fallback):**
- PySceneDetect — better scene detection; else histogram detector.
- torch + open_clip_torch — CLIP/SigLIP embeddings for dedup; else perceptual
  hash.
- timm — DINOv2 embeddings; else perceptual hash.
- openai-whisper / faster-whisper / whisper.cpp — transcription; else visual-only.
- Tesseract CLI — optional OCR inside the local detail dossier; else text-region
  geometry still runs.
- Local ONNX object detector + classes file — optional OpenCV-DNN object tags on
  top evidence frames only; there is no `onnxruntime` dependency.

All soft deps are attempted by `install.sh` but their failure is non-fatal.

## 3. Component specifications

### 3.1 lib/common.py
- `image_tokens(w, h, tier)` — Claude visual-token estimate using 28x28 patch
  accounting, standard tier (`max_edge=1568`, `max_tokens=1568`) or high tier
  (`max_edge=2576`, `max_tokens=4784`).
- `grid_tokens(cols, rows, cell_w, cell_h)` — cost of one contact sheet.
- `resized_image_size(w, h, tier)` — aspect-preserving size after Claude-visible
  edge/token constraints.
- `probe_video(path)` -> `VideoMeta(duration_s, fps, width, height, n_frames,
  has_audio, codec)` via ffprobe JSON.
- JSON IO, dir helpers, `hhmmss` timecode formatting.

### 3.2 expected-result control
- `scripts/lib/control.py` defines presets for analysis, forensic, creative
  edit, shorts, storyboard, and defect search.
- `run_pipeline.py --expected-result` routes free-form task text to a preset
  with deterministic keyword weights, records the routing audit in
  `control.json`, and applies the selected sampling controls. `--preset` and
  explicit CLI knobs override routing.
- Sampling controls include budget, target package tokens, grid size, cell
  width/height, `brief_mode`, detail frame count, vision tier, detector
  threshold/min-scene length, and `selection_profile`.
- `selection_profile=storyboard` activates paired state probes, frame
  self-information probes, flash-context probes, and a state-first budget reducer
  for quiet mid-scene evidence; `selection_profile=event` favors rare
  high-change events.
- `selection_profile=forensic` activates direct frame-stream selection. With
  auto budget, `run_pipeline.py --preset forensic` sets `budget=n_frames`,
  `min_gap_s=0`, and coverage/readiness/observability targets to 100, then QA
  gates all three. This is the intended route for exhaustive evidence and zero
  unobserved signal mass.

### 3.3 detect_scenes.py
- Input: video. Output: `scenes.json`.
- PySceneDetect `ContentDetector` (threshold default 27.0) or `AdaptiveDetector`;
  `auto` picks adaptive for clips > 60s. Histogram (HSV correlation) fallback.
- Scene record: `{index, start_s, end_s, start_frame, end_frame, duration_s}`.

### 3.4 extract_keyframes.py (core)
- Input: video + `scenes.json`. Output: `keyframes/`, `keyframes.json`,
  optional `embeddings.npy` + `embeddings_index.json`.
- Per-frame change score on downscaled frames:
  `0.55*pixel_delta + 0.25*laplacian_delta + 0.15*hsv_hist_delta + 0.05*entropy_delta`.
- Storyboard mode also computes frame self-information from center-weighted edge
  density, contrast, entropy, and color presence. This catches stable panels and
  labels whose transition delta is small after the first frame.
- Builds a policy frontier per scene: scene start, accumulated-change peaks,
  explicit local peaks for short rare events, paired state probes, frame
  information probes, flash-context probes, coverage anchors for long scenes, and
  scene end when it adds state. Scene caps still come from
  `sqrt(scene_energy + duration_prior)`.
- Optional `audio.json` peaks add `audio_peak` candidates. Both legacy `frame`
  and v1.9 `frame_index` are accepted, and robust audio z-score/energy is
  converted into selector salience without forcing audio on silent/no-audio
  clips.
- Enforces global `budget` with profile-specific convergence. Balanced/event
  profiles use structural scene-start quota plus a salience/coverage/observability
  greedy selector. Storyboard mode gives state candidates first claim on the
  budget, then fills leftover slots with starts/context/other evidence. The
  observability term approximates marginal gain over the per-frame change field
  with an exponential nearest-selected-frame kernel.
- Forensic mode is separate from the frontier selector: it creates candidates
  from the frame stream at `min_gap` stride. When stride is one frame and budget
  covers all frames, the selection audit must report signal capture `1.0`,
  unobserved signal mass `0.0`, and observability `100.0`.
- Embedding dedup: greedy cosine-similarity removal vs last kept (`open_clip` for
  clip/siglip, `timm` for dino, perceptual-hash DCT fallback). Threshold = cosine
  similarity; higher keeps more.
- Keyframe record: `{id, file, frame_index, timestamp_s, timecode, scene_index,
  change_score, reason, width, height, embedding_id}`.
- `selection_audit`: selector version, reason counts, high-salience candidate
  recall, salience mass capture, capture radius, salience floor, and top
  captured/missed candidate frames, plus state observability, unobserved signal
  mass, and blindspot windows.

### 3.5 motion_summary.py
- Input: video + `keyframes.json`. Output: `motion.json`.
- Farneback dense optical flow on downscaled stream (default 0.25), every Nth
  frame (stride 2) within each keyframe gap.
- Per 3x3 region: mean flow vector + magnitude -> direction label + magnitude
  bucket. One-line natural-language summary per gap.
- Gap record: `{gap_id, from/to_keyframe, from/to_timecode, overall_magnitude,
  overall_bucket, regions[], summary}`.

### 3.5b audio_profile.py
- Input: video. Output: `audio.json`.
- Uses ffmpeg to stream 8kHz mono signed 16-bit PCM from stdout in bounded
  chunks. It does not call `communicate()` on full decoded audio and does not
  depend on scipy/librosa.
- Emits `has_audio`, sample rate, chunk count, `rms_stats`, `peaks`,
  `transients`, `silence_ranges`, and event entries with `timestamp_s` and
  `frame_index`.
- Long audio remains bounded by chunk size; no-audio and decode failures emit a
  valid empty profile so downstream selectors can no-op.

### 3.5c spatial_reframe.py
- Input: video + `motion.json`. Output: optional `reframe.json`.
- Converts motion center-of-mass and lightweight Haar face anchors into smoothed
  crop centers for supported aspects, currently `9:16`.
- Records crop windows in normalized and pixel coordinates. The renderer still
  applies bounded crop math at render time so bad centers cannot leave the
  source frame.

### 3.6 transcribe_align.py
- Input: video + `scenes.json` + `keyframes.json`. Output: `transcript.json`.
- Backend priority: whisper.cpp (16k mono wav via ffmpeg, `-oj` JSON) >
  faster-whisper > openai-whisper.
- Each segment tagged `scene_index` + `keyframe_ids` in range.
- `propose_sections(target_s)` groups contiguous scenes to ~target length, each
  with its own transcript slice.

### 3.7 coverage_audit.py
- Input: video + `scenes.json` + `keyframes.json` + optional `motion.json`.
  Output: `coverage.json`.
- Computes strict scene-count coverage, duration-weighted scene coverage,
  max/mean/p95 temporal keyframe gaps, high-motion gap risk, and a score:
  `0.45*(0.60*scene_count_score + 0.40*scene_duration_score) + 0.35*cadence_score + 0.20*motion_score`.
- Also computes `evidence_readiness_score`, which blends scene coverage, cadence,
  motion, selection-audit salience capture, and state observability. This score
  is exposed beside conservative coverage; it does not suppress coverage flags.
- Flags uncovered scenes, gaps above the profile threshold, and high-motion gaps
  that deserve either a larger budget or an on-demand full-res frame pull.

### 3.8 suggest_highlights.py
- Input: `keyframes.json`, optional `motion.json`, optional `coverage.json`.
  Output: `highlights.json`.
- Scores moments with:
  `0.42*normalized_change + 0.24*adjacent_motion + 0.22*signal_peak + 0.12*boundary_bonus`.
- Emits ranked edit/inspection moments, scene summaries, and review flags.

### 3.8b detail_dossier.py
- Input: `keyframes.json` plus optional motion, coverage, and highlights.
  Output: `detail_dossier.json` and `detail_dossier.md`.
- Uses OpenCV/NumPy to emit local evidence atoms: shot class, text-like region
  boxes, text band count, text zone, exposure, palette, color temperature, edge
  density, skin-tone region ratio, selector reason, motif recurrence, transition
  deltas, scene summaries, and optional Tesseract OCR.
- Optional object probes use OpenCV DNN with user-supplied `--onnx-model` and
  `--onnx-classes`, bounded by `--object-max-frames`. Unknown model output shapes
  set `object_probe.status="unsupported_output_shape"` instead of failing the
  dossier.
- Reports `evidence_atom_count`, atoms per keyframe, atoms per ranked moment,
  text-like keyframe ratio, recurring motif count, OCR status, and the exact
  objective used to count detail.

### 3.9 build_package.py
- Input: `keyframes.json` (+ optional `motion.json`, `transcript.json`,
  `detail_dossier.json`).
  Output: `package/` with `contact_sheets/`, `detail_frames/`, `package.md`,
  `package.json`, `token_report.json`.
- Contact sheets: PIL grids, default 3x3, cell 512x288 + 22px caption strip per
  cell (`#id  timecode`); presets and CLI may choose compact cells for
  vision-first storyboard runs.
- Detail frames: top-K by change score, full resolution.
- `package.md`: full mode writes how-to-read, keyframe timeline, motion
  sentences, transcript by section, coverage audit, ranked moments, local detail
  summary, sheet index, and detail index. Compact mode writes the irreducible
  visual contract and sheet index for low-text storyboard packages.
- `token_report.json`: package tokens (sheets+details+text) vs every-frame vs
  1fps, with reduction ratios, brief mode, and sheet geometry.

### 3.10 build_model_context.py
- Input: scenes, keyframes, motion, coverage, highlights, token report, optional
  transcript, optional detail dossier. Output: `package/model_context.md` and
  `package/model_context.json`.
- Builds one evidence packet per scene: time range, confidence from coverage,
  keyframe citations (`#id@timecode`), motion summaries, ranked moments, local
  detail observations/transitions, and transcript snippets.
- Emits a reasoning contract for Claude/LLM use: cite keyframes and timecodes,
  do not invent detail between sampled frames, request full-resolution frames
  when fine detail matters, and validate EDL before rendering.

### 3.10b build_agent_memory.py
- Input: scenes, keyframes, motion, coverage, highlights, detail dossier,
  package JSON, token report, and control. Output:
  `package/agent_memory.md` and `package/agent_memory.json`.
- Writes stable `ff://` handles for keyframes, source regions, contact-sheet
  cells, motifs, transitions, and edit anchors.
- Records source-frame boxes (`source_bbox_px`, `source_bbox_norm`) and
  contact-sheet boxes (`cell_bbox_px`, `label_bbox_px`,
  `visible_frame_bbox_px`) so future editing agents can resume spatial
  reasoning after context loss.
- Emits a rehydration prompt that tells a fresh agent exactly which files to load
  and how to interpret coordinates.
- Patches `package/package.json` with an `agent_memory` index:
  `load_first=agent_memory.md`, `files.coordinate_ledger=agent_memory.json`,
  stable handle prefix, coordinate contract, and anchor/region summary counts.

### 3.11 run_pipeline.py
- Orchestrates all stages into a single run dir. Auto-profile at 5-min threshold.
  Auto budget planning uses duration, scene count, sqrt frame volume, grid token
  cost, detail-frame reserve, and target package tokens. Writes `run.json`
  manifest with the budget plan.
- Runs a bounded self-refinement loop by default. When `coverage.json` falls
  below `--coverage-target` or carries structural flags, the loop increases
  budget, lowers min-gap, reruns keyframes/motion/coverage, and records each
  pass in `run.json`.
- Accepts `--control`, `--preset`, `--expected-result`, `--selection-profile`,
  `--scene-threshold`, and `--min-scene-len`; writes `control.json`; passes the
  control contract into model context and QA. Preset/control values apply unless
  the same CLI destination was explicitly set by the user.
- v1.9 controls: `--audio-profile auto|off`, `--spatial-reframe off|9:16`,
  `--onnx-model PATH`, `--onnx-classes PATH`, and `--object-max-frames N`.
  Audio profiling runs whenever source audio exists and is independent of
  transcript generation.

### 3.12 get_frame.py
- Resolves `--id` (via keyframes.json), `--timecode`, or `--frame` to a frame
  index; writes a full-res JPEG. The model's detail escape hatch.

### 3.13 render_edl.py
- Input: `edl.json` + source. Output: rendered mp4.
- Builds per-segment ffmpeg commands (seek+duration, vf/af filtergraphs for
  speed/punch_in/fade/drawtext), concatenates surviving segments. `--dry-run`,
  `--preview`, `--crf`. `broll` ops flagged as gaps.
- `effect:auto_reframe` uses `aspect`, `center_x`, and `center_y` to add a
  bounded crop expression. `validate_edl.py` ensures centers are normalized
  before render.
- Runs `validate_edl.py` before rendering to catch schema, timecode, source
  bounds, and impractical op errors before ffmpeg execution.

### 3.14 build_report.py
- Input: package JSON, token report, coverage, highlights, keyframes, optional
  detail dossier.
  Output: `package/report.html`.
- Produces a local human inspection dashboard with coverage metrics, ranked
  moments, model-context/detail links, contact sheets, detail frames, keyframes,
  local detail atom metrics, and token math.

### 3.15 build_timeline.py / qa_gate.py
- `build_timeline.py` emits `package/timeline.svg`: scene spans, keyframe dots,
  highlight markers, and coverage score.
- `qa_gate.py` emits `qa_report.json` and fails the pipeline when required
  artifacts, model-context contract, or minimum practical thresholds are missing.
- `math_regression.py` checks image-token estimates, contact-sheet savings,
  selection invariants, state-observability math, coverage math, EDL timecode
  parsing, model-context packet shape, answerability decoder invariants,
  detail-dossier atom/motif/transition invariants, audio-profile event contracts,
  auto-reframe crop bounds, ONNX optional
  degradation, and agent-memory coordinate invariants.
- `benchmark_selectors.py` generates a synthetic 90s 1080p needle-event clip and
  compares Morphena against every-frame, raw 1fps, same-budget uniform,
  scene-start, global top-change raw, scene+change hybrid raw, and packaged
  ablation baselines. Gates include event recall, 10x efficiency lift vs hard raw
  baselines, and 10x token lift vs every-frame.
- `benchmark_task_suite.py` adds expected-result storyboard retrieval plus dense
  uniform contact-sheet stress baselines. The dense stress gate is separate from
  the frame-count-controlled >50x packaged-baseline gate.
- `benchmark_answerability.py` runs the real pipeline, decodes actual
  contact-sheet cells, verifies model-context citations, checks that every
  keyframe id appears exactly once in the package index, and compares
  answerability-per-token against raw, packaged, phase-swept, and dense packaged
  baselines.

### 3.16 check_env.py / install.sh
- `check_env.py`: prints required/optional capability table; exit nonzero only if
  hard reqs missing.
- `install.sh`: resolves plugin root; links/copies into `~/.claude/plugins/`;
  registers in `settings.json` `enabledPlugins`; creates `.venv`; installs hard
  deps then attempts soft deps (non-fatal); prints ffmpeg/whisper.cpp guidance;
  runs `check_env.py`.

## 4. Data contracts (JSON)

All sidecar files are stable contracts between stages. Downstream scripts read by
field name. The `id` field of a keyframe is the canonical reference the model and
`get_frame` use. v1.9 adds `audio.json` and optional `reframe.json`; both are
sidecars, not mandatory model inputs. See each component above for record shapes.

## 5. EDL schema (model output -> renderer)

```json
{
  "source": "path/to/input.mp4",
  "timeline": [
    {"op": "keep", "in": "TC", "out": "TC", "note": "..."},
    {"op": "cut", "in": "TC", "out": "TC"},
    {"op": "speed", "in": "TC", "out": "TC", "factor": 2.0},
    {"op": "overlay_text", "in": "TC", "out": "TC", "text": "...", "position": "lower-third"},
    {"op": "effect", "in": "TC", "out": "TC", "effect": "punch_in", "amount": 1.15},
    {"op": "effect", "in": "TC", "out": "TC", "effect": "auto_reframe", "aspect": "9:16", "center_x": 0.5, "center_y": 0.5},
    {"op": "broll", "in": "TC", "out": "TC", "note": "..."}
  ]
}
```
Ops: `keep, cut, trim, speed, overlay_text, effect(punch_in|fade_in|fade_out|
crossfade|auto_reframe), broll`. Timecodes `HH:MM:SS.mmm` or seconds.

## 6. Configuration

`config/defaults.json` holds default knobs (budgets, thresholds, grid size). CLI
flags override. Profiles (`short`/`long`) set budget and transcript defaults.

## 7. Security / safety

- No network egress required by the pipeline; model input is the curated package
  only, sent by the user's existing Claude Code session.
- Render is the only irreversible op; the skill requires explicit confirmation of
  output path.
- Scripts validate input existence and fail with clear messages.
