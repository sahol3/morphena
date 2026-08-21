# Morphena

**Token-efficient video understanding and creative editing for Claude Opus, as a Claude Code plugin.**

**Author:** Sahol Mohammad

Feeding raw video to a multimodal model is ruinously token-expensive. Morphena
selects the frames that actually matter — dense through motion, sparse through
stillness, with rare-event retention — with a frontier policy-ensemble selector,
self-audited state observability, submodular signal-coverage gain,
self-refines when coverage is weak,
describes the motion between frames as text, builds a local detail dossier of
visual evidence atoms (text-region geometry, shot grammar, motif recurrence,
palette/exposure/texture probes, optional OCR and bounded ONNX object probes),
writes persistent agent memory
with source/contact-sheet coordinates and rehydration prompts, tiles frames into contact sheets
(many frames at the cost of one image), can switch to a compact vision-first
brief when text would dominate the package, profiles audio peaks/transients from
streamed 8kHz PCM, transcribes speech with Whisper,
audits coverage numerically, verifies package-grounded visual answerability with
citations, and hands Claude Opus a compact package with ranked edit moments, an
LLM reasoning contract, a browsable local report, a timeline SVG, benchmark
evidence, and a QA report.

It then lets Claude reason over that package to make timecode-accurate editing and
VFX decisions, then renders the resulting edit with ffmpeg for the local
Claude Code workflow.

## The one thing to understand

Claude Opus takes **images + text**, not embedding vectors. So embeddings here are
used only to *select and dedupe frames* and to index them for retrieval — never as
direct model input. The model perceives the video through curated image frames
(contact sheets + a few full-res detail frames) plus structured text (timeline,
motion summaries, transcript, and local detail atoms). This delivers the goal —
huge token reduction with full perceptual coverage — through what the model can
actually consume.

## Local model strategy

For very low-memory machines (roughly 1.5-2 GB available RAM), Morphena does
not assume a tiny captioning VLM will be reliable or fast enough to improve the
run by itself. The default local lane is deterministic and cheap:

- OpenCV/NumPy detail atoms always run when core requirements are present.
- Tesseract OCR is optional and only used when the CLI is installed.
- ONNX object detectors are optional through OpenCV DNN only
  (`--onnx-model`, `--onnx-classes`) and run over the top few highlight/detail
  frames, not every keyframe.
- Tiny captioning VLMs remain a slow-path experiment, not the default narrator.

That keeps the system honest: local probes produce checkable evidence; Claude
does the higher-level reasoning over cited frames, motion, transcript, and atoms.

## Install (auto)

```bash
bash scripts/install.sh
```

On Windows PowerShell:

```powershell
.\scripts\install.ps1 -SkipOptional
```

This installs the plugin into `~/.claude/plugins/`, enables it in
`settings.json`, creates a Python venv, installs required deps, attempts optional
deps (embeddings + Whisper, non-fatal if they fail), and prints a capability
report. Restart Claude Code (or reload plugins) afterwards.

**Hard requirements:** Python 3.10+, ffmpeg, numpy, opencv, pillow.
**Optional (graceful fallback):** PySceneDetect, torch+open_clip / timm (SigLIP/
CLIP/DINOv2), whisper.cpp / openai-whisper / faster-whisper, Tesseract CLI OCR.

## Use

```
/morphena:analyze path/to/clip.mp4
```

Optionally configure the expected result before analysis:

```bash
python scripts/init_control.py --out controls/launch_cut.json \
  --expected-result "tight 30 second launch cut with cited edit decisions"

python scripts/run_pipeline.py path/to/clip.mp4 \
  --run-dir frame-forge-runs/launch \
  --control controls/launch_cut.json
```

If you skip the editable control file, `--expected-result` still routes to a
task preset automatically. For example, "quiet mid-scene state map" routes to
storyboard sampling, "find defects and anomalies" routes to defect-search, and
"maximum observability 100" routes to forensic. Explicit `--preset` and CLI
knobs still override the route.

For absolute evidence density, use forensic mode:

```bash
python scripts/run_pipeline.py path/to/clip.mp4 \
  --run-dir frame-forge-runs/clip-forensic \
  --preset forensic
```

Forensic mode sets `selection_profile=forensic`, `budget=n_frames`,
`min_gap_s=0`, and coverage/readiness/observability targets to `100`. It is the
honest way to get `100/100` observability: every frame is represented, so the
state-observability kernel has zero unobserved signal mass. It is intentionally
heavier than normal analysis.

Then ask Claude to understand or edit the clip. Behind the scenes:

```
detect_scenes → audio_profile → extract_keyframes (adaptive + dedup + audio peaks) → motion_summary
             → coverage_audit → [refine if weak] → suggest_highlights
             → detail_dossier [optional ONNX object probes]
             → [optional spatial_reframe]
             → transcribe_align (long/audio) → build_package
             → build_model_context → build_agent_memory
             → build_timeline → build_report → qa_gate
             → [Claude Opus reasons] → validate_edl → render_edl
```

Pull any frame full-resolution on demand:

```
/morphena:get-frame path/to/clip.mp4 #12
```

## What you get per run

```
<run_dir>/
├── scenes.json          # shot boundaries
├── audio.json           # streamed audio RMS peaks/transients/silence sidecar
├── keyframes.json       # selected frames + change scores + reasons
├── keyframes/           # the selected frame JPEGs
├── control.json         # expected result + edit/sampling/QA controls
├── motion.json          # per-gap optical-flow motion sentences
├── reframe.json         # optional 9:16 crop windows when requested
├── detail_dossier.json  # local visual evidence atoms, motifs, text regions
├── detail_dossier.md    # compact human/LLM-readable detail dossier
├── transcript.json      # Whisper segments aligned to scenes + sections
├── package/
│   ├── package.md        # the structured brief (inject as text)
│   ├── package.json      # package manifest, including agent_memory load hint
│   ├── model_context.md  # LLM grounding contract + scene evidence packets
│   ├── model_context.json# structured evidence packets for tools/agents
│   ├── agent_memory.md   # rehydration prompt + durable coordinate index
│   ├── agent_memory.json # source/sheet coordinates, handles, motifs, anchors
│   ├── contact_sheets/   # labelled grids (attach as images)
│   ├── detail_frames/    # full-res high-detail frames
│   └── token_report.json # naive vs package token cost, audited
├── coverage.json         # scene/gap/motion coverage audit with score + flags
├── highlights.json       # ranked edit/inspection moments and scene summaries
├── package/report.html   # local human inspection report
├── package/timeline.svg  # scene/keyframe/highlight timeline
├── qa_report.json        # final artifact/metric quality gate
└── run.json
```

## Skills

| Skill | Role |
|-------|------|
| `video-ingest-plan` | entry point; probes, picks profile, runs the pipeline |
| `adaptive-keyframes` | the change-score + embedding-dedup selection method |
| `transcript-align` | Whisper + scene/keyframe alignment + long-form sections |
| `visual-package` | contact sheets + detail frames + brief + token report |
| `creative-edit-reason` | reason over the package → timecode-accurate EDL |
| `edit-execute` | render the EDL to a finished video via ffmpeg |

## Math upgrades

- The budget greedy runs as lazy greedy (CELF/Minoux): every utility component
  is non-increasing as the selected set grows, so lazy re-evaluation is exact —
  bit-identical selections, ~240x faster on hour-scale candidate pools, with
  the observability kernel evaluated by binary search over the sorted
  selection instead of a per-frame max over the whole kept set.
- Embedding dedup tests max cosine similarity against ALL kept frames, so
  A-B-A shot patterns no longer ship duplicate frames.
- Long-form sectioning is exact dynamic programming with speech-pause credits:
  boundaries land on silence gaps between Whisper segments, not mid-sentence.
- Expected-result routing matches prefix-of-word regexes ('cut' no longer
  matches 'execute') and the bare '100' forensic trigger requires context, so
  a duration mention cannot route to the ~100x more expensive every-frame preset.
- Partial final contact sheets only pay for the rows they use.
- Keyframes use a weighted signal: pixel delta, Laplacian edge delta, HSV
  histogram change, and entropy change.
- The selector builds a candidate frontier from scene starts, accumulated change
  peaks, local rare-event peaks, coverage anchors, and scene ends, then converges
  with a salience/coverage/observability greedy objective under the same frame
  budget.
- The budget selector includes a marginal observability-gain term: selected
  frames act like sensors over the per-frame change field, and new candidates
  earn less if nearby evidence is already explained.
- `keyframes.json` includes a selection audit that measures high-salience visual
  capture: candidate recall, salience mass capture, capture radius, and top
  captured/missed candidate frames.
- `keyframes.json` also reports state observability: exponential-kernel signal
  capture, temporal state coverage, unobserved signal mass, and the highest-risk
  blindspot windows.
- `selection_profile=forensic` switches from frontier compression to direct
  frame-stream evidence. With auto budget, it emits every source frame and gates
  QA on coverage, readiness, and observability all reaching `100.0/100`.
- Budget projection protects high-salience rare events instead of letting
  detector-fragmented scene starts consume the whole frame budget.
- Coverage scoring blends strict scene-count coverage with duration-weighted
  scene coverage, so tiny detector fragments do not count the same as long
  missed shots while still being reported.
- `coverage.json` reports both conservative `coverage_score` and
  `evidence_readiness_score`, which adds salience capture and state observability
  to the scene/cadence/motion audit without hiding structural flags.
- Readiness/observability targets are separate from coverage targets. Normal
  runs stop when coverage is strong; forensic runs keep the stricter targets at
  `100` and fail QA if they are not met.
- Auto budget planning considers duration, scene count, `sqrt(duration_s*fps)`,
  grid density, contact-sheet cell geometry, detail-frame reserve, and a target
  package token budget.
- Token accounting uses Claude's current 28x28 visual-token patch model with
  standard and high-resolution tiers.
- Package controls include `cell_width`, `cell_height`, and `brief_mode`; the
  storyboard preset uses compact 72x40 cells and a tiny visual brief when the
  model needs an index map of ordered state evidence more than prose.
- `control.json` lets the run be configured for expected result, allowed edit
  ops, QA floors, sampling density, token ceiling, transcript behavior, and
  vision tier before analysis.
- `coverage.json` scores scene coverage, max/p95 keyframe gaps, and high-motion
  gap risk before the model makes edit decisions, and includes salience capture
  plus evidence readiness.
- `highlights.json` ranks practical edit/inspection moments from salience:
  change, motion, signal peak, and boundary role.
- `detail_dossier.json/md` adds local visual evidence atoms: shot class,
  text-like region geometry, text bands/zones, palette/exposure/texture probes,
  skin-tone region ratio, motif recurrence, transition deltas, scene summaries,
  optional Tesseract OCR, and optional OpenCV-DNN ONNX object tags over bounded
  top evidence frames.
- `audio.json` is generated from streamed 8kHz mono PCM, so long audio is never
  loaded as one buffer. Audio peaks and transients enter the selector as robust
  z-score candidates while silent or no-audio video remains a no-op.
- `spatial_reframe.py` converts motion center-of-mass evidence into smoothed
  9:16 crop windows; `render_edl.py` validates `effect:auto_reframe` and uses
  bounded crop math so the crop never leaves the source frame.
- The detail objective is measurable:
  `atoms = frame_atoms + transition_atoms + recurring_motifs`, giving a
  practical detail-density score per keyframe and per ranked moment.
- `run.json` records refinement passes: budget, min-gap, coverage score, and stop
  reason for each attempt.
- `model_context.md/json` turns the package into scene-indexed evidence packets
  with explicit rules for grounded LLM reasoning plus scene-level detail
  observations: cite keyframes/timecodes, do not invent unseen detail, request
  full-res frames when uncertain, validate EDL.
- `agent_memory.md/json` lets an editing agent reload the run after context loss:
  stable `ff://` handles, source-frame boxes, contact-sheet cell boxes, region
  refs, motif refs, transition refs, edit anchors, and a short rehydration prompt.
- `package.json.agent_memory` repeats the load-first hint and key counts, so an
  agent that starts from the package directory can discover the durable memory
  without already knowing the file names.
- `benchmark_answerability.py` verifies that the actual contact-sheet pixels plus
  `model_context.json` can answer grounded visual state questions with matching
  citations and complete package-index coverage.
- `qa_report.json` checks that final artifacts are present and meet practical
  coverage/reduction/highlight/model-context thresholds.
- `validate_edl.py` preflights model-authored edits before ffmpeg renders them.
- `math_regression.py` checks token math, coverage scoring, keyframe selection,
  timecode parsing, audio-profile contracts,
  auto-reframe crop bounds, ONNX-probe degradation, and model-context packet
  invariants.
- `benchmark_selectors.py` measures evidence utility per token against
  every-frame, raw 1fps, same-budget uniform, scene-start, global top-change,
  scene+change hybrid, and packaged ablation baselines.
- `benchmark_task_suite.py` adds an expected-result-aware storyboard benchmark:
  quiet mid-scene state windows are required evidence, while flashy changes are
  distractors. It also measures dense uniform contact-sheet stress baselines that
  spend many more packaged frames.
- `benchmark_portfolio.py` aggregates event and task benchmark reports into one
  claim-boundary report, so passing one scenario cannot masquerade as universal
  superiority.

## Smoke regression

```bash
python scripts/smoke_test.py
python scripts/math_regression.py
python scripts/benchmark_selectors.py
python scripts/benchmark_task_suite.py
python scripts/benchmark_answerability.py
python scripts/benchmark_portfolio.py
```

This generates a synthetic cut-heavy clip with an audio transient, runs the full
pipeline, checks coverage/token/model-context/audio assertions, extracts one
frame, renders a minimal EDL, checks the underlying math
contracts separately, and benchmarks rare-event selection against baselines. The
v1.4 event selector gate uses a 90s 1080p
needle-event case and gates against raw 1fps, same-budget uniform, scene-start,
every-frame, global top-change raw, and scene+change hybrid raw baselines.
Current event evidence from `frame-forge-runs/benchmark-v16`: `1.0` event
recall, `3.9742` utility per 10k tokens, `279.87x` efficiency lift vs raw
1fps, `15.83x` vs global top-change raw, `15.83x` vs scene+change hybrid raw,
and `592.91x` token lift vs every-frame.

The v1.4 task-aware storyboard gate uses irregular quiet referred state windows,
flash distractors, phase-swept uniform samplers, and dense uniform contact-sheet
stress baselines. Short evidence from `frame-forge-runs/task-suite-v12`: `1.0`
required-state recall, 164 package tokens, `8370.7x` token reduction vs raw
every-frame, `2183.94x` lift vs best raw existing baseline, `50.21x` lift vs best
frame-count-controlled packaged existing baseline, and `30.48x` lift vs the best
dense packaged stress baseline.

Long-sparse evidence from `frame-forge-runs/task-suite-v13-long`: `1.0`
required-state recall, 164 package tokens, `15752.2x` token reduction vs raw
every-frame, `8198.74x` lift vs best raw existing baseline, `680.16x` lift vs
best packaged existing baseline, and `69.40x` lift vs the best dense packaged
stress baseline.

The v1.5 answerability gate asks the stricter LLM-facing question: can the
generated package itself answer visual questions with citations? Evidence from
`frame-forge-runs/answerability-v3`: `1.0` answer accuracy across 16 referred
state questions, `1.0` citation integrity, `1.0` package-index integrity, 164
package tokens, `55.51x` lift vs the best frame-count-controlled packaged
baseline, and `43.41x` lift vs the best dense packaged stress baseline.

## Profiles

- **short** (≤ ~3.5 min): full creative-editing density.
- **long** (> 5 min): structural pre-pass — larger budget, transcript on,
  sections proposed; edit section by section.

## Docs

- `docs/01_PRD.md` — product requirements
- `docs/02_TECHNICAL_SPEC.md` — components, data contracts, EDL schema
- `docs/03_LOGIC_FLOW.md` — step-by-step control flow
- `docs/04_MATH_FLOW.md` — every formula with worked numbers
- `docs/05_RESEARCH_BENCHMARKS.md` — research sources and benchmark evidence
- `docs/06_V19_AUDIT_AND_COMPATIBILITY.md` — v1.9 audit, compatibility answer,
  regression found/fixed, and verification matrix

## Tuning

See `skills/video-ingest-plan/references/tuning.md` for per-footage settings
(talking head, cinematic, screen recording, product, long-form).

## Honesty about limits

Morphena is an assemble-cut + motivated-effects engine and a perception
optimiser, not a finishing editor or a generative-VFX tool. It identifies *where*
and *what* precisely; deep compositing is handed off. Very fast single-frame events
can be missed between samples — raise the budget, lower the min-gap, or pull the
known timestamp with `get_frame`. Token numbers are estimates from Anthropic's
documented image-cost approximation and are reported per run so you can audit them.

## License

MIT.
