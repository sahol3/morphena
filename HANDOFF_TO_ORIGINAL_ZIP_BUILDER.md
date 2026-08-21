# Morphena Handoff For The Original Zip Builder

Date: 2026-07-02
Current source path: `G:\elIte-heights\Frameforge\frame-forge\frame-forge`
Current installed plugin path: `C:\Users\sahol\.claude\plugins\frame-forge`
Current plugin version: `1.9.1`

## Why This Exists

The first zip got the basic idea working, but the user pushed hard on three
things: it felt too primitive, it needed mathematically defensible claims, and it
needed to match how Claude Code and LLMs actually consume video evidence.

Morphena is now an evidence compiler and durable visual memory for Claude: it
selects task-relevant frames, compresses them into contact sheets, explains
uncertainty, estimates Claude vision cost with 28x28 patch math, creates a
model-facing evidence contract, builds a local visual detail dossier, emits a
long-lived coordinate ledger, can switch into forensic every-frame mode when
absolute readiness/observability matters more than token savings, and now adds
low-RAM streamed audio events, optional vertical reframe windows, and bounded
OpenCV-DNN ONNX object probes. A misplaced v1.9 lane was removed in `1.9.1`;
the real target is Claude Code plus local render/tool workflows. It validates itself
against raw, packaged, dense-packaged, package-grounded answerability, real-world
detail, agent-memory, forensic-completeness, and v1.9 low-RAM correctness runs.

## Current State

- Source plugin is at version `1.9.1`.
- Installed plugin is refreshed to `1.9.1`.
- `frame-forge.zip` has been rebuilt after the v1.9.1 cleanup.
- The manifest is valid JSON and advertises compact briefs, cell geometry,
  frame-information probes, flash-context probes, phase-swept baselines, and
  dense contact-sheet adversary benchmarking, answerability/citation gates,
  local detail dossiers with evidence atoms, persistent agent memory with
  source-frame coordinates, contact-sheet coordinates, stable `ff://` handles,
  edit anchors, motifs, transitions, and a rehydration prompt, plus forensic
  frame-stream selection for 100/100 readiness and observability.

## What Changed Since The First Zip

- v0.2-v0.7 moved the project from sampler to benchmarked evidence package:
  multi-signal scoring, coverage audit, self-refinement, QA, model context,
  Claude patch-token accounting, controls, and hard raw-frame baselines.
- v0.8-v1.0 added frontier policy-ensemble selection, local rare-event peaks,
  selection audit, evidence readiness, state observability, and blindspot math.
- v1.1 added task-aware storyboard selection with paired state probes for quiet
  mid-scene evidence and `benchmark_task_suite.py`.
- v1.2 added expected-result routing and `benchmark_portfolio.py`, keeping event
  and task claims separate.
- v1.3 added compact vision-first package briefs, end-to-end `cell_width` /
  `cell_height` / `brief_mode` controls, and dense uniform contact-sheet stress
  baselines.
- v1.4 added frame self-information probes, flash-context probes, phase-swept
  dense baselines, irregular task timing, long-sparse dense stress validation,
  state-first storyboard budget convergence, and 72x40 ultra-compact storyboard
  contact sheets.
- v1.5 added `benchmark_answerability.py`: a package-grounded visual QA benchmark
  that decodes actual contact-sheet cells, requires `model_context.json`
  citations, checks package-index equality against `keyframes.json`, and scores
  answerability-per-token against raw, packaged, phase-swept, and dense-packaged
  baselines.
- v1.6 added `detail_dossier.py`: a local OpenCV/NumPy evidence-atom stage that
  measures shot class, text-region geometry, text bands/zones, palette/exposure/
  texture, skin-tone region ratio, motif recurrence, transition deltas, scene
  summaries, and optional Tesseract OCR. The dossier is threaded through
  `run_pipeline.py`, `package.md/json`, `model_context.md/json`, `report.html`,
  `qa_gate.py`, README/docs/skills, and math regression.
- v1.7 added `build_agent_memory.py`: a persistent editing-agent memory stage
  that emits `package/agent_memory.md/json` with source-frame coordinates,
  contact-sheet cell coordinates, detail-region references, motif references,
  transition references, edit anchors, stable `ff://` handles, artifact paths,
  and a rehydration prompt for fresh agent contexts. It also patches
  `package/package.json` with `agent_memory.load_first`,
  `agent_memory.files.coordinate_ledger`, stable handle prefix, coordinate
  contract, and anchor/region summary counts.
- v1.8 added `selection_profile=forensic`: direct frame-stream selection for
  cases where the user wants coverage, evidence readiness, and state
  observability all honestly gated at 100. `--preset forensic` sets
  `budget=n_frames`, `min_gap=0`, readiness/observability targets to 100, and
  QA thresholds to enforce those targets.
- v1.9 added the hardware-constrained expansion lanes: streaming ffmpeg PCM
  audio profiling (`audio.json`), audio-peak selector integration, low-cost
  `spatial_reframe.py` 9:16 crop memory, renderer/validator support for
  `effect:auto_reframe`, and optional OpenCV-DNN ONNX object probes bounded to
  top evidence frames.
- v1.9.1 removed a misaligned v1.9 lane and all related smoke/math/docs
  claims because it did not match the actual Claude Code + local tool workflow.

## Main Architecture

LLMs do not watch video continuously. They receive images, text, timestamps,
transcripts, and instructions inside a finite context window. Morphena does
seven things before Claude reasons:

1. Preserve broad temporal coverage.
2. Preserve rare/high-change events.
3. Preserve task-referred quiet states, not only flashy deltas.
4. Package evidence so Claude can cite keyframe ids and request full-res frames
   when detail is uncertain.
5. Add local, checkable detail atoms before Claude writes semantic claims.
6. Emit durable coordinate memory so a later editing agent can reload what was
   seen without depending on chat context.
7. When explicitly requested, switch from efficient sampling to forensic
   every-frame evidence so the observability kernel has zero unobserved signal
   mass.

The core math lives in `scripts/lib/common.py`: `resized_image_size`,
`image_tokens`, and `grid_tokens`. The task contract lives in
`scripts/lib/control.py`. The model-facing reasoning contract lives in
`package/model_context.md/json`. The long-term editing memory lives in
`package/agent_memory.md/json`.

## v1.8 Benchmark Evidence

Event benchmark report:
`frame-forge-runs/benchmark-v16/benchmark_report.json`

Short task-aware storyboard benchmark report:
`frame-forge-runs/task-suite-v12/task_benchmark_report.json`

Long-sparse task-aware storyboard benchmark report:
`frame-forge-runs/task-suite-v13-long/task_benchmark_report.json`

Package-grounded answerability benchmark report:
`frame-forge-runs/answerability-v3/answerability_report.json`

Real-world agent-memory validation:
`frame-forge-runs/real-world-v17-agent-memory-final`

Forensic 100-readiness validation:
`frame-forge-runs/real-world-v18-forensic-100`

Event selector gate:

- `event_recall`: `1.0`
- `utility_per_10k_tokens`: `3.9742`
- `efficiency_lift_vs_1fps_raw`: `279.87x`
- `efficiency_lift_vs_uniform_budget_raw`: `47.65x`
- `efficiency_lift_vs_global_top_change_raw`: `15.83x`
- `efficiency_lift_vs_scene_change_hybrid_raw`: `15.83x`
- `token_lift_vs_every_frame_raw`: `592.91x`

Task-aware storyboard gate:

- `required_recall`: `1.0`
- Short `package_tokens`: `164`
- Short `reduction_vs_every_frame`: `8370.7x`
- Short `lift_vs_best_raw_existing`: `2183.94x`
- Short `lift_vs_best_packaged_existing`: `50.21x`
- Short `lift_vs_best_dense_packaged_stress`: `30.48x`
- Long-sparse `package_tokens`: `164`
- Long-sparse `reduction_vs_every_frame`: `15752.2x`
- Long-sparse `lift_vs_best_raw_existing`: `8198.74x`
- Long-sparse `lift_vs_best_packaged_existing`: `680.16x`
- Long-sparse `lift_vs_best_dense_packaged_stress`: `69.40x`

Package-grounded answerability gate:

- `answer_accuracy`: `1.0` over 16 referred visual state questions
- `citation_integrity`: `1.0`
- `package_index_integrity`: `1.0`
- `package_tokens`: `164`
- `lift_vs_best_packaged_existing`: `55.51x`
- `lift_vs_best_dense_packaged_stress`: `43.41x`

The honest claim is precise: Morphena is >10x better in evidence-per-token
than strong raw-frame baselines on the needle-event benchmark; >50x better than
frame-count-controlled existing-style packaged baselines on the short irregular
referred-state benchmark; and >50x better than the best dense uniform
contact-sheet stress baseline on the long-sparse irregular referred-state
benchmark. The v1.5 extension proves that the compact package itself can answer
the referred visual questions with complete citation and index integrity. It is
not a universal proof against every possible task-aware selector or real-world
dataset.

v1.7 real-world agent-memory gate on `real-world.mp4`:

- `coverage_score`: `100.0/100`
- `evidence_readiness_score`: `99.3/100`
- `state_observability_score`: `95.3/100`
- `keyframes`: `54`
- `contact_sheets`: `6`
- `detail_frames`: `8`
- `ranked_moments`: `10`
- `detail_atom_count`: `941`
- `detail_atoms_per_keyframe`: `17.426`
- `text_like_keyframes`: `53/54`
- `recurring_motifs`: `15`
- `agent_memory_run_id`: `ff-78dc7214a187`
- `agent_memory_region_refs`: `546`
- `agent_memory_edit_anchors`: `22`
- `package_json_agent_memory_load_first`: `agent_memory.md`
- `package_json_agent_memory_prefix`: `ff://ff-78dc7214a187/`
- `package_tokens`: `25870`
- `reduction_vs_every_frame`: `36.8x`
- `qa_gate`: passed
- Agent-memory note: future editing agents should load
  `package/agent_memory.md` first and keep `package/agent_memory.json` available
  as the exact coordinate ledger. If they start from `package/package.json`,
  read `agent_memory.load_first` and
  `agent_memory.files.coordinate_ledger`.
- OCR note: Tesseract is not installed on this machine, so OCR status is
  `unavailable`; text-region geometry still ran.

v1.8 forensic 100-readiness gate on `real-world.mp4`:

- `coverage_score`: `100.0/100`
- `evidence_readiness_score`: `100.0/100`
- `state_observability_score`: `100.0/100`
- `signal_capture`: `1.0`
- `unobserved_signal_mass`: `0.0`
- `keyframes`: `611/611`
- `contact_sheets`: `68`
- `detail_frames`: `16`
- `detail_atom_count`: `8048`
- `text_like_keyframes`: `605/611`
- `recurring_motifs`: `29`
- `agent_memory_run_id`: `ff-5de3d4e43c2c`
- `agent_memory_region_refs`: `4430`
- `agent_memory_edit_anchors`: `22`
- `package_tokens`: `160896`
- `reduction_vs_every_frame`: `5.9x`
- `qa_gate`: passed with min coverage/readiness/observability all set to `100`.
- Claim boundary: this is a completeness mode, not the efficiency mode. It
  spends every-frame evidence to make the observability score mathematically
  true.

## v1.9 Low-RAM Expansion Evidence

Source smoke:
`frame-forge-runs/regression-smoke-v19`

Key v1.9 smoke metrics:

- Synthetic source includes an audio transient.
- `audio.json`: `has_audio=true`, profile `streaming_rms_v1`, `peaks=1`,
  `transients=3`.
- Coverage=`100.0/100`, readiness=`99.1/100`, observability=`94.0/100`.
- Detail atoms=`131`, memory anchors=`15`, token reduction=`3.8x`.

Source math regression now covers:

- Streaming audio no-audio/silence/transient contracts and selector
  `audio_peak` survival under budget pressure.
- Bounded `auto_reframe` crop expression generation.
- ONNX-absent object probe degradation while preserving deterministic atoms.

Implementation boundaries:

- No new required dependencies.
- No PyTorch, librosa, scipy, or onnxruntime in the default v1.9 path.
- ONNX object tagging requires explicit local `--onnx-model` and
  `--onnx-classes` paths and only runs on bounded top evidence frames.
- Audit note: the first v1.9 task benchmark run caught a compact-package
  regression. Selection recall stayed `1.0`, but compact `package.md` had grown
  from 164 package tokens to 226 because detail-dossier summaries leaked into
  the vision-first brief. `scripts/build_package.py` now keeps compact mode as a
  tiny visual index; detail atoms remain in sidecars.

## Smoke And QA State

Source smoke:
`frame-forge-runs/regression-smoke-v19-final`

Key smoke metrics:

- `ok`: true
- `coverage_score`: `100.0`
- `evidence_readiness_score`: `99.1`
- `state_observability_score`: `94.0`
- `reduction_vs_every_frame`: `3.8x`
- `detail_atom_count`: `131`
- `agent_memory_edit_anchors`: `15`
- `agent_memory_region_refs`: `55`
- `audio_profile`: streamed RMS profile with `peaks=1`, `transients=3`.
- EDL validation and render passed.
- Spatial reframe pipeline passed separately:
  `frame-forge-runs/regression-spatial-v19/run`, `reframe.json` windows=`7`.
- Real-world audit run passed:
  `frame-forge-runs/real-world-v19-audit`, with 7 scenes, 61 keyframes,
  audio peaks=`10`, transients=`10`, coverage=`100.0/100`,
  readiness=`99.4/100`, observability=`95.8/100`, detail atoms=`1067`,
  memory anchors=`21`, region refs=`628`, reduction=`34.1x`, and QA passed.

Regression:

- `python scripts/math_regression.py` passed.
- `python -m compileall -q scripts` passed.
- Source manifest/config JSON validation passed.
- Selector benchmark passed:
  `frame-forge-runs/benchmark-v19-audit`, event recall=`1.0`, lift vs 1fps raw
  `192.49x`, lift vs global top-change raw `14.52x`.
- Task benchmark first failed due compact text overhead:
  `frame-forge-runs/task-suite-v19-audit`, packaged lift=`40.41x`.
- Task benchmark passed after compact-mode fix:
  `frame-forge-runs/task-suite-v19-audit-fix`, package tokens=`164`,
  recall=`1.0`, packaged lift=`50.21x`, dense stress lift=`30.48x`.
- Answerability passed:
  `frame-forge-runs/answerability-v19-audit`, accuracy=`1.0`,
  citation integrity=`1.0`, package-index integrity=`1.0`,
  packaged lift=`55.51x`, dense stress lift=`43.41x`.
- Portfolio aggregation passed:
  `frame-forge-runs/portfolio-v19-audit`, `ok=true`.
- `python scripts/benchmark_task_suite.py --work-dir frame-forge-runs/task-suite-v12` passed.
- `python scripts/benchmark_task_suite.py --work-dir frame-forge-runs/task-suite-v13-long --scene-len 45 --fps 6 --width 1280 --height 720 --min-dense-packaged-stress-lift 50 --min-best-packaged-lift 50` passed.
- `python scripts/benchmark_answerability.py --work-dir frame-forge-runs/answerability-v3` passed.
- Source portfolio aggregation passed:
  `frame-forge-runs/portfolio-v4`.
- Installed plugin validation passed:
  `frame-forge-runs/installed-regression-v20`, including streamed audio,
  `agent_memory.md/json` generation, and QA `memory_anchors=15`.
- Installed answerability validation passed:
  `frame-forge-runs/installed-answerability-v1`.
- Installed manifest readback, compile, env check, and `math_regression.py`
  passed at version `1.9.0` before the `1.9.1` cleanup.
- Installed smoke passed:
  `frame-forge-runs/installed-regression-v20`, with coverage=`100.0/100`,
  readiness=`99.1/100`, observability=`94.0/100`, reduction=`3.8x`,
  detail atoms=`131`, memory anchors=`15`, audio peaks=`1`, transients=`3`, and
  QA/get-frame/EDL/render passed.
- Installed copy was checked after installer exclude fixes: no `real-world.mp4`
  and no `frame-forge-runs` inside `C:\Users\sahol\.claude\plugins\frame-forge`.
- Final `1.9.0` zip verification passed after rebuild: manifest `1.9.0`, 84 entries,
  portable forward-slash archive paths, `.memory` included,
  `.memory/v1.9-low-ram-expansion-pass.md` and
  `.memory/v1.9-git-audit-compatibility-pass.md` included, v1.9 scripts
  included, no `.git`, `.venv`, `frame-forge-runs`, `__pycache__`, `.pyc`,
  `.pyo`, generated zip entries, or `real-world.mp4`.
- v1.9.1 cleanup verification passed:
  source compile, 13-test math regression, source smoke, spatial lane,
  real-world run, compact task benchmark, installed compile/math/smoke, and
  installed payload cleanliness all passed.
- Final v1.9.1 zip verification passed after rebuild: manifest `1.9.1`,
  84 entries, portable forward-slash archive paths,
  `.memory/v1.9.1-misaligned-lane-removal.md` included, v1.9.1 scripts
  included, no `.git`, `.venv`, `frame-forge-runs`, `__pycache__`, `.pyc`,
  `.pyo`, generated zip entries, old removed script, or `real-world.mp4`.

## Files To Read First

- `.claude-plugin/plugin.json`
- `README.md`
- `docs/02_TECHNICAL_SPEC.md`
- `docs/03_LOGIC_FLOW.md`
- `docs/04_MATH_FLOW.md`
- `docs/05_RESEARCH_BENCHMARKS.md`
- `scripts/run_pipeline.py`
- `scripts/build_package.py`
- `scripts/detail_dossier.py`
- `scripts/build_agent_memory.py`
- `scripts/benchmark_task_suite.py`
- `scripts/benchmark_answerability.py`
- `scripts/benchmark_portfolio.py`
- `scripts/lib/common.py`
- `scripts/lib/control.py`
- `.memory/log.md`
- `.memory/v1.4-frame-information-phase-sweep-pass.md`
- `.memory/v1.5-answerability-package-grounding-pass.md`
- `.memory/v1.6-local-detail-dossier-pass.md`
- `.memory/v1.7-agent-coordinate-memory-pass.md`
- `.memory/v1.8-forensic-readiness-100-pass.md`
- `.memory/v1.9-low-ram-expansion-pass.md`

## What Not To Break

- Keep Claude 28x28 patch-token accounting aligned with current Claude vision
  docs.
- Keep `--expected-result` routing and `control.json.routing`.
- Keep compact package controls wired end to end: `cell_width`, `cell_height`,
  and `brief_mode`.
- Keep paired `state_probe` storyboard sampling for quiet state evidence.
- Keep frame self-information and flash-context probes; transition-only sampling
  fails the irregular/long-sparse storyboard tests.
- Keep dense packaged stress baselines separate from the frame-count-controlled
  >50x packaged gate.
- Keep answerability distinct from timestamp recall: package-grounded visual QA
  must decode the actual contact-sheet cells and require model-context citations.
- Keep detail atoms distinct from captions: text-region geometry is layout
  evidence unless OCR text is actually present.
- Keep `agent_memory.md/json` distinct from `model_context.md/json`:
  `model_context` is for immediate reasoning, while `agent_memory` is the
  durable coordinate ledger for later editing agents.
- Keep stable `ff://` handles and the coordinate contract intact: source-region
  boxes are original-frame pixels plus normalized boxes; contact-sheet boxes are
  rendered-sheet pixels with label and visible-frame areas separated.
- Keep forensic 100 honest: only claim readiness/observability `100` when the
  run actually reaches signal capture `1.0` and unobserved signal mass `0.0`.
  Do not round sampled evidence into a completeness claim.
- Keep v1.9 low-RAM lanes honest: audio must stream chunks from ffmpeg and ONNX
  probes must stay optional/top-N/OpenCV-DNN only.
- Keep workflow targets honest: future editor automation should target
  Claude Code/local tool workflows and explicit Node/code-editor integration
  tests, not a separate app path unless the user asks for one.
- Keep installer/package excludes for `real-world.mp4`, generated run dirs,
  `.venv`, and caches. These are validation inputs, not plugin payload.
- Keep the claim boundary honest: benchmarked gains, not universal superiority.
- Keep `model_context.md/json`; it is the bridge from media processing to LLM
  reasoning.

## Good Next Moves

- Add real-world benchmark clips beyond synthetic videos.
- Add task-specific benchmark modes: captioning, VFX planning, defect search,
  social edit selection, and long-form summarization.
- Add a human/model preference harness for package usefulness on real footage.
- Rebuild/install the plugin and zip after every source/doc change intended to
  ship.

Bottom line: this is no longer a primitive frame sampler. It is a benchmarked
Claude evidence compiler with auditable token math and explicit claim
boundaries.

---

# v1.10.0 Session Handoff (2026-07-02)

Version: source at 1.10.0 (plugin.json); INSTALLED COPY AND ZIP STILL 1.9.1 —
rebuild zip + `.\scripts\install.ps1 -SkipOptional` is the first ship step.

## What this session did (rounds 0-11, all committed on master, tree clean)
Read `.memory/log.md` bottom-up — every round has measured evidence. Highlights:
- Selector: CELF lazy greedy, bit-identical, ~240x faster; memory-bounded
  frame emission (forensic 1080p peak 118.6MB, was ~3.8GB OOM).
- Correctness sweep: VFR fps, even reframe dims, trim=REMOVE (BREAKING for
  old EDLs), crossfade removed, run.json-before-QA, atomic writes, DP
  sectioning, prefix-word routing, camera-motion decomposition, zero-lag
  reframe, gap-targeted refinement (+keep-best, forcing fixture in smoke).
- Local models on 3GB/i3 contract: faster-whisper (pipeline peak 650.6MB),
  Tesseract region+wholeframe OCR (cp1252 bug fixed), yolov8n.onnx at
  imgsz=320 in frame-forge-runs/models/ (class-index bug fixed), CLIP
  ViT-B-32-quickgelu retrieval (peak 685MB).
- Retrieval: semantic_index.npz/json per package (fp16, citation-aligned),
  patch_vectors 7x7 grids for region heatmaps; search_context.py modes
  fused/frames/speech/region/temporal (z-fused cross-modal; singleton kinds
  use global stats); /morphena:find-moment command.
- Long videos: run_long.py slices (stream copy, spans re-probed), per-slice
  pipeline + index with ABSOLUTE times, sNN:#id@abs-tc citations,
  master.json/md. EDLs target the ORIGINAL file.
- Micro-detail: spectral-residual saliency atoms + detail_crops/ on-demand
  assets (~90 tok/crop vs ~1200/frame). Per-scene calibrated confidence with
  confidence_basis (knee 2.5/decay 2.0, calibrated by vision-model judgment
  of real sheets).

## Verify (the judges)
- .venv/Scripts/python.exe scripts/math_regression.py  -> 26/26
- scripts/smoke_test.py (2 scenarios incl. forced refinement)
- benchmark_selectors / _task_suite / _answerability / _portfolio (gates:
  recall 1.0; 50.21x/30.48x; 1.0/1.0/1.0 + 55.51x/43.41x)
- Tesseract lives at C:\Program Files\Tesseract-OCR (prepend to PATH in
  harness shells); CLIP weights cache under ~/.cache/huggingface.

## New What-Not-To-Break
- Vectors are retrieval-only, NEVER model input. detail_crops/ and
  semantic_index.* are on-demand assets: zero package tokens until Read.
- Slice citations are absolute-time; run_long spans come from re-probing.
- test_lazy_greedy_matches_exhaustive_greedy pins selector equivalence;
  test_scene_confidence_calibration pins the eye-calibrated constants.

## Next moves (evaluator-blocked or deferred)
- Iso-token Pareto benchmark gates (rewrites the judge; own project).
- Mean-centered DCT motif signatures; crop listings in package.md.
- package.json pointer for semantic_index (currently via run.json).
- Real-model answerability calibration for 72x40 storyboard cells.
