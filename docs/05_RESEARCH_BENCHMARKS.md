# Morphena Research And Benchmark Notes

**Version:** 1.9.1

This document records why Morphena benchmarks evidence-per-token instead of
only checking that scripts pass.

## Claude-Native Grounding

- Claude vision inputs are counted as 28x28 visual-token patches after
  resolution-tier resizing. Morphena uses this patch accounting in
  `scripts/lib/common.py`.
- Claude Code slash commands are lightweight entry points, while skills and
  supporting resources carry task-specific context. Morphena therefore exposes
  `/morphena:configure` and keeps expected-result detail in `control.json`,
  `package/model_context.md`, and `package/model_context.json`.

Primary references:

- https://docs.claude.com/en/docs/build-with-claude/vision
- https://docs.claude.com/en/docs/claude-code/slash-commands
- https://docs.claude.com/en/docs/claude-code/skills

## Video Benchmark Motivation

Recent video-understanding benchmarks make the same point from different angles:
the hard part is retrieving and reasoning over the right temporal evidence, not
merely pushing frames through a model.

- Video-MME covers 900 videos, 254 total hours, and short/medium/long durations
  with video, subtitle, and audio modalities.
- LongVideoBench frames long-video QA as referred-context reasoning over
  interleaved video and text, with inputs up to an hour.
- VideoNIAH uses synthetic "needle in a video haystack" construction to isolate
  retrieval, ordering, and spatio-temporal skills.
- SlowFast-LLaVA and related work point toward token-efficient temporal modeling
  as a first-class design target.

Primary references:

- https://arxiv.org/abs/2405.21075
- https://arxiv.org/abs/2407.15754
- https://arxiv.org/abs/2406.09367
- https://arxiv.org/abs/2503.18943

## Morphena Internal Benchmark

`scripts/benchmark_selectors.py` builds a synthetic 90s 1080p video with 12
sub-second visual events. It then runs the real Morphena pipeline and compares
evidence utility per token against:

- `every_frame_raw`
- `one_fps_raw`
- `uniform_budget_raw`
- `scene_start_fill_raw`
- `global_top_change_raw`
- `scene_change_hybrid_raw`
- `uniform_budget_packaged`
- `global_top_change_packaged`

The utility function is intentionally event-heavy:

```
utility = 0.80 * event_recall + 0.12 * scene_coverage + 0.08 * cadence_score
```

`global_top_change_raw` is a hard external raw-frame baseline: it scans all
frames and keeps the largest visual changes as individual images.
`scene_change_hybrid_raw` is a harder structural variant: scene starts plus the
strongest global changes. The packaged global-change baseline is an upper-bound
ablation because it uses Morphena's own packaging strategy.

`scripts/benchmark_task_suite.py` adds a different task: referred storyboard
state retrieval. It builds an 88s 1080p clip with quiet mid-scene state windows
and full-frame flash distractors. The expected result is an ordered scene-state
map, so the utility function is almost entirely required-window recall:

```
utility = 0.99 * required_recall + 0.005 * scene_coverage + 0.005 * cadence_score
```

The state windows are phase-shifted away from one-fps and uniform grids. This is
intentional: a benchmark for referred-context retrieval should reward finding
the requested evidence, not accidentally landing on it with a generic sampler.

v1.4 adds irregular state timing, phase-swept uniform samplers, frame
self-information probes, flash-context probes, and dense packaged stress rows to
that task benchmark:
`dense_uniform_4x_packaged`, `dense_uniform_8x_packaged`,
`dense_uniform_12x_packaged`, `dense_uniform_16x_packaged`, and
`dense_every_frame_packaged`. These are not frame-count-controlled ablations;
they model a practical adversary that spends many more uniform frames in contact
sheets. Phase-swept variants model an operator who can shift the uniform sampling
phase after seeing a miss.

v1.5 adds `scripts/benchmark_answerability.py`, which checks the object Claude
actually receives. It runs the pipeline, decodes the actual contact-sheet pixels,
answers referred visual state questions from those decoded cells, requires a
matching `#id@timecode` citation in `package/model_context.json`, and requires
the contact-sheet index to contain every `keyframes.json` id exactly once.

v1.8 adds forensic completeness mode. This is not an efficiency claim: it is a
deliberate switch from compressed evidence to every-frame evidence when the user
wants coverage, readiness, and observability all gated at 100.

v1.9 adds low-RAM expansion gates rather than a new headline efficiency claim:
streamed audio profiling, audio-peak selector pressure tests, bounded
auto-reframe crop expressions, and optional OpenCV-DNN object-probe degradation.
These are practicality and correctness checks for i3/SATA/<2.5GB RAM hardware.

## v1.5 Evidence

Event run: `frame-forge-runs/benchmark-v16`

- Event recall: 1.0
- Evidence utility per 10k tokens: 3.9742
- Efficiency lift vs raw 1fps: 279.87x
- Efficiency lift vs same-budget uniform raw: 47.65x
- Efficiency lift vs global top-change raw: 15.83x
- Efficiency lift vs scene+change hybrid raw: 15.83x
- Token lift vs raw every-frame: 592.91x

Short task-aware storyboard run: `frame-forge-runs/task-suite-v12`

- Required state recall: 1.0
- Package geometry: 8x3 grid, 72x40 cells, compact brief
- Package cost: 164 tokens
- Efficiency lift vs best raw existing baseline: 2183.94x
- Efficiency lift vs best frame-count-controlled packaged existing baseline: 50.21x
- Efficiency lift vs best dense packaged stress baseline: 30.48x
- Token reduction vs raw every-frame: 8370.7x

Long-sparse task-aware storyboard run: `frame-forge-runs/task-suite-v13-long`

- Required state recall: 1.0
- Package geometry: 8x3 grid, 72x40 cells, compact brief
- Package cost: 164 tokens
- Efficiency lift vs best raw existing baseline: 8198.74x
- Efficiency lift vs best frame-count-controlled packaged existing baseline: 680.16x
- Efficiency lift vs best dense packaged stress baseline: 69.40x
- Token reduction vs raw every-frame: 15752.2x

Package-grounded answerability run: `frame-forge-runs/answerability-v3`

- Visual questions: 16 referred state questions
- Answer accuracy from actual contact-sheet pixels: 1.0
- Citation integrity in `model_context.json`: 1.0
- Package index integrity: 1.0
- Package geometry: 8x3 grid, 72x40 cells, compact brief
- Package cost: 164 tokens
- Efficiency lift vs best frame-count-controlled packaged existing baseline: 55.51x
- Efficiency lift vs best dense packaged stress baseline: 43.41x

Forensic real-world run: `frame-forge-runs/real-world-v18-forensic-100`

- Source clip: `real-world.mp4`, 12.2s, 50fps, 611 frames.
- Selection profile: `forensic`; selected keyframes: 611/611.
- Coverage: 100.0/100.
- Evidence readiness: 100.0/100.
- State observability: 100.0/100.
- Signal capture: 1.0; unobserved signal mass: 0.0.
- Local detail atoms: 8048.
- Agent-memory region refs: 4430.
- Package: 68 contact sheets, 16 detail frames.
- Package cost: 160896 tokens vs 953160 naive every-frame single-image tokens.
- Reduction vs naive every-frame singles: 5.9x.
- QA gate passed with min coverage/readiness/observability all set to 100.

v1.9 low-RAM source smoke: `frame-forge-runs/regression-smoke-v19-audit-fix`

- Synthetic clip includes a streamed audio transient.
- Audio profile emitted `peaks=1`, `transients=3`, and valid RMS stats.
- Source compile, math regression, smoke, EDL validation, and render all passed.

v1.9 audit benchmarks:

- Selector benchmark: `frame-forge-runs/benchmark-v19-audit`.
  Event recall `1.0`, lift vs raw 1fps `192.49x`, lift vs global top-change raw
  `14.52x`, lift vs scene+change hybrid raw `14.52x`, token lift vs every-frame
  raw `407.78x`.
- Task benchmark first exposed a regression in compact storyboard text:
  `frame-forge-runs/task-suite-v19-audit` had recall `1.0` but package tokens
  rose to `226`, dropping packaged lift to `40.41x` under the `50x` gate.
- After fixing compact mode so detail atoms remain in sidecars rather than
  `package.md`, `frame-forge-runs/task-suite-v19-audit-fix` restored package
  tokens `164`, required recall `1.0`, lift vs best packaged existing `50.21x`,
  and dense packaged stress lift `30.48x`.
- Answerability benchmark: `frame-forge-runs/answerability-v19-audit`.
  Answer accuracy `1.0`, citation integrity `1.0`, package-index integrity
  `1.0`, lift vs best packaged existing `55.51x`, dense packaged stress lift
  `43.41x`.
- Portfolio aggregation: `frame-forge-runs/portfolio-v19-audit`, `ok=true`.

This supports the precise v1.5 claim: Morphena is >10x better in
evidence-per-token than strong raw-frame baselines on the event benchmark, >50x
better than the frame-count-controlled existing-style packaged baselines on the
short irregular referred-state benchmark, >50x better than the best dense
uniform contact-sheet stress baseline on the long-sparse irregular referred-state
benchmark, and the compact package itself can answer the referred visual
questions with complete citation and index integrity. It does not claim universal
superiority over every possible selector or real-world dataset; it proves that
expected-result-aware state probes plus frame self-information beat generic
uniform, scene-start, top-change, phase-swept, and dense-uniform spending
strategies on tasks where the answer is quiet state evidence rather than the
biggest pixel delta.
