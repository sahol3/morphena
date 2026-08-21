# Morphena v1.9 Audit And Compatibility

**Date:** 2026-07-02
**Version audited:** 1.9.1

## Short Answer

No, this is not "all." v1.9 is a stronger low-RAM base, not the finish line.
It stabilizes practical lanes that were previously partial: streamed audio
events, optional vertical reframe memory, and optional ONNX object tags. It also
removes a misplaced v1.9 lane, because this project is intended for Claude Code
plus local render/tool workflows.
The next frontier is broader real-world corpus testing, Node/Claude Code editing
integration, target-machine performance profiling, and CI-style repeatability.

The latest changes do not fundamentally replace Morphena's core. The core is
still the same evidence compiler:

- visual keyframe selection
- motion summaries
- coverage/readiness/observability audit
- detail dossier
- package/model context
- persistent agent memory
- EDL validation/render
- forensic mode for honest 100/100 observability

v1.9 is mostly additive. The one default behavior that can change analysis is
audio profiling on clips with audio: `audio_peak` candidates can be added to the
selector. That should improve off-screen event and beat capture. Silent/no-audio
video remains a no-op, and the source/installed tests confirm that the older
visual path still passes.

## What Changed Fundamentally

### Additive, Default-Safe

- `audio_profile.py` runs by default only when ffprobe reports audio. It streams
  8kHz mono PCM from ffmpeg and emits peaks/transients/silence without loading
  the whole track.
- `extract_keyframes.py` can now preserve audio events under budget pressure,
  but still relies on visual evidence for visual claims.
- `spatial_reframe.py` is optional and off by default.
- ONNX object probes are optional and require explicit `--onnx-model` and
  `--onnx-classes`; there is no default DNN model path.

### Found During This Audit

The first v1.9 task-aware benchmark run failed one historical gate:

- required recall stayed `1.0`
- package tokens rose to `226`
- lift vs best packaged existing dropped to `40.41x`
- gate target was `50x`

Cause: compact storyboard `package.md` was including detail-dossier summary
text. That broke the compact-mode token contract. Fix:

- compact mode now keeps detail atoms in `detail_dossier.json/md` and
  `package.json`, not in `package.md`
- rerun restored package tokens to `164`
- packaged lift returned to `50.21x`

That means v1.9 works as well as the prior compact package only after this fix.

## Verification Matrix

| Area | Command / run | Result |
|------|---------------|--------|
| JSON contracts | manifest + defaults through `python -m json.tool` | PASS |
| Source compile | `python -m compileall -q scripts` | PASS |
| Environment | `scripts/check_env.py` | PASS core; torch/open_clip/timm absent by design |
| Math contracts | `scripts/math_regression.py` | PASS 13 tests after removing the misplaced lane |
| Source smoke | `frame-forge-runs/regression-smoke-v191-cleanup` | PASS |
| Smoke audio | synthetic pulse in source smoke | `peaks=1`, `transients=3` |
| Smoke QA | source smoke | coverage `100.0`, readiness `99.1`, observability `94.0`, reduction `3.8x` |
| Smoke render | source smoke | EDL validate/render PASS |
| Spatial reframe | `frame-forge-runs/regression-spatial-v191-cleanup` | PASS, `reframe.json` windows `7` |
| Real-world clip | `frame-forge-runs/real-world-v191-cleanup` | PASS |
| Real-world metrics | normal v1.9 run | 7 scenes, 61 keyframes, 1067 detail atoms, 628 region refs |
| Real-world QA | normal v1.9 run | coverage `100.0`, readiness `99.4`, observability `95.8`, reduction `34.1x` |
| Selector benchmark | `frame-forge-runs/benchmark-v19-audit` | PASS |
| Selector metrics | benchmark | event recall `1.0`, lift vs 1fps raw `192.49x`, vs global top-change raw `14.52x` |
| Task benchmark first run | `frame-forge-runs/task-suite-v19-audit` | FAIL packaged lift due compact text overhead |
| Task benchmark fixed | `frame-forge-runs/task-suite-v191-cleanup` | PASS |
| Task metrics fixed | benchmark | recall `1.0`, package tokens `164`, packaged lift `50.21x`, dense stress lift `30.48x` |
| Answerability | `frame-forge-runs/answerability-v19-audit` | PASS |
| Answerability metrics | benchmark | accuracy `1.0`, citation integrity `1.0`, package index integrity `1.0` |
| Portfolio | `frame-forge-runs/portfolio-v19-audit` | PASS, `ok=True` |
| Installed plugin | `C:\Users\sahol\.claude\plugins\frame-forge` | version `1.9.1`, compile/math/smoke PASS |
| Installed payload | installed path check | no removed script, no `real-world.mp4`, no `frame-forge-runs` |
| Installed smoke | `frame-forge-runs/installed-regression-v191-cleanup` | PASS, coverage `100.0`, readiness `99.1`, observability `94.0` |
| Release zip | `G:\elIte-heights\Frameforge\frame-forge.zip` | manifest `1.9.1`, 84 entries, excluded files absent |

## Compatibility Decision

v1.9 is compatible with the v1.8/v1.7 core behavior in the tested paths. It is
not a fundamental rewrite. The compact-mode regression found during audit was
real, fixed, and re-tested.

Expected practical effect:

- normal visual-only clips should behave like before
- clips with audio can select a few more useful frames around sound events
- compact storyboard packages keep the old token advantage after the fix
- real-world normal run looks slightly stronger than the earlier normal
  real-world pass: more keyframes, more atoms, and observability `95.8`
- optional lanes remain optional and do not impose heavy dependencies

## Remaining Work

- Run a small real-world corpus, not one real-world file.
- Measure wall-clock and peak memory on the actual i3/SATA/<2.5GB target.
- Add direct Node/Claude Code editor integration fixtures and tests.
- Add a tiny known-shape ONNX fixture so object-probe `ok` behavior is tested,
  not only disabled/missing/unsupported behavior.
- Add CI or a one-command `verify_release.py` that runs the agreed matrix and
  rebuilds the zip.
- Extend `spatial_reframe` from sidecar memory into edit-reason defaults, so
  vertical exports can consume reframe windows automatically.
