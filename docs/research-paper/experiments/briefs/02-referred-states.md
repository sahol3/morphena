# Brief: referred quiet states, short and long sparse

**Run directories:** `raw/task_short/`, `raw/task_long/`
**Script:** `scripts/benchmark_task_suite.py`
**Wall clock:** 826s short, 3,688s long
**Paper section:** 7.4, Figures 6 and 8, both method tables

## Question

When the evidence a task needs is a quiet mid-scene state rather than the largest
visual change, does the selector still find it, and what happens to the advantage
as the source gets longer while the required evidence stays the same size?

## Source, known by construction

Both variants share a design and differ only in scene length.

| Property | Short | Long sparse |
| --- | --- | --- |
| Duration | 88.0s | 352.0s |
| Frames | 880 | 3,520 |
| Resolution | 1920x1080 at 10 fps | 1920x1080 at 10 fps |
| Scenes | 8 | 8 |
| Required state windows | 16 | 16 |
| Flash distractors | 32 | 32 |
| State half-width | 0.1s | 0.1s |

Two properties make this benchmark adversarial rather than easy. The required
windows are phase-shifted away from 1-fps and uniform grids on purpose, so a
generic sampler cannot land on them by accident. And the 32 full-frame flash
distractors are the most visually dramatic thing in the clip while carrying no
required evidence at all, which is precisely the bait a change-ranking selector
is built to take.

## Method

Morphena runs at a budget of 24 frames with an 8x3 contact sheet, 72x40 cells,
compact brief. The baseline set is much larger than the event run:

| Family | Count | Notes |
| --- | --- | --- |
| Raw | 6 | every frame, 1 fps, uniform, scene starts, top change, hybrid |
| Packaged | 4 | same selectors through Morphena's packaging |
| Dense packaged stress | 12 | uniform and phase-swept at 4x, 8x, 12x, 16x, 32x, 64x density |

The dense stress rows model an operator who reacts to a miss by spending far
more uniform frames, and the phase-swept variants get 64 phase trials to shift
the sampling grid after seeing the miss. They are not frame-count controlled.

Utility is almost entirely required-window recall:

```text
utility = 0.99 * required_recall + 0.005 * scene_coverage + 0.005 * cadence_score
```

## Result

| | Short | Long sparse |
| --- | --- | --- |
| Methods scored | 23 | 25 |
| Morphena frames | 24 | 24 |
| Morphena tokens | 164 | 164 |
| Required-state recall | 1.00 | 1.00 |
| Utility per 10k tokens | 60.7134 | 60.67 |
| Lift vs best raw baseline | 2,183.94x | 12,908.66x |
| Lift vs best packaged baseline | 50.21x | 679.40x |
| Lift vs best dense packaged stress | 30.48x | 69.36x |

Package quality audit on the short run: coverage 43.4/100, evidence readiness
36.3/100, state observability 30.3/100. Those are low on purpose. The task asks
for 16 specific windows, not for even temporal coverage, and the selector spends
its budget accordingly.

The single most useful comparison in the whole programme sits here. The selector
that won the event benchmark loses this one: given identical packaging, `global
top change, packaged` recorded required recall 0.00 at 569 tokens. It spent its
budget on the flash distractors.

The cheapest baseline that also reaches recall 1.00 on the short run is `dense
phase sweep 12x packaged` at 6,641 tokens, roughly 40 times the cost for the same
answer. Spending more uniform frames does eventually find the states. It has to
buy most of the timeline to do it.

## Gates

| Gate | Short | Long | Target |
| --- | --- | --- | --- |
| required recall | 1.00 | 1.00 | 0.85 |
| lift vs best raw existing | 2,183.94x | 12,908.66x | 50.0 |
| lift vs best packaged existing | 50.21x | 679.40x | 50.0 |
| lift vs best dense packaged stress | 30.48x | 69.36x | 10.0 |

All pass on both runs.

## What it supports

Task-aware state probes plus frame self-information find quiet referred evidence
that generic uniform, scene-start, top-change, phase-swept, and dense-uniform
spending strategies miss or pay heavily for. The long-sparse variant shows the
direction the formulation predicts: as the source grows while the required
evidence stays the same size, a sampler that allocates by time pays more for the
same answer, and the reported lift against the best packaged baseline moves from
50.21x to 679.40x.

## What it does not support

This is a synthetic source built by the same repository being measured. The
phase-shifting of the required windows is a design decision we made, and a
different choice would move the numbers. The result should be independently
replicated before it carries weight.

The lifts are also large enough to invite misreading. They are utility-per-token
ratios against a named baseline under this benchmark's accounting rules, on a
task whose utility function is 99% recall of windows we planted. They are not a
general statement about video understanding.

## Reproduce

```bash
.venv/Scripts/python.exe scripts/benchmark_task_suite.py --work-dir docs/research-paper/experiments/raw/task_short --budget 24 --grid-cols 8 --grid-rows 3 --scene-count 8 --scene-len 11.0
```

```bash
.venv/Scripts/python.exe scripts/benchmark_task_suite.py --work-dir docs/research-paper/experiments/raw/task_long --budget 24 --grid-cols 8 --grid-rows 3 --scene-count 8 --scene-len 44.0
```

## Artifacts

- `raw/task_short/task_benchmark_report.json`, `raw/task_long/task_benchmark_report.json`
- `raw/*/ground_truth.json` required windows and distractor placement
- `raw/*/referring_story_state_windows*.mp4` the generated sources
- `results/tables/t3_task_benchmark_short.csv`, `t3_task_benchmark_long.csv`
- `results/tables/t4_task_gates_short.csv`, `t4_task_gates_long.csv`
