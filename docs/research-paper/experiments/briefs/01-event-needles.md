# Brief: event needles

**Run directory:** `raw/event_selector/`
**Script:** `scripts/benchmark_selectors.py`
**Wall clock:** 649s
**Paper section:** 7.3, Figures 1 and 7, Table of all methods

## Question

Under a fixed frame budget, can the selector find brief visual events that a
uniform sampler misses, and what does finding them cost in estimated input
tokens?

## Source, known by construction

The benchmark generates its own clip, so event timing is exact rather than
annotated.

| Property | Value |
| --- | --- |
| Duration | 90.0s |
| Resolution | 1920x1080 |
| Frame rate | 10 fps (900 frames) |
| Scenes | 9 |
| Planted events | 12, each under one second |

The events are the needles. Everything else in the clip is filler that a
sampler can safely spend nothing on.

## Method

Morphena runs its real pipeline at a budget of 32 frames with an 8x4 contact
sheet. Eight baselines are scored on the same source under the same token
accounting:

| Family | Baselines |
| --- | --- |
| Raw | every frame, 1 fps, uniform at budget, scene starts plus fill, global top change, scene plus top change |
| Packaged | uniform at budget, global top change |

The two packaged rows use Morphena's own contact-sheet packaging and change only
the selector, which makes them upper-bound ablations.

Utility is the benchmark's own weighted proxy:

```text
utility = 0.80 * event_recall + 0.12 * scene_coverage + 0.08 * cadence_score
```

The headline metric is utility per 10k estimated input tokens.

## Result

| Method | Frames | Tokens | Event recall | Utility per 10k |
| --- | --- | --- | --- | --- |
| Morphena | 32 | 3,615 | 1.00 | 2.6033 |
| global top change, packaged | 32 | 3,615 | 1.00 | 2.5995 |
| uniform at budget, packaged | 32 | 3,615 | 0.25 | 1.1065 |
| global top change, raw | 32 | 49,920 | 1.00 | 0.1882 |
| scene plus top change, raw | 32 | 49,920 | 1.00 | 0.1882 |
| uniform at budget, raw | 32 | 49,920 | 0.25 | 0.0801 |
| scene starts plus fill, raw | 31 | 48,360 | 0.00 | 0.0363 |
| 1 fps, raw | 90 | 140,400 | 0.00 | 0.0142 |
| every frame, raw | 900 | 1,404,000 | 1.00 | 0.0071 |

Package quality audit on this run: coverage 67.2/100, evidence readiness
80.4/100, state observability 74.2/100, signal capture 0.8059, unobserved signal
mass 0.1941.

## Gates

| Gate | Value | Target | Result |
| --- | --- | --- | --- |
| event recall | 1.00 | 0.85 | pass |
| lift vs 1 fps raw | 183.33x | 5.0 | pass |
| lift vs uniform budget raw | 32.50x | 10.0 | pass |
| lift vs global top change raw | 13.83x | 10.0 | pass |
| lift vs scene change hybrid raw | 13.83x | 10.0 | pass |
| lift vs every frame raw | 366.66x | 5.0 | pass |
| token lift vs every frame raw | 388.38x | 10.0 | pass |

## What it supports

Multi-policy adaptive selection reaches full event recall at a small fraction of
the representation cost of any raw-frame baseline that also reaches it. The 1-fps
sampler spends 90 frames and observes zero of the twelve events, which is the
failure mode Figure 1 illustrates directly.

## What it does not support

On this source the answer is by construction the biggest pixel change, so a
global top-change selector is a genuinely strong method. Given identical
packaging it reaches utility 0.9397 against Morphena's 0.9411 at the same 3,615
tokens. Most of the remaining advantage over that baseline comes from packaging
rather than from selection. The referred-state benchmark is the test that
separates the two, and it is where this baseline fails.

The coverage score of 67.2/100 is worth reading as a real limitation rather than
a rounding error. At 32 frames on an event-dense 90-second source, the package
buys event recall and leaves genuine temporal blind spots. The audit reports
them instead of hiding them.

## Reproduce

```bash
.venv/Scripts/python.exe scripts/benchmark_selectors.py --work-dir docs/research-paper/experiments/raw/event_selector --budget 32 --grid-cols 8 --grid-rows 4
```

## Artifacts

- `raw/event_selector/benchmark_report.json` the full result set and gates
- `raw/event_selector/ground_truth.json` event timings
- `raw/event_selector/needle_events_90s.mp4` the generated source
- `raw/event_selector/frameforge_run/` the complete pipeline working directory
- `results/tables/t1_event_benchmark.csv`, `results/tables/t2_event_gates.csv`
