# Brief: real-world clip, two operating points

**Run directories:** `raw/real_world_balanced/`, `raw/real_world_forensic/`
**Script:** `scripts/run_pipeline.py`
**Wall clock:** 496s balanced, 1,946s forensic
**Paper section:** 7.6, Figures 3, 4, 10 and 11

## Question

The synthetic runs answer questions about selection on sources we built. This one
asks something plainer: does the pipeline survive real footage end to end, and
what does the cost-observability trade actually look like when you move the dial?

## Source

`real-world.mp4`, a local clip. No annotation, so nothing here is a recall
measurement.

| Property | Value |
| --- | --- |
| Duration | 12.237s |
| Frame rate | 50 fps (611 frames) |
| Audio | present; 10 peaks, 10 transients detected |
| Transcript | disabled for this run (`--no-transcript`) |

## Method

The same clip is compiled twice at two deliberate operating points.

**Balanced** is the default profile. **Forensic** switches from compressed
evidence to every-frame evidence and gates coverage, readiness, and observability
all at 100, which is the deliberate high-cost point the framework predicts should
exist. Forensic is not an efficiency claim and the paper says so explicitly.

## Result

| Measure | Balanced | Forensic |
| --- | --- | --- |
| Keyframes selected | 61 | 611 of 611 |
| Coverage | 100.0/100 | 100.0/100 |
| Evidence readiness | 99.4/100 | 100.0/100 |
| State observability | 95.8/100 | 100.0/100 |
| Package tokens | 28,466 | 150,502 |
| Contact sheets | 7 | 68 |
| Detail frames | 8 | 8 |
| Reduction vs naive every-frame | 33.5x | 6.3x |
| QA gate | pass | pass |

Naive every-frame estimate for this clip is 953,160 tokens in both cases.

Balanced package composition: 10,850 sheet tokens, 12,480 detail tokens, 5,136
text tokens. The detail dossier recorded 1,319 local atoms, and agent memory
recorded 628 region references across 21 anchors.

Temporal spacing on the balanced run: mean gap 0.201s, p95 0.64s, worst gap 1.16s
at `00:00:04.200-00:00:05.360`.

### Which policy proposed each retained frame

| Policy | Frames | Share |
| --- | --- | --- |
| change peak | 26 | 42.6% |
| local peak | 20 | 32.8% |
| audio peak | 8 | 13.1% |
| scene start | 6 | 9.8% |
| coverage anchor | 1 | 1.6% |

This table answers the obvious objection to a multi-policy frontier: if one
policy dominates, the rest are decoration. The largest contributor accounts for
26 of 61 frames. The other 35 came from four further policies, including 8 frames
proposed by audio events that carried little immediate visual change.

## What it supports

The artifacts, the validation gate, and the low-memory lanes coexist in an actual
run on footage nobody constructed. The two profiles make the trade explicit:
observability is purchasable, and the framework reports the price rather than
pretending compression is free.

## What it does not support

One clip, 12 seconds, one camera, no annotation. This says nothing about
documentaries, films, live sports, or user-generated footage, and it contains no
recall measurement of any kind because there is nothing to recall against. The
paper calls it an engineering validation and that is the whole of the claim.

The 33.5x reduction is against a naive every-frame single-image token estimate,
which is a costing convention rather than a system anyone would actually deploy.

## Reproduce

```bash
.venv/Scripts/python.exe scripts/run_pipeline.py real-world.mp4 --run-dir docs/research-paper/experiments/raw/real_world_balanced --no-transcript --verbose-stages
```

```bash
.venv/Scripts/python.exe scripts/run_pipeline.py real-world.mp4 --run-dir docs/research-paper/experiments/raw/real_world_forensic --no-transcript --selection-profile forensic --coverage-target 100 --readiness-target 100 --observability-target 100 --qa-min-coverage 100 --verbose-stages
```

## Artifacts

Each run directory holds the complete working set: `keyframes.json`,
`coverage.json`, `motion.json`, `audio.json`, `scenes.json`,
`detail_dossier.json`, `qa_report.json`, and a full `package/` with contact
sheets, detail frames, `model_context.json`, `agent_memory.json`, and
`token_report.json`.

- `results/tables/t9_real_world.csv` the two-profile comparison
