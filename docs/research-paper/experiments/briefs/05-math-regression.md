# Brief: closed-form regression contract

**Artifact:** `raw/math_regression.json`
**Script:** `scripts/math_regression.py`
**Wall clock:** 22s
**Paper section:** 7.7, Figure 12

## Question

Sections 3 and 4 of the paper state formulas. Do those formulas hold as
executable checks, independently of any video?

## Method

27 closed-form checks run without decoding a single frame. They cover the token
accounting model, selector invariants, the observability kernel, the audio
contract, and the citation and coordinate contracts. Two are worth calling out
because they check claims the paper makes in prose:

- `test_lazy_greedy_matches_exhaustive_greedy` verifies the claim in Section 4.4
  that lazy greedy (CELF) produces the same selected set as exhaustive greedy.
  That equivalence is the justification for using it at all.
- `test_observability_rewards_nearby_evidence` verifies that the exponential
  coverage kernel behaves the way Proposition 1 and Appendix B describe.

## Result

27 of 27 passed, 0 failures, `ok: true`.

| Check | | Check |
| --- | --- | --- |
| token math | | selection invariants |
| frontier selector retains needle peak | | forensic selector reaches full observability |
| audio profile contract and selector boost | | flash context probe emits neighbors |
| observability rewards nearby evidence | | coverage cli |
| helpers and model context | | control contract |
| answerability math contract | | detail dossier atoms and motifs |
| agent memory coordinate contract | | routing word boundaries |
| dedup checks all kept frames | | dp sections prefer speech pauses |
| lazy greedy matches exhaustive greedy | | camera motion decomposition |
| letterbox fit preserves aspect | | reframe smoothing holds subject |
| rank normalization robustness | | onnx layout dispatch |
| scene confidence calibration | | semantic index and slice math |
| spectral saliency locates detail | | patch heatmap math |
| waterfill sheet math | | |

## A bug this suite caught

On the first attempt this run failed with exit code 1 before executing a single
check. `scripts/render_edl.py` line 1 carried a stray `1` before the shebang,
which made the file's `from __future__ import annotations` illegal and broke the
import chain. The suite could not run at all until it was fixed.

That is worth recording rather than quietly repairing. A regression contract that
fails loudly on an unrelated syntax error is doing its job; the failure surfaced a
real defect in the renderer that nothing else in the programme touches.

## What it supports

The formulas in the paper are not decorative. They have executable counterparts
that fail the build when the implementation drifts from the text.

## What it does not support

These are self-consistency checks against the paper's own definitions. They
confirm the implementation computes what Sections 3 and 4 say it computes. They
say nothing about whether those definitions are the right ones.

## Reproduce

```bash
.venv/Scripts/python.exe scripts/math_regression.py
```

## Artifacts

- `raw/math_regression.json` the pass list and failure list
- `raw/_logs/math_regression.log` per-check output
- `results/tables/t8_math_regression.csv`
