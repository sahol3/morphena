# Brief: package-grounded answerability

**Run directory:** `raw/answerability/`
**Script:** `scripts/benchmark_answerability.py`
**Wall clock:** 3,139s
**Paper section:** 7.5, Figure 9, gate table

## Question

Recall measures where frames landed. It says nothing about whether the object an
agent actually receives can be read. Can the delivered package answer referred
visual questions from its own pixels, and does every answer carry a citation
that resolves?

## Method

This benchmark is deliberately stricter than the others because it does not
trust the pipeline's own bookkeeping. It:

1. runs the real pipeline on an 88-second synthetic storyboard,
2. decodes the actual contact-sheet image cells rather than reading
   `keyframes.json`,
3. answers 16 referred visual-state questions from those decoded cells,
4. requires a matching `#id@timecode` citation in `package/model_context.json`,
5. requires the contact-sheet index to contain every `keyframes.json` identifier
   exactly once, with no missing, extra, or duplicated ids.

Step 2 is what makes the run meaningful. An index that claims a frame is present
proves nothing if the pixels in the delivered sheet say otherwise.

## Result

| Measure | Value |
| --- | --- |
| Questions | 16 |
| Answered | 16 |
| Answer accuracy from decoded pixels | 1.00 |
| Citation integrity | 1.00 |
| Package index integrity | 1.00 |
| Decoded keyframes | 24 |
| Model-context citations | 24 |
| Expected vs actual keyframe count | 24 / 24 |
| Missing / extra / duplicate ids | 0 / 0 / 0 |
| Sheet errors | 0 |

## Gates

| Gate | Value | Target | Result |
| --- | --- | --- | --- |
| answer accuracy | 1.00 | 0.95 | pass |
| citation integrity | 1.00 | 1.00 | pass |
| package index integrity | 1.00 | 1.00 | pass |
| lift vs best packaged existing | 55.51x | 50.0 | pass |
| lift vs best dense packaged stress | 43.41x | 25.0 | pass |

## What it supports

Under a controlled fixture, the package contained the intended evidence and its
identifiers were internally consistent. The contact sheet is legible enough at
72x40 cells for the planted states to be recovered from the delivered pixels, and
every recovered answer resolved to a citation in the structured model context.

That is the narrow claim the paper makes, and it is the one the framework needs:
Section 3.1 argues a representation without provenance may be descriptive and
still impossible to audit. This run is the check that provenance is real rather
than decorative.

## What it does not support

It does not establish that an arbitrary language model will answer real editing
questions correctly from the same package. The decoder here is a deterministic
fixture reading planted state markers, not a multimodal model reasoning about
ambiguous footage. Answer accuracy 1.00 means the evidence was present and
readable, not that a model would interpret it correctly.

Cell legibility is also fixture-specific. The planted states are designed to
survive downscaling to 72x40. Real text, faces, and micro-actions may not, which
is exactly the contact-sheet legibility limitation Section 9 records.

## Reproduce

```bash
.venv/Scripts/python.exe scripts/benchmark_answerability.py --work-dir docs/research-paper/experiments/raw/answerability --budget 24 --grid-cols 8 --grid-rows 3
```

## Artifacts

- `raw/answerability/answerability_report.json` per-question answers and citations
- `raw/answerability/ground_truth.json` the planted state windows
- `raw/answerability/answerability_story.mp4` the generated source
- `results/tables/t5_answerability.csv` summary
- `results/tables/t6_answerability_questions.csv` every question, decoded answer, citation
- `results/tables/t7_answerability_gates.csv` gates
