# Morphena Paper Context and Visual Production Guide

**Companion to:** `frameforge-theoretical-paper.md`  
**Purpose:** make the later visual paper, slide deck, or PDF faithful to the
actual theory, system, evidence, and claim boundaries.

## The one-sentence thesis

Morphena is a video-to-agent evidence compiler: it cheaply scans all of a
video, spends expensive visual and language context only where evidence says it
matters, and preserves citations so an editing agent can reason and act without
pretending it watched every source frame.

## What this paper is and is not

This is a theoretical/systems paper with a working instantiation. Its genuine
research contribution is the framing and architecture:

```text
task-conditioned rate--distortion problem
  + dual-channel evidence allocation
  + submodular observability-aware selection
  + provenance and persistent agent memory
```

It is **not** a claim that Morphena invented optical flow, keyframes, CLIP,
contact sheets, RMS audio, rate--distortion theory, or video summarization. It
is also not yet a benchmark paper proving universal superiority. The current
results are useful preliminary evidence and regression contracts, not the last
word.

## Readers and what each needs

| Reader | What they must understand | Best visual |
| --- | --- | --- |
| Research mentor | exact problem, formal contribution, evaluation gaps | rate--fidelity curve plus system map |
| Beginner research mate | why raw video is expensive and why uniform sampling fails | before/after timeline with selected frames |
| Technical reviewer | novelty boundary, math, reproducibility, baselines | formulation, greedy selector, ablation table |
| Editing practitioner | how it helps make an actual edit safely | evidence packet to validated EDL flow |

## Required visual figures

### Figure 1: The problem, not the product

**Message:** video has uneven information density, but a uniform sampler treats
time as uniform.

Draw a 60-second timeline with four distinct regions:

1. long static talking-head section;
2. a brief cut/reaction;
3. quiet screen state with important text;
4. audio-only impact or speech cue.

Place three sampling rows underneath:

- dense uniform: many expensive dots, lots of redundancy;
- sparse uniform: cheap dots, misses the short reaction and quiet screen state;
- Morphena: variable-density dots, plus one audio-candidate dot and one
  stable-state probe.

Use no performance numbers on this illustration. It teaches the problem.

### Figure 2: The dual-channel architecture

**Message:** Morphena does not run an LLM over every frame; it uses cheap
exhaustive signals to decide where the expensive semantic channel should look.

Use a left-to-right flow:

```text
Raw Video
  -> Quantitative Channel (all frames, cheap)
     [change | statefulness | scenes | motion | streamed audio]
  -> Candidate Frontier
  -> Budgeted Fusion Selector
  -> Qualitative Channel (selected evidence only)
     [contact sheets | detail frames | transcript | motion | local atoms]
  -> Grounded Agent Context
  -> Validated Edit Plan
```

Make the quantitative lane a calm technical color and qualitative lane another
contrasting color. Do not use a generic AI-brain icon. The important visual fact
is asymmetry: *all-frame cheap scan* versus *selected-frame expensive reasoning*.

### Figure 3: The mathematical trade-off

**Message:** the goal is a frontier, not maximum compression at any cost.

Axes:

- x-axis: representation cost (tokens + compute, logarithmic is appropriate);
- y-axis: editorial fidelity proxy.

Show hypothetical curve families:

- every-frame raw: high fidelity, high cost;
- sparse uniform: low cost, lower fidelity;
- global top-change: better event recall but lower stable-state coverage;
- dual-channel compilation: shifted frontier;
- forensic/every-frame mode: a deliberate high-cost high-observability point.

Label this `Conceptual, not measured from one dataset` unless a real experiment
later supplies the curve.

### Figure 4: Candidate fusion / observability

**Message:** selection is not merely "take the biggest changes."

Show a timeline with lines for:

- visual change score;
- audio peak score;
- stable-state information score;
- selected evidence frames.

Highlight two candidates:

- a second peak near an already selected peak: large raw score, low marginal
  coverage gain;
- a stable but structured state far from current selections: medium raw score,
  high marginal coverage gain.

Put the small formula beside it:

```text
U(c | S) = salience + reason bonus + temporal gain + observability gain
```

### Figure 5: Hierarchical evidence package

**Message:** the representation is an inspectable index, not a text summary.

Stack three levels:

1. labelled contact sheets for time navigation;
2. selected full-resolution detail frame/crop;
3. source frame/time/region coordinate.

At the side, include `model_context.json` and `agent_memory.json` with arrows to
stable `ff://`-style handles. The reader should see how a claim returns to source
evidence after context loss.

### Figure 6: Evaluation protocol

**Message:** token reduction alone is not success.

Use a four-column evaluation flow:

```text
Video + editing request
  -> competing representations with equal stated budget
  -> same downstream agent and edit task
  -> cost, evidence recall, citation integrity, blind human preference
```

Add an explicit note: `Synthetic fixtures test controlled needles; held-out
real-world clips and human preference test generalization.`

## Required tables

### Table 1: Paper contribution versus prior art

| Existing ingredient | Existing literature | Morphena's contribution |
| --- | --- | --- |
| keyframe / shot selection | video summarization | task-conditioned evidence rather than watchable summary |
| VLM token compression | LLaMA-VID, MovieChat, pruning work | external, model-agnostic evidence compilation |
| submodular coverage | summarization | observability audit plus source provenance |
| transcripts and audio | multimedia editing | quantitative audio events tied to visual selection |
| memory | long-video VLMs | persistent agent-readable coordinates outside model state |

This is the table that prevents novelty inflation.

### Table 2: Formal symbols

| Symbol | Meaning |
| --- | --- |
| `V` | video, audio, and metadata |
| `q` | editing request or task |
| `R` | representation/evidence package |
| `B` | budget |
| `C(R)` | cost of package |
| `F_editorial(R)` | auditable editorial-fidelity proxy |
| `S` | selected evidence frame set |
| `U(c | S)` | marginal utility of candidate `c` |
| `tau` | temporal coverage scale |
| `rho` | required fidelity floor |

### Table 3: Preliminary evidence, with strict labels

| Test | Observation | What it supports | What it does not support |
| --- | --- | --- | --- |
| synthetic event benchmark | event recall 1.0; reported lift vs included baselines | controlled rare-event selection | real-world generality |
| synthetic storyboard | required-state recall 1.0 at 164 token estimate | quiet-state probes matter | model-wide performance claim |
| answerability fixture | answer/citation/index integrity 1.0 | package self-consistency | arbitrary agent correctness |
| one real-world run | 7 scenes, 61 keyframes, 95.8 observability | engineering viability | corpus-level proof |

Never place the raw `50.21x`, `30.48x`, `55.51x`, or `34.1x` ratios on a cover
slide without the word `internal` and the test type. They are meaningful only
with their baselines and controlled conditions.

## Source artifacts for figures and verification

| Need | Existing project source |
| --- | --- |
| exact formulas | `docs/04_MATH_FLOW.md` |
| pipeline and decisions | `docs/03_LOGIC_FLOW.md` |
| benchmark contract and honest limitations | `docs/05_RESEARCH_BENCHMARKS.md` |
| low-RAM audit / real-world engineering data | `docs/06_V19_AUDIT_AND_COMPATIBILITY.md` |
| explanation for beginners | `docs/research-briefs/01-beginner-overview.md` |
| existing math explanation | `docs/research-briefs/03-mathematical-foundations.md` |
| paper body | `docs/research-paper/frameforge-theoretical-paper.md` |
| token accounting implementation | `scripts/lib/common.py` |
| selector implementation | `scripts/extract_keyframes.py` |
| coverage/observability implementation | `scripts/coverage_audit.py` |
| package-grounding evaluation | `scripts/benchmark_answerability.py` |

For publication figures, regenerate all values from a frozen experiment manifest.
Do not take screen captures of a local run as numerical evidence unless the run
directory, commit hash, input provenance, and command are recorded.

## Reference reading order

Read these in this order when turning the draft into a fully cited submission.

1. Shannon [1] and Tishby et al. [2]: language for rate--distortion and
   information bottleneck. Use them for the theoretical framing, not claims that
   our implementation computes exact mutual information.
2. Gygli et al. [3] and Lin & Bilmes [15]: submodular selection vocabulary and
   the diminishing-return argument.
3. Soucek & Lokoc [5], Zhang et al. [4]: shot/keyframe historical grounding.
4. Video-ChatGPT [6], Video-LLaVA [7], LLaMA-VID [8], MovieChat [9], and
   SlowFast-LLaVA [12]: video-language and long-context systems.
5. Learning To Cut [16], Vidi [17], and VEBench [18]: editing-specific context,
   task definition, and why evidence-grounded plans need evaluation.
6. LongVideoBench [10] and Video-MME [11]: evaluation motivation and datasets.
7. ForestPrune [13] and SCoRe [14]: current compression work. Be precise about
   layer difference: they prune model visual tokens; Morphena compiles external
   evidence before a general agent sees it.

## Claims that need citations

| Draft claim | Citation family |
| --- | --- |
| raw video is expensive for VLMs | [8], [9], [10], [11], [12], [13], [14] |
| video summaries optimize coverage/diversity | [3], [4] |
| shot boundaries are standard structure | [5] |
| information bottleneck / rate--distortion language | [1], [2] |
| greedy coverage selection has known precedent | [3], [15] |
| long-video retrieval is hard | [9], [10], [11] |

## Claim-safety rules during revision

- Say `we propose`, `we formulate`, and `we instantiate` for the theory and
  system.
- Say `internal`, `controlled`, and `preliminary` for existing benchmark values.
- Say `improves the reported metric against the included baselines` rather than
  `beats all methods`.
- Never call visual atoms "facts" without showing their source image/citation.
- Never claim 100 percent understanding from a 100-point coverage score. It is a
  score under specified signals and thresholds.
- Do not say contact sheets are intrinsically token-free; say they can change the
  token-per-frame trade-off while risking legibility.
- Do not call Morphena an LLM or VLM. It is a representation layer and
  evidence compiler used by an agent.

## What must be added before actual submission

1. Replace placeholder author metadata and select a target venue.
2. Convert inline URLs to the venue's bibliography format, ideally BibTeX.
3. Run a fresh related-work search immediately before submission; token-pruning
   literature changes quickly.
4. Build a held-out real-world editing corpus with task annotations.
5. Lock the prompts, downstream model/version, sampling budgets, and baselines.
6. Run blind human preference studies on rendered edits and citation audits.
7. Report failures, confidence intervals, runtime, peak memory, and all model
   costs.
8. Release a reproducibility package with source code, configuration, and any
   legally shareable media/annotations.

## Suggested visual style for the eventual PDF

The subject is engineering and research, so use a clean editorial technical
style: white background, black/charcoal type, one warm accent for quantitative
signals, one cool accent for qualitative evidence, and neutral gray for omitted
or uncertain regions. Use real contact-sheet crops or generated synthetic
timeline graphics, never vague stock imagery. The paper should feel precise and
inspectable rather than like a product landing page.
