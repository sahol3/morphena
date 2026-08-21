# Morphena: dual-channel evidence compilation for token-bounded video editing agents

**Draft type:** theoretical framework with a working-system instantiation
**Version:** 0.2
**Date:** 2026-07-30
**Authors:** Sahol Mohammad
**Status:** pre-submission research draft; internal results are preliminary

## Abstract

Video is an expensive modality for multimodal language models. One video carries
a high-rate stream of visual states, temporal transitions, speech, sound events,
and editorial cues, while the agent that has to use it gets a finite context
window and a finite inference budget. Uniform frame sampling keeps the interface
simple but spends representation on static material and can miss brief decisive
events. Dense sampling improves recall and then becomes impractical in token
cost, latency, and human inspectability. We formulate video-to-agent preparation
as an editorial rate-distortion problem: build a compact, cited representation
of a video that minimizes representation cost while keeping the evidence a
downstream editing decision needs. We propose a dual-channel evidence-compilation
framework. A cheap quantitative channel scans the complete source stream using
visual change, frame information, scene structure, motion, and streamed audio
events. Its output gates a more expensive qualitative channel that packages
selected visual frames, transcript segments, local visual evidence atoms, motion
descriptions, and provenance coordinates for model reasoning. The fusion
objective rewards salience, state coverage, and diminishing-return observability
together under a fixed budget. What comes out is not a replacement
video-language model. It is a model-agnostic, auditable representation layer
that gives an editing agent a grounded view of a long video, a way to request
more evidence when uncertainty is high, and durable coordinates that survive
context loss. We describe Morphena, a working-system instantiation, report
preliminary internal evidence, and give an evaluation protocol for testing the
fidelity-cost frontier against uniform, scene-based, top-change, and dense
packaging baselines.

## 1. Introduction

Video is the native material of editing and awkward input for language models. A
video of duration `D` at frame rate `f` contains approximately `D f` frames. If
each frame is represented independently at useful visual resolution, input cost
grows linearly with duration before the model has done any creative reasoning.
That is a poor match for practical editing, where a person or an agent has to
reason about persistent states, short transitions, dialogue, rhythm, continuity,
visual detail, and rare events at the same time.

Two familiar responses exist, and both are incomplete. The first is brute-force
sampling: take many frames, perhaps at a fixed rate, and let the model infer the
rest. Coverage is simple to reason about, but it does not scale gracefully, and
repeated frames dilute context that should have gone to the moments that differ.
The second is coarse uniform downsampling, which lowers cost but treats all
seconds as equally informative. It can miss a short cut, a text change, a beat, a
reaction, or an off-screen audio event. Long-video benchmarks make the retrieval
and temporal-grounding problem especially visible [10, 11].

This paper studies a third position. Before paying for model vision and language
reasoning, scan the entire source cheaply and allocate expensive representation
where the source itself shows it is needed. The central claim is modest and
useful: **representation budget should be allocated by measurable temporal
evidence, not by time alone.** We call the resulting object an *evidence
package*, a compact, provenance-preserving representation built for a downstream
editing agent instead of a viewer-facing highlight reel.

Figure 1 shows the concrete version of that argument on one of our own test
sources. A 1-fps sampler spends ninety frames and observes none of the twelve
annotated sub-second events. A uniform sampler on the same budget Morphena
uses observes three. The frames are not scarce in either case. They are simply
spent on time rather than on evidence.

![Figure 1. Where each sampler spends its frames on a 90-second source with twelve annotated sub-second events. Frame counts appear at the right of each row. Both uniform rows are reconstructed from the benchmark's own baseline definitions.](experiments/results/figures/fig01_sampling_problem.svg)

That difference in target changes what the object has to contain. Conventional
video summarization asks for a short, watchable account of a video. An editing
agent needs an inspectable working memory instead: where every selected image
came from, what changed between selected moments, what speech occurred, which
observations are local measurements rather than model interpretation, and where
uncertainty remains. A good package should let an agent answer questions like
these: *When does the title change? What happens immediately before a reaction?
Is the important detail actually visible in the provided evidence? Where should a
cut or reframing decision be anchored?*

Our contributions are fourfold:

1. We formulate video preparation for editing agents as a rate-distortion and
   information-bottleneck problem whose relevant variable is *editorial
   fidelity*, not generic visual similarity alone.
2. We introduce a dual-channel architecture in which exhaustive, low-cost
   quantitative signals gate sparse, higher-cost qualitative evidence. The
   channel boundary is explicit: embeddings and local probes help choose and
   index evidence; the downstream language model receives images, text, and
   citations rather than opaque vectors.
3. We specify a budgeted fusion objective that combines event salience,
   temporal-state coverage, and an observability term with diminishing returns.
   Under standard conditions, its coverage component is monotone submodular,
   which gives a principled greedy selection rule.
4. We instantiate the framework in Morphena, a local, low-memory pipeline
   that emits contact sheets, detail frames, motion and audio sidecars, a
   grounded model context, and persistent agent memory. We report preliminary
   internal measurements and keep them clearly separate from a general empirical
   claim.

We do not claim that pixel differences, optical flow, audio RMS, submodular
selection, contact sheets, or embeddings are individually novel. Those
ingredients have substantial prior art. What we claim is the theoretical and
systems-level synthesis: a verification-aware compiler from raw video to agent
context that treats qualitative model attention as a scarce resource and accounts
for how that resource is allocated, cited, and recovered.

## 2. Related work

### 2.1 Video-language models and long-context video understanding

Video-language models extend image-language reasoning to temporal visual input.
[6] introduces a video-adapted visual encoder and instruction data for detailed
video dialogue. [7] seeks a unified image-video visual representation before
language projection. These systems show that language models can reason over
video-conditioned representations. The cost of many frames remains fundamental.

Long-context methods attack that scaling problem directly. [8] compresses each
image into a small token representation, while [9] converts dense video tokens
into sparse memory for longer clips. [12] uses a two-rate design: slower
high-detail input for spatial semantics and faster, pooled input for temporal
motion. Recent work continues to explore temporal and spatial token compression
inside video-language models, including training-free adaptive pruning and
structured token reduction [13, 14].

Morphena addresses a neighboring but distinct layer. Instead of modifying a
video-language model's hidden tokens or requiring retraining, it compiles
external evidence that a general multimodal agent can consume. That makes the
method applicable when the downstream model is remote, proprietary, replaceable,
or accepts only images and text. It also exposes the selection decision for
inspection instead of burying it in model activations.

### 2.2 Frame sampling, shot structure, and keyframe selection

Shot boundary detection and keyframe selection are longstanding tools for video
analysis. [5] is a representative efficient approach to detecting both abrupt
and gradual shot transitions. Video summarization methods have optimized
representativeness, diversity, interestingness, and narrative coverage using
supervised, unsupervised, and structured objectives. [3] learned mixtures of
submodular objectives for summaries that are both representative and
interesting, while [4] transfers selection structure from annotated summaries
to new videos.

Morphena inherits the insight that a selected set should cover a sequence and
avoid redundancy at the same time. It departs in task definition. The target is
not a final summary video, and not a set of aesthetically strong keyframes. It is
an evidence representation for later editing and reasoning, so it has to retain
time coordinates, report blind spots, keep quiet but information-rich states, and
explain why each frame was selected. A cut boundary is useful. So is a stable
frame between two small changes, if that state contains a label, a product, or a
continuity fact an agent will later have to reference.

### 2.3 Computational video editing and assistive tools

Computational editing systems have long used transcript alignment, shot
segmentation, semantic search, and user-directed constraints to make video
editing more navigable. [16] formulates cut plausibility as a learned
audio-visual signal from existing edited films. More recent large multimodal
work studies hour-scale understanding and editing operations [17], while [18]
exposes a gap between general video reasoning and real editing cognition.
Contemporary multimodal agents make it plausible to turn structured evidence into
edit plans, but a plan is reliable only to the extent that its source evidence is
accessible and cited. Morphena is designed as a pre-edit layer. It does not
assert that a quantitative signal knows the "best" artistic cut. It narrows the
qualitative reasoning problem, offers grounded evidence, and requires edit
operations to be validated against source timecodes before rendering.

That framing places the system between media indexing and creative assistance. It
can support auto-editing, and the same representation is also useful for review,
search, accessibility, fact checking, and human-in-the-loop editing.

### 2.4 Information bottlenecks, rate-distortion, and submodular selection

Rate-distortion theory studies the minimum coding rate needed to keep distortion
below an allowed level [1]. The information-bottleneck principle formalizes a
related aim: compress an input while preserving information relevant to a target
variable [2]. We use these ideas as a task-oriented lens. Exact mutual
information between a video representation and future edit quality is not
directly observable in ordinary editing data, so we introduce auditable proxy
measures for editorial fidelity.

The set-selection part of our formulation follows the standard submodular
summarization intuition [3, 15]. When an additional frame covers evidence that
was already well represented, its marginal benefit should decrease. That permits
budgeted greedy selection with an interpretable approximation guarantee for the
submodular proxy, and it leaves the broader artistic objective explicitly outside
that guarantee.

## 3. Problem formulation: editorial representation as a budgeted bottleneck

### 3.1 Video, task, and representation

Let a source video be

```text
V = {x_1, x_2, ..., x_N},  a(t),  m,
```

where `x_t` is a visual frame, `a(t)` is the audio signal, and `m` contains
metadata such as frame rate, duration, and dimensions. Let `q` be a downstream
editing request, such as "make a 30-second trailer," "find every on-screen text
change," or "identify the strongest reaction shots." The same source may need a
different representation under a different request.

We seek a representation function

```text
R = f(V, q; B),
```

where `B` is a finite resource budget. `R` is not one object. It is a structured
tuple:

```text
R = (I, G, A, P, H).

I : selected visual evidence (contact sheets and detail images)
G : grounded textual evidence (timeline, transcript, motion summaries)
A : local visual atoms (text regions, palette, shot grammar, motifs, probes)
P : provenance (source frame ids, times, sheet cells, regions, confidence)
H : durable handles and rehydration memory for later agent contexts
```

The representation is designed to be sufficient for a class of downstream
decisions, not to reproduce the source video exactly. `P` and `H` are essential.
Without provenance a representation may be descriptive and still impossible to
audit. Without durable handles it evaporates when an agent's conversation context
is lost.

### 3.2 Cost

Representation cost combines model context cost, local computation, and human
inspection burden:

```text
C(R) = alpha * T_vision(I)
     + beta  * T_text(G, A, P, H)
     + gamma * K_local(R)
     + delta * H_review(R).
```

`T_vision` and `T_text` are estimated input tokens for the target multimodal
interface. `K_local` is preprocessing cost such as frame decoding, optical flow,
or OCR. `H_review` is optional and matters in editing: a package that is cheap
for a model and impossible for a person to scan is not operationally efficient.
The coefficients depend on deployment. A cloud model can make vision tokens
dominant; a low-RAM laptop can make local compute the binding constraint.

For a model whose visual accounting is approximated by `p x p` patches, the
implementation-specific image estimate is

```text
T_img(w, h) = ceil(w / p) * ceil(h / p),
```

after any allowed resolution-tier resize. Morphena currently uses `p = 28` in
its token estimator. This is an accounting model used for budgeting, not a claim
that all multimodal models tokenize images identically.

### 3.3 Editorial fidelity

The ideal target would be the expected quality of an edit decision made from the
representation instead of the source:

```text
E(R; V, q) = E_{d ~ Agent(R,q)} [ Q_edit(d, V, q) ].
```

Here `d` is an edit plan and `Q_edit` is a human- or task-defined score covering
accuracy, continuity, timing, relevance, and aesthetic preference. That quantity
is the right conceptual target, and it is costly to measure and has no single
universal definition. We therefore define an auditable proxy `F_editorial`:

```text
F_editorial(R) =
    w_s * S_salience(R)
  + w_t * S_state(R)
  + w_a * S_answer(R)
  + w_p * S_provenance(R)
  + w_l * S_language(R),

sum_j w_j = 1,  w_j >= 0.
```

The terms are:

- `S_salience`: how much high-change, eventful, or requested signal mass has
  nearby selected evidence.
- `S_state`: how well the timeline is represented away from peaks, including
  stable states that may matter for continuity or text.
- `S_answer`: ability to answer a fixed set of grounded questions from the
  package itself.
- `S_provenance`: integrity of timecode, keyframe, region, and contact-sheet
  citations.
- `S_language`: coverage of task-relevant transcript and audio boundaries.

This proxy is not a measure of artistic quality. It makes a weaker and testable
statement: before anyone judges creativity, the package should contain and cite
the evidence on which a creative decision could reasonably be based.

### 3.4 Rate-distortion and information-bottleneck views

The constrained form is

```text
min_R C(R)    subject to    F_editorial(R) >= rho,
```

where `rho` is the desired evidence floor. Equivalently, for a Lagrange
multiplier `lambda >= 0`,

```text
max_R F_editorial(R) - lambda C(R).
```

This is a rate-distortion problem with a task-specific distortion:

```text
D_editorial(V, R, q) = 1 - F_editorial(R; V, q).
```

The information-bottleneck interpretation makes the relevance variable explicit.
Let `Y_q` denote the latent evidence needed to make a good decision for request
`q`. The ideal is a representation that discards irrelevant source variation
while retaining information about `Y_q`:

```text
min_{p(R|V,q)} I(V; R | q) - eta I(R; Y_q | q).
```

Morphena does not estimate either mutual information term directly. The
quantitative channel approximates where `Y_q` may change, and the qualitative
channel preserves inspectable evidence there. That is a practical, measurable
surrogate, not a proof of optimal compression.

The practical question is whether a real system can move the resulting frontier.
Figure 6 in Section 7 plots that frontier as measured, with cost on a log axis
and the fidelity proxy on the vertical.

### 3.5 Why a dual channel is necessary

One channel alone is insufficient. A quantitative-only method can cheaply detect
change and cannot reliably decide whether a change is narratively meaningful,
visually readable, or appropriate for a particular edit. A qualitative-only
method can reason richly, and applying it densely over raw long video consumes
too much context and compute.

We therefore split the work:

```text
Quantitative channel: cheap, exhaustive, weakly semantic, high recall.
Qualitative channel: sparse, expensive, grounded, higher semantic utility.
```

The quantitative channel does not replace reasoning. It spends its effort buying
the qualitative channel better candidate moments.

## 4. Proposed method: dual-channel evidence compilation

### 4.1 Overview

Morphena transforms video into an evidence package through the following
sequence:

```text
Raw video V
  |
  +-- Quantitative scan over all frames/audio
  |     scene evidence, visual change, statefulness, motion, audio events
  |
  +-- Candidate frontier
  |     starts, ends, changes, rare local peaks, state probes, audio peaks
  |
  +-- Budgeted fusion selector
  |     salience + temporal gain + observability gain
  |
  +-- Qualitative evidence extraction on selected moments
  |     images, transcript alignment, motion text, visual atoms, optional probes
  |
  +-- Evidence compiler
  |     contact sheets, detail frames, cited model context, durable memory
  |
  +-- Editing agent
        grounded reasoning -> validated edit decision -> renderer/tooling
```

The first part sees the whole video cheaply. The later parts see relatively few
moments more richly and keep a map back to the full source. Figure 2 draws the
same sequence with the asymmetry made explicit: the left half touches every
frame at low cost, the right half touches few frames at high cost, and the
selector is the accounting boundary between them.

![Figure 2. The dual-channel architecture. Cheap exhaustive signals produce a candidate frontier; a budgeted selector decides where the expensive qualitative channel is allowed to look.](experiments/results/figures/fig02_architecture.svg)

### 4.2 Quantitative channel

The quantitative channel runs over the full source at low cost. It does not
require a large vision-language model in the default configuration.

#### Visual change

For a downscaled frame, Morphena computes four frame-to-frame deltas:

```text
pix_t  = mean_p |g_t(p) - g_(t-1)(p)| / 255
lap_t  = mean_p |L(g_t)(p) - L(g_(t-1))(p)| / 255
hist_t = 1 - corr(HSVhist_t, HSVhist_(t-1))
ent_t  = |H(g_t) - H(g_(t-1))|,
```

where `g_t` is grayscale intensity, `L` is the Laplacian operator, `HSVhist` is
a hue-saturation histogram, and `H` is histogram entropy. The composite change
score is

```text
s_t = 0.55 pix_t + 0.25 lap_t + 0.15 hist_t + 0.05 ent_t.
```

Multiple terms buy robustness. Pixel difference alone overreacts to brightness
flicker, so structural change, distribution change, and texture change provide
complementary evidence. The weights are engineering choices, documented and
subject to ablation rather than universal constants.

#### Stable-frame information

Change-based selection has a known failure mode: it favors entrances, exits,
flashes, and cuts, and skips an important state between them. To retain quiet but
visually informative frames, Morphena also computes a center-weighted
statefulness score. With center edge energy `e_c`, contrast `c_c`, entropy `h_c`,
and color presence `u_c`:

```text
center_info_t = 0.38 e_c + 0.30 c_c + 0.20 h_c + 0.12 u_c.

frame_info_t = 0.58 center_info_t
             + 0.18 edge_density_t
             + 0.12 contrast_t
             + 0.07 entropy_t
             + 0.05 color_presence_t.
```

This score is percentile-normalized within the source. It does not claim to know
meaning. It marks frames likely to contain structured visual evidence even when
their temporal derivative is small.

#### Scene and motion structure

Scene boundaries provide structural anchors. Between selected keyframes,
Farneback optical flow is measured on downscaled frames and summarized by region
and direction. The flow summary is not treated as dense ground truth. Its role is
to describe whether a visual gap contains negligible, mild, moderate, or strong
movement, and to inform coverage risk.

#### Streamed audio events

Audio is profiled without loading a full long track into memory. Morphena
decodes the source audio to low-rate mono PCM and processes it in chunks. For an
audio window `j`, root-mean-square energy is

```text
r_j = sqrt( (1/n) sum_(i=1)^n x_i^2 ).
```

Robust local surprise uses a median and median absolute deviation (MAD):

```text
z_j = (r_j - median(r)) / (1.4826 MAD(r) + epsilon).
```

Peaks, sudden log-energy differences, and sustained silence ranges become
timestamped candidates. That catches a beat, a clap, a shout, an impact, or an
off-screen event with little immediate visual change. Silence also helps align
long-form transcript sections at natural speech pauses.

#### Optional semantic redundancy signals

When available, an embedding model may be used for selection and retrieval only,
never as direct input to the downstream agent. For L2-normalized frame embeddings
`e_i`, a candidate is redundant if

```text
max_(k in K) e_i^T e_k >= tau,
```

where `K` is the current kept set. Comparing against all kept frames matters: it
prevents an `A-B-A` pattern from retaining two near-identical `A` states merely
because a different `B` occurred between them. The default low-memory path falls
back to deterministic visual measurements when heavy embedding dependencies are
unavailable.

### 4.3 Candidate frontier

The quantitative scan does not immediately emit every high-scoring frame. It
creates a candidate frontier by taking the union of multiple policies:

```text
C = C_start U C_end U C_change U C_local U C_state U C_audio U C_anchor.
```

- `C_start`, `C_end`: first and last evidence in detected scenes.
- `C_change`: accumulated-change emissions in busy intervals.
- `C_local`: non-max-suppressed local peaks for rare events.
- `C_state`: quiet but information-rich stable-state probes.
- `C_audio`: audio peak and transient candidates.
- `C_anchor`: low-priority anchors in long otherwise-static spans.

The accumulated-change policy uses a scene-relative threshold

```text
theta = max(mean(s) + 0.5 std(s), epsilon).
```

Since the last selected frame, an accumulator is updated by `A <- A + s_t`; a
candidate is emitted once `A >= theta` and the minimum temporal gap is met. Dense
activity therefore earns denser sampling, and static time does not consume the
same budget by default.

This multi-policy frontier matters because no single signal is reliable in all
footage. Scene starts preserve structure, local peaks preserve needles, state
probes protect quiet information, audio candidates preserve off-screen events,
and anchors avoid total blindness in long low-motion regions.

### 4.4 Fusion: budgeted salience, coverage, and observability

Let `S` be the selected set and `c` a candidate. Morphena ranks additions using
an auditable utility:

```text
U(c | S) = w_s * salience(c)
         + w_r * reason_bonus(c)
         + w_t * temporal_gain(c | S)
         + w_o * observability_gain(c | S).
```

The fixed salience and reason terms protect high-value candidates such as local
rare events and task-aware state probes. The last two terms impose diminishing
returns: a second image close to evidence already selected is worth less than one
that covers an uncovered interval.

For source frame time `t`, let `d(t, S)` be distance to the nearest selected
time. A soft coverage kernel is

```text
k_tau(t, S) = exp( - d(t,S) / tau ).
```

Let `a_t >= 0` be the relevant signal mass, such as normalized visual change plus
task-specific event weights. Signal capture is

```text
S_signal(S) = sum_t a_t k_(tau_s)(t,S) / sum_t a_t.
```

Temporal state coverage is the unweighted counterpart:

```text
S_time(S) = (1/N) sum_t k_(tau_T)(t,S).
```

Morphena uses a weighted observability score of the form

```text
S_observe(S) = 100 [0.80 S_signal(S) + 0.20 S_time(S)].
```

The exact weights and time constants are exposed configuration, not theoretical
invariants. Their purpose is to separate a package that merely samples evenly
from one that gives evidence to high-change mass while keeping basic temporal
awareness.

Figure 3 shows the fusion inputs and the resulting selection on a real clip. The
lower panel is the part worth reading closely: no single policy carries the
selection. Change peaks contribute the largest share, and scene starts, local
peaks, audio peaks, and a coverage anchor each contribute frames that the
dominant policy would not have proposed.

![Figure 3. Fusion inputs and selected evidence on the real-world clip. The upper panel shows the visual change score, the stable-state information score, and detected audio peaks. The lower panel shows which policy proposed each retained frame.](experiments/results/figures/fig03_fusion_timeline.svg)

#### Proposition 1: diminishing-return structure

Let the selected-frame objective be

```text
F(S) = sum_t a_t max_(s in S) exp(-|t-s|/tau),   a_t >= 0,
```

with `max` over the empty set defined as `0`.

Then `F` is monotone submodular over the finite candidate set.

**Sketch.** Adding a candidate cannot decrease any `max` term, so `F` is
monotone. For `A subseteq B` and a new candidate `c`, every source time `t` is
already at least as well covered by `B` as by `A`. Replacing the current maximum
by the larger of it and the candidate kernel can therefore yield no more gain for
`B` than for `A`. Summing nonnegative weighted terms preserves diminishing
returns. `F` is thus submodular.

With unit selection costs and a cardinality budget, classical greedy achieves a
`1 - 1/e` approximation to the maximum of this proxy objective. The result does
not extend automatically to editorial quality, which is neither fully observed
nor known to be submodular. It does justify using greedy selection for the
coverage component instead of an arbitrary ranking heuristic.

In implementation, lazy greedy (CELF) re-evaluates a candidate only when it
reaches the top of a priority queue. Because the coverage marginal gains do not
increase as `S` grows, it produces the same selected set as exhaustive greedy
while avoiding unnecessary rescoring.

### 4.5 Qualitative channel

The qualitative channel is invoked selectively after the candidate budget has
been allocated. It contains four kinds of evidence.

1. **Visual evidence.** Selected frames are emitted as labelled contact sheets
   for broad temporal orientation, with a bounded number of full-resolution
   detail frames and crops for close inspection.
2. **Language evidence.** Speech is transcribed and aligned to scenes and
   sections. Motion summaries give compact descriptions of what changes between
   visual anchors.
3. **Local measurable observations.** A detail dossier records checkable atoms
   such as shot class, text-region geometry, palette/exposure/texture probes,
   motif recurrence, transitions, optional OCR, and optional bounded object
   detection. These are observations, not certified semantic facts.
4. **Provenance and confidence.** Every observation is tied to source time,
   keyframe id, sheet cell, and where relevant a source-image region. Per-scene
   confidence is driven by gap length, motion pressure, and package coverage.

One design choice deserves emphasis: the default local system does not pretend to
be a complete captioning model. Local probes produce evidence that can be
checked. The downstream multimodal agent performs high-level interpretation over
the cited images, transcript, motion descriptions, and atoms. When the agent is
uncertain, the representation contract instructs it to request a full-resolution
frame instead of inventing unseen detail.

### 4.6 Contact sheets as a representation codec

Sending a contact sheet is not identical to sending its cells as separate images.
It trades per-frame legibility for broad temporal indexability. If a sheet has `c`
columns and `r` rows, cell geometry `(w_c, h_c)`, and caption strip height `a`,
its dimensions are

```text
W = c w_c,
H = r (h_c + a).
```

The estimated vision cost is `T_img(W,H)`, not the sum of independently encoded
cells. A sheet can therefore carry many labelled frames at a token cost bounded
by the target model's resolution tier. Tokens are not the only limiting factor:
the model and a human both still have to read the cells. Morphena treats detail
frames and crops as an on-demand second tier instead of forcing every selected
frame to be high resolution.

That makes the codec hierarchical:

```text
Level 1: contact sheets       -- temporal map and broad evidence
Level 2: detail frames/crops  -- local confirmation when a decision needs it
Level 3: source retrieval     -- exact original frame/video region on demand
```

Figure 4 shows how the budget actually divides across those levels on a real
clip, and what the whole package costs next to the raw alternatives it replaces.
Level 3 costs nothing until an agent asks for it, which is the point of making
retrieval a separate tier rather than a resolution setting.

![Figure 4. Package composition and total cost on the real-world clip. Contact sheets buy the temporal map, detail frames buy local confirmation, and grounded text carries the citations.](experiments/results/figures/fig04_hierarchy.svg)

### 4.7 Persistent agent memory

Long editing sessions exceed a single conversational context. Morphena emits
durable memory with stable identifiers, source and sheet coordinates, region
references, motif references, edit anchors, and a rehydration prompt. A new agent
context can load this memory before reasoning instead of reconstructing the video
map from raw footage or a forgotten conversation.

This extends the representation function in a practical way. The representation
is a local, inspectable index whose references outlive the prompt that first
carried them.

## 5. System instantiation: Morphena

### 5.1 Pipeline

Morphena is a Python and ffmpeg-based evidence compiler intended to cooperate
with a code-based editing workflow. Its normal pipeline is:

```text
detect_scenes
  -> audio_profile
  -> extract_keyframes
  -> motion_summary
  -> coverage_audit
  -> refine if required
  -> suggest_highlights
  -> detail_dossier
  -> optional spatial_reframe
  -> transcribe_align
  -> build_package
  -> build_model_context
  -> build_agent_memory
  -> build_timeline / build_report / qa_gate
  -> agent reasoning
  -> validate_edl
  -> render_edl
```

The pipeline is deliberately modular. Scene detection, transcript generation,
OCR, embeddings, and object probes can all be unavailable without invalidating
the core visual-selection path. Heavy local models are optional rather than
assumed, which matters on a constrained local machine.

### 5.2 Artifact schema

The main run artifacts are summarized below.

| Artifact | Role in the theory | Role in practice |
| --- | --- | --- |
| `scenes.json` | structural candidates | shot boundary map |
| `audio.json` | audio-side signal mass | peaks, transients, silence, RMS |
| `keyframes.json` | selected set `S` and audit | times, scores, reasons, selection metrics |
| `motion.json` | temporal qualitative evidence | gap-level motion summaries |
| `coverage.json` | observed fidelity proxies | coverage, cadence, motion risk, blind spots |
| `detail_dossier.json` | local evidence atoms | text regions, motifs, transitions, probes |
| `package/` | encoded representation `R` | sheets, detail frames, brief, token report |
| `model_context.json` | agent evidence contract | scene packets, citations, confidence |
| `agent_memory.json` | persistent representation | stable handles and source/sheet coordinates |
| `qa_report.json` | representation verification | required artifacts and threshold checks |

The schema makes a useful division visible. A model can use the compact package
for most reasoning, while a tool or a human inspects the sidecars to audit a
claim or retrieve a precise source coordinate.

### 5.3 Low-memory design

The core path uses OpenCV, NumPy, Pillow, ffmpeg, and optional PySceneDetect. It
avoids requiring a large local generative model. Audio is streamed at a low
sample rate, optical flow runs downscaled, and object detection, embeddings, OCR,
and transcription are optional lanes. This is more than an optimization. It
separates lightweight *evidence acquisition* from the expensive reasoning that
the selected downstream model handles better.

### 5.4 Editing boundary

The package does not render edits by itself. An agent reasons over evidence and
writes an edit decision list (EDL) whose operations are validated against source
duration and timecodes. A renderer then executes valid edits with ffmpeg or a
connected editor. The boundary is intentional: it keeps evidence collection,
creative reasoning, edit planning, validation, and media execution separately
testable.

## 6. Evaluation methodology

The main contribution here is theoretical and architectural, and the theory
should still make empirical claims falsifiable. Evaluation has to measure more
than token reduction. It has to measure whether the discarded material mattered
to an editing task. Figure 5 states the protocol as a contract: fix the request,
give every representation the same stated budget, hand them to the same
downstream agent, and measure four outcomes rather than one.

![Figure 5. The evaluation protocol. Token reduction is one of four measured outcomes, and on its own it decides nothing.](experiments/results/figures/fig05_protocol.svg)

### 6.1 Research questions

We propose the following questions.

- **RQ1: Efficiency.** At equal task fidelity, does dual-channel compilation
  require fewer input tokens and less wall-clock inference than raw or uniform
  video representations?
- **RQ2: Evidence quality.** At equal token budget, does it preserve more
  task-relevant events, stable states, and temporal references than competing
  samplers?
- **RQ3: Edit quality.** Do humans prefer cuts, trims, reframes, or annotations
  created from the compiled package over those created from a baseline package?
- **RQ4: Auditability.** Can an evaluator trace model claims and proposed edits
  to correct evidence, timecodes, and source regions?
- **RQ5: Robustness.** Which content types and requests defeat the separation
  between inexpensive quantitative signals and expensive qualitative reasoning?

### 6.2 Baselines

The comparison set should include increasingly strong baselines, not only a weak
uniform sampler:

| Family | Baseline | Why it matters |
| --- | --- | --- |
| Raw | every frame at target resolution | upper-cost reference |
| Raw | 1 fps | common practical shortcut |
| Budgeted | uniform fixed-count | same number of frames, no adaptivity |
| Structural | scene starts plus fill | conventional shot-based coverage |
| Salience | global top-change | strong simple event baseline |
| Hybrid | scene starts plus top-change | tests whether multi-policy fusion adds value |
| Packaged | uniform contact sheets at several densities | tests the practical "just tile more" alternative |
| Learned | an available token-pruning or long-video model | compares external compilation with internal token reduction |

All comparisons must use the same downstream model, prompt contract, output
format, and stated total budget wherever possible. A selector should not receive
credit for saving visual tokens while silently adding more text or
full-resolution images.

### 6.3 Metrics

#### Representation cost

Report visual tokens, text tokens, preprocessing runtime, peak memory, package
disk size, and number of manual inspection actions. The primary curve is a
frontier, not a single compression ratio:

```text
(representation cost, editorial fidelity proxy, human edit preference).
```

#### Event and state recall

For annotated task-relevant windows `W_q`, a window is observed if a selected
frame or qualifying source region lies within an allowed tolerance. Required
state recall is

```text
Recall_state = (# observed required windows) / (# required windows).
```

This stops a sampler from claiming success because it captured the largest
transitions while missing the stable visual states an editor has to inspect.

#### Answerability and citation integrity

Given grounded questions that are answerable from the source, score whether the
*package itself* contains visual evidence in the correct window and an aligned
citation. Let `A_q` be the event that question `q` is answered correctly and
cited to matching evidence:

```text
Answerability = (1/Q) sum_q 1[A_q].
```

Citation integrity should be measured separately. A correct answer with a wrong
timecode is not fully grounded.

#### Editing decision quality

For a controlled editing task, agents should generate plans from each
representation. Blind human raters then compare rendered outputs or EDLs using
pairwise preference on task fulfillment, continuity, timing, and absence of
unsupported claims. Where source-ground-truth edit markers exist, one can also
measure timecode error and action precision/recall.

### 6.4 Datasets and task strata

Evaluation should include existing long-video benchmarks for retrieval and
reasoning, including Video-MME [11] and LongVideoBench [10], alongside a
purpose-built editing dataset. The editing dataset should cover at least:

- talking head / interview edits with transcript and reaction timing;
- tutorials and screen recordings with quiet state changes and on-screen text;
- gameplay or sports with rapid action and rare events;
- music- or beat-driven clips where audio changes matter;
- cinematic footage with shot grammar and aesthetic continuity;
- surveillance or inspection material where high recall is more important than
  creative compression.

Each task should specify a request `q`, annotations for decisive visual and audio
windows, and a target deliverable. That makes it possible to study
request-conditioned selection instead of pretending one sample set is optimal for
every question.

### 6.5 Ablations

The following ablations isolate the framework's claims:

1. Quantitative only: selected frames without transcript, local atoms, or model
   context.
2. Qualitative only: uniform or dense frames with the same downstream model,
   but no quantitative gate.
3. No audio events: remove peak/transient candidates.
4. No state probes: use change peaks but omit stable-frame information.
5. No observability term: rank by salience only.
6. No provenance contract: remove citations and persistent handles.
7. Fixed request-independent policy versus request-conditioned control.
8. Contact-sheet-only versus hierarchical sheets plus detail retrieval.

The most meaningful result is a clear frontier shift: for the same cost, more
evidence and better decisions, or for the same evidence quality, lower cost.

### 6.6 Statistical protocol

For human preference, use blinded pairwise trials with randomized left/right
placement and report confidence intervals. For repeated clips and prompts, use
paired comparisons, because the same source is evaluated under multiple
representations. Pre-register the primary metric and budget thresholds before
testing a broad corpus. Synthetic tests are valuable for controlled needles and
must never be presented as a substitute for a real-world held-out evaluation.

## 7. Measured results from the Morphena instantiation

This section reports what the working implementation actually measured. The runs
show that the system operates end to end and that its measurement contracts catch
regressions. They are not evidence of universal superiority. Most controlled
numbers come from internally generated test clips whose event timing and
answerable states are known by construction, and the single real-world run is an
engineering validation rather than a dataset result. A submission would need to
add a held-out real-world corpus and a human editing study, and Section 7.8 says
exactly where the current evidence stops.

<!-- RESULTS:BEGIN -->

### 7.1 How these numbers were produced

Every value in this section comes from a run recorded under
`docs/research-paper/experiments/raw/`. Each run writes its own report, its
ground truth, and the complete Morphena working directory, so any figure here
traces back to the artifacts that produced it. The synthetic sources are
generated by the benchmark scripts themselves, which is what makes the event
timings and the answerable states known by construction.

| Run | Script | Source | Known by construction | Wall clock |
| --- | --- | --- | --- | --- |
| event needles | `benchmark_selectors.py` | 90s synthetic, 1920x1080, 10 fps | 12 sub-second events | 649s |
| referred states, short | `benchmark_task_suite.py` | 88s synthetic, 1920x1080, 10 fps | 16 required windows, 32 flash distractors | 826s |
| referred states, long sparse | `benchmark_task_suite.py` | 352s synthetic, 1920x1080, 10 fps | 16 required windows, 32 flash distractors | 3688s |
| answerability | `benchmark_answerability.py` | 88s synthetic storyboard | 16 referred visual questions | 3139s |
| real-world clip | `run_pipeline.py` | 12.2s local clip, 50.0 fps, 1920x1080 | no annotation; engineering validation | 496s |

The wall-clock column covers the whole benchmark, including generating the
source video, running the real pipeline, and scoring every baseline. It is not
a per-frame selection cost.

### 7.2 The measured cost-fidelity frontier

![Figure 6. Representation cost against the editorial fidelity proxy on both benchmarks. Up and to the left is better. The fidelity proxy is each benchmark's own weighted score, not human edit preference.](experiments/results/figures/fig06_frontier.svg)

Figure 6 is the picture the formulation in Section 3 asks for. On the event
source the compiled package costs 3,615 estimated input tokens and reaches an
evidence utility of 0.9411, against 1,404,000 tokens for the every-frame
reference at utility 1.0000. On the referred-state source the package costs 164
tokens at utility 0.9957. Neither point says anything about creative quality.
Both say the same narrow thing: the evidence a downstream decision needs
survived a large reduction in representation cost.

### 7.3 Event needles: finding brief events under a budget

The event benchmark builds a 90-second 1080p source containing 12 sub-second
visual events, then runs the real pipeline against every-frame, 1-fps,
uniform-budget, scene-start, top-change, and scene-plus-change baselines. Two
baselines also receive Morphena's own packaging. That makes them upper-bound
ablations rather than weak strawmen: they change the selector and nothing else.

![Figure 7. Every method on the event benchmark. The left panel shows what each method finds. The right panel shows what finding it costs.](experiments/results/figures/fig07_event_benchmark.svg)

Morphena recorded event recall 1.00 at 3,615 tokens. The 1-fps baseline
recorded recall 0.00 at 140,400 tokens, which is the failure mode Figure 1
illustrates. The comparison that actually matters is `global top change, raw`,
which scans every frame and keeps the largest visual changes. It reaches recall
1.00 as well, and pays 49,920 tokens for it, giving a reported
evidence-per-token lift of 13.83x in Morphena's favour.

The packaged version of that same baseline is the honest control. Give the
top-change selector Morphena's packaging and it reaches utility 0.9397 at 3,615
tokens, against 0.9411 at 3,615 tokens for the full system. On a source where
the answer is by construction the biggest pixel change, a top-change selector
is a strong method, and most of the remaining advantage over it comes from
packaging rather than from selection. Section 7.4 is the test that separates
the two.

| Method | Frames | Tokens | Event recall | Utility | Utility per 10k tokens |
| --- | --- | --- | --- | --- | --- |
| `Morphena` **(ours)** | 32 | 3,615 | 1.00 | 0.9411 | 2.6033 |
| `global top change, packaged` | 32 | 3,615 | 1.00 | 0.9397 | 2.5995 |
| `uniform at budget, packaged` | 32 | 3,615 | 0.25 | 0.4000 | 1.1065 |
| `global top change, raw` | 32 | 49,920 | 1.00 | 0.9397 | 0.1882 |
| `scene plus top change, raw` | 32 | 49,920 | 1.00 | 0.9397 | 0.1882 |
| `uniform at budget, raw` | 32 | 49,920 | 0.25 | 0.4000 | 0.0801 |
| `scene starts plus fill, raw` | 31 | 48,360 | 0.00 | 0.1756 | 0.0363 |
| `1 fps, raw` | 90 | 140,400 | 0.00 | 0.2000 | 0.0142 |
| `every frame, raw` | 900 | 1,404,000 | 1.00 | 1.0000 | 0.0071 |

The package's own quality audit on this run recorded coverage 67.2/100,
evidence readiness 80.4/100, and state observability 74.2/100, with signal
capture 0.8059 and unobserved signal mass 0.1941. Those middling coverage
numbers are worth stating plainly. On an event-dense source a budget of 32
frames buys full event recall and leaves real temporal blind spots, and the
audit reports them rather than hiding them.

### 7.4 Referred states: when the answer is not the biggest change

The second benchmark inverts the premise. It builds an irregular storyboard
whose required evidence is 16 quiet mid-scene states, and it adds full-frame
flash distractors that a change-ranking selector will happily spend its whole
budget on. The required windows are phase-shifted away from 1-fps and uniform
grids on purpose, so a generic sampler cannot land on them by accident. The
baseline set includes phase-swept uniform samplers, which model an operator who
gets to shift the sampling phase after seeing a miss, and dense packaged stress
rows that spend far more frames in contact sheets.

![Figure 8. Referred-state recall against cost across all baselines, including phase-swept and dense uniform contact-sheet adversaries.](experiments/results/figures/fig08_task_benchmark.svg)

Morphena recorded required-state recall 1.00 at 164 package tokens, using a 8x3
contact sheet with 72x40 cells and a compact brief. Reported lifts on this run
were 2,184x against the best raw baseline, 50.21x against the best
frame-count-controlled packaged baseline, and 30.48x against the best dense
packaged stress baseline.

The selector that won the event benchmark loses this one. Given identical
packaging, `global top change, packaged` recorded required recall 0.00 at 569
tokens. The distractors are exactly what a change-ranking selector is built to
find, and the required evidence is exactly what it is built to skip.

The fairest summary of this benchmark is the cheapest baseline that also
reaches recall 1.00. On this run that is `dense phase sweep 12x packaged` at
6,641 tokens, roughly 40 times the cost for the same answer. Spending more
uniform frames does eventually find the states. It has to buy most of the
timeline to do it.

| Method | Frames | Tokens | Required recall | Utility | Utility per 10k tokens |
| --- | --- | --- | --- | --- | --- |
| `Morphena` **(ours)** | 24 | 164 | 1.00 | 0.9957 | 60.7134 |
| `dense uniform 4x packaged` | 96 | 2,225 | 0.44 | 0.4431 | 1.9916 |
| `dense phase sweep 4x packaged` | 96 | 2,225 | 0.44 | 0.4431 | 1.9916 |
| `dense phase sweep 8x packaged` | 192 | 4,433 | 0.69 | 0.6906 | 1.5579 |
| `dense phase sweep 12x packaged` | 288 | 6,641 | 1.00 | 1.0000 | 1.5058 |
| `dense uniform 12x packaged` | 288 | 6,641 | 0.88 | 0.8762 | 1.3195 |
| `dense uniform 8x packaged` | 192 | 4,433 | 0.56 | 0.5669 | 1.2788 |
| `scene starts plus fill, packaged` | 23 | 569 | 0.06 | 0.0688 | 1.2091 |
| `dense uniform 16x packaged` | 384 | 8,849 | 1.00 | 1.0000 | 1.1301 |
| `dense phase sweep 16x packaged` | 384 | 8,849 | 1.00 | 1.0000 | 1.1301 |
| `dense uniform 32x packaged` | 768 | 17,681 | 1.00 | 1.0000 | 0.5656 |
| `dense phase sweep 32x packaged` | 768 | 17,681 | 1.00 | 1.0000 | 0.5656 |
| `dense uniform 64x packaged` | 880 | 20,441 | 1.00 | 1.0000 | 0.4892 |
| `dense phase sweep 64x packaged` | 880 | 20,441 | 1.00 | 1.0000 | 0.4892 |
| `uniform at budget, packaged` | 24 | 569 | 0.00 | 0.0088 | 0.1546 |
| `scene plus top change, packaged` | 24 | 569 | 0.00 | 0.0053 | 0.0940 |
| `global top change, packaged` | 24 | 569 | 0.00 | 0.0038 | 0.0660 |
| `1 fps, raw` | 88 | 137,280 | 0.38 | 0.3812 | 0.0278 |
| `scene starts plus fill, raw` | 23 | 35,880 | 0.06 | 0.0688 | 0.0192 |
| `every frame, raw` | 880 | 1,372,800 | 1.00 | 1.0000 | 0.0073 |
| `uniform at budget, raw` | 24 | 37,440 | 0.00 | 0.0088 | 0.0023 |
| `scene plus top change, raw` | 24 | 37,440 | 0.00 | 0.0053 | 0.0014 |
| `global top change, raw` | 24 | 37,440 | 0.00 | 0.0038 | 0.0010 |

A long-sparse variant of the same task stretches the source to 352 seconds
while holding the package geometry and the budget fixed. Required-state recall
stayed at 1.00 at 164 package tokens, and the reported lift against the best
packaged baseline moved to 679.40x, with 69.36x against the best dense packaged
stress row. The direction is what the formulation predicts. As the source gets
longer while the required evidence stays the same size, a sampler that
allocates by time pays more for the same answer.

### 7.5 Answerability: reading the object the agent actually receives

Recall measures where frames landed. It does not establish that the delivered
package can be read. This benchmark decodes the actual contact-sheet pixels,
answers 16 referred visual-state questions from those decoded cells, and
requires a matching `#id@timecode` citation in the structured model context. It
also requires the contact-sheet index to contain every `keyframes.json`
identifier exactly once.

![Figure 9. Package-grounded answerability. Answers are decoded from the delivered contact-sheet cells and must carry a matching citation.](experiments/results/figures/fig09_answerability.svg)

The run recorded answer accuracy 1.00, citation integrity 1.00, and
package-index integrity 1.00 over 24 decoded keyframes and 24 model-context
citations. The claim this supports is narrow and worth stating in full: under a
controlled fixture, the package contained the intended evidence and its
identifiers were internally consistent. It does not establish that an arbitrary
language model will answer real editing questions correctly from the same
package.

| Gate | Value | Target | Result |
| --- | --- | --- | --- |
| `answer accuracy` | 1.00 | 0.95 | pass |
| `citation integrity` | 1.00 | 1.00 | pass |
| `package index integrity` | 1.00 | 1.00 | pass |
| `lift vs best packaged existing` | 55.51 | 50.00 | pass |
| `lift vs best dense packaged stress` | 43.41 | 25.00 | pass |

### 7.6 One real-world clip, two operating points

The synthetic sources answer questions about selection. They say nothing about
whether the pipeline survives real footage, so the last run is an engineering
validation on a 12.2-second local clip at 50.0 fps.

![Figure 10. The same real clip under the balanced and forensic selection profiles. Forensic mode is not an efficiency claim. It is the deliberate high-cost operating point the framework predicts should exist.](experiments/results/figures/fig10_real_world.svg)

The balanced profile selected 61 keyframes and recorded coverage 100.0/100,
evidence readiness 99.4/100, and state observability 95.8/100, with a mean gap
of 0.20s and a worst gap of 1.16s at `00:00:04.200-00:00:05.360`. The package
cost 28,466 estimated tokens against 953,160 for the naive every-frame
estimate, a reduction of 33.5x. The detail dossier recorded 1,319 local atoms,
and agent memory recorded 628 region references across 21 anchors.

Forensic mode on the same clip selects 611 frames and drives coverage,
readiness, and observability to 100.0/100, 100.0/100, and 100.0/100
respectively, at 150,502 package tokens. That point exists to make the trade
explicit. Observability is purchasable, and the framework's job is to report
the price rather than to pretend compression is free.

![Figure 11. How the budget was spent on the real clip: which policy proposed each retained frame, and the distribution of gaps between retained frames.](experiments/results/figures/fig11_selection_mix.svg)

Figure 11 answers an obvious objection to the multi-policy frontier: if one
policy dominates, the rest are decoration. On this clip the largest
contributor, `change peak`, accounts for 26 of 61 retained frames. The other 35
came from 4 further policies, including 8 frames proposed by audio events that
carried little immediate visual change.

| Selection policy | Frames | Share |
| --- | --- | --- |
| `change peak` | 26 | 42.6% |
| `local peak` | 20 | 32.8% |
| `audio peak` | 8 | 13.1% |
| `scene start` | 6 | 9.8% |
| `coverage anchor` | 1 | 1.6% |

### 7.7 The regression contract

The formulas in Sections 3 and 4 are covered by 27 closed-form checks that run
without any video. They cover token accounting, selector invariants, the
equivalence of lazy greedy and exhaustive greedy, the observability kernel, the
audio contract, and the citation and coordinate contracts. On this run 27 of 27
passed.

![Figure 12. The closed-form regression contract. Each block is one executable check on a formula or invariant stated in this paper.](experiments/results/figures/fig12_math_regression.svg)

Each benchmark also carries numeric gates that fail the run rather than
reporting a degraded number quietly. That property is not decorative. During an
earlier audit of this codebase the referred-state gate caught a regression in
compact-mode packaging that had pushed package tokens up without changing
recall, which a recall-only report would have missed entirely. Figure 13
collects every reported lift ratio next to the gate it has to clear.

![Figure 13. Every reported evidence-per-token lift and its regression gate. These are internal, controlled measurements against the named baselines.](experiments/results/figures/fig13_gates.svg)

A portfolio aggregation over the event and referred-state runs reported
`ok=true`.

### 7.8 What this evidence supports, and what it does not

The results support three bounded claims:

1. The implementation produces an auditable evidence package and passes its
   own consistency checks, including citation and index integrity.
2. On these controlled tests, multi-policy adaptive sampling finds both brief
   events and quiet task-relevant states at a lower representation cost than
   the included baselines, including baselines that borrow its own packaging.
3. The evaluation objects the framework proposes, meaning coverage,
   answerability, citation integrity, and cost, are measurable in a working
   system and can be gated in regression.

They do not support claims of state-of-the-art video understanding, broad human
preference, superiority over learned token-pruning systems, or editorial
creativity comparable to professional editors. Three limits are structural
rather than incidental. The controlled sources are generated by the same
repository being measured, so they encode our own assumptions about what makes
evidence hard to find. There is one real-world clip and no annotation on it.
And no human has yet compared an edit made from this package against an edit
made from a baseline package, which is the comparison Section 6 argues actually
settles the question.

<!-- RESULTS:END -->

## 8. Discussion

### 8.1 Why the formulation is useful

The formulation's primary value is that it turns a vague instruction, "watch this
video efficiently," into testable design choices. It forces a system designer to
state what counts as evidence, what it costs, which task the evidence is for, how
a later agent will cite it, and what blind spots remain. The representation can
then be improved by moving a measurable frontier instead of by increasing model
size or adding more prose.

The design also gives a practical division of labor. Cheap computations make no
strong semantic claims and inspect the full stream. Expensive multimodal
reasoning sees fewer, better-indexed moments and can ask for targeted escalation.
That suits long footage and limited local hardware.

### 8.2 Relation to internal token pruning

Internal visual-token compression and external evidence compilation are
complementary. A learned video-language model may prune spatial or temporal
tokens after encoding frames. Morphena can reduce the number of frames and
organize the remaining evidence before the model is called. A hybrid system could
first compile a source package and then use an internal compression method within
each selected frame or detail crop. Fair comparison is still necessary: the two
approaches optimize at different layers and may fail differently.

### 8.3 Request-conditioned representation

No universally optimal frame set exists. A trailer edit, a defect search, a
caption check, and a vertical reframe require different evidence. The request
variable `q` should therefore influence candidate bonuses, coverage thresholds,
and detail-frame allocation. That makes the representation an *active contract*
between editor and compiler instead of a passive universal summary.

### 8.4 Beyond editing

The framework generalizes wherever a long sensor stream has to become auditable
agent context: video search, review of meetings, educational-video navigation,
robotics logs, security review, sports analysis, or scientific imaging. The
editorial-fidelity terms would need to be replaced by domain-specific utility and
risk. In robotics, a low-probability safety event may deserve a larger weight
than visual attractiveness. In scientific video, raw measurement integrity can
dominate compression.

## 9. Limitations and risks

The framework has important limitations.

Motion, pixel change, audio energy, and frame information are proxies, and
proxies are ambiguous. A static but semantically decisive gesture may be
undersampled; a flashy but irrelevant transition may be overrepresented. Multiple
policies and task controls mitigate this without solving it.

The assumed quantitative-qualitative coupling can fail. It is least helpful for
footage where meaning changes without visible or audible signals, or where every
frame has high motion and novelty. In the extreme, the correct response is to
increase the budget or switch to forensic every-frame mode, not to pretend
compression is lossless.

Contact-sheet legibility is a real constraint. Packing reduces token cost and can
make text, faces, or micro-actions too small to judge. Hierarchical detail
retrieval helps, and a model or a user may still miss a detail in the broad view.

The package is model-agnostic in format, not in outcome. Different multimodal
models have different visual resolution, OCR, temporal, and instruction-following
behavior, and token estimates are deployment-specific.

The evaluation gap is the largest current weakness. Internal evidence covers
synthetic fixtures and a single real-world engineering run. It does not replace a
preregistered corpus, external replication, or blind human evaluation.

Editorial quality has no scalar ground truth. The proposed fidelity proxy
measures evidence availability and grounding, not taste, so human preference and
task-specific outcomes remain necessary.

Video packages preserve faces, speech, text, and time-linked evidence, which
raises privacy and rights obligations. A production system has to handle consent,
retention, copyright, and secure local storage. Persistent agent memory is useful
precisely because it persists, and that creates a governance obligation.

Finally, a high coverage score is not a guarantee of truth. It measures proximity
to selected evidence under declared signals. The package has to show blind spots
and confidence instead of rendering uncertainty invisible.

## 10. Conclusion

We presented Morphena as a theoretical framework for preparing long video for
editing agents under finite context and computation budgets. The central object
is an auditable evidence package rather than a generic summary: selected images,
text, local observations, provenance, and durable memory. The framework casts
representation construction as a task-conditioned rate-distortion problem and
uses a dual channel in which cheap exhaustive signals guide sparse, expensive
qualitative extraction. Its selector balances salience, stable-state coverage,
and diminishing-return observability, and its output carries the coordinates
needed to verify and reuse evidence later.

The strongest claim at present is methodological rather than empirical. The
system shows that a practical evidence compiler can be built from lightweight
measurements, modular artifacts, and a grounding contract. The next research step
is clear: test whether this representation shifts the token-cost against
edit-quality frontier on a broad, held-out corpus with rigorous human comparison.
If it does, the implication reaches beyond editing. Long multimodal streams may
be better served by deliberate evidence allocation than by a choice between
brute-force context and blind downsampling.

## References

[1] C. E. Shannon. *A Mathematical Theory of Communication.* Bell System
Technical Journal, 27(3):379--423 and 27(4):623--656, 1948.
https://doi.org/10.1002/j.1538-7305.1948.tb00917.x

[2] N. Tishby, F. C. Pereira, and W. Bialek. *The Information Bottleneck
Method.* 2000. https://arxiv.org/abs/physics/0004057

[3] M. Gygli, H. Grabner, and L. Van Gool. *Video Summarization by Learning
Submodular Mixtures of Objectives.* CVPR, 2015, pp. 3090--3098.
https://openaccess.thecvf.com/content_cvpr_2015/html/Gygli_Video_Summarization_by_2015_CVPR_paper.html

[4] K. Zhang, W.-L. Chao, F. Sha, and K. Grauman. *Summary Transfer:
Exemplar-based Subset Selection for Video Summarization.* CVPR, 2016.
https://arxiv.org/abs/1603.03369

[5] T. Soucek and J. Lokoc. *TransNet V2: An Effective Deep Network Architecture
for Fast Shot Transition Detection.* 2020. https://arxiv.org/abs/2008.04838

[6] M. Maaz, H. Rasheed, S. Khan, and F. S. Khan. *Video-ChatGPT: Towards
Detailed Video Understanding via Large Vision and Language Models.* ACL, 2024.
https://arxiv.org/abs/2306.05424

[7] B. Lin, Y. Ye, B. Zhu, J. Cui, M. Ning, P. Jin, and L. Yuan. *Video-LLaVA:
Learning United Visual Representation by Alignment Before Projection.* EMNLP,
2024. https://arxiv.org/abs/2311.10122

[8] Y. Li, C. Wang, and J. Jia. *LLaMA-VID: An Image is Worth 2 Tokens in Large
Language Models.* 2023. https://arxiv.org/abs/2311.17043

[9] E. Song et al. *MovieChat: From Dense Token to Sparse Memory for Long Video
Understanding.* CVPR, 2024.
https://openaccess.thecvf.com/content/CVPR2024/papers/Song_MovieChat_From_Dense_Token_to_Sparse_Memory_for_Long_Video_CVPR_2024_paper.pdf

[10] H. Wu, D. Li, B. Chen, and J. Li. *LongVideoBench: A Benchmark for
Long-context Interleaved Video-Language Understanding.* 2024.
https://arxiv.org/abs/2407.15754

[11] C. Fu et al. *Video-MME: The First-Ever Comprehensive Evaluation Benchmark
of Multi-modal LLMs in Video Analysis.* CVPR, 2025.
https://arxiv.org/abs/2405.21075

[12] M. Xu et al. *SlowFast-LLaVA: A Strong Training-Free Baseline for Video
Large Language Models.* 2024. https://arxiv.org/abs/2407.15841

[13] S. Ju et al. *ForestPrune: High-ratio Visual Token Compression for Video
Multimodal Large Language Models Via Spatial-Temporal Forest Modeling.* CVPR
Findings, 2026, pp. 8326--8336.
https://openaccess.thecvf.com/content/CVPR2026F/html/Ju_ForestPrune_High-ratio_Visual_Token_Compression_for_Video_Multimodal_Large_Language_CVPRF_2026_paper.html

[14] T. Xu, H. Shi, and X. Gao. *SCoRe: Salience-Coverage Reduction for Vision
Token Pruning in Vision-Language Models.* CVPR, 2026, pp. 24686--24695.
https://openaccess.thecvf.com/content/CVPR2026/html/Xu_SCoRe_Salience-Coverage_Reduction_for_Vision_Token_Pruning_in_Vision-Language_Models_CVPR_2026_paper.html

[15] H. Lin and J. Bilmes. *A Class of Submodular Functions for Document
Summarization.* ACL, 2011, pp. 510--520.
https://aclanthology.org/P11-1052/

[16] A. Pardo, F. Caba, J. Leon Alcazar, A. K. Thabet, and B. Ghanem.
*Learning To Cut by Watching Movies.* ICCV, 2021, pp. 6858--6868.
https://openaccess.thecvf.com/content/ICCV2021/html/Pardo_Learning_To_Cut_by_Watching_Movies_ICCV_2021_paper.html

[17] Vidi Team et al. *Vidi: Large Multimodal Models for Video Understanding and
Editing.* 2025. https://arxiv.org/abs/2504.15681

[18] A. Deng et al. *VEBench: Benchmarking Large Multimodal Models for
Real-World Video Editing.* 2026. https://arxiv.org/abs/2605.03276

## Appendix A. Mapping theory to Morphena measurements

| Theoretical quantity | Operational artifact | Current measurement or audit |
| --- | --- | --- |
| `C(R)` | `package/token_report.json` | visual/text token estimates, reduction ratios |
| `S_salience` | `keyframes.json` | candidate recall and salience-mass capture |
| `S_state` | `coverage.json` | temporal-state coverage and blind-spot windows |
| `S_observe` | `coverage.json` | exponential-kernel signal capture plus state coverage |
| `S_language` | `audio.json`, `transcript.json` | peaks, transients, silence, aligned speech segments |
| `S_provenance` | `model_context.json`, `agent_memory.json` | keyframe, time, sheet-cell, and region references |
| `S_answer` | answerability benchmark | answer correctness plus citation/index integrity |
| local cost | pipeline logs | runtime and optional capability status |

## Appendix B. Example selection calculation

Suppose a candidate frame is a local visual peak with normalized salience `0.90`
and an audio transient bonus. If it occurs inside a time region already covered
by selected frames, its raw event value stays high while its temporal and
observability gains decline. A candidate with lower raw salience in a completely
uncovered stable state may therefore win the next budget slot. That is the
intended behavior: the selector should not spend every remaining frame on nearby
versions of the same event.

For a source time `t`, let the closest selected image be 0.2 seconds away and let
`tau = 0.5` seconds. Its kernel coverage is

```text
k = exp(-0.2 / 0.5) = exp(-0.4) approximately 0.6703.
```

Adding a frame exactly at `t` raises that local coverage to `1.0`, for marginal
gain `0.3297` times the time's signal weight. If another candidate lies only 0.05
seconds from an already selected frame, its comparable gain is much smaller.
Summing these gains over time gives the observability increment used in the
greedy choice.

## Appendix C. Minimum reproducibility checklist

Before treating a Morphena experiment as paper evidence, record:

- source video provenance, duration, frame rate, dimensions, and audio status;
- downstream model name, version/date, image-resolution mode, and prompt;
- complete representation budget: vision tokens, text tokens, detail images, and
  retrieval calls;
- exact selector parameters, task preset, optional models, and random seeds;
- baseline definitions and whether their cost includes packaging text;
- held-out split and annotation procedure;
- raw task outputs, citations, rendered edits, and rater instructions;
- runtime, peak memory, hardware, operating system, and dependency versions;
- all failed runs and any parameter search used to select the reported setting.

## Appendix D. Claim boundaries for a future submission

The following wording is currently defensible:

> We propose a task-conditioned evidence-compilation framework and show that a
> working implementation can measure its cost, coverage, answerability, and
> provenance contracts. On controlled internal fixtures, it improves the reported
> evidence-per-token metric over included baselines.

The following wording should wait for broader evidence:

> Morphena is state of the art, works for all videos, makes edits as well as
> professional editors, or universally preserves video understanding at a given
> compression ratio.
