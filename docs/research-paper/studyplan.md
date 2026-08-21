# Study plan: Morphena paper, in one sitting

Goal: walk out able to explain the whole paper, including the math, in your own
words. Sequenced exactly as the paper goes. Foundations come first so nothing
in Sections 3–4 lands as a surprise.

**Paper:** [`morphena-theoretical-paper.md`](morphena-theoretical-paper.md)
**Total:** ~8 hours including breaks. Compress-to-7h notes are marked where they apply.

## How to use this

- Work top to bottom. Do not skip Block 1 even if a topic sounds familiar — the
  paper's exact notation is used later, and matching notation is half of
  understanding the math fast.
- Every block ends with **Check yourself** questions. Answer out loud or on
  paper before reading on. If you can't, that block isn't done — reread it, not
  the whole paper.
- Worked examples use round, made-up numbers unless stated otherwise. When a
  number is the paper's actual reported result, it says so explicitly.
- Keep the paper open in a second window. This document explains; the paper is
  the primary source.

## Clock

| Time | Block | Minutes |
| --- | --- | --- |
| 0:00 | 0. Orientation | 20 |
| 0:20 | *break* | 10 |
| 0:30 | 1. Foundations | 95 |
| 2:05 | *break* | 10 |
| 2:15 | 2. Sections 1–2 (Intro, Related work) | 30 |
| 2:45 | 3. Section 3 (Problem formulation) | 60 |
| 3:45 | *break* | 10 |
| 3:55 | 4. Section 4 (Method — the core) | 85 |
| 5:20 | *break* | 10 |
| 5:30 | 5. Section 5 (System instantiation) | 25 |
| 5:55 | 6. Section 6 (Evaluation methodology) | 35 |
| 6:30 | *break* | 10 |
| 6:40 | 7. Section 7 (Results) | 40 |
| 7:20 | 8. Sections 8–10 + Appendices | 25 |
| 7:45 | 9. Consolidation + cheat sheet | 20 |
| 8:05 | done | |

**Short on time?** Cut Block 1 to 80 min (skim 1.5 and 1.6, you'll pick them up
in context), Block 4 to 70 min (do the Appendix B worked example once, not
twice), Block 8 to 15 min (Appendix C is a checklist, not content — skim it).
That gets you to ~7h.

---

## Block 0 — Orientation (20 min)

Don't open Section 1 yet. Get the shape of the whole thing first, in plain
language, so every later detail has somewhere to attach.

### The problem, in one paragraph

A video is a long list of frames. If you hand every frame to a language model
at full quality, the cost grows linearly with how long the video is — a
90-second clip at 10 frames/second is 900 images, and every one of them costs
tokens whether or not anything happened in it. The obvious fix, sample fewer
frames evenly spaced in time, treats one second of a static talking head the
same as one second containing a hard cut, an on-screen text change, or a
reaction. It can miss the thing that mattered and still overpay for the thing
that didn't.

### The claim

**Representation budget should be allocated by measurable evidence, not by
time.** Spend cheaply everywhere, so nothing is missed outright. Spend
expensively only where the cheap scan says something is actually going on.

### The one-line architecture

Two channels. A **quantitative channel** scans every single frame using cheap
signals (how much did the pixels change, is this a scene boundary, did the
audio spike). A **qualitative channel** — the expensive one, contact sheets,
transcripts, detail crops — only ever looks at the small set of moments the
quantitative channel flagged. A **budgeted fusion selector** sits between them
and decides, frame by frame, whether a candidate earns its slot.

### What comes out

Not a highlight reel. An **evidence package**: images, text, and — critically —
*provenance*, meaning every claim in the package points back to an exact
source timecode and frame id. The paper's test for whether this matters: can
you trace a claim back to where it came from? A viewer-facing summary doesn't
need that. An editing agent does, because it has to defend its decisions and
recover when it gets something wrong.

### Vocabulary you'll see everywhere

- **Evidence package (`R`)** — the compiled output: images + text + citations.
- **Budget (`B`)** — the resource ceiling the package has to fit inside.
- **Selector** — the thing deciding which candidate frames make the cut.
- **Coverage / observability** — how well the selected frames represent the
  *whole* timeline, not just the exciting parts.
- **Provenance** — the paper trail from a claim back to a source frame/time.

### Check yourself

1. In one sentence, why does uniform frame sampling fail?
2. What does the quantitative channel do that the qualitative channel doesn't,
   and vice versa?
3. Why is "evidence package" a different object from "video summary"? (Hint:
   who is the audience for each.)

---

## Block 1 — Foundations (95 min)

Everything here gets used directly in Sections 3 and 4. This is the slow part
on purpose — go slow now so Section 4 goes fast later.

### 1.1 Why images cost tokens (12 min)

Vision-language models don't see pixels directly. They chop a (possibly
resized) image into a grid of small square patches and treat each patch as one
token, the same way a word is one token in text. More pixels → more patches →
more tokens, and cost scales with image *area*, not with how interesting the
image is.

The paper's accounting formula, with patch size `p`:

```text
T_img(w, h) = ceil(w / p) * ceil(h / p)
```

Morphena uses `p = 28`.

**Worked example (toy numbers, not from the paper):** a 224×224 image with
`p = 28`.

```text
ceil(224 / 28) = 8
ceil(224 / 28) = 8
T_img = 8 * 8 = 64 tokens
```

Double the resolution to 448×448 and you get `ceil(448/28) = 16`, so
`16 * 16 = 256` tokens — 4x the cost for 2x the linear resolution, because
cost grows with *area*. This is the whole reason a full-resolution frame is
expensive and packing many small frames into one shared image (a contact
sheet) is cheap: you're buying one shared canvas instead of N separate
canvases. Section 4.6 is built entirely on this fact.

### 1.2 Entropy, rate-distortion, and the information bottleneck (25 min)

Three ideas, used as a **lens**, not implemented literally. The paper is
explicit about that: "Morphena does not estimate either mutual information
term directly" (§3.4). You still need to know what they mean, because Section
3's whole formulation is written in this language.

**Entropy.** For a variable with outcomes of probability `p_i`, entropy is
`H = -sum p_i log2(p_i)`. It measures *unpredictability*. A coin that always
lands heads has entropy 0 — no surprise, ever. A fair coin has maximum entropy
for two outcomes — you truly can't predict it. Applied to an image: build a
histogram of pixel intensities. A nearly blank frame has almost all its mass
in one bin → low entropy. A richly textured frame spreads mass across many
bins → high entropy. The paper uses `H(g_t)`, the entropy of frame `t`'s
grayscale histogram, as one of four change signals (you'll meet it again in
§4.2).

**Rate-distortion theory.** Given a tolerance for how wrong you're allowed to
be (distortion `D`), what's the minimum number of bits (rate `R`) you need to
spend to stay under it? There's a frontier: more rate buys less distortion,
and you can't beat that frontier no matter how clever you are. The paper's
translation: `C(R)` (representation cost) is the rate, `D_editorial = 1 -
F_editorial` (how far you are from perfect editorial fidelity) is the
distortion. Section 3.4's constrained form,

```text
min_R C(R)    subject to    F_editorial(R) >= rho
```

is *literally* "give me at least fidelity `rho`, at minimum cost" — the
rate-distortion problem statement, with the paper's own variable names
plugged in. The unconstrained (Lagrangian) rewrite,

```text
max_R F_editorial(R) - lambda * C(R)
```

is the standard trick for turning a constraint into a penalty: `lambda`
controls how cost-averse you are. Bigger `lambda` → the optimizer cares more
about staying cheap; smaller `lambda` → it cares more about hitting fidelity.

**Information bottleneck.** Given a source `V` and something you actually care
about, a relevance variable `Y`, find a compressed representation `R` that
throws away everything about `V` that doesn't help predict `Y`. Formally,
minimize `I(V; R)` (how much of the source survived into `R` — smaller is more
compressed) while maximizing `I(R; Y)` (how much `R` still tells you about
what you care about). One combined objective:

```text
min I(V; R) - eta * I(R; Y)
```

`I(X; Y)` is *mutual information*: how much knowing one variable reduces your
uncertainty about the other. It's 0 if `X` and `Y` are independent. You don't
need the formula (`H(X) - H(X|Y)`) memorized — just the idea: it's a measure
of shared information. The paper's version conditions everything on the
editing request `q`:

```text
min_{p(R|V,q)} I(V; R | q) - eta * I(R; Y_q | q)
```

`Y_q` is "whatever evidence would let you make a good decision for this
specific request." Because you can't actually measure mutual information for
real editing data, Morphena doesn't try. The quantitative channel is the
practical stand-in for "guess where `Y_q` probably changes." The qualitative
channel is the practical stand-in for "keep provable evidence there." That
substitution — theory language used to justify an engineering design, not
implemented as literal information-theoretic estimation — is the single most
important thing to understand about how this paper uses math. It's a compass,
not a formula you evaluate.

**Check yourself:**
1. Why does a blank frame have low entropy and a busy frame have high entropy?
2. In the rate-distortion framing, what plays the role of "rate," and what
   plays the role of "distortion"?
3. What does the information bottleneck ask you to throw away, and what does
   it ask you to keep?

### 1.3 Submodularity and greedy selection (25 min)

This is the piece that justifies *how* Morphena picks frames, and it comes
back hard in §4.4's Proposition 1.

**Set functions and diminishing returns.** A set function `F` takes a set and
returns a number — here, a set of selected frames and a "how well-covered is
the timeline" score. `F` is **submodular** if adding the same new item to a
*smaller* set helps at least as much as adding it to a *larger* set that
contains the smaller one:

```text
for A ⊆ B and any candidate c not in B:
  F(A ∪ {c}) - F(A)  >=  F(B ∪ {c}) - F(B)
```

Plain English: the more you already have, the less any one new addition can
help. Second cup of coffee helps less than the first. `F` is **monotone** if
adding items never makes the score go down (`A ⊆ B` implies `F(A) <= F(B)`) —
more selected frames can't hurt coverage, only more-of-the-same can fail to
help.

**Why this matters for selection.** Picking the best possible set of `k`
frames out of hundreds of candidates is, in general, a combinatorial
nightmare — you'd have to check every possible combination. But for a
monotone submodular function, there's a classical result (Nemhauser, Wolsey,
Fisher, 1978): the **greedy algorithm** — repeatedly add whichever remaining
candidate gives the biggest score gain *right now* — is guaranteed to reach at
least `(1 - 1/e) ≈ 63.2%` of the true optimal score, for *any* monotone
submodular function, with no extra cleverness required. That guarantee is why
Section 4.4 bothers proving Proposition 1 (that the coverage objective is
submodular): it upgrades "greedy is a reasonable heuristic" to "greedy is
provably close to optimal for this specific term."

**The catch, stated exactly as the paper states it:** that guarantee applies
to the *coverage proxy*, not to editorial quality as a whole. The paper is
careful: "The result does not extend automatically to editorial quality, which
is neither fully observed nor known to be submodular." Know this distinction —
it's exactly the kind of claim-boundary a professor will probe.

**Lazy greedy (CELF).** Naive greedy recomputes every remaining candidate's
marginal gain at every single step — slow. Lazy greedy keeps a priority queue
of candidates ranked by the *last* marginal gain computed for each. Because
submodularity guarantees marginal gains can only shrink as the selected set
grows, a candidate's old score is always an upper bound on its current true
score. Pop the top candidate, recompute its *actual* current gain. If it's
still at least as large as the next-best stale score in the queue, you're
done — no other candidate could possibly beat it, because everyone else's true
gain can only have shrunk further too. If not, reinsert with the updated
value and repeat. Same final selected set as full recomputation, far fewer
evaluations. This is why §4.4 states lazy greedy "produces the same selected
set as exhaustive greedy while avoiding unnecessary rescoring" — it's not an
approximation of the greedy result, it's an exact-but-faster way to compute
the same thing.

**Check yourself:**
1. State the submodularity inequality in your own words, no symbols.
2. What guarantee does greedy get you on a monotone submodular function, and
   what fraction is it?
3. Why is that guarantee *not* automatically a guarantee about the whole
   paper's editorial-quality claims?
4. Why does lazy greedy give the identical answer to exhaustive greedy, not
   just a close one?

### 1.4 The four visual change signals (18 min)

These are the raw ingredients of everything the quantitative channel does in
§4.2. Four independent ways of asking "did this frame change from the last
one," each catching something the others miss.

- **Pixel difference (`pix_t`)** — mean absolute difference between two
  frames' grayscale pixel values, divided by 255 to land in `[0, 1]`. Cheapest
  and most direct. Blind spot: a screen flash or lighting flicker changes
  every pixel even though structurally nothing happened.
- **Laplacian difference (`lap_t`)** — the Laplacian is a second-derivative
  edge detector: near zero in flat regions, large at sharp intensity
  boundaries (edges). Applying it to both frames and differencing measures
  change in *structure* (edges appearing, moving, disappearing) rather than
  raw brightness — more robust to a uniform lighting shift.
- **HSV histogram correlation (`hist_t`)** — build a hue-saturation histogram
  for each frame (roughly: what colors are present and how vivid), correlate
  the two histograms, and take `1 - correlation`. High when the color palette
  or composition shifted — a hard cut to a different scene — even if
  pixel-by-pixel motion is small.
- **Entropy difference (`ent_t`)** — from 1.2: `|H(g_t) - H(g_(t-1))|`. Picks
  up sudden shifts in how textured/varied a frame is, like a cut from a busy
  shot to a blank title card.

Combined into one composite score:

```text
s_t = 0.55 pix_t + 0.25 lap_t + 0.15 hist_t + 0.05 ent_t
```

**Worked example (toy numbers):** `pix_t = 0.20`, `lap_t = 0.10`,
`hist_t = 0.40`, `ent_t = 0.05`.

```text
s_t = 0.55(0.20) + 0.25(0.10) + 0.15(0.40) + 0.05(0.05)
    = 0.110 + 0.025 + 0.060 + 0.0025
    = 0.1975
```

Notice pixel difference dominates the weighting (0.55) because it's the
cheapest and most direct signal — the other three exist to correct its
specific blind spots, not to outvote it.

**Check yourself:**
1. Give a concrete scenario where pixel difference is high but nothing
   editorially meaningful happened.
2. Give a scenario where the Laplacian signal would catch something pixel
   difference alone would miss.
3. Recompute `s_t` with `pix_t = 0.05, lap_t = 0.05, hist_t = 0.60, ent_t =
   0.10`. (Answer: `0.0275 + 0.0125 + 0.09 + 0.005 = 0.135`.)

### 1.5 Robust statistics: median, MAD, z-score (10 min)

Used in the audio-peak detector (§4.2) and worth knowing generally — this
shows up in real data work constantly.

**Why not mean and standard deviation?** They get dragged around by outliers.
One very loud moment in an otherwise quiet track inflates the mean and
massively inflates the standard deviation, which then *mutes* that same
outlier's own z-score (because you divided by a std dev that outlier itself
puffed up).

**Median** — the middle value when sorted. Doesn't move much if one value is
extreme.

**MAD (median absolute deviation)** — `median(|x_i - median(x)|)`: the median
of how far each point is from the median. Plays the role standard deviation
plays for the mean, but stays robust to outliers.

**Robust z-score**, exactly as the paper defines it for an audio window `j`
with RMS energy `r_j`:

```text
z_j = (r_j - median(r)) / (1.4826 * MAD(r) + epsilon)
```

The constant `1.4826` is a standard statistical scaling factor that makes MAD
comparable to a normal-distribution standard deviation — not something the
paper invented, a well-known convention. `epsilon` just prevents division by
zero on a perfectly silent track.

**Worked example:** RMS values across seven windows,
`r = [0.10, 0.11, 0.09, 0.10, 0.12, 0.55, 0.10]`.

```text
median(r) = 0.10
deviations from median = [0, 0.01, 0.01, 0, 0.02, 0.45, 0]
MAD = median(deviations) = 0.01
z for the 0.55 window = (0.55 - 0.10) / (1.4826 * 0.01)
                       = 0.45 / 0.014826
                       ≈ 30.35
```

A huge z-score, correctly flagging that window as an outlier — a beat, a
shout, an impact. If you'd used mean/std instead, the 0.55 value itself would
have bloated the standard deviation and quietly muted its own signal. That's
the whole reason robust statistics exist.

**Check yourself:**
1. Why does using the *outlier itself* to compute std dev partially hide that
   outlier?
2. What does MAD measure, in one sentence?
3. What would `z_j` be for the `r = 0.09` window in the example above?
   (Deviation from median = 0.01, same as the small deviations, so
   `z ≈ (0.09-0.10)/0.014826 ≈ -0.67` — unremarkable, correctly not flagged.)

### 1.6 Coverage kernels and embedding similarity (5 min)

Two small pieces, both reused constantly in §4.4.

**Exponential kernel.** `k_tau(t, S) = exp(-d(t,S) / tau)`, where `d(t,S)` is
the time-distance from `t` to the nearest already-selected frame. At distance
0 (exactly on a selected frame), `k = 1` — fully covered. As distance grows,
`k` decays smoothly toward 0. `tau` is the decay constant: bigger `tau` means
each selected frame "protects" a wider window of nearby time before its
coverage value drops off; smaller `tau` means coverage is very local. This
smooth decay (instead of a hard "within X seconds, yes/no" rule) is what lets
the selector compare marginal gains meaningfully rather than working with a
step function.

**Cosine similarity via normalized dot product.** If two vectors are
L2-normalized (each divided by its own length, so `||e|| = 1`), their dot
product equals the cosine of the angle between them — a similarity score from
`-1` (opposite) to `1` (identical direction), with `0` meaning unrelated.

**Worked example:** `e_i = [0.6, 0.8]` (check: `0.6² + 0.8² = 1`, unit length)
and `e_k = [0.6, 0.8]`.

```text
e_i · e_k = 0.6(0.6) + 0.8(0.8) = 0.36 + 0.64 = 1.0
```

Identical vectors → similarity 1.0 → flagged redundant against any reasonable
threshold. Now `e_k = [0.8, -0.6]` (also unit length):

```text
e_i · e_k = 0.6(0.8) + 0.8(-0.6) = 0.48 - 0.48 = 0
```

Orthogonal → similarity 0 → not redundant at all.

**Check yourself:**
1. What happens to `k_tau(t,S)` as `tau → very large`? As `tau → very small`?
2. Why does a cosine similarity of 0 mean "unrelated" rather than "somewhat
   related"?

---

## Block 2 — Sections 1–2: Introduction and Related work (30 min)

Read the actual paper now: Section 1, then Section 2, in full. You have every
tool you need.

### What to focus on in Section 1

The four numbered contributions (end of the section) are the paper's own
summary of itself. Be able to restate each one without looking:

1. Rate-distortion / information-bottleneck framing, with *editorial fidelity*
   as the thing being optimized instead of generic visual similarity.
2. Dual-channel architecture — the explicit channel boundary: embeddings and
   local probes only *select and index*; the downstream model gets images,
   text, and citations, never opaque vectors.
3. The budgeted fusion objective, and that its coverage term is provably
   submodular (you now know exactly what that buys them).
4. The working system, Morphena, with results kept explicitly separate from
   general empirical claims.

Also flag this sentence, because it's the paper's own novelty boundary and
worth being able to quote back if asked "what's actually new here": *"We do
not claim that pixel differences, optical flow, audio RMS, submodular
selection, contact sheets, or embeddings are individually novel... What we
claim is the theoretical and systems-level synthesis."*

### What to focus on in Section 2

You do not need to memorize which numbered reference goes with which system.
You need the *map*:

| §2.x | Compares against | Morphena's stated difference |
| --- | --- | --- |
| 2.1 | Video-language models that compress tokens *inside* the model | Compiles evidence *outside* any specific model — works with any downstream model, exposes the selection decision for inspection instead of burying it in activations |
| 2.2 | Shot detection and video summarization | Target isn't a summary or aesthetically strong keyframes — it's evidence with retained time coordinates, reported blind spots, and quiet-but-important states kept |
| 2.3 | Computational editing tools | Positioned as a *pre-edit* layer — narrows the reasoning problem and validates edits against timecodes, doesn't claim to know the "best" cut itself |
| 2.4 | Rate-distortion / information bottleneck / submodular summarization | These are the *vocabulary* Morphena borrows, not systems it's competing with |

**Check yourself:**
1. Restate the four contributions from memory, in your own words.
2. What single sentence would you use to answer "so what's actually new about
   this?"
3. Why is "it's a pre-edit layer, not a full editor" a meaningful distinction
   in §2.3?

---

## Block 3 — Section 3: Problem formulation (60 min)

Read Section 3 straight through now, section by section, pausing at each
subsection heading to match it against this.

### 3.1 Video, task, and representation (10 min)

`V = {x_1, ..., x_N}, a(t), m` is just "frames, audio, metadata" written
formally. `R = f(V, q; B)` says the representation is a function of the
source, the specific request `q`, and the budget `B` — the same video needs a
different package for "make a trailer" versus "find every text change."

The representation is a 5-tuple `R = (I, G, A, P, H)`:

- `I` — selected images (contact sheets, detail frames)
- `G` — grounded text (transcript, motion summaries, timeline)
- `A` — local visual atoms (text regions, palette, motifs — checkable
  observations)
- `P` — provenance (which source frame/time/region backs each claim)
- `H` — durable handles (survives when the conversation context resets)

`P` and `H` are the two the paper insists are non-negotiable: without `P` you
have description with no audit trail; without `H` the whole thing evaporates
the moment an agent's context window resets.

### 3.2 Cost (10 min)

```text
C(R) = alpha * T_vision(I) + beta * T_text(G,A,P,H) + gamma * K_local(R) + delta * H_review(R)
```

Four cost terms, weighted by deployment-specific coefficients: vision tokens,
text tokens, local compute (decoding, optical flow, OCR), and human review
burden — a package cheap for a model but unreadable by a person isn't actually
efficient. `T_img(w,h)` from Block 1.1 is the building block for `T_vision`.

### 3.3 Editorial fidelity (12 min)

The *ideal* target, `E(R;V,q)`, is "expected quality of an edit made from `R`
instead of the source" — but that requires a human or task-defined score
`Q_edit` that has no single universal definition and is expensive to measure.
So the paper defines a **proxy**, `F_editorial`, as a weighted sum of five
measurable terms:

```text
F_editorial(R) = w_s*S_salience + w_t*S_state + w_a*S_answer + w_p*S_provenance + w_l*S_language
```

| Term | What it measures |
| --- | --- |
| `S_salience` | Did selected evidence land near high-change/eventful moments? |
| `S_state` | Is the timeline represented even *away* from peaks — quiet states too? |
| `S_answer` | Can you answer fixed grounded questions from the package alone? |
| `S_provenance` | Do citations/timecodes actually resolve correctly? |
| `S_language` | Is task-relevant transcript/audio coverage complete? |

The critical sentence to internalize: *"This proxy should not be confused with
objective artistic quality."* It's a weaker, testable claim — the evidence is
present and cited, not that the resulting creative decision is good. Every
number in Section 7 measures this proxy, never artistic quality.

### 3.4 Rate-distortion and information-bottleneck views (18 min)

This is Block 1.2, now with the real notation in front of you. Read the
constrained form, the Lagrangian rewrite, and the information-bottleneck
objective, and check each one matches what you already understand from Block
1.2. If any line doesn't parse immediately, that's a sign to go back to 1.2
rather than push forward — this subsection is dense on purpose and everything
in Section 4 assumes it landed.

### 3.5 Why a dual channel is necessary (10 min)

The argument in one line each:

- Quantitative-only: cheap and exhaustive, but can't judge whether a change is
  *narratively* meaningful.
- Qualitative-only: reasons richly, but applying it to every frame of a long
  video is too expensive.
- So: quantitative buys the qualitative channel better candidates. It "does
  not replace reasoning. It spends its effort buying the qualitative channel
  better candidate moments."

### Check yourself

1. Write `C(R)`'s four terms from memory, with a one-clause description of
   each.
2. Name all five `F_editorial` terms and what each one checks.
3. Why is `F_editorial` explicitly *not* a measure of artistic quality — what
   does it actually establish?
4. Reproduce the constrained optimization form and its Lagrangian rewrite.
5. In your own words, what does the quantitative channel supply to the
   qualitative channel, and what does it withhold?

---

## Block 4 — Section 4: Method, the core (85 min)

The heart of the paper. Read straight through, subsection by subsection,
against this guide. Budget extra time here — this is where a question is most
likely to probe.

### 4.1 Overview (5 min)

Just the pipeline shape:

```text
Raw video → quantitative scan → candidate frontier → budgeted fusion
selector → qualitative extraction on selected moments → evidence compiler
→ editing agent
```

Confirm you can draw this from memory before moving on.

### 4.2 Quantitative channel (20 min)

Four sub-parts, matching Block 1.4/1.5/1.6 to the real text:

- **Visual change** — the `s_t` composite score, already worked in 1.4.
- **Stable-frame information (statefulness)** — the *opposite* signal from
  change. Built from center edge energy, contrast, entropy, and color
  presence, weighted:

  ```text
  center_info_t = 0.38 e_c + 0.30 c_c + 0.20 h_c + 0.12 u_c
  frame_info_t  = 0.58 center_info_t + 0.18 edge_density_t
                + 0.12 contrast_t + 0.07 entropy_t + 0.05 color_presence_t
  ```

  Purpose: catch an important *still* frame — a held product shot, a static
  title card — that a pure change-detector would starve of budget because
  nothing about it changes frame to frame. This exists specifically to defeat
  the failure mode named in the text: change-based selection "favors
  entrances, exits, flashes, and cuts, and skips an important state between
  them."
- **Scene and motion structure** — Farneback optical flow between keyframes,
  summarized coarsely (negligible/mild/moderate/strong), used to flag coverage
  risk rather than as dense ground truth.
- **Streamed audio events** — RMS energy (Block 1.5) plus the robust z-score,
  computed on chunks so a long track never has to load fully into memory.
- **Optional embedding redundancy** — the cosine-similarity redundancy rule
  from 1.6, checked against *every* kept frame (not just the most recent one)
  specifically to prevent an A-B-A pattern from keeping two near-identical
  A's because a different B happened in between.

**Do this:** recompute `s_t` for a scenario you invent yourself (four made-up
values in `[0,1]`, apply the weights). If you can do this without looking at
the formula, this subsection is done.

### 4.3 Candidate frontier (12 min)

The scan doesn't emit every high-scoring frame directly — it builds a *union*
of seven policies first:

```text
C = C_start ∪ C_end ∪ C_change ∪ C_local ∪ C_state ∪ C_audio ∪ C_anchor
```

| Policy | Catches |
| --- | --- |
| `C_start`, `C_end` | Scene boundaries |
| `C_change` | Accumulated change in busy intervals |
| `C_local` | Rare local peaks (non-max-suppressed) |
| `C_state` | Quiet, information-rich stable states |
| `C_audio` | Audio peaks and transients |
| `C_anchor` | Low-priority anchors so long static spans aren't totally blind |

The accumulated-change rule: `theta = max(mean(s) + 0.5*std(s), epsilon)`, an
accumulator `A += s_t` since the last selected frame, and a candidate fires
once `A >= theta` *and* a minimum time gap has passed. Dense activity earns
denser sampling automatically; static stretches don't burn budget by default.

**Why seven policies and not one:** no single signal is reliable across all
footage — this is the direct payoff of everything in 4.2. Scene starts give
structure, local peaks give needles, state probes protect quiet information,
audio candidates catch off-screen events, anchors prevent total blindness.

### 4.4 Fusion: the selector itself (30 min)

This is the densest subsection in the paper. Take it slow.

**The utility function** ranking every candidate `c` against the current
selected set `S`:

```text
U(c|S) = w_s*salience(c) + w_r*reason_bonus(c) + w_t*temporal_gain(c|S) + w_o*observability_gain(c|S)
```

First two terms are *fixed* — they protect genuinely rare/important
candidates regardless of what's already selected. Last two terms carry
**diminishing returns** — a second image near existing evidence is worth less
than one that fills an uncovered gap.

**The coverage kernel** — this is Block 1.6's `k_tau(t,S) = exp(-d(t,S)/tau)`,
now doing real work. Two coverage scores built from it:

```text
S_signal(S) = sum_t a_t * k_(tau_s)(t,S) / sum_t a_t     -- weighted by signal mass a_t
S_time(S)   = (1/N) * sum_t k_(tau_T)(t,S)                -- unweighted, pure temporal spread
S_observe(S) = 100 * [0.80 * S_signal(S) + 0.20 * S_time(S)]
```

`S_signal` rewards covering high-change mass; `S_time` rewards covering the
timeline evenly regardless of where the "interesting" parts are. The 80/20
blend means Morphena mostly chases signal but keeps a baseline of temporal
honesty so it can never go fully blind to quiet stretches.

**Do the Appendix B worked example yourself before reading the paper's
version.** A candidate frame sits 0.2 seconds from the nearest already-
selected frame, `tau = 0.5`.

```text
k = exp(-0.2 / 0.5) = exp(-0.4) ≈ 0.6703
```

Selecting a frame exactly at that point raises local coverage to `1.0` — a
marginal gain of `1.0 - 0.6703 = 0.3297`.

Now do the second half yourself, then check against the paper: a different
candidate sits only 0.05 seconds from an existing selection.

```text
k = exp(-0.05 / 0.5) = exp(-0.1) ≈ 0.9048
marginal gain if selected = 1.0 - 0.9048 = 0.0952
```

`0.3297 > 0.0952` — the frame in the *emptier* neighborhood wins, even though
nothing here compared their raw salience. This is submodularity (Block 1.3)
made concrete: the same act of "adding a frame here" is worth roughly 3.5x
more where coverage was thin than where it was already dense.

**Proposition 1.** The objective `F(S) = sum_t a_t * max_(s in S)
exp(-|t-s|/tau)` is proven monotone submodular. Read the sketch once, then
try to reproduce the argument in one sentence yourself: *adding a candidate
can only raise or hold the `max()` at each point, never lower it (monotone);
and any point already well-covered by a bigger set `B` has less room left for
a new candidate to raise that `max()` than the same point would under a
smaller set `A` (submodular).* That licenses lazy-greedy selection with the
`1-1/e` guarantee from Block 1.3, explicitly scoped to the coverage term only.

### 4.5 Qualitative channel (8 min)

Four kinds of evidence, once a candidate has earned a budget slot: contact
sheets/detail images, transcript + motion summaries, a **detail dossier** of
checkable local atoms (explicitly *not* "certified semantic facts" — just
observations), and provenance tying every observation to a source coordinate.
One design principle worth quoting back if asked: local probes aren't trying
to be a full captioning model; when the downstream agent is uncertain, the
*contract* tells it to request a full-resolution frame rather than invent
detail. Trust is delegated to retrieval, not to guessing.

### 4.6 Contact sheets as a codec (7 min)

Direct payoff of Block 1.1. A sheet with `c` columns, `r` rows, cell size
`(w_c, h_c)`, caption strip `a`:

```text
W = c * w_c
H = r * (h_c + a)
```

Cost is `T_img(W, H)` — one shared canvas, not `c*r` separate images. This
creates a hierarchy: **Level 1** contact sheets (broad temporal map), **Level
2** detail frames/crops (on-demand local confirmation), **Level 3** exact
source retrieval (free until an agent actually asks for it). That "free until
asked" property is the point — you're not forced to pay full resolution for
information nobody ends up needing.

### 4.7 Persistent agent memory (3 min)

A durable record — stable ids, coordinates, edit anchors, a rehydration
prompt — so a *new* agent conversation can load prior context instead of
reconstructing the video map from scratch. Practical extension of the same
representation idea: an index whose references outlive the prompt that first
created them.

### Check yourself

1. Draw the 4.1 pipeline from memory.
2. Recompute `s_t` and `frame_info_t` for numbers you invent.
3. Name all seven candidate-frontier policies and what each catches.
4. Redo both halves of the Appendix B kernel calculation without looking, then
   check against the paper.
5. State Proposition 1's argument in one sentence.
6. Why does §4.5 say local probes are "not certified semantic facts"?
7. Write the contact-sheet `W, H` formulas and explain why Level 3 retrieval
   is "free until asked."

---

## Block 5 — Section 5: System instantiation (25 min)

Lighter section — systems literacy, not new math. Read straight through.

**The pipeline order** (memorize the sequence, not every flag):

```text
detect_scenes → audio_profile → extract_keyframes → motion_summary
→ coverage_audit → refine if required → suggest_highlights → detail_dossier
→ optional spatial_reframe → transcribe_align → build_package
→ build_model_context → build_agent_memory → build_timeline/report/qa_gate
→ agent reasoning → validate_edl → render_edl
```

**Artifact schema** — know that each pipeline stage writes a specific file
(`scenes.json`, `keyframes.json`, `coverage.json`, `package/`,
`model_context.json`, `agent_memory.json`, `qa_report.json`), and that this
split lets a model use the compact package while a human or tool audits the
sidecars for a specific claim.

**Low-memory design** — the point isn't just "runs on modest hardware." It's
that heavy models (embeddings, OCR, transcription, object detection) are
*optional lanes*: the core visual-selection path works without any of them.
That separation of concerns — cheap acquisition vs. expensive reasoning — is
the same dual-channel idea from Section 4, applied to system architecture
rather than to frame selection.

**Editing boundary** — Morphena does not render edits itself. An agent writes
an EDL (edit decision list), it gets validated against source timecodes, and
*then* a renderer executes it. Five separately testable stages: evidence
collection, creative reasoning, edit planning, validation, execution.

### Check yourself

1. Name the pipeline stages in order.
2. Why does making heavy models "optional lanes" matter for the paper's
   low-memory claim?
3. What does an EDL have to pass before it gets rendered?

---

## Block 6 — Section 6: Evaluation methodology (35 min)

This section is what makes Section 7's numbers meaningful. Read it before the
results, not after.

**Five research questions (RQ1–RQ5)** — know what each asks:

- RQ1 Efficiency: fewer tokens at equal fidelity?
- RQ2 Evidence quality: more relevant evidence at equal budget?
- RQ3 Edit quality: do humans prefer the resulting edits? *(not yet tested —
  flag this now, it matters in Section 7.8)*
- RQ4 Auditability: can claims be traced to correct evidence?
- RQ5 Robustness: where does the cheap/expensive split actually break down?

**Baselines, by family** — this table is worth being able to reproduce, since
"what did you compare against" is the single most common question a reviewer
asks:

| Family | Baseline | Why it's included |
| --- | --- | --- |
| Raw | every frame | upper-cost reference point |
| Raw | 1 fps | the common practical shortcut |
| Budgeted | uniform fixed-count | same frame count, zero adaptivity |
| Structural | scene starts + fill | conventional shot-based coverage |
| Salience | global top-change | the strong, honest single-signal baseline |
| Hybrid | scene starts + top-change | tests whether fusing policies adds value |
| Packaged | uniform contact sheets, several densities | tests "just tile more frames" |
| Learned | an available token-pruning/long-video model | external compression vs. internal |

The rule binding all of them: same downstream model, same prompt, same stated
budget. A selector never gets credit for saving image tokens while quietly
spending more on text.

**Metrics**, in one line each:

- **Recall_state** — of annotated required windows, what fraction landed a
  selected frame within tolerance? Prevents a sampler from claiming success
  purely by nailing the biggest transitions while missing quiet required
  states.
- **Answerability** — for grounded questions answerable from the source, does
  the *package itself* contain correctly cited evidence? Citation integrity is
  scored separately — a right answer with a wrong timecode doesn't count as
  fully grounded.
- **Editing decision quality** — blind pairwise human preference on rendered
  outputs. *This is RQ3, and it is the one metric Section 7 does not yet
  report.*

**Ablations** — eight of them (quantitative-only, qualitative-only, no audio,
no state probes, no observability term, no provenance, request-independent
policy, sheet-only vs. hierarchical). Each isolates exactly one design
decision from Section 4. You don't need every number, just the *shape*: each
ablation exists to answer "does removing this specific piece hurt, and by how
much."

**Statistical protocol** — blinded pairwise trials, paired comparisons because
the same source gets evaluated under multiple representations, pre-registered
metrics and thresholds before running on a broad corpus. Synthetic tests are
explicitly for "controlled needles," never a substitute for real-world
held-out evaluation.

### Check yourself

1. State all five RQs from memory, one clause each.
2. Which baseline family is the "honest strong opponent," and why does that
   matter more than beating a weak uniform sampler?
3. Why is citation integrity scored separately from answer accuracy?
4. Which RQ has *not* been tested yet, and why does that matter when you get
   to Section 7?

---

## Block 7 — Section 7: Results (40 min)

Now the numbers mean something, because you know exactly what each metric
checks and exactly what each baseline controls for. Read 7.1 through 7.8 in
order.

**7.1–7.2 — provenance and the frontier.** Every number traces to a run
recorded under `experiments/raw/`. The frontier plot (Figure 6) puts cost on a
log axis against the `F_editorial` proxy — this is the rate-distortion
tradeoff from Block 1.2 and §3.4, now measured instead of theorized.

**7.3 — event needles.** On the source built so the answer *is* the biggest
pixel change, Morphena hits full recall at a small fraction of raw-frame cost.
The honest part, worth remembering precisely: given *identical packaging*, a
plain global-top-change selector lands within about `0.001` utility of the
full system. On a source designed to reward top-change, a top-change selector
is genuinely strong — most of the remaining advantage there comes from
packaging, not from clever selection. Section 7.4 is where that stops being
true.

**7.4 — referred states.** The source is built the opposite way: the required
evidence is quiet, and 32 full-frame flash distractors exist purely to bait a
change-ranking selector. Here the same top-change baseline that won in 7.3
scores *zero* required recall — it spends its whole budget on the
distractors. This pairing (7.3 vs. 7.4) is the paper's actual proof that
multi-policy fusion earns its complexity: no single baseline wins both.

**7.5 — answerability.** Recall tells you where frames landed; this asks
whether the delivered package can actually be *read*. Answers are decoded from
real contact-sheet pixels, not from the index metadata, specifically so a
correct-looking index can't fake it.

**7.6 — real-world clip.** One clip, two deliberate operating points:
`balanced` (the default trade) and `forensic` (every frame, maximum
observability, the deliberate high-cost point the theory says should exist).
Not an efficiency claim — a demonstration that the trade is purchasable and
the system reports its price honestly instead of hiding it.

**7.7 — the regression contract.** 27 closed-form checks on the paper's own
formulas, independent of any video. Know that this exists as a category:
formulas that can be wrong get caught mechanically, not just argued about in
prose.

**7.8 — what this does and doesn't support.** Memorize this section closer to
verbatim than any other, because it is the exact shape of question a mentor or
professor will ask: *"okay, so what does this actually prove?"* Three bounded
claims — the implementation produces an auditable package that passes its own
consistency checks; multi-policy sampling beats the included baselines *on
these controlled tests*; the proposed evaluation objects are measurable in a
working system. And explicitly not yet supported: state-of-the-art claims,
broad human preference (RQ3, still open), superiority over every possible
learned method, or editorial creativity matching a professional editor.

### Check yourself

1. Why does Morphena's advantage over top-change *shrink* in 7.3 but *not* in
   7.4? What's different about the two sources?
2. What does 7.5 check that plain recall cannot?
3. What is "forensic mode" a demonstration of, and what is it explicitly not a
   claim about?
4. Recite the three things Section 7.8 says the evidence supports, and the
   things it says it does not.

---

## Block 8 — Sections 8–10 and Appendices (25 min)

### Discussion, Limitations, Conclusion (15 min)

Section 8 is mostly connective tissue you already understand — read it once,
fast. Section 9's limitations are worth listing from memory, because "what are
the weaknesses" is a guaranteed question:

1. **Signal ambiguity** — motion/pixel-change/entropy are proxies, not
   meaning; a static but decisive gesture can be undersampled.
2. **Quantitative-qualitative coupling can fail** — footage where meaning
   changes without any visible/audible signal defeats the whole split.
3. **Contact-sheet legibility** — packing saves tokens but can make detail too
   small to judge.
4. **Model dependence** — format is model-agnostic; outcome is not.
5. **Evaluation gap** — synthetic fixtures plus one real-world clip is not a
   preregistered corpus or human study.
6. **Editorial subjectivity** — the fidelity proxy measures grounding, not
   taste.
7. **Privacy and rights** — persistent memory is useful *because* it persists,
   which is also a governance obligation.

### Appendices (10 min)

- **A** — a lookup table mapping every theoretical symbol to the actual file
  that measures it (`C(R)` → `token_report.json`, `S_observe` →
  `coverage.json`, etc.). Skim now, keep as a reference during any Q&A.
- **B** — you already did this by hand in Block 4.4.
- **C** — a reproducibility checklist. Skim; it's a list, not content to
  learn.
- **D** — claim-boundary language. Read both quoted paragraphs closely. The
  "currently defensible" wording versus the "should wait for broader evidence"
  wording is the paper's own worked example of exactly the discipline Section
  7.8 practices. If you only have time to reread one paragraph the morning of,
  make it this one.

### Check yourself

1. List all seven limitations from Section 9, one clause each.
2. Which limitation is structural (can't be fixed by more engineering) and
   which is just "hasn't been done yet"?
3. Paraphrase Appendix D's two contrasting example sentences.

---

## Block 9 — Consolidation (20 min)

### Formula cheat sheet

```text
Vision token cost:        T_img(w,h) = ceil(w/p) * ceil(h/p)          [p=28]
Composite change score:   s_t = 0.55 pix + 0.25 lap + 0.15 hist + 0.05 ent
Robust z-score:           z_j = (r_j - median(r)) / (1.4826*MAD(r) + eps)
Coverage kernel:          k_tau(t,S) = exp(-d(t,S) / tau)
Signal coverage:          S_signal(S) = sum a_t k(t,S) / sum a_t
Temporal coverage:        S_time(S)   = (1/N) sum k(t,S)
Observability:            S_observe(S) = 100 [0.80 S_signal + 0.20 S_time]
Representation cost:      C(R) = alpha*T_vision + beta*T_text + gamma*K_local + delta*H_review
Editorial fidelity proxy: F_editorial(R) = w_s S_sal + w_t S_state + w_a S_ans + w_p S_prov + w_l S_lang
Constrained form:         min C(R) s.t. F_editorial(R) >= rho
Lagrangian form:          max F_editorial(R) - lambda*C(R)
Info bottleneck:          min I(V;R|q) - eta*I(R;Y_q|q)
Submodularity:            A⊆B, c∉B  ⟹  F(A∪{c})-F(A) >= F(B∪{c})-F(B)
Greedy guarantee:         (1 - 1/e) ≈ 63.2% of optimal, monotone submodular only
Sheet geometry:           W = c*w_c,  H = r*(h_c + a)
```

### 20-question full-paper self-test

Cover the answers. Score yourself honestly.

1. State the paper's one-sentence thesis.
2. What are the two channels, and what does each one see?
3. Name all five elements of the representation tuple `R`.
4. Write `C(R)`'s four cost terms.
5. Name all five `F_editorial` terms.
6. What is `F_editorial` explicitly *not* a proxy for?
7. State the rate-distortion constrained form and its Lagrangian rewrite.
8. What does the information bottleneck throw away, and what does it keep?
9. State the submodularity inequality.
10. What guarantee does greedy get on a monotone submodular function?
11. Why does lazy greedy give the *identical* answer to exhaustive greedy?
12. Name the four visual-change signals and one blind spot each.
13. What problem does the statefulness score solve that change-detection
    alone cannot?
14. Name all seven candidate-frontier policies.
15. Redo the Appendix B kernel calculation from memory.
16. Why does the coverage kernel use exponential decay instead of a hard
    cutoff?
17. What does answerability (§7.5) check that recall alone cannot?
18. Why does Morphena's margin over top-change shrink in the event benchmark
    but not in the referred-state benchmark?
19. List three of the seven limitations from Section 9.
20. What is the single research question (RQ) that hasn't been tested yet?

### If asked in conversation, here's the compressed answer

- **"What's actually new here?"** — Not any single signal or technique. The
  synthesis: a verification-aware compiler that treats a downstream model's
  attention as a scarce, budgeted resource, and accounts for how that budget
  is allocated, cited, and recovered.
- **"What do the big lift numbers (50x, 600x) actually mean?"** — Internal,
  controlled ratios against a *named* baseline under that benchmark's own
  accounting rules. Never quote one without its baseline and its "internal /
  controlled" qualifier — that's the paper's own rule (§7 preamble and
  Appendix D).
- **"Is this proven to work for real editing?"** — No. One real-world clip
  with no annotation, synthetic benchmarks built by the same repo being
  measured, and RQ3 (human edit preference) not yet tested. Say this before
  anyone else has to point it out.
