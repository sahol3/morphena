# Morphena — Mathematical Flow

**Version:** 1.9.1
All formulas the pipeline uses, with derivations and worked numbers.

---

## 1. Image token cost

Claude counts image input as 28x28 visual-token patches:

  T_img(w, h) = ceil(w / 28) · ceil(h / 28)

subject to a resolution tier:

  standard: max edge 1568 px, max visual tokens 1568
  high:     max edge 2576 px, max visual tokens 4784

Morphena binary-searches the largest aspect-preserving visible size satisfying
both tier constraints, then applies the patch count above.

**Examples**
- 1280×720 standard: ceil(1280/28) · ceil(720/28) = 46 · 26 = **1196 tokens**.
- 3840×2160 standard: resized to roughly 1456×819 → 52 · 30 = **1560 tokens**.
- 3840×2160 high: resized to roughly 2576×1449 → **4784 tokens**.
- A contact-sheet cell is never sent alone; only the composed sheet is sent.

## 2. Contact-sheet cost

A sheet of c columns × r rows of cells (cell w_c × h_c, plus caption strip of
height a per cell) is **one image**:

  W = c · w_c
  H = r · (h_c + a)
  T_sheet = T_img(W, H)

So N keyframes need ⌈N/(c·r)⌉ sheets, total

  T_sheets = ⌈N/(c·r)⌉ · T_img(c·w_c, r·(h_c+a)).

Because standard-tier T_img is capped at 1568, a denser sheet approaches the same
per-sheet cost while carrying more frames — this is the lever. The limit is
legibility, not tokens: per-cell effective resolution is w_c × h_c, and model OCR/
detail accuracy falls as that shrinks.

**Example** (defaults c=r=3, w_c=512, h_c=288, a=22):
  W=1536, H=930 → resized to fit standard tier → **1550 tok**.
  120 keyframes → ⌈120/9⌉ = 14 sheets → T_sheets ≈ **21,700 tok**.

## 3. Total package cost

  T_pkg = T_sheets + Σ_d T_img(w_d, h_d) + T_text

where the middle sum is over the K full-res detail frames and

  T_text ≈ chars(package.md) / 4   (≈4 chars/token heuristic).

v1.4+ uses `brief_mode=compact`, which keeps package.md to the irreducible visual
contract when the contact-sheet labels and model_context sidecars already carry
the structure. This matters because for dense storyboard sheets the text can be
larger than the sheet itself.

**Compact storyboard example** (task-suite-v12):
  c=8, r=3, w_c=72, h_c=40, a=22
  W=576, H=186 → ceil(576/28) · ceil(186/28) = 21 · 7 = **147 tokens**
  T_text = 17, K=0 → T_pkg = 147 + 17 = **164 tokens**.

## 4. Baselines and reduction ratio

Let the clip be D seconds at f fps, frame size (w,h).

  every-frame frames:  N_all = ⌊D · f⌋
  every-frame tokens:  T_all = N_all · T_img(w,h)
  1 fps tokens:        T_1   = ⌊D⌋ · T_img(w,h)

Reduction ratios reported in token_report.json:

  R_all = T_all / T_pkg
  R_1   = T_1   / T_pkg

Dense packaged stress baselines use the same package-token formula but spend
many more uniformly sampled frames:

  T_dense(n) = ceil(n / (c·r)) · T_sheet + T_text

Their utility-per-token is computed the same way as Morphena. This prevents a
false win where Morphena is compared only to equal-frame-count packaged
baselines while a practical operator could tile 4x, 8x, 12x, or every frame.

**Worked (D=180, f=30, 1280×720, package from §2/§3 ≈ 35k):**
  N_all = 5400; T_all ≈ 5400·1196 ≈ 6.46M → R_all ≈ 6.46M/35k ≈ **184×**.
  T_1 ≈ 180·1196 ≈ 215k → R_1 ≈ 215k/35k ≈ **6.1×**, and richer than 1fps because
  motion is described and sampling is adaptive.

## 5. Per-frame change score

On a downscaled frame (default 64×36), Morphena computes four bounded deltas:

  pix_t = (1 / |g|) · Σ_p |g_t(p) − g_{t−1}(p)| / 255
  lap_t = (1 / |g|) · Σ_p |ℓ_t(p) − ℓ_{t−1}(p)| / 255
  hist_t = 1 − corr(HSVhist_t, HSVhist_{t−1})
  ent_t  = |entropy(g_t) − entropy(g_{t−1})|

Composite score:

  s_t = 0.55·pix_t + 0.25·lap_t + 0.15·hist_t + 0.05·ent_t    (s_0 = 0)

- pix_t is normalized mean absolute difference (overall change).
- lap_t is the change in edge/structure energy; the Laplacian is a
  second-derivative operator, so lap_t is large when structure appears/moves and
  small for uniform brightness ramps.
- hist_t catches color/distribution changes that may be visually meaningful even
  when edges stay similar.
- ent_t catches texture/information-density shifts.
- Weights bias toward physical visual change while keeping structure, color, and
  information-density signals in the selector. Each term is bounded, so s_t is
  auditable and comparable across runs.

## 6. Frontier policy selection

For scene with score segment {s_i} (i over the scene's frames), Morphena first
creates a candidate frontier from several policies:

- `scene_start`: first frame of a detected scene.
- `change_peak`: accumulated change crossing a per-scene threshold.
- `local_peak`: explicit non-max-suppressed local maxima for short rare events.
- `coverage_anchor`: low-priority anchors in long scenes.
- `scene_end`: last frame when it adds state.

The accumulated-change policy uses:

  μ = mean(s_i),  σ = std(s_i)
  θ = max(μ + 0.5·σ, ε)        (ε = 1e-4)

Emit the scene's first frame unconditionally. Then maintain accumulator A
(reset to 0 on emit) and last-emit frame index e:

  A ← A + s_i
  emit frame i  iff  A ≥ θ  AND  (i − e) ≥ g_min
  on emit: e ← i, A ← 0

with g_min = ⌈min_gap_s · f⌉.

Interpretation: a frame is emitted once *accumulated* change since the last
keyframe reaches one scene-relative threshold's worth. Static scenes never
accumulate to θ → only the first frame survives. Busy scenes emit roughly in
proportion to ∫ s dt over the scene. Using a per-scene θ (relative to that
scene's μ,σ) makes quiet and loud scenes each sampled on their own terms.

**Expected emissions** for a scene of length n with mean change μ:
  E[emits] ≈ 1 + (n·μ) / θ   (gap permitting),
showing density scales with total change energy n·μ, normalized by θ.

Local-peak policy uses a stricter salience gate:

  θ_peak = max(μ + 0.75·σ, p85(s_i), ε)

then keeps local maxima above θ_peak with non-max suppression at g_min.

## 7. Global budget convergence

If Σ emits = m > B (budget):

  cluster scene_start candidates closer than 0.35s
  keep all starts when they fit within half the budget, otherwise keep a
  structural quota of high-energy starts including the first
  fill remaining budget by greedy utility over non-start candidates
  if room remains, backfill by descending score
  re-sort by frame index

The greedy utility for a candidate c is:

  U(c) = 2·clip(score_c / scale, 0, 4) + reason_bonus(c)
       + 0.65·temporal_gain(c) + 1.35·observability_gain(c)

where scale is max(p95(scores), mean(scores)+std(scores), ε), temporal_gain is
larger when the candidate is far from already selected frames, and
observability_gain(c) is the marginal increase in exponential-kernel coverage of
nearby visual-change mass. This keeps the selector from collapsing onto a
cluster of identical spikes while still favoring rare local peaks and sustained
state changes.

The greedy is executed as lazy greedy (CELF / Minoux accelerated greedy):
every component of U is non-increasing as the selected set grows (salience and
reason bonus are constant; temporal and observability gains are diminishing-
returns coverage terms), so marginal utilities only decay and a candidate whose
refreshed utility still tops a max-heap is the true argmax. The observability
term itself uses max_{s∈S} exp(-|t-s|/τ) = exp(-d_nearest(t,S)/τ), evaluated
with a binary search over the sorted selected set. Result: identical selections
(pinned by `test_lazy_greedy_matches_exhaustive_greedy`) at roughly
O(C log C + B·W) instead of O(B²·C·W·k) — measured ~240x faster on an
hour-scale candidate pool.

This retains structure without letting fragmented detector starts or one fixed
sampling policy starve rare events.

## 8. Embedding dedup

With L2-normalized embeddings e_i (so ‖e_i‖=1), cosine similarity is the dot
product. Greedy keep vs ALL kept frames K:

  keep e_i  iff  max_{k∈K} e_i · e_k < τ      (τ = dedup_threshold ∈ (0,1])

Comparing only against the last kept frame let A-B-A shot patterns (cutaways,
interviews) ship duplicate A frames; the max over the kept set is the correct
near-duplicate test and is O(|K|) vectorized per candidate.

Higher τ ⇒ stricter ⇒ more frames kept (a frame must be *more* different to be
dropped). The perceptual-hash fallback uses the same rule on DCT-derived unit
vectors (top-left 8×8 block of the 32×32 DCT, mean-removed, L2-normalized), so
similarity is a coarse structural match rather than a semantic one.

## 9. Optical-flow motion summary

On downscaled frames (factor ρ, default 0.25), Farneback yields a flow field
(f_x, f_y) per pixel. For region R (one of the 3×3 grid), averaged over the
gap's sampled frame pairs:

  d_x(R) = mean_{p∈R} f_x(p),   d_y(R) = mean_{p∈R} f_y(p)
  m(R)   = mean_{p∈R} sqrt(f_x(p)² + f_y(p)²)

Direction label from angle (screen y points down, so negate for math convention):

  φ = atan2(−d_y, d_x)   → nearest of {right, up-right, up, up-left, left,
                                       down-left, down, down-right}

Magnitude bucket on m(R):

  m < 0.5 → negligible | < 1.5 → mild | < 4 → moderate | < 9 → strong | else very strong

Only regions with m(R) ≥ 0.5 are reported; the summary lists the top 3 by m.
Note flow magnitudes are in downscaled-pixel units; ρ keeps cost bounded and the
buckets are calibrated for the default ρ.

## 10. Sectioning (long-form)

Sections are chosen by exact dynamic programming over scene boundaries.
For a split into sections with durations L_j and internal boundaries b_j:

  cost = Σ_j ((L_j − T_section) / T_section)²  −  λ · Σ_j pause(b_j)/P_cap

with T_section = 90s default, λ = 0.5, P_cap = 2s. pause(b) is the silence gap
between the Whisper segments flanking boundary time b (0 when b lands inside a
spoken segment; free before the first / after the last word; capped at P_cap).
dp[i] = min_j dp[j] + cost(j, i) over scene prefixes is O(n²) in the scene
count and globally optimal.

This implements the speech-pause preference the previous greedy accumulator
documented but never applied: boundaries move to natural pauses instead of
slicing sentences, section lengths concentrate around the target, and the
final section can no longer be an arbitrarily short tail. Each section inherits
the transcript segments whose start falls in its [start_s, end_s).

## 11. Speed op audio (renderer)

ffmpeg `atempo` accepts factors in [0.5, 2.0]. For factor x outside the range,
chain filters so the product equals x:

  while x > 2:  emit atempo=2.0; x ← x/2
  while x < 0.5: emit atempo=0.5; x ← x/0.5
  emit atempo=x

Video uses setpts: PTS ← (1/x)·PTS.

## 12. Model-context confidence

The LLM handoff is not treated as magic — and the label is per scene, not a
run-level constant stamped on every packet. The run level is:

  run_conf = low     if the scene is uncovered
           = high    if max(coverage, readiness) ≥ 90
           = medium  if max(coverage, readiness) ≥ 70
           = low     otherwise

Each covered scene is then scored on its own evidence density. With
max_scene_gap the largest unobserved span inside the scene (start→first
keyframe, between keyframes, last keyframe→end) and motion_pressure the max
motion-bucket weight of the scene's gaps:

  g_eff = max_scene_gap · (0.6 + 0.8 · motion_pressure)
  scene_score = 100 · exp(−max(0, g_eff − 2.5) / 2.0)

  confidence = min_rank(run_conf, label(scene_score))   (90/70 cuts)

and every packet carries `confidence_basis` (max_scene_gap_s,
motion_pressure, scene_evidence_score, run_confidence) so the label is
auditable evidence rather than an oracle.

The knee (2.5s) and decay (2.0s) are calibrated against a vision model
reading the actual contact sheets of a budget-starved real-world run: a
3.44s unobserved span under moderate motion between two dissimilar frames
was judged unbridgeable (rates low; the uncalibrated 3.0/3.0 constants gave
it 82.5/medium), while ~1s gaps under heavy motion and a single frame
covering a 1-second scene were judged trustworthy (rate high before the
run-level cap). Pinned by `test_scene_confidence_calibration`.

This tells Claude how much to trust each packet and when to request a
full-resolution frame before making a frame-critical claim.

## 13. Coverage score

Coverage blends strict scene counting with duration weighting:

  scene_count_score    = covered_scenes / scene_count
  scene_duration_score = covered_scene_duration / total_scene_duration
  scene_score          = 0.60·scene_count_score + 0.40·scene_duration_score

Then:

  coverage = 0.45·scene_score + 0.35·cadence_score + 0.20·motion_score

This is closer to real editing risk than pure scene-count coverage: missing a
0.2s detector fragment still gets reported, but it does not damage the score as
much as missing a long shot.

## 14. Selection audit and evidence readiness

Morphena audits whether final selected keyframes captured the high-salience
candidate frontier:

  C = global_top_change_candidates ∪ local_peak_candidates
  floor = max(p95(s), mean(s)+std(s), 0.03·max(s), ε)
  C* = {c in C | score(c) ≥ floor}

A candidate is captured if a final keyframe lies within capture radius r:

  r = max(0.12s, min(0.35s, 1.5·min_gap_s))

Then:

  salience_recall = captured_count / |C*|
  mass_capture    = captured_salience_mass / total_salience_mass
  salience_score  = 100 · (0.55·salience_recall + 0.45·mass_capture)

Morphena also treats selected frames as sensors over the visual-change field.
For each source frame t, let d(t,K) be distance in seconds to the nearest selected
keyframe. With τ_s = max(0.18s, min(1.25s, 2·min_gap_s)):

  signal_capture = Σ_t s_t · exp(-d(t,K)/τ_s) / Σ_t s_t

For temporal state coverage, use τ_T = max(1.0s, min(4.0s, 12·min_gap_s)):

  temporal_state_coverage = mean_t exp(-d(t,K)/τ_T)

Then:

  state_observability_score =
      100 · (0.80·signal_capture + 0.20·temporal_state_coverage)

The audit also reports unobserved signal mass and the highest-risk blindspot
windows, where visual-change mass remains far from selected evidence.

Coverage remains conservative. Evidence readiness adds the salience and
observability audits:

  readiness = 0.30·scene_score + 0.15·cadence_score
            + 0.15·motion_score + 0.25·salience_score
            + 0.15·state_observability_score

This separates two truths that matter in practice: a package can have weak
cadence coverage and still capture every high-salience event, or it can look
evenly sampled while missing the decisive spike.

## 15. Expected-result routing

When no explicit preset or control-file preset is supplied, Morphena routes the
free-form expected result to a preset with deterministic keyword weights:

```
score[preset] = Σ weight(term, preset) for term matching expected_result_text
```

Terms match as prefix-of-word regexes (`\b` + escaped term): 'cut' no longer
matches 'execute' and 'rare' no longer matches 'infrared', while inflections
still match ('defect' → 'defects'). The bare '100' forensic trigger was
replaced with contextual phrases ('observability 100', '100/100', 'readiness
100', ...), so a duration mention like 'cut it to 100 seconds' can no longer
route to the ~100x more expensive every-frame preset.

The applied preset is:

```
control_file_preset if present and not auto
else explicit_cli_preset if present and not auto
else argmax(score[preset], fixed_priority)
else analysis
```

The current fixed priority for score ties is:

```
forensic > defect-search > storyboard > shorts > creative-edit > analysis
```

`control.json.routing` records the source, requested preset, suggested preset,
matched terms, scores, confidence, and applied preset. This makes native Claude
Code usage practical: a user can pass only `--expected-result "find rare product
defects"` and still get defect-search sampling, or `--expected-result "maximum
observability 100"` and get forensic sampling, while an explicit `--preset`
remains authoritative.

## 16. Storyboard state probes and frame information

For storyboard-style expected results, the needed evidence is often the visual
state between two transitions rather than the transition frame itself. Morphena adds
paired state probes:

1. Find modest local peaks whose scores are above a low quiet-transition floor
   but below the high-change flash ceiling.
2. Pair nearby peaks separated by roughly 0.12s to 1.10s.
3. Require the valley between the peaks to be low, indicating a stable plateau.
4. Add the midpoint frame as `state_probe`.

With score sequence `s_t`, percentile estimates `p92` and `p95`, the current
quiet-transition band is:

```
low_cut  = max(0.0035, min(0.020, 0.25 * p92))
high_cut = max(1.8 * low_cut, min(0.120, max(3.0 * p92, 0.25 * p95)))
```

For a candidate pair `(i,j)`, keep it when:

```
0.12s <= (j-i)/fps <= 1.10s
percentile_75(s_(i+1)..s_(j-1)) <= 0.45 * min(s_i, s_j)
```

Then:

```
state_probe_frame = round((i + j) / 2)
```

The storyboard selection profile gives `state_probe` a high reason bonus and a
low structural-start quota, so fragmented flash scenes do not consume the whole
budget.

v1.4 adds a second, complementary source for quiet states: frame
self-information. Transition scores answer "what changed?" but a stable panel or
label can be important even when its frame-to-frame delta is almost zero.

For each frame, Morphena measures a center-weighted information score:

```
center_info = 0.38*center_edge + 0.30*center_contrast
            + 0.20*center_entropy + 0.12*center_color

frame_info = 0.58*center_info + 0.18*edge_density + 0.12*contrast
           + 0.07*frame_entropy + 0.05*color_presence

statefulness = clip((frame_info - p50(frame_info)) /
                    (p99(frame_info) - p50(frame_info)), 0, 1)
```

High-statefulness runs emit `state_probe` candidates at their strongest quiet
frame. The quiet filter allows modest panel-entry transitions but rejects
full-frame flash interiors:

```
transition_score <= quiet_ceiling, where quiet_ceiling >= 0.050
reject if low-chroma and near a high-transition flash
```

When multiple policies hit the same frame, the merge keeps the selected reason
paired with that policy's own score. This prevents a capped state probe from
inheriting a higher context-probe score.

The storyboard reducer gives state candidates first claim on the budget, then
uses starts/context/other candidates as leftovers. This is necessary because a
24-frame package with 16 required state windows has little room for generic
coverage.

## 17. Package-grounded answerability

Timestamp recall is necessary but not sufficient for an LLM-facing video
package. The stricter score asks whether the package itself can answer a
grounded visual question with a citation.

For Q required questions:

```text
answered_q = 1 if there exists selected keyframe k such that:
             start_q - eps <= t_k <= end_q + eps
             decoded_contact_sheet_role(k) == expected_role_q
             model_context.json contains citation "#k@timecode_k"

answer_accuracy = sum_q answered_q / Q
```

Citation integrity is computed over visually correct evidence candidates:

```text
citation_integrity = visually_correct_candidates_with_citation
                     / visually_correct_candidates
```

Package index integrity is exact set equality:

```text
package_index_ok = observed_contact_sheet_keyframe_ids == keyframes.json ids
                   and every observed id appears exactly once
```

Answerability efficiency uses the same token denominator as the selector
benchmarks:

```text
answerability_per_10k_tokens = answer_accuracy * 10000 / T_method
lift(A,B) = eff_A / eff_B
```

`benchmark_answerability.py` gates:

- answer accuracy >= 0.95
- citation integrity = 1.0
- package index integrity = 1.0
- lift vs best frame-count-controlled packaged baseline >= 50x
- lift vs best dense packaged stress baseline >= 25x

The current answerability run (`frame-forge-runs/answerability-v3`) measured:

- answer accuracy = 1.0
- citation integrity = 1.0
- package index integrity = 1.0
- package tokens = 164
- lift vs best frame-count-controlled packaged baseline = 55.51x
- lift vs best dense packaged stress baseline = 43.41x

## 18. Local detail atom objective

v1.6 adds a local detail dossier. Its goal is not to replace Claude's visual
reasoning with a small local caption model. Its goal is to increase the number
of checkable, cited facts available to the model.

For each selected keyframe k, Morphena emits a frame atom count:

```text
A_frame(k) = |roles_k|
           + min(text_region_count_k, 8)
           + min(text_band_count_k, 4)
           + optional_ocr_word_atoms_k
```

Roles include shot class, exposure state, palette temperature, edge/texture
density, skin-tone regions, selector reason, and high selector-change evidence.

For each consecutive keyframe transition i -> j:

```text
A_transition(i,j) = |transition_atoms(i,j)|

transition_score =
    0.24*I[shot_changed]
  + min(0.24, 4*text_area_delta + 0.018*text_region_delta)
  + min(0.18, luma_delta/255)
  + min(0.16, 1.6*edge_delta)
  + min(0.12, saturation_delta/255)
  + min(0.18, signature_distance)
```

Motifs are greedy cosine clusters over compact visual signatures:

```text
signature = normalize([8x8_gray, luma, contrast, saturation,
                       edge_density, text_area, black, white, skin])

same_class threshold = 0.955
cross_class threshold = 0.985
```

The dossier's reported objective is:

```text
A_total = sum_k A_frame(k)
        + sum_(i,j) A_transition(i,j)
        + count(recurring_motifs)

detail_density = A_total / selected_keyframes
detail_per_ranked_moment = A_total / max(1, ranked_moment_count)
```

This improves downstream LLM reasoning when a video has visible text, repeated
motifs, subtle shot grammar, or micro transitions that a generic "highlight"
label would flatten.

## 19. Forensic 100-readiness mode

Normal Morphena runs are evidence-efficient. They can reach
`coverage_score=100` while still reporting state observability below 100 because
the observability kernel asks a stricter question: how much per-frame visual
change mass is directly explained by selected frames?

For selected frame set `S` and per-frame change weights `w_i`:

```text
d_i = min_{s in S} |i - s| / fps
signal_kernel_i = exp(-d_i / tau_signal)
signal_capture = sum_i w_i * signal_kernel_i / sum_i w_i
unobserved_signal_mass = 1 - signal_capture
observability_score = 100 * (0.80 * signal_capture + 0.20 * temporal_state_coverage)
```

Therefore, a sampled run should not claim `observability_score=100` while any
positive-weight frame remains only near, not at, selected evidence. The honest
route to 100 is:

```text
selection_profile = forensic
budget = n_frames
min_gap_s = 0
selected_frames = {0, 1, 2, ..., n_frames-1}
```

Then every positive-weight frame has `d_i = 0`, so:

```text
signal_kernel_i = 1
signal_capture = 1
unobserved_signal_mass = 0
observability_score = 100
```

`run_pipeline.py --preset forensic` also sets coverage/readiness/observability
targets to `100` and passes those targets to `qa_gate.py`. This mode optimizes
evidence completeness, not token reduction.

## 20. Agent memory coordinate contract

v1.7 adds a persistent editing-agent memory. Its purpose is context survival:
the agent can reload stable handles and coordinates from disk instead of relying
on chat memory.

Canonical handles:

```text
ff://<run_id>/kf/<keyframe_id>
ff://<run_id>/kf/<keyframe_id>/region/<region_id>
ff://<run_id>/sheet/<sheet_index>/cell/<keyframe_id>
ff://<run_id>/motif/<motif_id>
ff://<run_id>/transition/<from>-<to>
ff://<run_id>/anchor/<rank>
```

Source-frame coordinates:

```text
source_bbox_px   = [x, y, w, h] in original source pixels
source_bbox_norm = [x/source_w, y/source_h, w/source_w, h/source_h]
```

Contact-sheet coordinates:

```text
label_h = sheet_h / rows - cell_h
x = col * cell_w
y = row * (cell_h + label_h)

cell_bbox_px          = [x, y, cell_w, cell_h + label_h]
label_bbox_px         = [x, y, cell_w, label_h]
visible_frame_bbox_px = [x, y + label_h, cell_w, cell_h]
```

The invariant is that every keyframe id maps to:

- its source frame/timecode
- its contact-sheet cell
- its detail observations if present
- zero or more source region refs
- zero or more edit anchors

This lets a future agent reconstruct where something was seen, where it appears
inside the sheet image, and which source-frame coordinates to inspect at full
resolution.

`package.json.agent_memory` is a discoverability index over the same contract:

```text
load_first = agent_memory.md
files.coordinate_ledger = agent_memory.json
stable_handle_prefix = ff://<run_id>/
summary.region_ref_count = sum_k len(source_region_refs(k))
summary.edit_anchor_count = len(edit_anchors)
```

The manifest index is redundant by design. It lets an agent that only knows the
package directory find the persistent memory before it has loaded any brief.

## 21. Low-RAM v1.9 expansion math

### Streaming audio events

Audio is decoded as mono 8kHz signed PCM in bounded chunks. For chunk `c` with
samples normalized to [-1,1]:

```text
rms_c = sqrt(mean(sample_i^2))
```

Robust z-score avoids clip-specific loudness assumptions:

```text
z_c = (rms_c - median(rms)) / (1.4826 * MAD(rms) + eps)
```

Peaks are local maxima above the peak z gate. Transients use positive first
differences:

```text
drms_c = max(0, rms_c - rms_(c-1))
z_transient_c = robust_z(drms_c)
```

Each event carries both:

```text
timestamp_s = chunk_midpoint_s
frame_index = round(timestamp_s * fps)
```

Selector salience is bounded and additive; it can promote a candidate but cannot
create fake visual detail:

```text
audio_salience = clamp(0.55*z_score + 0.45*energy_norm, 0, 6)
```

### Auto-reframe crop bounds

For source dimensions `(W,H)` and target aspect `a = crop_w/crop_h`:

```text
if W / H > a:
    crop_h = H
    crop_w = H * a
else:
    crop_w = W
    crop_h = W / a

x = clamp(cx * W - crop_w / 2, 0, W - crop_w)
y = clamp(cy * H - crop_h / 2, 0, H - crop_h)
```

This is repeated in the ffmpeg filter expression so EDL values cannot request a
crop outside the frame.

### Optional object probes

The object lane is not part of the evidence completeness proof. It is bounded:

```text
attempted_frames <= object_max_frames
```

If the model is missing, invalid, classless, or returns an unknown tensor shape,
the status is recorded and the deterministic OpenCV/NumPy atoms remain the
ground truth.

## 22. Regression invariants

`math_regression.py` checks the assumptions above:

- 1280×720 standard image cost is 1196 visual tokens.
- Large images and 3×3 sheets remain under the safe image-token cap.
- Contact sheets beat frame-by-frame transfer on synthetic clips.
- Keyframe selection respects budget/order, keeps structural starts where budget
  permits, and retains an isolated high-salience needle peak as `local_peak`.
- Forensic stride-one selection retains every frame and reaches signal capture
  `1.0`, unobserved signal mass `0.0`, and observability `100.0`.
- Selection audit captures the isolated high-salience peak and reports high
  salience capture plus state-observability scores.
- Audio-profile regressions prove no-audio contracts, synthetic silence, one
  transient, and audio-peak selector retention under budget pressure.
- Auto-reframe regressions prove the renderer dry-run filter uses bounded crop
  expressions.
- ONNX regressions prove missing/disabled probes preserve deterministic detail
  atoms.
- Full synthetic scene/cadence coverage scores 100.
- EDL timecode parsing and model-context keyframe citations are stable.
- Answerability color-role classification, contact-sheet cell decoding, and
  answerability-per-token scoring remain stable.
- Detail-dossier text-region detection, recurring motif clustering, transition
  scoring, and evidence atom counts remain nontrivial on synthetic title-card
  frames.
- Agent-memory coordinate contracts preserve stable handles, source region
  boxes, contact-sheet visible frame boxes, edit anchors, and rehydration prompt
  text.

`benchmark_selectors.py` adds empirical gates:

- event recall >= 0.85 on the synthetic needle-event case
- utility-per-token lift vs raw 1fps >= 5x
- utility-per-token lift vs same-budget uniform raw >= 10x
- utility-per-token lift vs global top-change raw >= 10x
- utility-per-token lift vs scene+change hybrid raw >= 10x
- token lift vs raw every-frame >= 10x

The current event run (`frame-forge-runs/benchmark-v16`) uses a 90s 1080p clip with
12 sub-second events. Final measured gates:

- event recall = 1.0
- lift vs raw 1fps = 279.87x
- lift vs same-budget uniform raw = 47.65x
- lift vs global top-change raw = 15.83x
- lift vs scene+change hybrid raw = 15.83x
- token lift vs every-frame raw = 592.91x

`benchmark_task_suite.py` adds task-aware gates:

- required state recall >= 0.85
- lift vs best raw existing baseline >= 50x
- lift vs best frame-count-controlled packaged existing baseline >= 50x
- lift vs best dense packaged stress baseline >= 10x

The current short task-aware run (`frame-forge-runs/task-suite-v12`) measured:

- required state recall = 1.0
- package tokens = 164
- token reduction vs every-frame raw = 8370.7x
- lift vs best raw existing baseline = 2183.94x
- lift vs best frame-count-controlled packaged existing baseline = 50.21x
- lift vs best dense packaged stress baseline = 30.48x

The current long-sparse task-aware run
(`frame-forge-runs/task-suite-v13-long`) measured:

- required state recall = 1.0
- package tokens = 164
- token reduction vs every-frame raw = 15752.2x
- lift vs best raw existing baseline = 8198.74x
- lift vs best frame-count-controlled packaged existing baseline = 680.16x
- lift vs best dense packaged stress baseline = 69.40x

---

### Symbols
D duration (s), f fps, (w,h) frame px, N_all all frames, B keyframe budget,
s_t change score, θ per-scene threshold, g_min min-gap frames, τ dedup
similarity threshold, ρ flow downscale, T_* token costs, R_* reduction ratios,
rms_c audio chunk energy, cx/cy normalized crop center.
