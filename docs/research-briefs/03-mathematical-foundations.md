# Morphena Brief 3: Mathematical Foundations

Version: 2026-07-22

Audience: a research teammate who wants the mathematical basis for a theoretical paper.

## 1. Core formulation

Let a video be a sequence of frames:

```text
V = (f_0, f_1, ..., f_{T-1})
```

The goal is to choose a small selected set:

```text
S subset {0, 1, ..., T-1}
```

subject to a budget:

```text
|S| <= B
```

The selected set should maximize useful evidence for an LLM:

- high visual salience,
- coverage across time,
- coverage across scenes,
- audio-event capture,
- low redundancy,
- high observability of unselected states,
- low visual-token cost.

This is a constrained evidence selection problem.

## 2. Per-frame visual change

Each frame is downscaled for cheap processing. Morphena computes several bounded signals between frame `t` and frame `t-1`.

Pixel difference:

```text
pixel_t = mean(abs(gray_t - gray_{t-1})) / 255
```

Edge difference:

```text
edge_t = mean(abs(Laplacian(gray_t) - Laplacian(gray_{t-1}))) / 255
```

HSV histogram difference:

```text
hist_t = clamp(1 - corr(hist_t, hist_{t-1}), 0, 1)
```

Entropy difference:

```text
entropy_t = abs(H(gray_t) - H(gray_{t-1}))
```

Composite change score:

```text
c_t =
  0.55 * pixel_t
+ 0.25 * edge_t
+ 0.15 * hist_t
+ 0.05 * entropy_t
```

This score is not meant to be a full semantic description. It is a cheap proxy for state change.

## 3. Frame statefulness

Some frames matter even when they do not change much. A static title card, UI screen, face, or object display can be important.

Morphena computes center information:

```text
center_info_t =
  0.38 * center_edge_t
+ 0.30 * center_contrast_t
+ 0.20 * center_entropy_t
+ 0.12 * center_color_t
```

Then it computes frame information:

```text
info_t =
  0.58 * center_info_t
+ 0.18 * edge_density_t
+ 0.12 * contrast_t
+ 0.07 * entropy_t
+ 0.05 * color_presence_t
```

This is normalized between the median and 99th percentile:

```text
statefulness_t = clamp((info_t - p50(info)) / (p99(info) - p50(info)), 0, 1)
```

This adds a second route into the candidate set: visually informative states, not only transitions.

## 4. Audio event math

Audio is streamed through ffmpeg as 8 kHz mono PCM. It is not loaded as a full audio buffer.

For each video-frame-sized audio chunk:

```text
rms_t = sqrt(mean(samples_t^2))
```

Morphena uses median absolute deviation for robust outlier scoring:

```text
robust_scale = 1.4826 * MAD(rms)
z_t = (rms_t - median(rms)) / robust_scale
```

Peak threshold:

```text
peak_threshold = max(p95(rms), median + 2.5 * robust_scale, mean + std)
```

Transient score:

```text
delta_t = max(0, log(1 + rms_t) - log(1 + rms_{t-1}))
```

Transient threshold:

```text
transient_threshold = max(0.08, median(delta) + 2.0 * 1.4826 * MAD(delta))
```

Audio events become selection candidates. Their visual score is boosted by robust z-score and normalized energy:

```text
audio_score =
  salience_ref * (1 + 0.35 * min(4, z_t) + 0.65 * min(1, energy_norm_t))
```

This helps catch offscreen events and rhythm changes.

## 5. Candidate frontier

Morphena does not run the expensive selection objective over every frame by default.

It first builds a frontier of candidate frames:

```text
C = scene_starts
  union scene_ends
  union visual_peaks
  union rare_local_peaks
  union coverage_anchors
  union state_probes
  union audio_peaks
  union refinement_hints
```

For forensic mode:

```text
C = all frames
```

The frontier is a practical approximation: keep likely useful choices, then optimize inside that smaller set.

## 6. Candidate utility

For candidate `i`, given already selected frames `S`, utility is:

```text
U(i | S) =
  w_salience * salience_i
+ reason_bonus_i
+ w_temporal * temporal_gain(i | S)
+ w_observability * observability_gain(i | S)
```

Normalized salience:

```text
salience_i = min(4, c_i / salience_scale)
```

Temporal gain:

```text
temporal_gain(i | S) =
  1, if S is empty
  min(1, nearest_distance_in_frames(i, S) / (2 * fps)), otherwise
```

This rewards frames that are far enough away from already selected frames.

## 7. Observability gain

The key idea is that selected frames act like sensors over the video timeline.

A selected frame explains nearby frames strongly and far frames weakly:

```text
K(d) = exp(-d / tau)
```

where `d` is distance to the nearest selected frame.

For candidate `i`, Morphena estimates how much additional visual-change mass it would explain:

```text
gain(i | S) =
  sum_t c_t * max(K(distance(t, i)) - current_coverage(t, S), 0)
  / sum_t c_t
```

This is a diminishing-returns term. If another selected frame already explains the neighborhood, the new candidate gets less credit.

That makes the selector behave like a submodular coverage optimizer.

## 8. Greedy optimization

The system repeatedly chooses the candidate with highest marginal utility until the budget is filled:

```text
S_0 = empty
S_{k+1} = S_k union argmax_i U(i | S_k)
```

It uses lazy greedy acceleration, also known as CELF or Minoux-style lazy evaluation.

The reason this works efficiently is that the expensive terms only decrease as `S` grows. If a candidate's old utility is still high enough after refresh, it is the true best candidate without rescoring everything.

This gives the same selection as full greedy in this implementation, but with fewer utility evaluations.

## 9. Embedding deduplication

When optional embeddings are available, selected frames can be deduplicated by cosine similarity.

For a new candidate embedding `e_i`, compare it to all kept embeddings:

```text
max_sim_i = max_j cosine(e_i, e_j)
```

Keep it only if:

```text
max_sim_i < threshold
```

This is better than comparing only to the previous kept frame because repeated A-B-A patterns can otherwise sneak through.

Embeddings are not sent to the LLM as evidence. They are only used for selection, deduplication, and optional retrieval.

## 10. Observability audit

After selection, Morphena audits how well the selected frames explain the video's visual-change signal.

For every frame `t`, compute distance to the nearest selected frame:

```text
d_t = min_{s in S} abs(t - s) / fps
```

Signal kernel:

```text
k_t = exp(-d_t / tau_signal)
```

Signal capture:

```text
signal_capture =
  sum_t c_t * k_t / sum_t c_t
```

Temporal state coverage:

```text
temporal_state_coverage =
  mean_t exp(-d_t / tau_temporal)
```

Final observability score:

```text
observability =
  100 * (0.80 * signal_capture + 0.20 * temporal_state_coverage)
```

Unobserved signal mass:

```text
unobserved_signal_mass = 1 - signal_capture
```

Blindspot risk:

```text
risk_t = c_t * (1 - k_t)
```

High-risk windows are contiguous spans where `risk_t` exceeds a robust floor. These are moments where the package may need more evidence.

## 11. Coverage audit

Coverage is different from observability.

Coverage asks whether the selected frames cover the structure of the video.

Scene count coverage:

```text
scene_count_score = 100 * covered_scene_count / total_scene_count
```

Scene duration coverage:

```text
scene_duration_score = 100 * covered_scene_duration / total_scene_duration
```

Scene score:

```text
scene_score = 0.60 * scene_count_score + 0.40 * scene_duration_score
```

Cadence score punishes large gaps:

```text
cadence_score = 100 * exp(-max(0, max_gap - target_gap) / target_gap)
```

Motion risk:

```text
risk_gap = motion_weight * max(0, gap_duration / target_gap - 1)
```

Motion score:

```text
motion_score = max(0, 100 - min(35, 10 * sum(risk_gap)))
```

Coverage score:

```text
coverage =
  0.45 * scene_score
+ 0.35 * cadence_score
+ 0.20 * motion_score
```

Evidence readiness can additionally include salience capture and observability:

```text
readiness =
  0.30 * scene_score
+ 0.15 * cadence_score
+ 0.15 * motion_score
+ 0.25 * salience_capture
+ 0.15 * observability
```

This separates structural coverage from signal observability.

## 12. Token economics

Claude visual tokens are modeled as 28 by 28 image patches.

For an image:

```text
image_tokens = ceil(width / 28) * ceil(height / 28)
```

For a contact sheet:

```text
grid_tokens = image_tokens(cols * cell_width, rows * cell_height)
```

The whole point is:

```text
cost(contact sheet with N frames) ~= cost(one image)
```

up to resolution limits.

The planner chooses a keyframe budget using:

- video duration,
- fps,
- scene count,
- contact-sheet capacity,
- detail-frame reserve,
- target token budget,
- vision tier.

A simplified budget prior is:

```text
raw_budget =
  min(profile_cap, max(duration_floor, 2 * scene_count, 3 * sqrt(duration * fps)))
```

Then token budget constraints reduce the final number of frames if needed.

## 13. Semantic retrieval math

Optional semantic search uses embeddings.

The query becomes a vector:

```text
q = embed_text(query)
```

Each indexed frame or transcript segment has vector `v_i`.

Similarity:

```text
sim_i = q dot v_i
```

Because text-text similarities and text-image similarities can have different scales, Morphena z-normalizes by evidence kind:

```text
z_i = (sim_i - mean_kind) / std_kind
```

This prevents transcript hits from burying visual-frame hits merely because their raw cosine range is larger.

## 14. Why this can become a paper

The theoretical contribution is not one isolated formula.

The contribution is a representation strategy:

```text
video -> audited evidence package -> LLM reasoning and editing
```

The paper can argue that LLM video understanding should be treated as constrained evidence compilation.

Morphena provides:

- signal-driven candidate generation,
- budgeted selection,
- token-aware visual packaging,
- observability auditing,
- persistent coordinate memory,
- edit validation and execution.

## 15. Honest limitations

The math is approximate. It does not prove semantic understanding.

Known limitations:

- pixel and edge changes are proxies, not meaning,
- contact sheets can hide tiny details,
- scene detection can fragment or miss boundaries,
- audio peaks do not always imply visual importance,
- embeddings can be biased or unavailable,
- the LLM can still hallucinate if it ignores the grounding contract,
- edit-schema semantics need to remain stable for editor integrations.

The system is strongest when it admits these limits and exposes coverage/observability rather than pretending to watch perfectly.

## 16. Short theoretical claim

Morphena treats video understanding for LLM agents as a budgeted observability problem.

It selects and packages evidence so that the agent receives a compact, cited, and coordinate-preserving approximation of the video state trajectory.

