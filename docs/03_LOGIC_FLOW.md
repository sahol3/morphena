# Morphena — Logic Flow

**Version:** 1.9.1
Step-by-step control flow of the pipeline and the editing loop.

---

## 0. Entry

Triggered by `/morphena:analyze <video>` or by the `video-ingest-plan` skill
firing on any "work from this video" request.

```
analyze(video, run_dir?)
  run_dir = run_dir or ./frame-forge-runs/<basename(video)>
  optional control = /morphena:configure output or --control
  check_env()                       # capability table
  if core_missing: stop -> tell user to run install.sh
  embed = "siglip" if clip/siglip else "dino" if timm else "none"
  run_pipeline(video, run_dir, embed)
  report token_report.json
  offer: understanding | creative-edit
```

## 1. run_pipeline control flow

```
meta = probe_video(video)                       # ffprobe
profile = "long" if meta.duration_s > 300 else "short"   (unless overridden)
budget  = auto(profile, meta.duration_s)        (unless overridden)
want_transcript = (not no_transcript) and meta.has_audio
control = load_control(--control?, --preset?, --expected-result?)
if no explicit preset/control:
    route expected_result text by weighted task keywords
apply control sampling unless CLI explicitly set same option
write control.json

detect_scenes(video, detector, threshold, min_scene_len) -> scenes.json
audio_profile(video) -> audio.json when source audio exists and --audio-profile auto
extract_keyframes(video, scenes.json, audio.json?, budget, embed, selection_profile) -> keyframes.json (+embeddings)
motion_summary(video, keyframes.json) -> motion.json
coverage_audit(video, scenes, keyframes, motion) -> coverage.json
if coverage weak and refine passes remain:
    increase budget, lower min_gap, rerun keyframes/motion/coverage
suggest_highlights(keyframes, motion, coverage) -> highlights.json
detail_dossier(keyframes, motion, coverage, highlights, onnx?) -> detail_dossier.json/md
if --spatial-reframe != off:
    spatial_reframe(video, motion) -> reframe.json
if want_transcript:
    try transcribe_align(video, scenes, keyframes) -> transcript.json
    except: transcript = none ; continue
build_package(keyframes, motion, transcript?, coverage, highlights, detail_dossier) -> package/
build_model_context(scenes, keyframes, motion, coverage, highlights, tokens, detail_dossier) -> package/model_context.*
build_agent_memory(scenes, keyframes, package, detail_dossier, highlights, motion) -> package/agent_memory.*
build_timeline(package, coverage, highlights) -> package/timeline.svg
build_report(package, coverage, highlights, detail_dossier, agent_memory) -> package/report.html
qa_gate(run_dir) -> qa_report.json
write run.json
```

## 2. Scene detection logic

```
if detector == histogram or PySceneDetect unavailable:
    for each frame:
        h = hsv_hist(frame); normalize
        if prev and corr(prev,h) < (1 - threshold/100) and gap>=min_gap:
            mark cut
    scenes = spans between cuts
else:
    chosen = adaptive if (auto and duration>60) else content
    scenes = PySceneDetect(chosen, threshold, min_scene_len)
if no scenes: scenes = [whole clip]
```

## 2a. Audio profile logic

```
if --audio-profile off or not meta.has_audio:
    write empty audio.json
else:
    ffmpeg -f s16le -ac 1 -ar 8000 pipe:1
    for each bounded PCM chunk:
        rms = sqrt(mean(samples^2))
        timestamp_s = chunk_midpoint
        frame_index = round(timestamp_s * fps)
    robust baseline = median/MAD over RMS chunks
    peaks = local high RMS chunks above robust z gate
    transients = local positive RMS deltas above robust z gate
    silence_ranges = consecutive low-RMS spans longer than min_silence
```

This stage is independent of transcript. It catches off-screen hits and beats
without forcing Whisper or loading decoded audio into memory.

## 3. Adaptive keyframe selection logic (core)

```
# 3a. cheap per-frame signal (ALL frames)
for each frame t:
    g = gray(downscale(frame, 64x36))
    lap = laplacian(g)
    hist = hsv_hist(frame)
    ent = gray_entropy(frame)
    score[t] = 0.55*pixel_delta + 0.25*laplacian_delta
             + 0.15*hsv_hist_delta + 0.05*entropy_delta   (0 for t=0)
    if storyboard:
        statefulness[t] = normalized center-weighted frame information

# 3b. per-scene policy frontier
candidates = {}
if selection_profile == forensic:
    if budget == 0: budget = n_frames
    if min_gap not explicit: min_gap = 0
    emit frame-stream candidates every max(1, min_gap_frames)
    require coverage/readiness/observability targets of 100
else:
    for scene in scenes:
        seg = score[scene.start : scene.end]
        thr = max(mean(seg) + 0.5*std(seg), eps)
        emit_candidate(scene.start, reason=scene_start)
        accum = 0 ; last = scene.start
        for i in 1..len(seg):
            accum += seg[i]
            if accum >= thr and (frame_i - last) >= min_gap_frames:
                emit_candidate(frame_i, reason=change_peak); last = frame_i; accum = 0
                if scene_emits >= max_per_scene: break
        emit local maxima above max(mean+0.75*std, p85), reason=local_peak
        emit low-priority long-scene anchors, reason=coverage_anchor
        emit scene end when it adds state, reason=scene_end
    for audio event in audio.peaks + audio.transients:
        map timestamp/frame_index to nearest source frame
        boost by robust z-score and emit reason=audio_peak
    if selection_profile == storyboard:
        find paired modest local peaks with low valley between them
        emit midpoint, reason=state_probe
        find high-statefulness quiet runs, reject low-chroma flash interiors
        emit strongest quiet frame, reason=state_probe
        probe quiet frames around full-frame flashes, reason=context_probe

# 3c. scene cap allocation
scene_weight = sqrt(scene_energy + duration_prior)
scene_cap = 1 + round(extra_budget * scene_weight / sum(scene_weight))

# 3d. global budget
selected = candidates
if len(selected) > budget:
    if storyboard:
        keep first start
        give state_probe candidates first claim on the budget
        fill leftovers by greedy salience + temporal + observability utility
    elif forensic:
        keep scene starts
        fill leftovers by greedy salience + temporal + observability utility
    else:
        cluster nearby scene_start candidates
        keep starts by structural quota
        fill remaining budget by greedy salience + temporal + observability utility
    re-sort by frame index

# 3e. pull actual frames for selected indices

# 3f. embedding dedup (selected set only)
embs = embed(frames)                 # clip/siglip/dino, or phash fallback
kept = [0]; last = embs[0]
for i in 1..n:
    if cos(last, embs[i]) < dedup_threshold:
        kept.append(i); last = embs[i]

# 3g. selection audit
top_salience = global_top_change_candidates ∪ local_peak_candidates
salience_floor = max(p95(score), mean(score)+std(score), 0.03*max(score))
salience_recall = captured(top_salience within radius) / len(top_salience)
salience_mass_capture = captured_salience_mass / total_salience_mass
signal_capture = Σ score[t]*exp(-nearest_selected_distance[t]/tau) / Σ score[t]
state_observability = 100*(0.80*signal_capture + 0.20*temporal_state_coverage)

# 3h. write kept frames + keyframes.json (+ selection_audit, embeddings.npy)
```

Staging principle: cheap signal on **all** frames decides density; expensive
embedding on the **small selected set** decides redundancy.

## 4. Motion summary logic

```
for i in 0..len(keyframes)-2:
    a, b = keyframes[i], keyframes[i+1]
    accumulate over frames in [a.frame, b.frame] step stride:
        flow = farneback(downscale(prev,0.25), downscale(cur,0.25))
        for each of 3x3 regions: accumulate mean(fx),mean(fy),mean(mag)
    per region with mag>=0.5: direction_label + magnitude_bucket
    summary = top-3 regions joined; or "static"
    write gap record
```

## 4a. Spatial reframe logic

```
if --spatial-reframe 9:16:
    for each motion gap:
        center = motion center_of_mass if available else frame center
        face anchor from Haar cascade can override when confident
        smooth center with exponential smoothing
        crop_w/crop_h = largest source crop matching 9:16
        clamp x/y so crop stays inside source dimensions
    write reframe.json
```

The renderer repeats the bounds check with ffmpeg crop expressions, so the JSON
is guidance, not an unsafe crop command.

## 5. Transcript + sectioning logic

```
if no audio: write empty transcript + sections-from-scenes ; return
segments = whisper_cpp(...) or faster_whisper(...) or openai_whisper(...)
for seg in segments:
    seg.scene_index = scene_containing(seg.start)
    seg.keyframe_ids = keyframes within [seg.start, seg.end]
sections = group contiguous scenes until cumulative >= section_target
           (break on scene boundary); attach transcript slice per section
```

## 6. Package build logic

```
sheets = []
for batch of (cols*rows) keyframes:
    compose grid; caption each cell "#id timecode"; save sheet
    record est_tokens = grid_tokens(...)
details = top_k keyframes by change_score, copied full-res
package.md = full(how_to_read + timeline + motion_sentences + transcript_sections)
          or compact(visual_contract + sheet_index)
             + sheet_index + detail_index
token_report = {package: sheets+details+text}, {baselines: every_frame, one_fps},
               reduction ratios
```

## 6a. Model-context logic

```
for scene in scenes:
    collect keyframes in scene
    attach citations: #id@timecode
    attach motion gaps beginning in scene
    attach top highlights and transcript snippets
    confidence = high/medium/low from coverage score + uncovered-scene flags

model_context.md = expected result + reasoning contract + coverage risk + scene evidence packets
model_context.json = same structure for tools/agents
```

## 6b. Coverage audit logic

```

## 6c. Highlight scoring logic

```
salience = 0.42*normalized_change
         + 0.24*adjacent_motion
         + 0.22*signal_peak
         + 0.12*boundary_bonus

pick top moments with a minimum time gap so the list is useful, not clustered
```

## 6d. Refinement and QA logic

```
for pass in 1..max_refine_passes+1:
    extract_keyframes(budget, min_gap)
    motion_summary()
    coverage_audit()
    if coverage_score >= target and no structural flags:
        stop
    budget  = min(cap, ceil(budget * refine_multiplier))
    min_gap = max(0.08, min_gap * 0.72)

qa_gate checks required artifacts, coverage floor, token reduction, highlights,
keyframes, contact sheets, and model-context contract before the run is
considered complete.
```
scene_count_score    = covered_scenes / scene_count
scene_duration_score = covered_scene_duration / total_scene_duration
scene_score          = 0.60*scene_count_score + 0.40*scene_duration_score
cadence_score = exp(-max(0, max_gap - target_gap) / target_gap)
motion_score  = 1 - capped_penalty(high_motion_gap_duration)
coverage      = 0.45*scene_score + 0.35*cadence_score + 0.20*motion_score
readiness     = 0.30*scene_score + 0.15*cadence_score
              + 0.15*motion_score + 0.25*salience_capture_score
              + 0.15*state_observability_score

flags:
  uncovered scenes
  max temporal gaps above target
  high-motion gaps where frame-critical edits need review
```

## 6d. Detail dossier logic

```
for each selected keyframe:
    measure luma/saturation/value, entropy, edge density
    detect text-like regions by gradient morphology + contrast masks
    group text boxes into bands and zones
    classify shot: dark text card, light text card, screen/overlay,
                   human/skin closeup, texture, dark hold, mixed
    extract coarse palette and color-temperature ratio
    emit evidence atoms for shot, text geometry, exposure, texture,
         palette, selector reason, and optional OCR text
    if frame is in top-N object-probe set and ONNX model/classes are supplied:
         run OpenCV DNN object probe
         emit object tags or explicit unsupported_output_shape/no_detections status

cluster frames by cosine similarity of compact visual signatures
build transitions between consecutive keyframes:
    shot change + motif change + text delta + luminance/texture/saturation jumps

evidence_atoms = frame_atoms + transition_atoms + recurring_motifs
```

OCR is a local optional lane. If `tesseract` is missing, Morphena still reports
text-region geometry so Claude can reason about typography/layout and request a
full-resolution frame when decoded words matter.

## 7. Understanding / editing loop (model side)

```
if resuming or delegating:
    load package/agent_memory.md first
    keep package/agent_memory.json available as the coordinate ledger
    package/package.json also exposes agent_memory.load_first and counts
inject package.md + model_context.md + detail_dossier.md + control.json (text) + contact_sheets/*.jpg (images)
[+ detail_frames]
model reasons over shown + said, citing keyframe ids and timecodes
if model needs a clearer frame:
    get_frame(video, --id N) -> full-res frame ; view ; continue
for editing:
    creative-edit-reason -> edl.json   (timecode-accurate, cites keyframe ids)
    validate_edl(edl.json)
    confirm output path
    render_edl(edl.json) -> edit_output.mp4
    report b-roll gaps to fill
```

## 8. Long-form variation (> 5 min)

```
profile=long: bigger budget, transcript ON, sections proposed
edit per section:
    pick section S (timecode range + scenes + transcript)
    optionally re-run extract_keyframes scoped to S.scene_range for denser sub-package
    creative-edit-reason on S -> partial EDL
    render or stitch partial EDLs
```

## 9. Failure handling (everywhere)

```
PySceneDetect missing -> histogram detector
torch/open_clip/timm missing -> perceptual-hash dedup (warn)
whisper missing -> empty transcript, visual-only (warn)
ONNX model/classes missing -> object_probe disabled or model_missing (warn)
unknown ONNX output shape -> object_probe.status unsupported_output_shape
ffmpeg missing -> hard stop with install guidance
transcription error mid-run -> continue without transcript
unreadable frame -> skip; unreadable video -> clear error + exit
```

## 10. Benchmark validation loop

```
benchmark_answerability.py
    make synthetic referred-state video
    run_pipeline(... storyboard + compact contact sheet ...)
    decode package/contact_sheets/*.jpg cell pixels
    match decoded roles to required visual questions
    require matching #id@timecode citations in package/model_context.json
    require package index ids == keyframes.json ids exactly once
    score raw, packaged, phase-swept, and dense-packaged baselines
    fail unless answerability and lift gates pass
```

This loop is intentionally outside normal analysis. It proves that the package
Claude receives can answer grounded visual questions, not only that selected
timestamps overlap synthetic windows.
