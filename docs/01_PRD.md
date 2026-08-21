# Morphena — Product Requirements Document

**Version:** 1.9.1
**Owner:** Elite Heights
**Status:** Build-ready
**Target runtime:** Claude Code with Claude Opus 4.8 as the reasoning model

---

## 1. Problem statement

Feeding raw video to a multimodal LLM is prohibitively token-expensive. Claude
counts image input in 28x28 visual-token patches; even after standard-tier image
resizing, a 3-minute 1080p/30fps clip is millions of tokens if every frame is
sent. Uniform low-rate sampling (e.g. 1fps) cuts cost but is blind: it
oversamples static footage and misses fast action and fine detail. Builders who
want Claude to *understand and creatively edit* video need a way to give the
model effectively complete perceptual coverage at a tractable token cost.

## 2. Goal

Ship a Claude Code plugin that ingests a video and produces a compact,
token-budgeted package which lets Claude Opus perceive every meaningful detail of
the footage and make creative editing and VFX decisions, at a fraction (target:
>50x, typically ~100–200x) of the naive every-frame token cost.

## 3. Non-goals

- Not a frame-accurate finishing editor or a compositing/VFX engine. Morphena
  identifies *where* and *what* precisely; heavy VFX is handed off.
- Not a hosted service. It runs locally alongside Claude Code.
- Not a re-implementation of Whisper, ffmpeg, or PySceneDetect; it orchestrates
  them.
- Does not attempt to feed embeddings directly to the model (not possible; see
  the key constraint).

## 4. Key constraint (drives the whole design)

Claude Opus accepts **images and text only**, not embedding vectors. Therefore:
- Embeddings are used solely to select/dedupe frames and to build a retrieval
  index — never as model input.
- The model's perception comes from a curated set of actual image frames (tiled
  into contact sheets) plus structured text (timeline, motion summaries,
  transcript).

This is the explicit correction to the common "just send embeddings to save
tokens" intuition. The design delivers that intuition's *goal* (token reduction +
full coverage) through means the model can actually consume.

## 5. Users and use cases

- **Primary:** a builder/editor using Claude Code who wants Claude to understand a
  clip and propose/produce an edit.
- **Use cases:**
  - "Understand this 2-minute clip and tell me the three strongest moments."
  - "Cut this 3-minute talking-head down to 90 seconds, drop dead air."
  - "Find every shot with on-screen text and list timecodes."
  - "This is a 12-minute interview — break it into sections and edit section 3."
  - "Suggest tasteful effects and overlays and render an assemble cut."

## 6. Functional requirements

| ID | Requirement |
|----|-------------|
| FR1 | Probe any common video (via ffprobe) for duration, fps, resolution, audio. |
| FR2 | Detect scene/shot boundaries (PySceneDetect; histogram fallback). |
| FR3 | Select keyframes adaptively from a per-frame change signal, dense through motion and sparse through stillness, bounded by a global budget. |
| FR4 | Optionally dedupe selected frames in embedding space (CLIP/SigLIP/DINOv2), with a perceptual-hash fallback. |
| FR5 | Summarise motion between consecutive keyframes as compact text (optical flow). |
| FR6 | Transcribe speech (Whisper: cpp/openai/faster) and align segments to scenes and keyframes. |
| FR7 | For videos > 5 min, propose editable sections grouped on scene boundaries. |
| FR8 | Build a local detail dossier with evidence atoms for text-region geometry, shot class, palette/exposure/texture, motifs, transitions, scene summaries, and optional OCR. |
| FR9 | Build persistent agent memory with source coordinates, contact-sheet coordinates, stable handles, edit anchors, and a rehydration prompt. |
| FR10 | Provide a forensic preset that can select every source frame, require coverage/readiness/observability targets of 100, and fail QA if those targets are not met. |
| FR11 | Profile audio by streaming low-rate mono PCM from ffmpeg, emitting peaks, transients, silence ranges, RMS stats, frame indices, and timestamps without loading full audio into memory. |
| FR12 | Feed audio peaks/transients into keyframe selection as robust z-score candidates while preserving no-audio/silent-video no-op behavior. |
| FR13 | Assemble contact sheets (labelled grids), a reserve of full-res detail frames, a structured markdown brief, and an auditable token report. |
| FR14 | Provide on-demand extraction of any single frame full-resolution by keyframe id, timecode, or frame number. |
| FR15 | Provide a reasoning skill that emits a timecode-accurate edit decision list (EDL). |
| FR16 | Render the EDL to a finished video via ffmpeg (assemble cuts, speed, text overlays, basic effects, and validated auto-reframe crop windows). |
| FR17 | Optionally emit 9:16 spatial reframe windows from optical-flow center-of-mass and lightweight face anchors. |
| FR18 | Optionally enrich top evidence frames with OpenCV-DNN ONNX object tags only when a local model/classes path is supplied. |
| FR19 | Auto-install as a Claude Code plugin and set up dependencies; degrade gracefully when optional deps are absent. |

## 7. Non-functional requirements

- **Graceful degradation:** missing embedding stack -> perceptual-hash dedup;
  missing Whisper -> visual-only; missing PySceneDetect -> histogram detector;
  missing Tesseract -> text geometry without decoded OCR; missing/invalid ONNX
  model -> deterministic detail atoms without object tags. Only ffmpeg + numpy +
  opencv + pillow are hard requirements.
- **Auditability:** every run emits a token report comparing package cost to
  every-frame and 1fps baselines.
- **Reproducibility:** deterministic given the same inputs and flags.
- **Local-first / private:** no footage leaves the machine except the final
  curated package the user chooses to send to the model.
- **Speed:** cheap per-frame signal on all frames; expensive signals (flow,
  embeddings, Whisper) only on small selected sets or bounded gaps.

## 8. Success metrics

- **Token reduction:** >= 50x vs every-frame on a 3-minute 720p clip (target
  ~100–200x). Reported per run.
- **Coverage:** on a labelled test clip, every distinct shot and every
  significant action is represented by >= 1 keyframe.
- **Detail density:** default runs emit nonzero local evidence atoms and expose
  atoms per keyframe / per ranked moment in `detail_dossier.json`.
- **Context survival:** default runs emit `package/agent_memory.md/json` so a new
  editing agent can reload ids, coordinates, motifs, transitions, and anchors
  after the chat context is gone.
- **Forensic completeness:** `--preset forensic` emits every source frame when
  auto-budget can read frame count, and must reach coverage, readiness, and
  state observability `100.0/100` with unobserved signal mass `0.0`.
- **Edit usefulness:** EDLs reference only real timecodes; rendered assemble cut
  plays without gaps (b-roll gaps explicitly flagged).
- **Low-RAM operation:** audio profiling streams chunks, object probing is top-N
  and optional, and no PyTorch/DNN runtime is required by default.
- **Setup:** one command (`install.sh`) leaves a working short-profile pipeline
  even with no GPU and no Whisper.

## 9. Deliverables

- Claude Code plugin `frame-forge/` with manifest, skills, commands, pipeline
  scripts, benchmarks, references, and an auto-installer.
- Build docs: this PRD, technical spec, logic flow, mathematical flow.

## 10. Risks

| Risk | Mitigation |
|------|------------|
| Single-frame events missed between samples | Budget/min-gap/threshold tuning; transcript-driven get_frame |
| Contact sheets too dense to read detail | Detail frames + on-demand get_frame; tunable density |
| Model hallucinates beyond coverage | Brief instructs frame requests; edits must cite real ids |
| Heavy deps fail to install | Optional, non-fatal; documented fallbacks |
| Render overwrites a file | Confirm output path before rendering |
