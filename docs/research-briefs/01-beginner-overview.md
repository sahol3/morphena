# Morphena Brief 1: Beginner Overview

Version: 2026-07-22

Audience: a beginner research teammate who needs to understand what the project is before reading the math.

## 1. One-sentence summary

Morphena is a system that converts a video into a compact, structured evidence package that an LLM agent can read, remember, search, reason over, and use to make editing decisions.

It is best understood as a video-to-agent-context compiler.

## 2. The problem

Modern LLMs are strong at reasoning over text and images, but video is difficult for them because video is huge.

A video is not one image. A 10 minute video at 30 fps contains:

```text
10 minutes * 60 seconds * 30 frames per second = 18,000 frames
```

If each frame were sent as a normal image, the visual token cost would become enormous. It would also overwhelm the model with repeated frames that do not add new information.

The naive options are bad:

1. Send every frame.
   This is too expensive and too large for context.

2. Sample every N seconds.
   This misses fast events and wastes frames during still scenes.

3. Ask a local captioning model to describe the video.
   This can be slow, memory-heavy, and often less reliable than preserving real visual evidence.

Morphena tries a different route: keep the evidence that matters, prove how much was covered, and give the LLM a compact map of the video.

## 3. The main idea

Morphena treats a video as a sequence of measurable states.

It asks:

- Where does the image change?
- Where do scenes begin and end?
- Where does audio spike or become silent?
- Where is there important motion?
- Which frames are visually informative?
- Which frames are redundant?
- Which moments are still not covered well?

Then it selects a small set of frames and builds artifacts around them:

- contact sheets,
- full-resolution detail frames,
- timestamps,
- scene summaries,
- motion summaries,
- transcript alignment,
- audio event summaries,
- local visual detail atoms,
- coverage and observability scores,
- persistent agent memory,
- edit-ready handles and coordinates.

The LLM does not receive raw video. It receives a curated evidence package.

## 4. What the LLM actually sees

The model receives two kinds of input:

1. Images:
   Contact sheets and detail frames.

2. Text:
   Scene lists, timestamps, motion summaries, transcript excerpts, evidence packets, coverage notes, and reasoning instructions.

This matters because the model can consume images and text. It does not directly consume video streams or embedding vectors.

Embeddings may be used inside Morphena to select or search frames, but the final reasoning still happens over real images and written evidence.

## 5. What happens during a run

A normal Morphena run is roughly:

```text
input video
  -> probe metadata
  -> detect scenes
  -> profile audio
  -> select keyframes
  -> summarize motion
  -> audit coverage
  -> refine if weak
  -> build highlights
  -> build detail dossier
  -> align transcript if available
  -> build package
  -> build model context
  -> build agent memory
  -> build report and timeline
  -> let Claude reason over the package
  -> validate an edit plan
  -> render with ffmpeg
```

The important point is that Morphena is not only extracting frames. It is preparing the video for an agent that must reason, remember, and act.

## 6. Why contact sheets matter

If 40 frames are sent as 40 separate images, the token cost is high.

If those same 40 frames are tiled into one labelled contact sheet, the model sees many frames at roughly the cost of one image.

That is the central compression trick:

```text
many frames -> one visual input
```

The downside is that each cell is smaller, so Morphena also keeps a few high-detail frames separately.

Contact sheets give breadth. Detail frames give depth.

## 7. Why persistent memory matters

LLM context can be lost or compressed during long work. Morphena therefore writes memory files that preserve:

- source video path,
- frame ids,
- timestamps,
- contact-sheet row and column,
- pixel coordinates,
- region references,
- motif references,
- edit anchors,
- a rehydration prompt.

This lets a future editing agent reload the run and understand the same evidence again.

In simple terms: the agent does not need to remember everything in chat. Morphena gives it durable external memory.

## 8. What is new or unusual

The individual ingredients are not all new. Scene detection, optical flow, audio RMS, OCR, contact sheets, and embeddings already exist.

The unusual part is the combination:

- It is designed around what LLMs can actually perceive.
- It converts video into an evidence package instead of a plain summary.
- It scores coverage and observability numerically.
- It gives the agent coordinates, not just captions.
- It supports editing decisions that can be rendered locally.
- It treats token budget as a first-class constraint.
- It is built for a code-agent workflow, not only for a human video editor.

The project claim should not be "we invented keyframes." A better claim is:

Morphena proposes an evidence-compiled video representation for LLM agents, combining adaptive frame selection, audited observability, token-aware packaging, and persistent coordinate memory.

## 9. How to explain it out loud

Use this version:

"Morphena is a system that helps an LLM understand and edit video without sending the whole video into context. It measures visual change, audio events, motion, scene structure, and information density, then selects the most useful frames. It packs those frames into contact sheets, adds timestamps and summaries, scores what was covered or missed, and writes memory files so an agent can return to exact frame coordinates later. The result is a compact evidence package that Claude can reason over and use to produce real edit decisions."

## 10. Glossary

Keyframe:
A selected frame that represents an important state or event in the video.

Contact sheet:
A grid image containing many labelled frames.

Detail frame:
A full-resolution frame preserved for close inspection.

Scene:
A detected shot or segment of continuous visual context.

Motion summary:
Text generated from optical-flow measurements between selected frames.

Detail atom:
A small local observation such as text region, color palette, texture, motif, or detected object.

Coverage:
How much of the video structure is represented by selected evidence.

Observability:
How much of the underlying visual-change signal can be inferred from selected frames.

Agent memory:
Persistent files that let an LLM agent reload the evidence after context loss.

EDL:
An edit decision list, meaning a structured plan for what segments and effects should appear in the final edit.

