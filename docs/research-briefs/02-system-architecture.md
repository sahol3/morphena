# Morphena Brief 2: System Architecture and Workflow

Version: 2026-07-22

Audience: a research teammate who understands basic programming and wants to know how the pieces fit together.

## 1. What Morphena is architecturally

Morphena is a pipeline plus an agent interface.

The pipeline analyzes video and writes structured artifacts. The agent interface lets Claude Code use those artifacts to reason about the video, find moments, request frames, build edits, validate edits, and render results.

The safest architecture is:

```text
video file
  -> Python analysis core
  -> stable run artifacts
  -> Claude/Node/editor reads artifacts
  -> edit plan JSON
  -> Python/ffmpeg renderer
  -> output video
```

This keeps the heavy video work local and deterministic while letting the LLM reason over compact evidence.

## 2. Main subsystems

Morphena can be understood as seven subsystems.

### 2.1 Ingest and probing

The system first discovers basic facts about the source:

- duration,
- fps,
- width and height,
- frame count,
- audio presence,
- video path.

These facts influence budgets, time conversion, contact-sheet layout, and whether audio/transcript stages should run.

### 2.2 Scene and temporal structure

Scene detection divides the video into coherent regions.

The goal is not perfect film theory. The goal is practical coverage:

- do not miss an entire shot,
- do not treat tiny detector fragments as equally important as long scenes,
- give the LLM a timeline it can cite.

Each scene becomes a container for keyframes, motion summaries, transcript snippets, and local detail atoms.

### 2.3 Signal extraction

Morphena computes cheap signals across the video:

- pixel difference,
- edge difference,
- HSV color histogram difference,
- entropy difference,
- center information,
- audio RMS,
- audio peaks,
- audio transients,
- optical-flow motion,
- optional OCR,
- optional object probes,
- optional semantic embeddings.

These signals are not the final explanation. They are evidence selectors.

### 2.4 Candidate generation

Instead of choosing frames from every frame directly, Morphena builds a candidate frontier.

Candidate sources include:

- scene starts,
- scene ends,
- accumulated change peaks,
- local rare-event peaks,
- periodic coverage anchors,
- audio peaks,
- state probes,
- refinement hints from the coverage audit,
- every frame in forensic mode.

This makes selection more robust than a single rule such as "one frame per second."

### 2.5 Budgeted selection

The system has a frame budget. It cannot keep everything unless forensic mode is requested.

The selector chooses candidates with high utility:

- visually salient,
- temporally useful,
- not redundant,
- near important audio or visual events,
- helpful for observing otherwise uncovered signal mass.

Optional embedding deduplication removes near-duplicates by comparing each candidate against all kept frames.

### 2.6 Packaging

Selected evidence is converted into a package:

- `package.md`,
- `package.json`,
- `model_context.md`,
- `model_context.json`,
- `agent_memory.md`,
- `agent_memory.json`,
- contact sheets,
- detail frames,
- token report,
- local report,
- timeline SVG,
- QA report.

The package has two audiences:

1. A human researcher or editor.
2. An LLM agent that needs strict evidence handles.

### 2.7 Reasoning and rendering

Claude reasons over the package and can produce an edit plan.

The edit plan is validated before rendering. Rendering is done locally with `ffmpeg`.

This split matters:

- Claude reasons.
- Morphena validates.
- ffmpeg renders.

The model should not be trusted to invent unseen video detail or unchecked edit operations.

## 3. Important artifacts

`scenes.json`
The detected scene boundaries.

`audio.json`
Streamed RMS, peaks, transients, silence ranges, and thresholds.

`keyframes.json`
Selected frames, timestamps, reasons, change scores, and selection audit.

`motion.json`
Optical-flow based descriptions of motion between selected frames.

`coverage.json`
Scene, cadence, motion, salience, and observability audit.

`detail_dossier.json`
Local visual evidence atoms: text-like regions, shot type, palette, exposure, texture, motifs, OCR, optional objects.

`transcript.json`
Speech segments and longer sections aligned to the video.

`package/contact_sheets`
Labelled grid images that compress many frames into a few visual inputs.

`package/detail_frames`
Full-resolution evidence frames for close inspection.

`package/model_context.md`
The LLM-facing grounding contract and scene evidence packets.

`package/agent_memory.md`
Rehydration prompt and persistent coordinate index.

## 4. Why the architecture is agent-friendly

An LLM agent needs more than a summary. It needs:

- evidence it can cite,
- boundaries on what it knows,
- ways to request more evidence,
- persistent handles after context loss,
- a schema for producing actions,
- validation before execution.

Morphena gives the agent a map rather than a monologue.

For example, a frame can be referenced by:

```text
source video -> timestamp -> keyframe id -> contact sheet -> cell -> coordinates
```

This is what lets a later editor or agent return to the same moment.

## 5. Why this is different from a normal video editor

A normal video editor is optimized for humans manipulating timelines.

Morphena is optimized for an LLM understanding video under context limits.

That means its core products are not only clips and timelines. Its core products are:

- evidence,
- compression,
- observability,
- citations,
- memory,
- edit actions.

A Node.js editor can sit on top of Morphena, but it should consume stable artifacts rather than reaching into every internal script.

## 6. Suggested Node/editor boundary

The clean editor boundary should look like:

```text
Morphena run manifest
  -> list scenes
  -> list frames
  -> list contact sheets
  -> list highlights
  -> search moments
  -> get frame by handle
  -> write timeline JSON
  -> validate timeline
  -> render timeline
```

The Node editor should not need to understand the whole internal math. It should treat Morphena as an analysis engine and artifact server.

## 7. Current research framing

Morphena is not only a tool. It suggests a research direction:

How should video be represented for LLM agents when raw video is too expensive and plain summaries are too lossy?

Morphena's answer is:

Use an audited, token-aware, coordinate-preserving evidence package.

## 8. Possible paper structure

1. Introduction:
   LLMs need video evidence, but raw video is too large.

2. Related work:
   Video summarization, keyframe extraction, multimodal retrieval, agent memory, LLM tool use.

3. Method:
   Adaptive signal extraction, candidate frontier, budgeted selection, observability audit, token-aware packaging.

4. System:
   Pipeline stages and artifacts.

5. Evaluation:
   Token reduction, answerability, coverage, edit usefulness, runtime, memory footprint.

6. Limitations:
   Approximate visual signals, scene detection errors, small-object loss in contact sheets, model hallucination risk, edit-schema stability.

7. Conclusion:
   Evidence packaging is a practical bridge between video and LLM agents.

