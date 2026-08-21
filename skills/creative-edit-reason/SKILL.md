---
name: creative-edit-reason
description: >-
  Make creative video editing and VFX decisions from a Morphena package —
  cuts, trims, pacing, b-roll placement, effect and overlay suggestions, and an
  edit decision list (EDL). Use when the user wants Claude to actually edit, cut,
  restructure, or apply effects to a video after it has been ingested, or asks
  "what should I cut / how should I edit this". Works against the contact-sheet
  package and emits a structured, timecode-accurate edit plan that edit-execute
  can render.
---

# Creative editing and VFX reasoning

## Inputs

This skill assumes a Morphena package already exists (run `video-ingest-plan` /
`/morphena:analyze` first). You reason against:

- `package/package.md` — full timeline/motion/transcript brief, or a compact
  visual contract plus sheet index when `brief_mode=compact`.
- `package/model_context.md` — expected result, reasoning contract, evidence
  packets, and coverage confidence.
- `control.json` — the user's allowed edit behavior and success criteria.
- `package/contact_sheets/*.jpg` — the visual map (cells labelled `#id timecode`).
- `package/detail_frames/*.jpg` — full-res high-detail moments.

If you need a frame you cannot see clearly, request it by `#id` with
`scripts/get_frame.py` rather than guessing.

## How to reason

Work from both channels at once — what is shown (keyframes + motion) and what is
said (transcript). Strong edit points usually coincide: a sentence boundary that
lands on a shot change, a motion peak that lands on an emphasised word.

Produce decisions as precise timecodes referencing keyframe ids and
`#id@timecode` citations from `model_context`, never vague ("around the middle").
For each decision give a one-line rationale grounded in the package (e.g. "trim
00:00:12.4-00:00:14.1: static dead air, no speech, negligible motion per gap
#8->#9").

## Output: the edit decision list

ALWAYS emit the plan as a JSON EDL the `edit-execute` skill can render. Use this
shape:

```json
{
  "source": "path/to/input.mp4",
  "timeline": [
    {
      "op": "keep",
      "in": "00:00:00.000",
      "out": "00:00:12.400",
      "note": "cold open, strong motion #0->#3"
    },
    {
      "op": "cut",
      "in": "00:00:12.400",
      "out": "00:00:14.100",
      "note": "dead air, drop"
    },
    {
      "op": "overlay_text",
      "in": "00:00:15.000",
      "out": "00:00:18.000",
      "text": "Key point",
      "position": "lower-third"
    },
    {
      "op": "speed",
      "in": "00:00:30.000",
      "out": "00:00:36.000",
      "factor": 2.0,
      "note": "compress slow b-roll"
    },
    {
      "op": "effect",
      "in": "00:00:40.000",
      "out": "00:00:41.500",
      "effect": "punch_in",
      "amount": 1.15,
      "note": "emphasis on reveal at #22"
    }
  ]
}
```

Supported ops: `keep`, `cut`, `trim` (both cut and trim REMOVE their range
from the output), `speed`, `overlay_text`, `effect` (`punch_in`, `fade_in`,
`fade_out`, `auto_reframe` — crossfade is not supported; use fade_out +
fade_in for a dip), `broll` (mark where external footage should drop). Keep
effects tasteful and motivated by the content.

## Guardrails

- Stay timecode-accurate; every op references real moments from the package.
- Treat a visual claim as grounded only when it is visible in a contact-sheet or
  detail frame and supported by a `model_context` citation.
- For long videos, edit one section at a time (see `transcript-align` sections).
- Do not invent content not supported by the keyframes/transcript. If unsure
  whether a moment exists, pull the frame and check.

Save the EDL to `<RUN_DIR>/edl.json`, then offer to render it with `edit-execute`.
