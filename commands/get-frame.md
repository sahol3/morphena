---
description: Pull one full-resolution frame from a video by keyframe id, timecode, or frame number.
argument-hint: <video-path> <#id | timecode | frame-number>
---

# /frame-forge:get-frame

Fetch a single full-resolution frame on demand — used when, while reading a
contact sheet, you need to inspect fine detail in one specific moment.

The user invoked this command with: `$ARGUMENTS`

1. Parse `$ARGUMENTS`: first token is the video path; second is either `#<id>`
   (a keyframe id from the package), a timecode like `00:01:23.500`, or a bare
   integer frame number.

2. Locate the matching `keyframes.json` (in the run directory for this video) if
   an `#id` was given.

3. Run:
   ```bash
   # by keyframe id
   python "${CLAUDE_PLUGIN_ROOT}/scripts/get_frame.py" "<INPUT>" \
       --keyframes "<RUN_DIR>/keyframes.json" --id <ID> --out "<OUT>.jpg"
   # or by timecode
   python "${CLAUDE_PLUGIN_ROOT}/scripts/get_frame.py" "<INPUT>" \
       --timecode "<TC>" --out "<OUT>.jpg"
   ```

4. View the resulting frame and continue the analysis.
