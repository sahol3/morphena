---
description: Create an expected-results control file before Morphena analysis.
argument-hint: <out-json> [preset] [expected result...]
---

# /morphena:configure

Create a Morphena control file the user can edit before analysis. The control
file captures the expected result, allowed edit behavior, sampling density, token
target, QA thresholds, transcript behavior, and Claude vision tier. Low-RAM
runtime lanes such as `--audio-profile`, `--spatial-reframe`, and optional ONNX
object probes are still supplied as pipeline CLI flags.

The user invoked this command with: `$ARGUMENTS`

Do the following:

1. Parse `$ARGUMENTS`: first token is the output JSON path. Optional second token
   is a preset: `analysis`, `forensic`, `creative-edit`, `shorts`,
   `storyboard`, or `defect-search`. If omitted, use `auto` so the expected-result text routes
   the preset. Remaining text is the expected result.

2. Run:
   ```bash
   python "${CLAUDE_PLUGIN_ROOT}/scripts/init_control.py" \
       --out "<OUT_JSON>" --preset "<PRESET>" \
       --expected-result "<EXPECTED_RESULT>"
   ```

3. Tell the user the file is ready and can be passed to analysis:
   ```bash
   python "${CLAUDE_PLUGIN_ROOT}/scripts/run_pipeline.py" "<INPUT>" \
       --run-dir "<RUN_DIR>" --control "<OUT_JSON>"
   ```

Keep output tight; this command creates the control surface, it does not run the
video pipeline.
