---
description: Ingest a video into a token-efficient package for understanding and editing.
argument-hint: <video-path> [run-dir] [--control control.json] [--preset storyboard] [--expected-result "..."]
---

# /morphena:analyze

Run the Morphena pipeline on a video so Claude can understand and creatively
edit it at a fraction of the naive token cost.

The user invoked this command with: `$ARGUMENTS`

Do the following:

1. Parse `$ARGUMENTS`: the first token is the input video path (required); an
   optional second token is the run directory (default:
   `./frame-forge-runs/<basename>`). Preserve optional flags such as
   `--control`, `--preset`, and `--expected-result`.

2. Verify the environment:
   ```bash
   python "${CLAUDE_PLUGIN_ROOT}/scripts/check_env.py"
   ```
   If core requirements are missing, stop and tell the user to run
   `bash "${CLAUDE_PLUGIN_ROOT}/scripts/install.sh"`. Read the capability report
   to decide the `--embed` value: use `siglip` if clip/siglip is available, `dino`
   if only timm is available, otherwise `none`.

3. Run the pipeline (auto profile picks short vs long-form):
   ```bash
   python "${CLAUDE_PLUGIN_ROOT}/scripts/run_pipeline.py" "<INPUT>" \
       --run-dir "<RUN_DIR>" --embed <EMBED> <OPTIONAL_FLAGS>
   ```
   Add `--no-transcript` only if the user asked for visual-only or the video is
   silent. Leave `--audio-profile auto` unless the user explicitly disables
   audio event profiling; it is independent of transcript.
   If the user asks for absolute `100/100` readiness, maximum observability,
   every-frame evidence, or no blindspots, use or preserve `--preset forensic`.

4. Read `<RUN_DIR>/package/token_report.json`, `<RUN_DIR>/coverage.json`,
   `<RUN_DIR>/package/model_context.json`, and
   `<RUN_DIR>/package/agent_memory.json`.
   Report the concrete token reduction and coverage score to the user in one
   line.

5. Tell the user the package is ready and what is in it (`package.md`,
   `contact_sheets/`, `detail_frames/`, `audio.json`, optional `reframe.json`,
   `coverage.json`, `highlights.json`, `detail_dossier.json/md`,
   `package/model_context.md`,
   `package/agent_memory.md/json`, `package/report.html`, `package/timeline.svg`,
   `qa_report.json`). If another editing agent will continue later, tell it to
   load `package/agent_memory.md` first; `package/package.json` also contains
   `agent_memory.load_first` and the coordinate-ledger file name. Offer to
   proceed to understanding or to creative editing (the `creative-edit-reason`
   skill). Do not dump the whole brief into chat — summarise.

Keep output tight. The point is to get to the package, not narrate every step.
