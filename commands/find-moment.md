---
description: Semantic search over a run's evidence — find frames/speech matching a text query, returned as citations.
argument-hint: <run-dir> <query...>
---

# /frame-forge:find-moment

Retrieve evidence by meaning instead of re-reading contact sheets. Works on a
single run or a `run_long.py` master directory (searches every slice).

The user invoked this command with: `$ARGUMENTS`

1. Parse `$ARGUMENTS`: first token is the run directory; the rest is the query.

2. Run:
   ```bash
   python "${CLAUDE_PLUGIN_ROOT}/scripts/search_context.py" \
       --run-dir "<RUN_DIR>" --query "<QUERY>" --top-k 8
   ```

3. Each hit is a citation: `#id@timecode` keyframes (pull full-res with
   `/frame-forge:get-frame` if detail is needed) or transcript spans. For
   sliced runs, citations are `sNN:`-prefixed with ABSOLUTE source timecodes —
   edit decisions target the original file.

4. If no index exists, build one:
   ```bash
   python "${CLAUDE_PLUGIN_ROOT}/scripts/build_semantic_index.py" \
       --keyframes "<RUN_DIR>/keyframes.json" --kf-root "<RUN_DIR>" \
       --transcript "<RUN_DIR>/transcript.json" --out-dir "<RUN_DIR>/package"
   ```
