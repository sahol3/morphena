#!/usr/bin/env python3
"""
search_context.py - Retrieve evidence by meaning instead of re-reading it.

Text query -> CLIP text vector -> cosine top-k over every semantic index it
can find (a single run, or the master of a sliced long run). Results are
citations, not vectors: keyframe handles (#id@timecode) and transcript spans
that an agent can act on directly — pull the frame with get_frame, or read
that slice's package. This is the context-offloading step: the index stays on
disk, only the winners enter the conversation.

Usage:
    python search_context.py --run-dir RUN_DIR --query "person typing" \
        [--top-k 8] [--kinds keyframe,transcript_segment,section]
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from lib.common import maybe_reexec_venv, read_json  # noqa: E402

maybe_reexec_venv(__file__)


def find_indexes(run_dir: Path) -> list[tuple[Path, Path]]:
    """(npz, json) pairs for a plain run or every slice of a long run."""
    pairs = []
    direct = run_dir / "package" / "semantic_index.npz"
    if direct.exists():
        pairs.append((direct, direct.with_suffix(".json")))
    for npz in sorted(run_dir.glob("slices/*/run/package/semantic_index.npz")):
        pairs.append((npz, npz.with_suffix(".json")))
    return pairs


HEAT_RAMP = " .:-=+*#%@"


def patch_cell_box(cell_idx: int, grid: int, width: int, height: int) -> list[int]:
    """Map a ViT patch-cell index to a source-pixel box.

    CLIP's preprocess resizes to a square, so the grid maps linearly onto the
    full frame (mild aspect distortion; the box is a locator, the pixels the
    model then reads are the source crop)."""
    row, col = divmod(int(cell_idx), max(grid, 1))
    cell_w = width / max(grid, 1)
    cell_h = height / max(grid, 1)
    return [int(col * cell_w), int(row * cell_h),
            max(1, int(cell_w)), max(1, int(cell_h))]


def ascii_heatmap(cell_sims, grid: int) -> list[str]:
    """Render a per-frame query-relevance heatmap as terminal art. The
    normalization is per frame: this shows WHERE the query lives, the frame
    ranking already said HOW WELL."""
    import numpy as np

    sims = np.asarray(cell_sims, dtype=np.float32).reshape(grid, grid)
    lo, hi = float(sims.min()), float(sims.max())
    span = max(hi - lo, 1e-6)
    lines = []
    for row in sims:
        chars = [HEAT_RAMP[min(len(HEAT_RAMP) - 1,
                               int((v - lo) / span * (len(HEAT_RAMP) - 1)))]
                 for v in row]
        lines.append("".join(chars))
    return lines


def temporal_novelty(vectors) -> list[float]:
    """Semantic change between consecutive keyframes: 1 - cosine. High values
    mark meaning-level transitions that pixel deltas can miss (and vice
    versa: a hard cut between semantically identical shots scores ~0)."""
    import numpy as np

    v = np.asarray(vectors, dtype=np.float32)
    return [float(1.0 - (a @ b)) for a, b in zip(v, v[1:])] if len(v) >= 2 else []


def search(query_vec, pairs, top_k: int, kinds: set[str]):
    import numpy as np

    raw = []
    for npz_path, json_path in pairs:
        manifest = read_json(json_path)
        vectors = np.load(npz_path)["vectors"].astype(np.float32)
        if not len(vectors):
            continue
        sims = vectors @ query_vec
        for idx, entry in enumerate(manifest.get("entries", [])):
            if kinds and entry.get("kind") not in kinds:
                continue
            raw.append((float(sims[idx]), entry, npz_path.parent))

    # CLIP has a modality gap: text-text cosines run ~2x text-image cosines,
    # so raw fusion buries every keyframe under transcript hits. Z-score
    # within each kind (classic IR score normalization), rank on that, and
    # keep the raw cosine visible for the reader.
    by_kind: dict[str, list[float]] = {}
    for sim, entry, _pkg in raw:
        by_kind.setdefault(entry.get("kind", "?"), []).append(sim)
    all_sims = [sim for sim, _entry, _pkg in raw]
    global_stats = (float(np.mean(all_sims)), max(float(np.std(all_sims)), 1e-6))
    stats = {}
    for kind, vals in by_kind.items():
        # A singleton (or constant) kind has no distribution of its own —
        # z would pin it to 0. Rank it against the global pool instead.
        if len(vals) >= 2 and float(np.std(vals)) > 1e-6:
            stats[kind] = (float(np.mean(vals)), float(np.std(vals)))
        else:
            stats[kind] = global_stats
    scored = [
        ((sim - stats[entry.get("kind", "?")][0]) / stats[entry.get("kind", "?")][1],
         sim, entry, pkg)
        for sim, entry, pkg in raw
    ]
    scored.sort(key=lambda row: row[0], reverse=True)
    return scored[:top_k]


def main() -> int:
    ap = argparse.ArgumentParser(description="Semantic search over run evidence.")
    ap.add_argument("--run-dir", required=True)
    ap.add_argument("--query", required=True)
    ap.add_argument("--top-k", type=int, default=8)
    ap.add_argument("--mode", default="fused",
                    choices=["fused", "frames", "speech", "region", "temporal"],
                    help="fused: z-fused all kinds | frames/speech: filtered | "
                         "region: WHERE in each frame (patch heatmap + box) | "
                         "temporal: semantic-novelty timeline")
    ap.add_argument("--kinds", default="",
                    help="Comma filter: keyframe,transcript_segment,section")
    ap.add_argument("--model", default="ViT-B-32-quickgelu")
    ap.add_argument("--pretrained", default="openai")
    args = ap.parse_args()

    run_dir = Path(args.run_dir)
    pairs = find_indexes(run_dir)
    if not pairs:
        sys.stderr.write(
            f"[search_context] no semantic_index.npz under {run_dir} — "
            "build one with build_semantic_index.py (or rerun the pipeline "
            "with --semantic-index on).\n"
        )
        return 2

    from build_semantic_index import load_clip

    try:
        _embed_images, embed_texts, _embed_patches = load_clip(args.model, args.pretrained)
    except Exception as exc:  # noqa: BLE001
        sys.stderr.write(f"[search_context] CLIP unavailable: {str(exc)[:120]}\n")
        return 3

    import numpy as np

    query_vec = embed_texts([args.query])[0]

    if args.mode == "temporal":
        print(f"[search_context] temporal semantic-novelty | indexes: {len(pairs)}")
        transitions = []
        for npz_path, json_path in pairs:
            manifest = read_json(json_path)
            data = np.load(npz_path)
            kf_entries = [e for e in manifest.get("entries", [])
                          if e["kind"] == "keyframe"]
            vectors = data["vectors"].astype(np.float32)[:len(kf_entries)]
            for i, novelty in enumerate(temporal_novelty(vectors)):
                transitions.append((novelty, kf_entries[i], kf_entries[i + 1]))
        transitions.sort(key=lambda t: t[0], reverse=True)
        peak = max((t[0] for t in transitions), default=1e-6)
        for novelty, a, b in transitions[:args.top_k]:
            bar = HEAT_RAMP[min(len(HEAT_RAMP) - 1,
                                int(novelty / max(peak, 1e-6) * (len(HEAT_RAMP) - 1)))] * 12
            print(f"  novelty={novelty:.3f} {bar} {a['citation']} -> {b['citation']}")
        return 0

    if args.mode == "region":
        from PIL import Image
        print(f"[search_context] region heatmaps for {args.query!r} | indexes: {len(pairs)}")
        frame_hits = []
        for npz_path, json_path in pairs:
            manifest = read_json(json_path)
            data = np.load(npz_path)
            if "patch_vectors" not in data:
                sys.stderr.write(f"[search_context] {npz_path} has no patch grid; rebuild the index.\n")
                continue
            grid = int(manifest.get("patch_grid") or 0)
            patches = data["patch_vectors"].astype(np.float32)
            kf_entries = [e for e in manifest.get("entries", [])
                          if e["kind"] == "keyframe"][:len(patches)]
            sims = patches @ query_vec  # (frames, grid*grid)
            for i, entry in enumerate(kf_entries):
                frame_hits.append((float(sims[i].max()), sims[i], entry, grid,
                                   npz_path.parent.parent))
        frame_hits.sort(key=lambda h: h[0], reverse=True)
        for best, cell_sims, entry, grid, run_root in frame_hits[:args.top_k]:
            src = run_root / entry["source"]
            try:
                width, height = Image.open(src).size
            except Exception:  # noqa: BLE001
                width = height = 0
            box = patch_cell_box(int(np.argmax(cell_sims)), grid, width, height) \
                if width else None
            print(f"  peak={best:+.3f} {entry['citation']} | region_px={box}")
            for line in ascii_heatmap(cell_sims, grid):
                print(f"      {line}")
        return 0

    kinds = {k.strip() for k in args.kinds.split(",") if k.strip()}
    if args.mode == "frames":
        kinds = {"keyframe"}
    elif args.mode == "speech":
        kinds = {"transcript_segment", "section"}
    hits = search(query_vec, pairs, args.top_k, kinds)

    print(f"[search_context] query: {args.query!r} | indexes: {len(pairs)} | hits: {len(hits)}")
    for z_score, sim, entry, package_dir in hits:
        snippet = f" | {entry['text']}" if entry.get("text") else ""
        print(f"  z={z_score:+.2f} cos={sim:+.3f} {entry['kind']:19} {entry['citation']}"
              f" | {package_dir.parent.name}/{entry.get('source', '')}{snippet}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
