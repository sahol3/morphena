#!/usr/bin/env python3
"""
build_semantic_index.py - Vectorize a run's evidence for retrieval.

The vectors are NEVER model input: Claude consumes images + text. They exist
so an agent working a long video can ask "where does X happen?" and get back
three citations instead of re-reading every contact sheet — the agentic
retrieval loop that makes progressive disclosure scale with duration.

Embeds, into one joint CLIP space:
  - every keyframe JPEG (image tower), citation "#id@timecode"
  - every transcript segment and section summary (text tower)

Output:
  <package_dir>/semantic_index.npz   float16 unit vectors, one matrix
  <package_dir>/semantic_index.json  aligned manifest: kind, citation,
                                     timestamp span, source path, text snippet

Usage:
    python build_semantic_index.py --keyframes keyframes.json \
        [--transcript transcript.json] --kf-root RUN_DIR \
        --out-dir RUN_DIR/package [--model ViT-B-32] [--pretrained openai]
        [--time-offset 0.0] [--handle-prefix ""]

`--time-offset` shifts every timestamp (slice support: slice-relative times
become absolute). `--handle-prefix` qualifies citations ("s02:" -> "s02:#14").
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from lib.common import maybe_reexec_venv, read_json, write_json, hhmmss  # noqa: E402

maybe_reexec_venv(__file__)

BATCH = 8  # bound peak memory on low-RAM machines


def load_clip(model_name: str, pretrained: str):
    """Return (embed_images(paths)->ndarray, embed_texts(strs)->ndarray)."""
    import numpy as np
    import torch
    import open_clip
    from PIL import Image

    model, _, preprocess = open_clip.create_model_and_transforms(
        model_name, pretrained=pretrained
    )
    model.eval()
    tokenizer = open_clip.get_tokenizer(model_name)

    def embed_images(paths: list[str]):
        vecs = []
        for start in range(0, len(paths), BATCH):
            ims = [preprocess(Image.open(p).convert("RGB"))
                   for p in paths[start:start + BATCH]]
            with torch.no_grad():
                feats = model.encode_image(torch.stack(ims))
                feats = feats / feats.norm(dim=-1, keepdim=True)
            vecs.append(feats.cpu().numpy())
        return np.concatenate(vecs, axis=0) if vecs else np.zeros((0, 1))

    def embed_texts(texts: list[str]):
        vecs = []
        for start in range(0, len(texts), BATCH * 4):
            tokens = tokenizer(texts[start:start + BATCH * 4])
            with torch.no_grad():
                feats = model.encode_text(tokens)
                feats = feats / feats.norm(dim=-1, keepdim=True)
            vecs.append(feats.cpu().numpy())
        return np.concatenate(vecs, axis=0) if vecs else np.zeros((0, 1))

    def embed_image_patches(paths: list[str]):
        """Per-image ViT patch-token grid, projected into the text space.

        The pooled vector says WHICH frame matches; the 7x7 patch field says
        WHERE — text-query heatmaps and query-guided crops fall out of a
        patches @ query product. Tokens are pre-projection width-space, so
        they go through visual.proj before normalization."""
        model.visual.output_tokens = True
        grids = []
        try:
            for start in range(0, len(paths), BATCH):
                ims = [preprocess(Image.open(p).convert("RGB"))
                       for p in paths[start:start + BATCH]]
                with torch.no_grad():
                    _pooled, tokens = model.visual(torch.stack(ims))
                    if model.visual.proj is not None:
                        tokens = tokens @ model.visual.proj
                    tokens = tokens / tokens.norm(dim=-1, keepdim=True)
                grids.append(tokens.cpu().numpy())
        finally:
            model.visual.output_tokens = False
        return np.concatenate(grids, axis=0) if grids else np.zeros((0, 0, 1))

    return embed_images, embed_texts, embed_image_patches


def build_index(keyframes_doc: dict, transcript_doc: dict, kf_root: Path,
                embed_images, embed_texts,
                time_offset: float = 0.0, handle_prefix: str = ""):
    """Pure assembly: gather items, call the embedders, align a manifest.

    Embedders are injected so the index math is testable without torch."""
    import numpy as np

    entries: list[dict] = []
    image_paths: list[str] = []
    texts: list[str] = []

    for kf in keyframes_doc.get("keyframes", []):
        path = kf_root / str(kf["file"])
        if not path.exists():
            continue
        ts = float(kf["timestamp_s"]) + time_offset
        entries.append({
            "kind": "keyframe",
            "citation": f"{handle_prefix}#{kf['id']}@{hhmmss(ts)}",
            "keyframe_id": int(kf["id"]),
            "start_s": round(ts, 3),
            "end_s": round(ts, 3),
            "source": str(kf["file"]),
            "text": "",
        })
        image_paths.append(str(path))

    n_images = len(entries)

    for seg in (transcript_doc or {}).get("segments", []):
        text = str(seg.get("text", "")).strip()
        if not text:
            continue
        start = float(seg.get("start_s", 0.0)) + time_offset
        end = float(seg.get("end_s", start)) + time_offset
        entries.append({
            "kind": "transcript_segment",
            "citation": f"{handle_prefix}{hhmmss(start)}-{hhmmss(end)}",
            "start_s": round(start, 3),
            "end_s": round(end, 3),
            "source": "transcript.json",
            "text": text[:240],
        })
        texts.append(text[:300])
    for sec in (transcript_doc or {}).get("sections", []):
        text = str(sec.get("transcript", "")).strip()
        if not text:
            continue
        start = float(sec.get("start_s", 0.0)) + time_offset
        end = float(sec.get("end_s", start)) + time_offset
        entries.append({
            "kind": "section",
            "citation": f"{handle_prefix}{hhmmss(start)}-{hhmmss(end)}",
            "start_s": round(start, 3),
            "end_s": round(end, 3),
            "source": "transcript.json",
            "text": text[:240],
        })
        texts.append(text[:300])

    blocks = []
    if image_paths:
        blocks.append(np.asarray(embed_images(image_paths), dtype=np.float32))
    if texts:
        blocks.append(np.asarray(embed_texts(texts), dtype=np.float32))
    if not blocks:
        return np.zeros((0, 1), dtype=np.float16), []
    dim = blocks[0].shape[1]
    if any(b.shape[1] != dim for b in blocks):
        raise ValueError("image and text embedders must share one space")
    matrix = np.concatenate(blocks, axis=0)
    # Guard alignment: manifest order is images then texts by construction.
    if matrix.shape[0] != len(entries):
        raise ValueError(f"index misaligned: {matrix.shape[0]} vectors "
                         f"for {len(entries)} entries")
    del n_images
    return matrix.astype(np.float16), entries


def main() -> int:
    ap = argparse.ArgumentParser(description="Build a semantic retrieval index.")
    ap.add_argument("--keyframes", required=True)
    ap.add_argument("--transcript", default="")
    ap.add_argument("--kf-root", required=True,
                    help="Directory containing the keyframes/ folder.")
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--model", default="ViT-B-32-quickgelu")
    ap.add_argument("--pretrained", default="openai")
    ap.add_argument("--time-offset", type=float, default=0.0)
    ap.add_argument("--handle-prefix", default="")
    args = ap.parse_args()

    import numpy as np

    keyframes_doc = read_json(args.keyframes)
    transcript_doc = read_json(args.transcript) if args.transcript and Path(args.transcript).exists() else {}

    try:
        embed_images, embed_texts, embed_image_patches = load_clip(args.model, args.pretrained)
    except Exception as exc:  # noqa: BLE001
        sys.stderr.write(
            f"[semantic_index] CLIP unavailable ({str(exc)[:120]}); "
            "install open_clip_torch + torch to enable retrieval.\n"
        )
        return 3

    matrix, entries = build_index(
        keyframes_doc, transcript_doc, Path(args.kf_root),
        embed_images, embed_texts,
        time_offset=args.time_offset, handle_prefix=args.handle_prefix,
    )

    # Patch grids only for entries that are keyframes (manifest order puts
    # images first, so patch row i aligns with entry i).
    kf_paths = [str(Path(args.kf_root) / e["source"])
                for e in entries if e["kind"] == "keyframe"]
    patches = embed_image_patches(kf_paths) if kf_paths else None

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    arrays = {"vectors": matrix}
    grid = 0
    if patches is not None and patches.size:
        arrays["patch_vectors"] = patches.astype(np.float16)
        grid = int(round(patches.shape[1] ** 0.5))
    np.savez_compressed(out_dir / "semantic_index.npz", **arrays)
    write_json({
        "model": args.model,
        "pretrained": args.pretrained,
        "dim": int(matrix.shape[1]) if len(matrix) else 0,
        "count": len(entries),
        "kinds": {kind: sum(1 for e in entries if e["kind"] == kind)
                  for kind in {e["kind"] for e in entries}},
        "time_offset_s": args.time_offset,
        "handle_prefix": args.handle_prefix,
        "patch_grid": grid,
        "entries": entries,
    }, out_dir / "semantic_index.json")
    print(f"[semantic_index] {len(entries)} vectors (dim {matrix.shape[1] if len(matrix) else 0}, "
          f"fp16, {(matrix.nbytes if len(matrix) else 0) / 1024:.0f} KB) -> {out_dir / 'semantic_index.npz'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
