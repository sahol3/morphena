# The change-score signal

## What it is

For each frame `t`, the change score blends four normalised cheap signals
computed on a hard-downscaled (default 64x36) frame:

```
score[t] = 0.55 * mean_abs_pixel_diff(gray[t], gray[t-1])
         + 0.25 * mean_abs_laplacian_diff(lap[t], lap[t-1])
         + 0.15 * hsv_histogram_delta(frame[t], frame[t-1])
         + 0.05 * gray_entropy_delta(frame[t], frame[t-1])
```

- **mean_abs_pixel_diff** captures overall change: motion, exposure shifts, cuts.
- **mean_abs_laplacian_diff** captures *structural* change: edges appearing or
  moving. The Laplacian is an edge/second-derivative operator, so this term spikes
  when an object enters, a face turns, or a hard cut introduces new structure, and
  stays low for a flat brightness ramp. Weighting it in means structural events
  outrank mere lightness changes.
- **hsv_histogram_delta** catches color/distribution changes that survive
  downscaling better than raw pixels.
- **gray_entropy_delta** catches texture/information changes, especially useful
  for slides, UI, and overlays.

Downscaling to 64x36 makes this cheap enough to run on every frame of a long clip
in seconds, which matters because the whole adaptive strategy needs a per-frame
signal, not a sampled one.

## How selection uses it

Within each scene the selector computes an adaptive threshold
`thr = mean(scene) + 0.5*std(scene)` (floored), then walks the scene accumulating
score. When accumulated change crosses `thr` and the minimum time gap has passed,
it emits a frame and resets the accumulator. This means:

- A static scene only ever emits its first frame (accumulation never crosses thr).
- A busy scene emits frames roughly in proportion to how much it changes.
- The threshold is *relative to each scene*, so a quiet scene and a loud scene are
  each sampled sensibly rather than against one global cutoff.

For `--selection-profile storyboard`, the selector also looks for paired modest
peaks with a low valley between them. The midpoint is emitted as `state_probe`.
This catches quiet evidence such as a UI state, label, pose, or overlay that is
visible between two small transitions. Full-frame flashes are rejected by the
high-change ceiling and are handled by event/local-peak policies instead.

If `audio.json` is supplied, v1.9 also maps streamed RMS peaks/transients to
source frames. These emit `audio_peak` candidates with salience from robust
z-score plus normalized energy. This lane is intentionally auxiliary: it can
protect an off-screen event timestamp, but visual claims still come from the
selected image evidence.

## Why not just optical flow or just embeddings for selection?

- Optical flow is more accurate for motion but far more expensive per frame; we
  use it later, only on the gaps between already-selected frames, where its cost
  is bounded. Using it for primary selection on every frame would be slow.
- Embeddings are semantically rich but also heavier; running them on every frame
  of a long video is wasteful. We run them only on the already-selected candidate
  set, for dedup. This staging — cheap signal on all frames, expensive signals on
  a small set — is the efficiency trick.

## Dedup interaction

After selection, embedding dedup (or perceptual-hash fallback) removes candidates
that are too similar to the previously kept one in feature space. So the pixel
score decides *density*, and the embedding decides *redundancy*. They are
complementary: the score can over-emit during, say, flicker, and dedup cleans it.
