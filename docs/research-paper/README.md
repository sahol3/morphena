# Morphena research paper

The theoretical paper, the experiments behind its numbers, and the build that
turns both into a PDF.

## What is here

| Path | What it is |
| --- | --- |
| `morphena-theoretical-paper.md` | the paper source; Section 7 is generated, everything else is written |
| `Morphena-theoretical-paper.pdf` | the typeset output |
| `contexty.md` | the original figure and claim-boundary brief the paper was built against |
| `inject_results.py` | regenerates Section 7 from `raw/` so prose and data cannot drift |
| `build_pdf.py` | markdown to styled HTML to PDF, through headless Chrome |
| `experiments/` | the full experiment package: briefs, code, raw data, results, web bundle |

Everything behind Section 7 lives in one place. See
[`experiments/README.md`](experiments/README.md) for the package index.

```text
experiments/
  briefs/     what each experiment tests, and what it does not
  code/       run_core_suite.sh, analyze.py, ffviz/palette.py
  raw/        one directory per run, exactly as recorded (183 MB)
  results/    figures/, tables/, summary.json
  web/        self-contained bundle for publishing
```

## Rebuilding everything

```bash
bash docs/research-paper/experiments/code/run_core_suite.sh
```

That takes a few hours on a laptop, because each benchmark generates its own
1080p source video and then runs the real pipeline plus every baseline. It writes
`experiments/raw/_logs/timings.csv` with the wall clock for each run.

Then:

```bash
.venv/Scripts/python.exe docs/research-paper/experiments/code/analyze.py
```

```bash
.venv/Scripts/python.exe docs/research-paper/inject_results.py
```

```bash
.venv/Scripts/python.exe docs/research-paper/build_pdf.py
```

The three steps are ordered. `analyze.py` needs the runs, `inject_results.py`
needs the runs, and `build_pdf.py` needs the figures that `analyze.py` produced.

## Where the numbers come from

Nothing in Section 7 is typed by hand. `inject_results.py` reads the report JSON
for each run and formats the prose around it, so editing a number means rerunning
the experiment rather than editing the paper. Figures follow the same rule:
`analyze.py` reads the same reports and the figure captions in the paper are the
single source of truth for the web gallery, which parses them back out of the
markdown.

## Requirements

The core path needs `numpy`, `opencv-python-headless`, `pillow`, and `ffmpeg`,
which the project already requires. The paper build adds `pandas`, `matplotlib`,
`markdown`, and `playwright`. PDF rendering drives the system Chrome through
Playwright's `channel="chrome"`, so no extra browser download is needed.

## Palette

Blue `#2453D4`, red `#C7261D`, green `#0E7C46`, orange `#E56A00`, yellow
`#8F6B00`, black `#141414`, white background. The categorical set was checked
against the lightness band, the chroma floor, adjacent-pair separation under
simulated colour-vision deficiency, and the 3:1 contrast rule on white. The
red-orange-yellow adjacency sits in the weak band under protanopia, which is why
every figure also carries a legend, distinct marker shapes, and direct labels
rather than relying on colour alone. A lighter yellow step is used for decorative
fills where nothing has to be legible against it.
