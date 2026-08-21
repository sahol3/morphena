# Morphena experiment package

Everything behind Section 7 of the paper: the analysis and visualization code,
a brief per experiment, the derived results, and the raw run data.

## Layout

```text
experiments/
  briefs/     what each experiment tests, and what it does not
  code/       the driver, the analysis, and the plotting style
  raw/        one directory per run, exactly as recorded
  results/    figures, tables, and the summary the paper reads
  web/        self-contained bundle for publishing
```

### briefs/

One file per experiment. Each states the question, the source and what is known
about it by construction, the method and baselines, the measured result, the
gates, what the result supports, what it does not, and the exact command to
reproduce it.

| File | Covers |
| --- | --- |
| `00-overview.md` | the programme as a whole and the honesty rules it follows |
| `01-event-needles.md` | brief events under a fixed budget |
| `02-referred-states.md` | quiet states, short and long sparse |
| `03-answerability.md` | can the delivered package be read and cited |
| `04-real-world.md` | one real clip at two operating points |
| `05-math-regression.md` | the paper's formulas as executable checks |

Start with `00-overview.md`. It explains why the event source and the
referred-state source are adversarial to each other, which is the part of the
design that matters most.

### code/

| File | What it does |
| --- | --- |
| `run_core_suite.sh` | runs every benchmark and writes `raw/`, including per-run wall clocks |
| `analyze.py` | reads `raw/` with pandas and numpy, writes `results/` and `web/` |
| `ffviz/palette.py` | the shared palette and matplotlib style for every figure |

`analyze.py` is the whole analytics and visualization layer. It loads each
report into a pandas frame, derives the tables, and renders all 13 figures
through matplotlib as 300dpi PNG plus vector SVG. Figure captions are not stored
here: `paper_captions()` parses them back out of the paper markdown, so the
paper is the single source of truth and the web gallery cannot drift from it.

### raw/

One directory per run, 183 MB in total. Each holds the benchmark report, the
ground truth, the generated source video, and the complete pipeline working
directory including `keyframes.json`, `coverage.json`, `motion.json`,
`audio.json`, `detail_dossier.json`, `qa_report.json` and the full `package/`.

```text
raw/
  _logs/                    driver log, per-run stdout, timings.csv
  math_regression.json      27 closed-form checks
  event_selector/           90s synthetic, 12 sub-second events
  task_short/               88s synthetic, 16 quiet states, 32 distractors
  task_long/                352s sparse variant of the same task
  answerability/            16 referred visual questions
  portfolio/                aggregation across the selection benchmarks
  real_world_balanced/      12.2s local clip, default profile
  real_world_forensic/      the same clip, every-frame mode
```

Nothing in `raw/` is edited by hand. It is what the runs wrote.

### results/

| Path | Contents |
| --- | --- |
| `figures/` | 13 figures, each as 300dpi PNG and vector SVG |
| `tables/` | 12 tables, each as CSV and Markdown |
| `summary.json` | the headline values the paper's title page reads |

### web/

Self-contained bundle for publishing: an HTML gallery with the paper's real
captions, every figure in both formats, every table as CSV, and a copy of the
PDF. Open `web/index.html` directly, no server needed.

## Reproducing

The three steps are ordered. `analyze.py` and `inject_results.py` both need the
runs; `build_pdf.py` needs the figures `analyze.py` produced.

```bash
bash docs/research-paper/experiments/code/run_core_suite.sh
```

```bash
.venv/Scripts/python.exe docs/research-paper/experiments/code/analyze.py
```

```bash
.venv/Scripts/python.exe docs/research-paper/inject_results.py
```

```bash
.venv/Scripts/python.exe docs/research-paper/build_pdf.py
```

The suite takes roughly three hours on a laptop, because each benchmark
generates its own 1080p source video and then runs the real pipeline plus every
baseline. Recorded wall clocks:

| Run | Seconds |
| --- | --- |
| math regression | 22 |
| event needles | 649 |
| referred states, short | 826 |
| referred states, long sparse | 3,688 |
| answerability | 3,139 |
| portfolio aggregation | 0 |
| real-world balanced | 496 |
| real-world forensic | 1,946 |

## A note on naming

The project is Morphena. Inside `raw/` you will still find `frameforge_run`
directories and `frameforge` keys in the report JSON. Those are data: they are
the identifiers the runs wrote to disk, and every lookup in `analyze.py` and
`inject_results.py` resolves against them. Renaming them would break the
provenance chain the paper depends on, so they stay as recorded. The display
name is mapped at read time and never reaches the page.

## Requirements

Core pipeline: `numpy`, `opencv-python-headless`, `pillow`, `ffmpeg`. Analysis
adds `pandas` and `matplotlib`. The paper build adds `markdown` and
`playwright`, which drives the system Chrome through `channel="chrome"` so no
extra browser download is needed.
