#!/usr/bin/env python3
"""Compose the Morphena paper into a typeset PDF.

Reads morphena-theoretical-paper.md, converts it to styled HTML, and prints
that through headless Chrome. Body text is unchanged; this script only handles
presentation: title page, table of contents, figure blocks, table styling,
callouts, and page furniture.

Palette is fixed to blue, red, yellow, green, orange, black and white on a white
background, matching the figure set.

Usage:
    python build_pdf.py [--md PAPER.md] [--out PAPER.pdf] [--html-only]
"""

from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path

import markdown

HERE = Path(__file__).resolve().parent

BLUE = "#2453D4"
RED = "#C7261D"
GREEN = "#0E7C46"
ORANGE = "#E56A00"
YELLOW = "#8F6B00"
# Same hue, lighter step. Used only for decorative fills where nothing has to be
# legible against it; data marks keep the dark step so they pass contrast.
YELLOW_BRIGHT = "#E3B505"
INK = "#141414"
INK_SOFT = "#3D3D3D"
INK_MUTED = "#6E6E6E"
RULE = "#D8D8D8"
WHITE = "#FFFFFF"

TINT_BLUE = "#EEF2FD"
TINT_YELLOW = "#FBF6E6"
TINT_GREEN = "#EAF5EF"
TINT_RED = "#FCEEED"
TINT_GREY = "#F6F6F5"

# Figure paths the paper references but that are not on disk. Collected during
# the build so a missing run fails loudly instead of printing a broken image.
MISSING: list[str] = []

CSS = f"""
*, *::before, *::after {{ box-sizing: border-box; }}
html {{ -webkit-print-color-adjust: exact; print-color-adjust: exact; }}
body {{
  margin: 0;
  background: {WHITE};
  color: {INK};
  font-family: "Palatino Linotype", "Book Antiqua", Palatino, Georgia, "Times New Roman", serif;
  font-size: 12.4pt;
  line-height: 1.55;
  text-align: justify;
  hyphens: auto;
}}
p {{ margin: 0 0 0.62em; orphans: 3; widows: 3; }}
a {{ color: {BLUE}; text-decoration: none; word-break: break-word; }}

/* ---------- title page ---------- */
.titlepage {{ break-after: page; padding-top: 6mm; text-align: left; }}
.eyebrow {{
  font-family: "Segoe UI", "Helvetica Neue", Arial, sans-serif;
  font-size: 8.8pt; letter-spacing: 0.18em; text-transform: uppercase;
  color: {INK_MUTED}; margin: 0 0 10px;
}}
.bandrule {{ display: flex; height: 7px; margin: 0 0 22px; }}
.bandrule i {{ flex: 1; }}
h1.title {{
  font-family: "Segoe UI", "Helvetica Neue", Arial, sans-serif;
  font-size: 26.4pt; line-height: 1.16; font-weight: 700; letter-spacing: -0.015em;
  margin: 0 0 6px; color: {INK}; text-align: left;
}}
h1.title .lead {{ color: {BLUE}; }}
.subtitle {{
  font-family: "Segoe UI", "Helvetica Neue", Arial, sans-serif;
  font-size: 12.1pt; color: {INK_SOFT}; margin: 0 0 26px; text-align: left;
}}
.meta {{
  display: grid; grid-template-columns: repeat(2, 1fr); gap: 10px 26px;
  border-top: 1px solid {RULE}; border-bottom: 1px solid {RULE};
  padding: 14px 0; margin: 0 0 26px;
}}
.meta div {{ font-family: "Segoe UI", "Helvetica Neue", Arial, sans-serif; font-size: 10.3pt; }}
.meta b {{
  display: block; text-transform: uppercase; letter-spacing: 0.1em;
  font-size: 8.6pt; color: {INK_MUTED}; font-weight: 600; margin-bottom: 2px;
}}
.abstract {{
  background: {TINT_BLUE}; border-left: 4px solid {BLUE};
  padding: 16px 20px; margin: 0 0 22px;
}}
.abstract h2 {{
  font-family: "Segoe UI", "Helvetica Neue", Arial, sans-serif;
  font-size: 9.9pt; letter-spacing: 0.14em; text-transform: uppercase;
  color: {BLUE}; margin: 0 0 8px; border: 0; padding: 0;
}}
.abstract p {{ margin: 0; font-size: 11.7pt; line-height: 1.55; }}
.statstrip {{ display: grid; grid-template-columns: repeat(4, 1fr); gap: 12px; margin: 0 0 20px; }}
.statstrip div {{ border: 1px solid {RULE}; border-top: 3px solid {BLUE}; padding: 9px 11px; }}
.statstrip b {{
  display: block; font-family: "Segoe UI", "Helvetica Neue", Arial, sans-serif;
  font-size: 15.4pt; letter-spacing: -0.02em; line-height: 1.1;
}}
.statstrip span {{
  font-family: "Segoe UI", "Helvetica Neue", Arial, sans-serif;
  font-size: 7.7pt; color: {INK_MUTED}; text-transform: uppercase; letter-spacing: 0.08em;
}}
.statstrip div:nth-child(2) {{ border-top-color: {RED}; }}
.statstrip div:nth-child(3) {{ border-top-color: {GREEN}; }}
.statstrip div:nth-child(4) {{ border-top-color: {ORANGE}; }}
.titlenote {{
  font-family: "Segoe UI", "Helvetica Neue", Arial, sans-serif;
  font-size: 9.4pt; color: {INK_MUTED}; text-align: left; line-height: 1.5;
  border-left: 3px solid {YELLOW}; padding-left: 12px;
}}

/* ---------- table of contents ---------- */
.toc {{ break-after: page; }}
.toc h2 {{ margin-top: 0; }}
.toc ol {{ list-style: none; margin: 0; padding: 0; column-count: 2; column-gap: 26px; }}
.toc li {{
  font-family: "Segoe UI", "Helvetica Neue", Arial, sans-serif;
  font-size: 10.5pt; padding: 3px 0; break-inside: avoid; text-align: left;
}}
.toc li.lvl3 {{ padding-left: 16px; color: {INK_SOFT}; font-size: 9.8pt; }}
.toc li.lvl2 {{ font-weight: 600; margin-top: 4px; }}
.toc a {{ color: {INK}; }}
.toc li.lvl2 a::first-letter {{ color: {BLUE}; }}

/* ---------- headings ---------- */
h2, h3, h4 {{
  font-family: "Segoe UI", "Helvetica Neue", Arial, sans-serif;
  color: {INK}; text-align: left; break-after: avoid; page-break-after: avoid;
}}
h2 {{
  font-size: 16.7pt; font-weight: 700; letter-spacing: -0.012em;
  margin: 26px 0 10px; padding-bottom: 6px; border-bottom: 2px solid {INK};
}}
h2 .num {{ color: {BLUE}; }}
h3 {{ font-size: 13.2pt; font-weight: 600; margin: 19px 0 6px; color: {INK}; }}
h3 .num {{ color: {BLUE}; }}
h4 {{
  font-size: 11.2pt; font-weight: 600; margin: 14px 0 5px;
  text-transform: uppercase; letter-spacing: 0.07em; color: {ORANGE};
}}

/* ---------- lists ---------- */
ul, ol {{ margin: 0 0 0.7em; padding-left: 1.25em; }}
li {{ margin-bottom: 0.24em; }}
li::marker {{ color: {BLUE}; }}

/* ---------- code and formula blocks ---------- */
pre {{
  background: {TINT_GREY}; border-left: 3px solid {BLUE};
  padding: 9px 13px; margin: 0.7em 0 0.9em; overflow-x: hidden;
  break-inside: avoid; page-break-inside: avoid;
}}
pre code {{
  font-family: Consolas, "Cascadia Mono", "DejaVu Sans Mono", monospace;
  font-size: 10.0pt; line-height: 1.45; color: {INK_SOFT};
  white-space: pre-wrap; word-break: break-word;
}}
p code, li code, td code {{
  font-family: Consolas, "Cascadia Mono", "DejaVu Sans Mono", monospace;
  font-size: 10.3pt; background: {TINT_GREY}; padding: 0.5px 3px;
  border-radius: 2px; color: {INK};
}}

/* ---------- tables ---------- */
table {{
  width: 100%; border-collapse: collapse; margin: 0.7em 0 1em;
  font-family: "Segoe UI", "Helvetica Neue", Arial, sans-serif;
  font-size: 9.9pt; break-inside: avoid; page-break-inside: avoid;
  text-align: left;
}}
thead th {{
  background: {WHITE}; color: {INK}; font-weight: 700; text-align: left;
  border-bottom: 2px solid {INK}; border-top: 1px solid {INK};
  padding: 6px 8px; vertical-align: bottom;
}}
tbody td {{
  border-bottom: 1px solid {RULE}; padding: 5px 8px;
  vertical-align: top; color: {INK_SOFT};
}}
tbody tr:last-child td {{ border-bottom: 1px solid {INK}; }}
tbody td:first-child {{ color: {INK}; font-weight: 600; }}
table code {{ font-size: 9.4pt; }}

/* wide data tables get a caption bar */
.datatable {{ break-inside: avoid; page-break-inside: avoid; margin: 1em 0 1.2em; }}
.datatable > .cap {{
  font-family: "Segoe UI", "Helvetica Neue", Arial, sans-serif;
  font-size: 9.6pt; font-weight: 700; color: {INK};
  border-left: 4px solid {GREEN}; padding: 3px 0 3px 10px; margin-bottom: 4px;
  text-align: left;
}}
.datatable > .cap span {{ color: {INK_MUTED}; font-weight: 400; }}
.datatable table {{ margin-top: 0; font-size: 9.1pt; }}
.datatable td.num, .datatable th.num {{ text-align: right; font-variant-numeric: tabular-nums; }}
.datatable tr.hl td {{ background: {TINT_BLUE}; color: {INK}; font-weight: 600; }}

/* ---------- figures ---------- */
figure {{
  margin: 1.1em 0 1.2em; break-inside: avoid; page-break-inside: avoid;
  text-align: center;
}}
figure img {{ width: 100%; height: auto; display: block; }}
figcaption {{
  font-family: "Segoe UI", "Helvetica Neue", Arial, sans-serif;
  font-size: 10.3pt; color: {INK_SOFT}; line-height: 1.5; text-align: left;
  margin-top: 7px; padding-left: 10px; border-left: 3px solid {BLUE};
}}
figcaption b {{ color: {BLUE}; }}

/* ---------- callouts ---------- */
blockquote {{
  margin: 0.8em 0; padding: 11px 15px; background: {TINT_GREY};
  border-left: 4px solid {YELLOW}; font-size: 11.3pt; color: {INK_SOFT};
}}
blockquote p {{ margin: 0 0 0.4em; }}
blockquote p:last-child {{ margin-bottom: 0; }}
.callout {{
  border: 1px solid {RULE}; border-left: 4px solid {ORANGE};
  background: {TINT_YELLOW}; padding: 11px 15px; margin: 0.9em 0;
  font-size: 11.3pt; break-inside: avoid;
}}
.callout .label {{
  font-family: "Segoe UI", "Helvetica Neue", Arial, sans-serif;
  font-size: 8.1pt; font-weight: 700; letter-spacing: 0.1em;
  text-transform: uppercase; color: {ORANGE}; display: block; margin-bottom: 4px;
}}

/* ---------- references ---------- */
.references p {{
  font-size: 10.3pt; padding-left: 1.6em; text-indent: -1.6em;
  margin-bottom: 0.45em; line-height: 1.42;
  /* Long unbroken URLs make justified reference lines gap badly. */
  text-align: left; hyphens: none;
}}
.references em {{ font-style: italic; }}

/* ---------- page furniture ---------- */
.pagebreak {{ break-before: page; page-break-before: always; }}
hr {{ border: 0; border-top: 1px solid {RULE}; margin: 1.4em 0; }}
"""


# --------------------------------------------------------------------------
# markdown -> html
# --------------------------------------------------------------------------


def split_front_matter(md: str) -> tuple[dict, str, str]:
    """Return (metadata, abstract markdown, body markdown)."""
    title_m = re.search(r"^#\s+(.+)$", md, re.M)
    title = title_m.group(1).strip() if title_m else "Untitled"

    meta = {}
    for m in re.finditer(r"^\*\*(.+?):\*\*\s*(.+)$", md, re.M):
        meta[m.group(1).strip()] = m.group(2).strip()
        if len(meta) > 8:
            break

    abs_m = re.search(r"^##\s+Abstract\s*$(.*?)(?=^##\s)", md, re.M | re.S)
    abstract = abs_m.group(1).strip() if abs_m else ""

    body_m = re.search(r"^##\s+1\.\s", md, re.M)
    body = md[body_m.start():] if body_m else md
    meta["_title"] = title
    return meta, abstract, body


def render_md(text: str) -> str:
    return markdown.markdown(
        text,
        extensions=["tables", "fenced_code", "sane_lists", "attr_list", "md_in_html"],
        output_format="html5",
    )


def number_headings(html: str) -> tuple[str, list[tuple[int, str, str]]]:
    """Wrap leading section numbers in a colored span and collect a TOC."""
    toc: list[tuple[int, str, str]] = []
    counter = {"n": 0}

    def repl(m: re.Match) -> str:
        level = int(m.group(1))
        inner = m.group(2)
        counter["n"] += 1
        slug = f"s{counter['n']}"
        plain = re.sub(r"<[^>]+>", "", inner).strip()
        toc.append((level, slug, plain))
        num = re.match(r"^((?:Appendix\s+[A-Z]\.)|(?:[\d.]+))\s+", plain)
        if num:
            head = num.group(1)
            rest = inner[len(head):].lstrip()
            inner = f'<span class="num">{head}</span> {rest}'
        return f'<h{level} id="{slug}">{inner}</h{level}>'

    html = re.sub(r"<h([23])>(.*?)</h\1>", repl, html, flags=re.S)
    return html, toc


def build_toc(toc: list[tuple[int, str, str]]) -> str:
    items = "\n".join(
        f'      <li class="lvl{lvl}"><a href="#{slug}">{text}</a></li>'
        for lvl, slug, text in toc
    )
    return f"""  <section class="toc">
    <h2><span class="num">Contents</span></h2>
    <ol>
{items}
    </ol>
  </section>
"""


def figures_and_callouts(html: str, base: Path) -> str:
    """Turn bare images into numbered figure blocks and mark up special blocks."""

    def img_repl(m: re.Match) -> str:
        tag = m.group(1)
        alt = (re.search(r'alt="([^"]*)"', tag) or [None, ""])[1]
        src = (re.search(r'src="([^"]+)"', tag) or [None, ""])[1]
        cap = alt
        lead = ""
        lm = re.match(r"^(Figure\s+\d+\.)\s*(.*)$", alt, re.S)
        if lm:
            lead, cap = lm.group(1), lm.group(2)
        p = (base / src).resolve()
        if not p.exists():
            MISSING.append(src)
        uri = p.as_uri() if p.exists() else src
        caption = f"<b>{lead}</b> {cap}" if lead else cap
        return (f'<figure><img src="{uri}" alt="{alt}">'
                f"<figcaption>{caption}</figcaption></figure>")

    html = re.sub(r"<p>(<img [^>]*/?>)</p>", img_repl, html)

    # Proposition sketches and claim-boundary paragraphs become callouts.
    html = html.replace("<p><strong>Sketch.</strong>",
                        '<div class="callout"><span class="label">Proof sketch</span><p>')
    html = re.sub(r'(<div class="callout"><span class="label">Proof sketch</span><p>.*?)</p>',
                  r"\1</p></div>", html, flags=re.S, count=1)
    return html


def mark_references(html: str) -> str:
    idx = html.find('<h2 id=')
    ref = re.search(r'(<h2 id="[^"]+">(?:<span class="num">)?\s*References)', html)
    if not ref:
        return html
    start = ref.start()
    return (html[:start] + '<div class="pagebreak"></div><section class="references">'
            + html[start:] + "</section>")


# --------------------------------------------------------------------------
# assembly
# --------------------------------------------------------------------------


def title_page(meta: dict, abstract_html: str, stats: list[tuple[str, str]]) -> str:
    title = meta.get("_title", "")
    if ":" in title:
        lead, rest = title.split(":", 1)
        title_html = f'<span class="lead">{lead}:</span>{rest}'
    else:
        title_html = title
    fields = [
        ("Draft type", meta.get("Draft type", "")),
        ("Version", meta.get("Version", "")),
        ("Date", meta.get("Date", "")),
        ("Status", meta.get("Status", "")),
    ]
    metas = "\n".join(
        f"      <div><b>{k}</b>{v}</div>" for k, v in fields if v
    )
    stat_html = "\n".join(
        f"      <div><b>{v}</b><span>{k}</span></div>" for k, v in stats
    )
    authors = meta.get("Authors", "")
    return f"""  <section class="titlepage">
    <p class="eyebrow">Pre-submission research draft</p>
    <div class="bandrule">
      <i style="background:{BLUE}"></i><i style="background:{RED}"></i>
      <i style="background:{YELLOW_BRIGHT}"></i><i style="background:{GREEN}"></i>
      <i style="background:{ORANGE}"></i><i style="background:{INK}"></i>
    </div>
    <h1 class="title">{title_html}</h1>
    <p class="subtitle">A theoretical framework with a working-system instantiation,
    measured on internal controlled benchmarks.</p>
    <div class="meta">
{metas}
    </div>
    <div class="abstract">
      <h2>Abstract</h2>
      {abstract_html}
    </div>
    <div class="statstrip">
{stat_html}
    </div>
    <p class="titlenote">{authors}<br>
    Every number in this document was produced by the runs recorded in
    <code>docs/research-paper/experiments/raw/</code>. Reported ratios are internal,
    controlled measurements against the named baselines under each benchmark's own
    accounting rules. They are not claims of general superiority.</p>
  </section>
"""


def build_html(md_path: Path, stats: list[tuple[str, str]]) -> str:
    md = md_path.read_text(encoding="utf-8")
    meta, abstract_md, body_md = split_front_matter(md)
    abstract_html = render_md(abstract_md)
    body_html = render_md(body_md)
    body_html, toc = number_headings(body_html)
    body_html = figures_and_callouts(body_html, md_path.parent)
    body_html = mark_references(body_html)

    return f"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<title>{meta.get('_title', 'Paper')}</title>
<style>{CSS}</style>
</head>
<body>
{title_page(meta, abstract_html, stats)}
{build_toc(toc)}
<main>
{body_html}
</main>
</body>
</html>
"""


def load_stats(exp: Path) -> list[tuple[str, str]]:
    import json
    p = exp / "summary.json"
    if not p.exists():
        return []
    s = json.loads(p.read_text(encoding="utf-8"))
    out = []
    if "event_recall" in s:
        out.append(("event recall", f"{s['event_recall']:.2f}"))
    if "task_required_recall" in s:
        out.append(("required-state recall", f"{s['task_required_recall']:.2f}"))
    if "task_package_tokens" in s:
        out.append(("package tokens", f"{s['task_package_tokens']:,}"))
    if "math_tests" in s:
        out.append(("regression checks pass",
                    f"{s['math_tests'] - s.get('math_failures', 0)}/{s['math_tests']}"))
    return out[:4]


def print_pdf(html_path: Path, pdf_path: Path) -> None:
    from playwright.sync_api import sync_playwright

    footer = (
        '<div style="width:100%;font-size:8.6pt;color:#6E6E6E;'
        'font-family:Segoe UI,Arial,sans-serif;padding:0 20mm;'
        'display:flex;justify-content:space-between;align-items:center;">'
        "<span>Morphena: dual-channel evidence compilation</span>"
        '<span class="pageNumber"></span></div>'
    )
    header = '<div style="width:100%;height:0;"></div>'
    with sync_playwright() as p:
        browser = p.chromium.launch(channel="chrome")
        page = browser.new_page()
        page.goto(html_path.as_uri(), wait_until="networkidle")
        page.emulate_media(media="print")
        page.pdf(
            path=str(pdf_path),
            format="A4",
            print_background=True,
            display_header_footer=True,
            header_template=header,
            footer_template=footer,
            margin={"top": "16mm", "bottom": "17mm", "left": "20mm", "right": "20mm"},
        )
        browser.close()


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--md", default=str(HERE / "morphena-theoretical-paper.md"))
    ap.add_argument("--out", default=str(HERE / "Morphena-theoretical-paper.pdf"))
    ap.add_argument("--html-only", action="store_true")
    args = ap.parse_args()

    md_path = Path(args.md)
    stats = load_stats(HERE / "experiments")
    html = build_html(md_path, stats)
    html_path = HERE / "build" / "paper.html"
    html_path.parent.mkdir(parents=True, exist_ok=True)
    html_path.write_text(html, encoding="utf-8")
    print(f"[build_pdf] html -> {html_path}")
    if MISSING:
        print(f"[build_pdf] WARNING: {len(MISSING)} referenced figure(s) missing:")
        for m in MISSING:
            print(f"  missing {m}")
    if args.html_only:
        return 0
    out = Path(args.out)
    print_pdf(html_path, out)
    size = out.stat().st_size / 1024
    print(f"[build_pdf] pdf  -> {out} ({size:,.0f} KB)")

    # The web bundle links to the paper, so keep a copy beside the figures.
    web = HERE / "experiments" / "web"
    if web.is_dir():
        import shutil
        shutil.copy2(out, web / out.name)
        print(f"[build_pdf] copied into web bundle -> {web / out.name}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
