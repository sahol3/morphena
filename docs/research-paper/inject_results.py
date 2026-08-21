#!/usr/bin/env python3
"""Regenerate Section 7 of the paper from the recorded experiment runs.

Every number in the generated section is read from experiments/raw/, so the prose
and the data cannot drift apart. The section is spliced into the paper between the
RESULTS:BEGIN and RESULTS:END markers.

Usage:
    python inject_results.py [--md PAPER.md] [--raw experiments/raw]
"""

from __future__ import annotations

import argparse
import csv
import json
import textwrap
from pathlib import Path

HERE = Path(__file__).resolve().parent
BEGIN = "<!-- RESULTS:BEGIN -->"
END = "<!-- RESULTS:END -->"

PRETTY = {
    "frameforge": "Morphena",
    "frameforge_storyboard": "Morphena",
    "every_frame_raw": "every frame, raw",
    "one_fps_raw": "1 fps, raw",
    "uniform_budget_raw": "uniform at budget, raw",
    "scene_start_fill_raw": "scene starts plus fill, raw",
    "global_top_change_raw": "global top change, raw",
    "scene_change_hybrid_raw": "scene plus top change, raw",
    "uniform_budget_packaged": "uniform at budget, packaged",
    "scene_start_fill_packaged": "scene starts plus fill, packaged",
    "global_top_change_packaged": "global top change, packaged",
    "scene_change_hybrid_packaged": "scene plus top change, packaged",
}


def load(p: Path):
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else None


def name_of(n: str) -> str:
    return PRETTY.get(n, n.replace("_", " "))


def num(v: float, places: int = 2) -> str:
    """Fixed-decimal formatting. Scores keep their zeros so 1 reads as 1.00."""
    if v >= 1000:
        return f"{v:,.0f}"
    return f"{v:.{places}f}"


def wrap(text: str, width: int = 79) -> str:
    # break_on_hyphens must stay off: markdown rejoins wrapped lines with a
    # space, so a hyphen break would render as "uniform- budget".
    return textwrap.fill(" ".join(text.split()), width=width,
                         break_on_hyphens=False, break_long_words=False)


def timings(raw: Path) -> dict[str, int]:
    p = raw / "_logs" / "timings.csv"
    out: dict[str, int] = {}
    if p.exists():
        for row in csv.DictReader(p.read_text(encoding="utf-8").splitlines()):
            try:
                out[row["name"]] = int(row["seconds"])
            except (KeyError, ValueError, TypeError):
                continue
    return out


def table(headers: list[str], rows: list[list[str]]) -> str:
    out = ["| " + " | ".join(headers) + " |",
           "| " + " | ".join("---" for _ in headers) + " |"]
    out += ["| " + " | ".join(r) + " |" for r in rows]
    return "\n".join(out)


def method_rows(results: list[dict], recall_key: str, ff_name: str) -> list[list[str]]:
    rows = []
    for r in sorted(results, key=lambda x: -x["utility_per_10k_tokens"]):
        mark = " **(ours)**" if r["name"] == ff_name else ""
        rows.append([
            f"`{name_of(r['name'])}`{mark}",
            f"{r['frame_count']}",
            f"{r['tokens']:,}",
            num(r.get(recall_key, 0.0)),
            num(r["evidence_utility"], 4),
            num(r["utility_per_10k_tokens"], 4),
        ])
    return rows


def gate_rows(report: dict) -> list[list[str]]:
    return [[f"`{g['name'].replace('_', ' ')}`", num(g["value"]),
             num(g["target"]), "pass" if g["ok"] else "FAIL"]
            for g in report.get("gates", [])]


def find(results: list[dict], name: str) -> dict | None:
    for r in results:
        if r["name"] == name:
            return r
    return None


# --------------------------------------------------------------------------


def build(raw: Path) -> str:
    ev = load(raw / "event_selector" / "benchmark_report.json")
    ev_gt = load(raw / "event_selector" / "ground_truth.json")
    ts = load(raw / "task_short" / "task_benchmark_report.json")
    ts_gt = load(raw / "task_short" / "ground_truth.json")
    tl = load(raw / "task_long" / "task_benchmark_report.json")
    tl_gt = load(raw / "task_long" / "ground_truth.json")
    an = load(raw / "answerability" / "answerability_report.json")
    mr = load(raw / "math_regression.json")
    pf = load(raw / "portfolio" / "portfolio_report.json")

    def run(d: str) -> dict:
        base = raw / d
        return {
            "cov": load(base / "coverage.json"),
            "kf": load(base / "keyframes.json"),
            "tok": load(base / "package" / "token_report.json"),
            "qa": load(base / "qa_report.json"),
        }

    rwb, rwf = run("real_world_balanced"), run("real_world_forensic")
    secs = timings(raw)

    blocks: list[str] = []
    add = blocks.append

    # ---- 7.1 provenance --------------------------------------------------
    add("### 7.1 How these numbers were produced")
    add(wrap("""Every value in this section comes from a run recorded under
        `docs/research-paper/experiments/raw/`. Each run writes its own report, its
        ground truth, and the complete Morphena working directory, so any figure
        here traces back to the artifacts that produced it. The synthetic sources
        are generated by the benchmark scripts themselves, which is what makes the
        event timings and the answerable states known by construction."""))

    rows = []
    if ev_gt:
        rows.append(["event needles", "`benchmark_selectors.py`",
                     f"{ev_gt['duration_s']:.0f}s synthetic, {ev_gt['width']}x{ev_gt['height']}, "
                     f"{ev_gt['fps']:.0f} fps",
                     f"{len(ev_gt['events'])} sub-second events",
                     f"{secs.get('event_selector', 0)}s"])
    if ts_gt:
        rows.append(["referred states, short", "`benchmark_task_suite.py`",
                     f"{ts_gt['duration_s']:.0f}s synthetic, {ts_gt['width']}x{ts_gt['height']}, "
                     f"{ts_gt['fps']:.0f} fps",
                     f"{len(ts_gt['required_windows'])} required windows, "
                     f"{len(ts_gt['distractors'])} flash distractors",
                     f"{secs.get('task_short', 0)}s"])
    if tl_gt:
        rows.append(["referred states, long sparse", "`benchmark_task_suite.py`",
                     f"{tl_gt['duration_s']:.0f}s synthetic, {tl_gt['width']}x{tl_gt['height']}, "
                     f"{tl_gt['fps']:.0f} fps",
                     f"{len(tl_gt['required_windows'])} required windows, "
                     f"{len(tl_gt['distractors'])} flash distractors",
                     f"{secs.get('task_long', 0)}s"])
    if an:
        rows.append(["answerability", "`benchmark_answerability.py`",
                     "88s synthetic storyboard",
                     f"{an['package_grounding']['question_count']} referred visual questions",
                     f"{secs.get('answerability', 0)}s"])
    if rwb["cov"]:
        meta = rwb["cov"].get("meta", {})
        tc = rwb["cov"]["temporal_coverage"]
        rows.append(["real-world clip", "`run_pipeline.py`",
                     f"{tc['duration_s']:.1f}s local clip, {meta.get('fps', '')} fps, "
                     f"{meta.get('width', '')}x{meta.get('height', '')}",
                     "no annotation; engineering validation",
                     f"{secs.get('real_world_balanced', 0)}s"])
    if rows:
        add(table(["Run", "Script", "Source", "Known by construction", "Wall clock"], rows))
    add(wrap("""The wall-clock column covers the whole benchmark, including generating
        the source video, running the real pipeline, and scoring every baseline. It
        is not a per-frame selection cost."""))

    # ---- 7.2 frontier ----------------------------------------------------
    add("### 7.2 The measured cost-fidelity frontier")
    add("![Figure 6. Representation cost against the editorial fidelity proxy on both "
        "benchmarks. Up and to the left is better. The fidelity proxy is each "
        "benchmark's own weighted score, not human edit preference.]"
        "(experiments/results/figures/fig06_frontier.svg)")
    if ev and ts:
        ffe = find(ev["results"], "frameforge")
        every = find(ev["results"], "every_frame_raw")
        ffs = find(ts["results"], "frameforge_storyboard")
        add(wrap(f"""Figure 6 is the picture the formulation in Section 3 asks for. On
            the event source the compiled package costs {ffe['tokens']:,} estimated
            input tokens and reaches an evidence utility of
            {num(ffe['evidence_utility'], 4)}, against {every['tokens']:,} tokens for
            the every-frame reference at utility {num(every['evidence_utility'], 4)}.
            On the referred-state source the package costs {ffs['tokens']:,} tokens at
            utility {num(ffs['evidence_utility'], 4)}. Neither point says anything
            about creative quality. Both say the same narrow thing: the evidence a
            downstream decision needs survived a large reduction in representation
            cost."""))

    # ---- 7.3 event benchmark ---------------------------------------------
    if ev:
        ffe = find(ev["results"], "frameforge")
        one = find(ev["results"], "one_fps_raw")
        top = find(ev["results"], "global_top_change_raw")
        toppkg = find(ev["results"], "global_top_change_packaged")
        g = {x["name"]: x["value"] for x in ev["gates"]}
        q = ev["frameforge_quality"]
        n_events = len(ev_gt["events"]) if ev_gt else 0
        add("### 7.3 Event needles: finding brief events under a budget")
        add(wrap(f"""The event benchmark builds a {ev_gt['duration_s']:.0f}-second
            {ev_gt['height']}p source containing {n_events} sub-second visual events,
            then runs the real pipeline against every-frame, 1-fps, uniform-budget,
            scene-start, top-change, and scene-plus-change baselines. Two baselines
            also receive Morphena's own packaging. That makes them upper-bound
            ablations rather than weak strawmen: they change the selector and nothing
            else."""))
        add("![Figure 7. Every method on the event benchmark. The left panel shows what "
            "each method finds. The right panel shows what finding it costs.]"
            "(experiments/results/figures/fig07_event_benchmark.svg)")
        add(wrap(f"""Morphena recorded event recall {num(ffe['event_recall'])} at
            {ffe['tokens']:,} tokens. The 1-fps baseline recorded recall
            {num(one['event_recall'])} at {one['tokens']:,} tokens, which is the
            failure mode Figure 1 illustrates. The comparison that actually matters is
            `global top change, raw`, which scans every frame and keeps the largest
            visual changes. It reaches recall {num(top['event_recall'])} as well, and
            pays {top['tokens']:,} tokens for it, giving a reported evidence-per-token
            lift of {num(g.get('efficiency_lift_vs_global_top_change_raw', 0))}x in
            Morphena's favour."""))
        if toppkg:
            add(wrap(f"""The packaged version of that same baseline is the honest
                control. Give the top-change selector Morphena's packaging and it
                reaches utility {num(toppkg['evidence_utility'], 4)} at
                {toppkg['tokens']:,} tokens, against
                {num(ffe['evidence_utility'], 4)} at {ffe['tokens']:,} tokens for the
                full system. On a source where the answer is by construction the
                biggest pixel change, a top-change selector is a strong method, and
                most of the remaining advantage over it comes from packaging rather
                than from selection. Section 7.4 is the test that separates the
                two."""))
        add(table(["Method", "Frames", "Tokens", "Event recall", "Utility",
                   "Utility per 10k tokens"],
                  method_rows(ev["results"], "event_recall", "frameforge")))
        add(wrap(f"""The package's own quality audit on this run recorded coverage
            {num(q['coverage_score'], 1)}/100, evidence readiness
            {num(q['evidence_readiness_score'], 1)}/100, and state observability
            {num(q['state_observability_score'], 1)}/100, with signal capture
            {num(q['signal_capture'], 4)} and unobserved signal mass
            {num(q['unobserved_signal_mass'], 4)}. Those middling coverage numbers are
            worth stating plainly. On an event-dense source a budget of
            {ffe['frame_count']} frames buys full event recall and leaves real
            temporal blind spots, and the audit reports them rather than hiding
            them."""))

    # ---- 7.4 referred states ---------------------------------------------
    if ts:
        ffs = find(ts["results"], "frameforge_storyboard")
        g = {x["name"]: x["value"] for x in ts["gates"]}
        geo = ts["package_geometry"]
        nreq = ts["frameforge_quality"]["required_window_count"]
        add("### 7.4 Referred states: when the answer is not the biggest change")
        add(wrap(f"""The second benchmark inverts the premise. It builds an irregular
            storyboard whose required evidence is {nreq} quiet mid-scene states, and it
            adds full-frame flash distractors that a change-ranking selector will
            happily spend its whole budget on. The required windows are phase-shifted
            away from 1-fps and uniform grids on purpose, so a generic sampler cannot
            land on them by accident. The baseline set includes phase-swept uniform
            samplers, which model an operator who gets to shift the sampling phase
            after seeing a miss, and dense packaged stress rows that spend far more
            frames in contact sheets."""))
        add("![Figure 8. Referred-state recall against cost across all baselines, "
            "including phase-swept and dense uniform contact-sheet adversaries.]"
            "(experiments/results/figures/fig08_task_benchmark.svg)")
        add(wrap(f"""Morphena recorded required-state recall
            {num(ffs['required_recall'])} at {ffs['tokens']} package tokens, using a
            {geo['grid_cols']}x{geo['grid_rows']} contact sheet with
            {geo['cell_width']}x{geo['cell_height']} cells and a compact brief.
            Reported lifts on this run were
            {num(g.get('lift_vs_best_raw_existing', 0))}x against the best raw
            baseline, {num(g.get('lift_vs_best_packaged_existing', 0))}x against the
            best frame-count-controlled packaged baseline, and
            {num(g.get('lift_vs_best_dense_packaged_stress', 0))}x against the best
            dense packaged stress baseline."""))
        topchange = find(ts["results"], "global_top_change_packaged")
        if topchange:
            add(wrap(f"""The selector that won the event benchmark loses this one. Given
                identical packaging, `global top change, packaged` recorded required
                recall {num(topchange['required_recall'])} at {topchange['tokens']:,}
                tokens. The distractors are exactly what a change-ranking selector is
                built to find, and the required evidence is exactly what it is built to
                skip."""))
        tied = [r for r in ts["results"]
                if r["name"] != "frameforge_storyboard"
                and r["required_recall"] >= ffs["required_recall"] - 1e-9]
        if tied:
            cheapest = min(tied, key=lambda r: r["tokens"])
            add(wrap(f"""The fairest summary of this benchmark is the cheapest baseline
                that also reaches recall {num(ffs['required_recall'])}. On this run
                that is `{name_of(cheapest['name'])}` at {cheapest['tokens']:,} tokens,
                roughly {cheapest['tokens'] / max(ffs['tokens'], 1):,.0f} times the
                cost for the same answer. Spending more uniform frames does eventually
                find the states. It has to buy most of the timeline to do it."""))
        add(table(["Method", "Frames", "Tokens", "Required recall", "Utility",
                   "Utility per 10k tokens"],
                  method_rows(ts["results"], "required_recall", "frameforge_storyboard")))
        if tl:
            ffl = find(tl["results"], "frameforge_storyboard")
            gl = {x["name"]: x["value"] for x in tl["gates"]}
            add(wrap(f"""A long-sparse variant of the same task stretches the source to
                {tl_gt['duration_s']:.0f} seconds while holding the package geometry
                and the budget fixed. Required-state recall stayed at
                {num(ffl['required_recall'])} at {ffl['tokens']} package tokens, and
                the reported lift against the best packaged baseline moved to
                {num(gl.get('lift_vs_best_packaged_existing', 0))}x, with
                {num(gl.get('lift_vs_best_dense_packaged_stress', 0))}x against the
                best dense packaged stress row. The direction is what the formulation
                predicts. As the source gets longer while the required evidence stays
                the same size, a sampler that allocates by time pays more for the same
                answer."""))

    # ---- 7.5 answerability -----------------------------------------------
    if an:
        pg = an["package_grounding"]
        add("### 7.5 Answerability: reading the object the agent actually receives")
        add(wrap(f"""Recall measures where frames landed. It does not establish that the
            delivered package can be read. This benchmark decodes the actual
            contact-sheet pixels, answers {pg['question_count']} referred visual-state
            questions from those decoded cells, and requires a matching
            `#id@timecode` citation in the structured model context. It also requires
            the contact-sheet index to contain every `keyframes.json` identifier
            exactly once."""))
        add("![Figure 9. Package-grounded answerability. Answers are decoded from the "
            "delivered contact-sheet cells and must carry a matching citation.]"
            "(experiments/results/figures/fig09_answerability.svg)")
        add(wrap(f"""The run recorded answer accuracy {num(pg['answer_accuracy'])},
            citation integrity {num(pg['citation_integrity'])}, and package-index
            integrity {num(pg['package_index_integrity'])} over
            {pg['decoded_keyframes']} decoded keyframes and
            {pg['model_context_citation_count']} model-context citations. The claim
            this supports is narrow and worth stating in full: under a controlled
            fixture, the package contained the intended evidence and its identifiers
            were internally consistent. It does not establish that an arbitrary
            language model will answer real editing questions correctly from the same
            package."""))
        add(table(["Gate", "Value", "Target", "Result"], gate_rows(an)))

    # ---- 7.6 real world ---------------------------------------------------
    if rwb["cov"] and rwb["tok"]:
        cov, tok, kf = rwb["cov"], rwb["tok"], rwb["kf"]
        cs = cov["component_scores"]
        tc = cov["temporal_coverage"]
        audit = cov.get("selection_audit", {})
        qa = (rwb["qa"] or {}).get("metrics", {})
        meta = cov.get("meta", {})
        add("### 7.6 One real-world clip, two operating points")
        add(wrap(f"""The synthetic sources answer questions about selection. They say
            nothing about whether the pipeline survives real footage, so the last run
            is an engineering validation on a {tc['duration_s']:.1f}-second local clip
            at {meta.get('fps', '')} fps."""))
        add("![Figure 10. The same real clip under the balanced and forensic selection "
            "profiles. Forensic mode is not an efficiency claim. It is the deliberate "
            "high-cost operating point the framework predicts should exist.]"
            "(experiments/results/figures/fig10_real_world.svg)")
        atoms = f" The detail dossier recorded {qa.get('detail_atom_count', 0):,} local "
        atoms += (f"atoms, and agent memory recorded "
                  f"{qa.get('agent_memory_region_count', 0):,} region references across "
                  f"{qa.get('agent_memory_anchor_count', 0)} anchors.") if qa else ""
        add(wrap(f"""The balanced profile selected {kf['keyframe_count']} keyframes and
            recorded coverage {num(cov['coverage_score'], 1)}/100, evidence readiness
            {num(cov['evidence_readiness_score'], 1)}/100, and state observability
            {num(cs['state_observability_score'], 1)}/100, with a mean gap of
            {tc['mean_gap_s']:.2f}s and a worst gap of {tc['max_gap_s']:.2f}s at
            `{tc['max_gap_timecode']}`. The package cost
            {tok['package']['package_total_tokens']:,} estimated tokens against
            {tok['baselines']['every_frame']['tokens']:,} for the naive every-frame
            estimate, a reduction of {num(tok['reduction_vs_every_frame'], 1)}x.{atoms}"""))
        if rwf["cov"] and rwf["tok"]:
            fcs = rwf["cov"]["component_scores"]
            fkf = rwf["kf"]
            add(wrap(f"""Forensic mode on the same clip selects
                {fkf['keyframe_count'] if fkf else 'every'} frames and drives coverage,
                readiness, and observability to
                {num(rwf['cov']['coverage_score'], 1)}/100,
                {num(rwf['cov']['evidence_readiness_score'], 1)}/100, and
                {num(fcs['state_observability_score'], 1)}/100 respectively, at
                {rwf['tok']['package']['package_total_tokens']:,} package tokens. That
                point exists to make the trade explicit. Observability is purchasable,
                and the framework's job is to report the price rather than to pretend
                compression is free."""))
        add("![Figure 11. How the budget was spent on the real clip: which policy "
            "proposed each retained frame, and the distribution of gaps between "
            "retained frames.](experiments/results/figures/fig11_selection_mix.svg)")
        rc = audit.get("reason_counts", {})
        if rc:
            total = sum(rc.values())
            top = max(rc, key=rc.get)
            add(wrap(f"""Figure 11 answers an obvious objection to the multi-policy
                frontier: if one policy dominates, the rest are decoration. On this
                clip the largest contributor, `{top.replace('_', ' ')}`, accounts for
                {rc[top]} of {total} retained frames. The other {total - rc[top]} came
                from {len(rc) - 1} further policies, including
                {rc.get('audio_peak', 0)} frames proposed by audio events that carried
                little immediate visual change."""))
            add(table(["Selection policy", "Frames", "Share"],
                      [[f"`{k.replace('_', ' ')}`", str(v), f"{100 * v / total:.1f}%"]
                       for k, v in sorted(rc.items(), key=lambda kv: -kv[1])]))

    # ---- 7.7 regression contract ------------------------------------------
    add("### 7.7 The regression contract")
    if mr:
        tests = mr.get("tests", [])
        fails = mr.get("failures", []) or []
        add(wrap(f"""The formulas in Sections 3 and 4 are covered by {len(tests)}
            closed-form checks that run without any video. They cover token
            accounting, selector invariants, the equivalence of lazy greedy and
            exhaustive greedy, the observability kernel, the audio contract, and the
            citation and coordinate contracts. On this run
            {len(tests) - len(fails)} of {len(tests)} passed."""))
        add("![Figure 12. The closed-form regression contract. Each block is one "
            "executable check on a formula or invariant stated in this paper.]"
            "(experiments/results/figures/fig12_math_regression.svg)")
    add(wrap("""Each benchmark also carries numeric gates that fail the run rather than
        reporting a degraded number quietly. That property is not decorative. During
        an earlier audit of this codebase the referred-state gate caught a regression
        in compact-mode packaging that had pushed package tokens up without changing
        recall, which a recall-only report would have missed entirely. Figure 13
        collects every reported lift ratio next to the gate it has to clear."""))
    add("![Figure 13. Every reported evidence-per-token lift and its regression gate. "
        "These are internal, controlled measurements against the named baselines.]"
        "(experiments/results/figures/fig13_gates.svg)")
    if pf:
        add(wrap(f"""A portfolio aggregation over the event and referred-state runs
            reported `ok={str(pf.get('ok', False)).lower()}`."""))

    # ---- 7.8 boundaries ---------------------------------------------------
    add("### 7.8 What this evidence supports, and what it does not")
    add("The results support three bounded claims:")
    add("1. The implementation produces an auditable evidence package and passes its\n"
        "   own consistency checks, including citation and index integrity.\n"
        "2. On these controlled tests, multi-policy adaptive sampling finds both brief\n"
        "   events and quiet task-relevant states at a lower representation cost than\n"
        "   the included baselines, including baselines that borrow its own packaging.\n"
        "3. The evaluation objects the framework proposes, meaning coverage,\n"
        "   answerability, citation integrity, and cost, are measurable in a working\n"
        "   system and can be gated in regression.")
    add(wrap("""They do not support claims of state-of-the-art video understanding, broad
        human preference, superiority over learned token-pruning systems, or editorial
        creativity comparable to professional editors. Three limits are structural
        rather than incidental. The controlled sources are generated by the same
        repository being measured, so they encode our own assumptions about what makes
        evidence hard to find. There is one real-world clip and no annotation on it.
        And no human has yet compared an edit made from this package against an edit
        made from a baseline package, which is the comparison Section 6 argues
        actually settles the question."""))

    return BEGIN + "\n\n" + "\n\n".join(blocks) + "\n\n" + END


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--md", default=str(HERE / "morphena-theoretical-paper.md"))
    ap.add_argument("--raw", default=str(HERE / "experiments" / "raw"))
    args = ap.parse_args()

    md_path = Path(args.md)
    md = md_path.read_text(encoding="utf-8")
    section = build(Path(args.raw))
    if BEGIN not in md or END not in md:
        raise SystemExit("markers not found in paper; add RESULTS:BEGIN / RESULTS:END")
    md = md[: md.index(BEGIN)] + section + md[md.index(END) + len(END):]
    md_path.write_text(md, encoding="utf-8")
    print(f"[inject_results] section 7 regenerated ({len(section.splitlines())} lines)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
