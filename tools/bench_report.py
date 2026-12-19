#!/usr/bin/env python3
"""Build docs/benchmark.html from the criterion results of
rlicot-ref/benches/rust_vs_fortran.rs, and link it from docs/index.html.

Run the benchmarks first, for example (quick settings, about 1-2 hours):

    cargo bench -p rlicot-ref --bench rust_vs_fortran -- \
        --warm-up-time 0.5 --measurement-time 1 --sample-size 10 --noplot

then:  python3 tools/bench_report.py [--criterion DIR]

DIR defaults to $CARGO_TARGET_DIR/criterion, else target/criterion.
docs/index.html is a StrictDoc export: re-run this script after re-exporting it,
which restores the link (it sits between marker comments and is replaced, not added twice).

Purpose: Publish Rust vs Fortran timings for every comparison case, one heading and table per routine.
Rationale: Generated from criterion's own JSON so the page is reproducible and never hand-edited.
Assumptions: Criterion benchmark ids are "<routine>/rust/<n>" and "<routine>/fortran/<n>".
Constraints: Standard library only.
Reference: Req: SRS-VERIF-002, plans/20261219_114226_benchmark-report-page.md
"""
import argparse
import datetime
import html
import json
import math
import os
import pathlib
import re
import subprocess

ROOT = pathlib.Path(__file__).resolve().parent.parent
DOCS = ROOT / "docs"
CASES = ROOT / "rlicot-ref" / "src"

CHAPTERS = {
    "a": "A: Analysis routines",
    "b": "B: Benchmark and test problems",
    "c": "C: Adaptive control",
    "d": "D: Data analysis",
    "f": "F: Filtering",
    "i": "I: Identification",
    "m": "M: Mathematical routines",
    "n": "N: Nonlinear systems",
    "s": "S: Synthesis routines",
    "t": "T: Transformation routines",
    "u": "U: Utility routines",
}
SLICOT_NAME = re.compile(r"^[a-z]{2}\d{2}[a-z]{2}")
LINK_BEGIN = "<!-- bench-report-link -->"
LINK_END = "<!-- /bench-report-link -->"


def case_names():
    """Every Case name registered in rlicot-ref, so routines without data are still listed."""
    names = set()
    for f in [CASES / "cases.rs", *sorted((CASES / "cases").glob("*.rs"))]:
        names.update(re.findall(r'\bname:\s*"([a-z0-9_]+)"', f.read_text()))
    return names


def load(criterion):
    """{routine: {lang: {n: mean_ns}}} from criterion's new/ estimates."""
    data = {}
    for bench in criterion.glob("*/*/*/new/benchmark.json"):
        meta = json.loads(bench.read_text())
        est = json.loads((bench.parent / "estimates.json").read_text())
        lang, n = meta["function_id"], int(meta["value_str"])
        data.setdefault(meta["group_id"], {}).setdefault(lang, {})[n] = est["mean"]["point_estimate"]
    return data


def fmt_time(ns):
    if ns is None:
        return "–"
    for unit, scale in (("s", 1e9), ("ms", 1e6), ("µs", 1e3)):
        if ns >= scale:
            return f"{ns / scale:.3g} {unit}"
    return f"{ns:.3g} ns"


def ratios(entry):
    rust, fort = entry.get("rust", {}), entry.get("fortran", {})
    return {n: rust[n] / fort[n] for n in sorted(set(rust) & set(fort)) if fort[n] > 0}


def geomean(values):
    values = [v for v in values if v > 0]
    return math.exp(sum(map(math.log, values)) / len(values)) if values else None


def ratio_cell(r):
    if r is None:
        return '<td class="na">–</td>'
    cls = "faster" if r < 0.95 else "slower" if r > 1.05 else "even"
    return f'<td class="{cls}">{r:.2f}</td>'


def chapter_of(name):
    return CHAPTERS.get(name[0], "Other") if SLICOT_NAME.match(name) else "Other: callbacks and helpers"


def run(cmd):
    try:
        return subprocess.run(cmd, capture_output=True, text=True, cwd=ROOT).stdout.strip()
    except OSError:
        return "unknown"


def machine_info():
    cpu = "unknown"
    for line in pathlib.Path("/proc/cpuinfo").read_text().splitlines():
        if line.startswith("model name"):
            cpu = line.split(":", 1)[1].strip()
            break
    blas = run(["sh", "-c", "readlink -f $(ldconfig -p | awk '/libblas.so.3 /{print $NF; exit}')"])
    lapack = run(["sh", "-c", "readlink -f $(ldconfig -p | awk '/liblapack.so.3 /{print $NF; exit}')"])
    dirty = " (uncommitted changes)" if run(["git", "status", "--porcelain", "--untracked-files=no", "src", "rlicot-ref"]) else ""
    return [
        ("CPU", f"{cpu}, {os.cpu_count()} logical cores"),
        ("Rust", run(["rustc", "-V"])),
        ("Fortran", run(["gfortran", "--version"]).splitlines()[0] if run(["gfortran", "--version"]) else "unknown"),
        ("BLAS / LAPACK (Fortran side)", f"{blas} / {lapack}"),
        ("Commit", run(["git", "rev-parse", "--short=12", "HEAD"]) + dirty),
        ("Generated", datetime.datetime.now().astimezone().strftime("%Y-%m-%d %H:%M %Z")),
        ("Statistic", "criterion mean; ratio = Rust time / Fortran time (below 1: Rust faster)"),
    ]


STYLE = """
body { font-family: system-ui, sans-serif; margin: 2rem auto; max-width: 70rem; padding: 0 1rem; color: #222; }
h1 { margin-bottom: .2rem; } h2 { margin-top: 2.5rem; border-bottom: 1px solid #ccc; } h3 { margin: 1.4rem 0 .4rem; font-family: monospace; }
table { border-collapse: collapse; margin: .3rem 0 1rem; font-variant-numeric: tabular-nums; }
th, td { border: 1px solid #ccc; padding: .25rem .7rem; text-align: right; } th { background: #f3f3f3; }
td:first-child, th:first-child { text-align: left; }
td.faster { background: #e3f4e3; } td.slower { background: #fbe3e3; } td.even { background: #f6f6f6; } td.na { color: #999; }
.toc { columns: 6 8rem; font-family: monospace; font-size: .9rem; } .toc a { display: block; }
nav a { margin-right: 1rem; }
"""


def failures(criterion):
    """{routine: reason} written by tools/bench_all.py for routines that timed out or failed."""
    f = criterion / "bench_all_failures.txt"
    lines = f.read_text().splitlines() if f.exists() else []
    return dict(line.split(": ", 1) for line in lines if ": " in line)


def build(data, names, failed):
    every = sorted(names | set(data))
    by_chapter = {}
    for name in every:
        by_chapter.setdefault(chapter_of(name), []).append(name)
    order = sorted(by_chapter, key=lambda c: (c.startswith("Other"), c))

    summary = {n: geomean(ratios(data.get(n, {})).values()) for n in every}
    have = [r for r in summary.values() if r is not None]
    faster = sum(r < 0.95 for r in have)
    slower = sum(r > 1.05 for r in have)
    overall = geomean(have)

    out = ["<!DOCTYPE html>", '<html lang="en"><head><meta charset="UTF-8"/>',
           "<title>RLICOT: Rust vs Fortran benchmarks</title>", f"<style>{STYLE}</style></head><body>",
           '<nav><a href="index.html">← Project index</a></nav>',
           "<h1>Rust vs Fortran benchmarks</h1>",
           "<p>Each routine is timed on identical inputs in its Rust port and in the reference SLICOT Fortran, "
           "via <code>rlicot-ref/benches/rust_vs_fortran.rs</code>. Input construction is excluded. "
           "Generated by <code>tools/bench_report.py</code>; do not edit by hand.</p>",
           "<h2>Machine and build</h2><table>"]
    out += [f"<tr><th>{html.escape(k)}</th><td style='text-align:left'>{html.escape(v)}</td></tr>" for k, v in machine_info()]
    out.append("</table>")

    out.append("<h2>Summary</h2>")
    out.append(f"<p>{len(have)} of {len(every)} routines have data. Geometric-mean ratio over them: "
               f"<b>{overall:.2f}</b>. Rust faster (ratio &lt; 0.95): {faster}; within ±5%: {len(have) - faster - slower}; "
               f"Rust slower (ratio &gt; 1.05): {slower}.</p>" if have else "<p>No benchmark data found.</p>")
    for chapter in order:
        out.append(f"<h3 style='font-family:inherit'>{html.escape(chapter)}</h3>")
        out.append("<table><tr><th>Routine</th><th>Sizes</th><th>Geo-mean Rust/Fortran</th></tr>")
        for name in by_chapter[chapter]:
            sizes = ", ".join(map(str, ratios(data.get(name, {})))) or "no data"
            if name in failed:
                sizes += f" ({html.escape(failed[name])})"
            out.append(f'<tr><td><a href="#{name}">{name}</a></td><td>{sizes}</td>{ratio_cell(summary[name])}</tr>')
        out.append("</table>")

    for chapter in order:
        out.append(f"<h2>{html.escape(chapter)}</h2>")
        for name in by_chapter[chapter]:
            entry = data.get(name, {})
            rust, fort = entry.get("rust", {}), entry.get("fortran", {})
            out.append(f'<h3 id="{name}">{name.upper()}</h3>')
            if name in failed:
                out.append(f"<p><b>Run incomplete:</b> {html.escape(failed[name])}; sizes without a row were not measured.</p>")
            sizes = sorted(set(rust) | set(fort))
            if not sizes:
                out.append("<p>No data: this routine was not benchmarked in this run.</p>")
                continue
            out.append("<table><tr><th>n</th><th>Rust</th><th>Fortran</th><th>Rust / Fortran</th></tr>")
            for n in sizes:
                r = rust[n] / fort[n] if n in rust and n in fort and fort[n] > 0 else None
                out.append(f"<tr><td>{n}</td><td>{fmt_time(rust.get(n))}</td><td>{fmt_time(fort.get(n))}</td>{ratio_cell(r)}</tr>")
            out.append("</table>")
    out.append("</body></html>")
    return "\n".join(out) + "\n"


def link_index():
    index = DOCS / "index.html"
    text = index.read_text()
    block = (f'{LINK_BEGIN}<p style="margin:1rem 0"><a href="benchmark.html">'
             f"Rust vs Fortran benchmarks</a>: timings for every ported routine.</p>{LINK_END}")
    if LINK_BEGIN in text:
        text = re.sub(re.escape(LINK_BEGIN) + ".*?" + re.escape(LINK_END), block, text, flags=re.S)
    else:
        anchor = '<div class="main">'
        if anchor not in text:
            raise SystemExit(f"{index}: no {anchor!r} to insert the link after")
        text = text.replace(anchor, anchor + "\n" + block, 1)
    index.write_text(text)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    target = pathlib.Path(os.environ.get("CARGO_TARGET_DIR", ROOT / "target"))
    ap.add_argument("--criterion", type=pathlib.Path, default=target / "criterion")
    args = ap.parse_args()
    data = load(args.criterion)
    (DOCS / "benchmark.html").write_text(build(data, case_names(), failures(args.criterion)))
    link_index()
    print(f"docs/benchmark.html: {len(data)} routines with data from {args.criterion}")


if __name__ == "__main__":
    main()
