#!/usr/bin/env python3
"""Print SLICOT routines in dependency order (callees first), one per line:
<NAME> <status> <slicot deps> | <external non-SLICOT deps>
status is 'done' when src/ already defines pub fn <name lowercase>.
Usage: tools/port_order.py [--todo] [--prefix MB02]
Reference: plans/20261218_173616_complete-slicot-port.md
"""
import pathlib, re, sys

ROOT = pathlib.Path(__file__).resolve().parent.parent
SRC = ROOT / "slicot" / "src"

def code_lines(path):
    for line in path.read_text(errors="replace").splitlines():
        if line[:1] in "Cc*!" or not line.strip():
            continue
        yield line[6:] if len(line) > 6 else ""

def deps(path):
    text = " ".join(code_lines(path)).upper()
    names = set(re.findall(r"CALL\s+([A-Z0-9_]+)", text))
    for decl in re.findall(r"EXTERNAL\s+([A-Z0-9_,\s$]+?)(?=\s{2,}[A-Z]|$)", text):
        names |= {n for n in re.split(r"[\s,$]+", decl) if n}
    return names - {"XERBLA", "LSAME"}

def ported():
    out = set()
    for f in (ROOT / "src").rglob("*.rs"):
        out |= set(re.findall(r"pub fn ([a-z0-9_]+)", f.read_text()))
    return out

def main():
    args = sys.argv[1:]
    todo = "--todo" in args
    prefix = args[args.index("--prefix") + 1] if "--prefix" in args else ""
    routines = {p.stem.upper(): p for p in SRC.glob("*.f")}
    graph = {n: deps(p) for n, p in routines.items()}
    done = ported()
    order, seen = [], set()
    def visit(n, stack=()):
        if n in seen or n in stack:
            return
        for d in sorted(graph[n] & routines.keys()):
            visit(d, stack + (n,))
        seen.add(n)
        order.append(n)
    for n in sorted(routines):
        visit(n)
    for n in order:
        st = "done" if n.lower() in done or n.lower() + "_pack" in done else "todo"
        if (todo and st == "done") or not n.startswith(prefix):
            continue
        sl = sorted(graph[n] & routines.keys())
        ext = sorted(graph[n] - routines.keys())
        print(n, st, ",".join(sl) or "-", "|", ",".join(ext) or "-")

if __name__ == "__main__":
    main()
