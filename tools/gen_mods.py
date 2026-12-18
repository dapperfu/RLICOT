#!/usr/bin/env python3
"""Regenerate module declarations from the files on disk, so ports only add
files and parallel branches merge without conflicts.

- src/lib.rs: `pub mod` for every top-level .rs file and chapter directory
- src/<dir>/mod.rs (chapters, la): `pub mod` for each child file or directory
- src/<chapter>/<family>/mod.rs: `mod x; pub use x::*;` for each routine file
Leading `//!` doc lines of each file are kept.
Reference: plans/20261218_173616_complete-slicot-port.md
"""
import pathlib

SRC = pathlib.Path(__file__).resolve().parent.parent / "src"

def children(d):
    out = []
    for p in sorted(d.iterdir()):
        if p.is_dir() and (p / "mod.rs").exists():
            out.append(p.name)
        elif p.suffix == ".rs" and p.name not in ("mod.rs", "lib.rs"):
            out.append(p.stem)
    return out

def docs(path, default):
    if path.exists():
        lines = [l for l in path.read_text().splitlines() if l.startswith("//!")]
        if lines:
            return lines
    return [f"//! {default}"]

def write(path, lines):
    text = "\n".join(lines) + "\n"
    if not path.exists() or path.read_text() != text:
        path.write_text(text)

def family(d):
    mods = children(d)
    write(d / "mod.rs", docs(d / "mod.rs", f"{d.name.upper()} routines.") + [""]
          + [f"mod {m};" for m in mods] + [f"pub use {m}::*;" for m in mods])

def module(d):
    for c in d.iterdir():
        if c.is_dir():
            if not (c / "mod.rs").exists():
                (c / "mod.rs").write_text("")
            family(c) if d.name != "la" and len(d.name) == 1 else module(c)
    write(d / "mod.rs", docs(d / "mod.rs", f"Chapter {d.name.upper()}.") + [""]
          + [f"pub mod {m};" for m in children(d)])

def main():
    for d in sorted(SRC.iterdir()):
        if d.is_dir():
            module(d)
    lib = SRC / "lib.rs"
    keep = [l for l in lib.read_text().splitlines() if l.startswith("//!") or l.startswith("pub use")]
    doc = [l for l in keep if l.startswith("//!")]
    uses = [l for l in keep if l.startswith("pub use")]
    write(lib, doc + [""] + [f"pub mod {m};" for m in children(SRC)] + [""] + uses)

if __name__ == "__main__":
    main()
