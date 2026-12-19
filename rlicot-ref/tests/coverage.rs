//! Fails when a public rlicot routine has no entry in `cases::all()`.

use std::collections::BTreeSet;
use std::path::Path;

/// Purpose: Public helpers that only compute array sizes for a routine and have no Fortran
/// subroutine of their own to compare against.
/// Rationale: Their result is exercised by the Case of the routine they size.
/// Reference: plans/20261218_173616_complete-slicot-port.md
const SIZE_HELPERS: &[&str] = &["nf01bd_size", "nf01br_nranks"];

/// Purpose: Keep "every routine is compared and benchmarked" true as routines are ported.
/// Rationale: compare.rs and the benchmarks both iterate cases::all(), so one registry check covers both.
/// Assumptions: A public routine is a `pub fn` whose name, up to the first `_`, is a file stem in slicot/src
/// (e.g. `ma02dd_pack` -> MA02DD); src/la holds BLAS/LAPACK helpers, not SLICOT routines, and is skipped.
/// Reference: Req: SRS-VERIF-003, plans/20261218_172025_fortran-comparison-and-benchmark-harness.md
#[test]
fn every_routine_has_a_case() {
    let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("..");
    let slicot: BTreeSet<String> = std::fs::read_dir(root.join("slicot/src"))
        .expect("slicot/src")
        .filter_map(|e| {
            let p = e.ok()?.path();
            (p.extension()? == "f").then_some(())?;
            Some(p.file_stem()?.to_str()?.to_lowercase())
        })
        .collect();

    let mut public = BTreeSet::new();
    collect(&root.join("src"), &slicot, &mut public);
    let names: Vec<&str> = rlicot_ref::cases::all().map(|c| c.name).collect();
    let covered: BTreeSet<&str> = names.iter().copied().collect();
    assert_eq!(covered.len(), names.len(), "a routine has more than one Case");
    let missing: Vec<_> = public
        .iter()
        .filter(|n| !covered.contains(n.as_str()) && !SIZE_HELPERS.contains(&n.as_str()))
        .collect();
    assert!(
        missing.is_empty(),
        "{} of {} public routines have no Case in rlicot-ref/src/cases.rs or cases/gNN.rs: {missing:?}",
        missing.len(),
        public.len()
    );
}

fn collect(dir: &Path, slicot: &BTreeSet<String>, out: &mut BTreeSet<String>) {
    for entry in std::fs::read_dir(dir).unwrap().flatten() {
        let p = entry.path();
        if p.is_dir() {
            if p.file_name().is_some_and(|n| n != "la") {
                collect(&p, slicot, out);
            }
        } else if p.extension().is_some_and(|x| x == "rs") {
            for line in std::fs::read_to_string(&p).unwrap().lines() {
                let Some(rest) = line.trim_start().strip_prefix("pub fn ") else { continue };
                let name: String = rest.chars().take_while(|c| c.is_alphanumeric() || *c == '_').collect();
                if slicot.contains(name.split('_').next().unwrap()) {
                    out.insert(name);
                }
            }
        }
    }
}
