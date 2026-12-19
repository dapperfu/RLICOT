//! Compile slicot/src/*.f with gfortran into libslicot.a and link it against
//! the system reference BLAS/LAPACK.

use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::Mutex;

/// Purpose: Provide the Fortran reference the comparison tests and benchmarks call.
/// Rationale: Building all of slicot/src avoids tracking each routine's call tree by hand.
/// Assumptions: gfortran, ar, libblas and liblapack are installed; slicot/src is present.
/// Constraints: Reference BLAS (not OpenBLAS) so benchmarks compare SLICOT code, not BLAS tuning.
/// Reference: Req: SRS-VERIF-001, plans/20261218_172025_fortran-comparison-and-benchmark-harness.md
fn main() {
    let src = Path::new(env!("CARGO_MANIFEST_DIR")).join("../slicot/src");
    let out = PathBuf::from(std::env::var("OUT_DIR").unwrap());
    println!("cargo:rerun-if-changed={}", src.display());
    println!("cargo:rerun-if-env-changed=RLICOT_REF_CHECK_ONLY");
    if std::env::var_os("RLICOT_REF_CHECK_ONLY").is_some() {
        return; // type-check only (`cargo check`); linking will fail without libslicot.a
    }
    println!("cargo:rerun-if-env-changed=RLICOT_REF_SLICOT_LIB");
    if let Some(dir) = std::env::var_os("RLICOT_REF_SLICOT_LIB") {
        // Prebuilt libslicot.a (e.g. shared by parallel worktrees): link it, skip gfortran.
        let dir = PathBuf::from(dir);
        assert!(dir.join("libslicot.a").is_file(), "RLICOT_REF_SLICOT_LIB has no libslicot.a: {}", dir.display());
        link(&dir);
        return;
    }
    let fc = std::env::var("FC").unwrap_or_else(|_| "gfortran".into());
    if Command::new(&fc).arg("--version").output().is_err() {
        panic!("rlicot-ref needs a Fortran compiler: `{fc}` not found. Install gfortran or set FC.");
    }

    let files: Vec<PathBuf> = std::fs::read_dir(&src)
        .unwrap_or_else(|e| panic!("cannot read {}: {e}", src.display()))
        .filter_map(|e| e.ok().map(|e| e.path()))
        .filter(|p| p.extension().is_some_and(|x| x == "f"))
        .collect();
    let queue = Mutex::new(files.iter());
    let objs = Mutex::new(Vec::new());
    let threads = std::thread::available_parallelism().map_or(4, |n| n.get());
    std::thread::scope(|s| {
        for _ in 0..threads {
            s.spawn(|| loop {
                let Some(f) = queue.lock().unwrap().next() else { break };
                let obj = out.join(f.file_stem().unwrap()).with_extension("o");
                let st = Command::new(&fc)
                    .args(["-O2", "-fPIC", "-std=legacy", "-c"])
                    .arg(f).arg("-o").arg(&obj)
                    .status().unwrap();
                assert!(st.success(), "{fc} failed on {}", f.display());
                objs.lock().unwrap().push(obj);
            });
        }
    });

    let lib = out.join("libslicot.a");
    let _ = std::fs::remove_file(&lib);
    let st = Command::new("ar").arg("crs").arg(&lib).args(objs.into_inner().unwrap()).status().unwrap();
    assert!(st.success(), "ar failed building {}", lib.display());

    link(&out);
}

/// Link libslicot.a from `dir` plus the reference BLAS/LAPACK and gfortran runtimes.
fn link(dir: &Path) {
    println!("cargo:rustc-link-search=native={}", dir.display());
    println!("cargo:rustc-link-lib=static=slicot");
    // Versioned sonames: Debian/Ubuntu ship them with the runtime packages,
    // while the unversioned libblas.so/liblapack.so need the -dev packages.
    for lib in ["liblapack.so.3", "libblas.so.3", "libgfortran.so.5"] {
        println!("cargo:rustc-link-arg=-l:{lib}");
    }
}
