//! rlicot-ref: verification of RLICOT against the Fortran SLICOT reference.
//!
//! Each ported routine gets one [`Case`] in [`cases::all()`]. The comparison
//! test (`tests/compare.rs`), the benchmarks (`benches/rust_vs_fortran.rs`)
//! and the coverage check (`tests/coverage.rs`) all iterate that one list, so
//! adding a routine means writing one adapter.

pub mod cases;
pub mod ffi;

use faer::Mat;
use rand::rngs::SmallRng;
use rand::{Rng, SeedableRng};
use rlicot::Error;

/// Inputs and outputs of one call: matrices and scalars, compared entry by entry.
#[derive(Clone, Debug, Default)]
pub struct Problem {
    pub mats: Vec<Mat<f64>>,
    pub scalars: Vec<f64>,
    pub ints: Vec<i32>,
}

/// Outcome of a call, normalised across Rust `Result` and Fortran `INFO`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Status {
    Ok,
    IllegalArgument,
    Computation(i32),
}

impl Status {
    pub fn from_info(info: i32) -> Self {
        match info {
            0 => Status::Ok,
            i if i < 0 => Status::IllegalArgument,
            i => Status::Computation(i),
        }
    }

    pub fn from_result<T>(r: &Result<T, Error>) -> Self {
        match r {
            Ok(_) => Status::Ok,
            Err(Error::IllegalArgument(_)) => Status::IllegalArgument,
            Err(Error::Computation { info, .. }) => Status::Computation(*info),
        }
    }
}

/// Purpose: Describe one routine once, for comparison, benchmarking and coverage.
/// Rationale: Function pointers keep each adapter a few plain functions with no trait boilerplate.
/// Assumptions: `rust` and `fortran` mutate the Problem in place and leave all outputs in it.
/// Constraints: `make` must be deterministic in (n, rng) so both sides see identical inputs.
/// Reference: Req: SRS-VERIF-001, plans/20261218_172025_fortran-comparison-and-benchmark-harness.md
/// Reference: Req: SRS-VERIF-002, plans/20261218_172025_fortran-comparison-and-benchmark-harness.md
pub struct Case {
    /// Public Rust function name, e.g. `mb01td` or `ma02dd_pack`.
    pub name: &'static str,
    /// Problem sizes for the benchmarks.
    pub sizes: &'static [usize],
    /// Error-bound multiplier `k` in `k * n * eps * scale`.
    pub tol_k: f64,
    /// Require bitwise-equal outputs instead of the norm bound.
    pub bitwise: bool,
    pub make: fn(n: usize, rng: &mut SmallRng) -> Problem,
    /// Inputs that both sides must reject (`INFO < 0` / `IllegalArgument`).
    pub illegal: &'static [fn() -> Problem],
    pub rust: fn(&mut Problem) -> Status,
    pub fortran: fn(&mut Problem) -> Status,
    /// Zero the output entries the routine leaves unspecified, before comparison only.
    pub clean: fn(&mut Problem),
    /// A diagnosed Rust/Fortran disagreement not yet fixed in the port. The comparison
    /// skips the case and prints this note; the benchmark and coverage still include it.
    pub known_mismatch: Option<&'static str>,
}

impl Case {
    /// Base for `..Case::DEFAULT` in the registry.
    pub const DEFAULT: Case = Case {
        name: "",
        sizes: BENCH_SIZES,
        tol_k: 8.0,
        bitwise: false,
        make: |_, _| Problem::default(),
        illegal: &[],
        rust: |_| Status::Ok,
        fortran: |_| Status::Ok,
        clean: |_| {},
        known_mismatch: None,
    };
}

/// Purpose: Mask outputs that are defined only on a band, e.g. one triangle of a symmetric result.
/// Rationale: Routines may leave arbitrary values outside the documented output part; comparing them would report false mismatches.
/// Reference: Req: SRS-VERIF-001, plans/20261218_172025_fortran-comparison-and-benchmark-harness.md
pub fn keep_band(a: &mut Mat<f64>, below: usize, above: usize) {
    for j in 0..a.ncols() {
        for i in 0..a.nrows() {
            if i > j + below || j > i + above {
                a[(i, j)] = 0.0;
            }
        }
    }
}

/// Keep the upper (`upper`) or lower triangle, diagonal included.
pub fn keep_triangle(a: &mut Mat<f64>, upper: bool) {
    let big = a.nrows().max(a.ncols());
    if upper { keep_band(a, 0, big) } else { keep_band(a, big, 0) }
}

/// Fortran mode character from a choice index stored in `Problem::ints`.
pub fn pick<T: Copy>(table: &[(T, u8)], i: i32) -> (T, u8) {
    table[i as usize]
}

pub const BENCH_SIZES: &[usize] = &[8, 64, 256, 1024];
pub const SCALAR_SIZES: &[usize] = &[1];

pub fn rng(seed: u64) -> SmallRng {
    SmallRng::seed_from_u64(seed)
}

/// Uniform entries in [-1, 1).
pub fn random_mat(rng: &mut SmallRng, m: usize, n: usize) -> Mat<f64> {
    Mat::from_fn(m, n, |_, _| rng.random_range(-1.0..1.0))
}

/// Fortran leading dimension of a faer matrix, as the FFI expects it.
pub fn ld(a: &Mat<f64>) -> i32 {
    a.col_stride().max(1) as i32
}

pub fn dim(x: usize) -> i32 {
    i32::try_from(x).expect("dimension exceeds Fortran INTEGER")
}

/// Compare two outputs of `case` for a problem of size `n`. Returns a description of the first mismatch.
pub fn compare(case: &Case, n: usize, rust: &Problem, fortran: &Problem) -> Result<(), String> {
    if rust.mats.len() != fortran.mats.len() || rust.scalars.len() != fortran.scalars.len() {
        return Err("output arity differs".into());
    }
    if rust.ints != fortran.ints {
        return Err(format!("integer outputs differ: {:?} vs {:?}", rust.ints, fortran.ints));
    }
    let tol = |scale: f64| case.tol_k * (n.max(1) as f64) * f64::EPSILON * scale.max(1.0);
    for (i, (r, f)) in rust.mats.iter().zip(&fortran.mats).enumerate() {
        if r.shape() != f.shape() {
            return Err(format!("matrix {i}: shape {:?} vs {:?}", r.shape(), f.shape()));
        }
        let mut diff = 0.0f64;
        let mut scale = 0.0f64;
        for j in 0..f.ncols() {
            for i in 0..f.nrows() {
                let (x, y) = (r[(i, j)], f[(i, j)]);
                if y.is_finite() {
                    scale = scale.max(y.abs());
                }
                diff = diff.max(entry_diff(x, y));
            }
        }
        let bound = if case.bitwise { 0.0 } else { tol(scale) };
        if diff.is_nan() || diff > bound {
            return Err(format!("matrix {i}: max |rust - fortran| = {diff:e} > {bound:e}"));
        }
    }
    for (i, (r, f)) in rust.scalars.iter().zip(&fortran.scalars).enumerate() {
        let bound = if case.bitwise { 0.0 } else { tol(if f.is_finite() { f.abs() } else { 0.0 }) };
        if !(entry_diff(*r, *f) <= bound) {
            return Err(format!("scalar {i}: {r:e} vs {f:e} (bound {bound:e})"));
        }
    }
    Ok(())
}

/// Purpose: Put every 2x2 block of the leading `nq` x `nq` real Schur form `a` in one orientation, |a(i,i+1)| >= |a(i+1,i)|.
/// Rationale: A standardized block [[x,b],[c,x]] and its 90-degree rotation [[x,-c],[-b,x]] are both valid
/// real Schur forms (DLANV2 fixes the equal diagonal, not this rotation), so Rust (faer) and LAPACK Schur
/// paths can return either. The rotation Z = [[0,1],[-1,0]] is an orthogonal state change, applied as
/// A <- Z'AZ, rows of `rows` <- Z'(.), columns of `cols` <- (.)Z, so the system stays equivalent.
/// Assumptions: `rows` matrices have the state index on rows, `cols` on columns, both at least `nq` long.
/// Reference: Req: SRS-VERIF-001, plans/20261219_194558_debug-mb04vd-mb04ty-sb08cd.md
pub fn canon_schur_blocks(a: &mut Mat<f64>, nq: usize, rows: &mut [&mut Mat<f64>], cols: &mut [&mut Mat<f64>]) {
    let mut i = 0;
    while i + 1 < nq {
        if a[(i + 1, i)] == 0.0 {
            i += 1;
            continue;
        }
        if a[(i, i + 1)].abs() < a[(i + 1, i)].abs() {
            // Z'M on rows i, i+1: new row i = -row(i+1), new row i+1 = row i.
            let rot_rows = |m: &mut Mat<f64>| {
                for j in 0..m.ncols() {
                    let (r0, r1) = (m[(i, j)], m[(i + 1, j)]);
                    m[(i, j)] = -r1;
                    m[(i + 1, j)] = r0;
                }
            };
            // MZ on columns i, i+1: new col i = col(i+1), new col i+1 = -col i.
            let rot_cols = |m: &mut Mat<f64>| {
                for r in 0..m.nrows() {
                    let (c0, c1) = (m[(r, i)], m[(r, i + 1)]);
                    m[(r, i)] = c1;
                    m[(r, i + 1)] = -c0;
                }
            };
            rot_rows(a);
            rot_cols(a);
            rows.iter_mut().for_each(|m| rot_rows(m));
            cols.iter_mut().for_each(|m| rot_cols(m));
        }
        i += 2;
    }
}

/// Purpose: Observed relative error of `rust` against `fortran`: the largest max|r - f| / max(max|f|, 1) over all real outputs.
/// Rationale: `compare` only says pass or fail; the report needs the actual figure, on the same scale.
/// Assumptions: Integer outputs are excluded; they are compared exactly by `compare`.
/// Constraints: Returns infinity when output arity or shapes differ or a non-finite value disagrees.
/// Reference: Req: SRS-VERIF-001, plans/20261219_193143_relative-error-report.md
pub fn rel_error(rust: &Problem, fortran: &Problem) -> f64 {
    if rust.mats.len() != fortran.mats.len() || rust.scalars.len() != fortran.scalars.len() {
        return f64::INFINITY;
    }
    let mut worst = 0.0f64;
    for (r, f) in rust.mats.iter().zip(&fortran.mats) {
        if r.shape() != f.shape() {
            return f64::INFINITY;
        }
        let (mut diff, mut scale) = (0.0f64, 0.0f64);
        for j in 0..f.ncols() {
            for i in 0..f.nrows() {
                let (x, y) = (r[(i, j)], f[(i, j)]);
                if y.is_finite() {
                    scale = scale.max(y.abs());
                }
                diff = diff.max(entry_diff(x, y));
            }
        }
        worst = worst.max(diff / scale.max(1.0));
    }
    for (r, f) in rust.scalars.iter().zip(&fortran.scalars) {
        let scale = if f.is_finite() { f.abs() } else { 0.0 };
        worst = worst.max(entry_diff(*r, *f) / scale.max(1.0));
    }
    worst
}

/// Purpose: Replace the reference LAPACK XERBLA, which prints and STOPs the process on INFO < 0.
/// Rationale: The illegal-argument comparison needs the Fortran routine to return its INFO to the caller.
/// Assumptions: A symbol defined in the test executable takes precedence over liblapack's for both static and dynamic references.
/// Constraints: Must keep the gfortran ABI: name by pointer, INFO by pointer, hidden name length.
/// Reference: Req: SRS-VERIF-001, plans/20261218_172025_fortran-comparison-and-benchmark-harness.md
#[unsafe(no_mangle)]
pub extern "C" fn xerbla_(_srname: *const u8, _info: *const i32, _srname_len: usize) {}

/// Purpose: Distance between two output entries that treats identical non-finite values as equal.
/// Rationale: Over- or underflow that both implementations reproduce (inf, NaN) is agreement, not a mismatch.
/// Reference: Req: SRS-VERIF-001, plans/20261218_172025_fortran-comparison-and-benchmark-harness.md
fn entry_diff(x: f64, y: f64) -> f64 {
    if x == y || (x.is_nan() && y.is_nan()) {
        0.0
    } else if x.is_finite() && y.is_finite() {
        (x - y).abs()
    } else {
        f64::INFINITY
    }
}
