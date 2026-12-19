//! Comparison cases for group g19: sb04mr sb04mu sb04mw sb04my sb04nd sb04nv sb04nw sb04nx sb04ny.
//! Reference: plans/20261218_225420_fortran-cases-for-all-ported-routines.md

#[allow(unused_imports)]
use super::*;
use rlicot::s::sb04;

/// SB04ND/NX/NY: O(n^3) (or a dense 2m x 2m factor), so the largest size is 512.
const SYL_SIZES: &[usize] = &[8, 64, 256, 512];

pub const CASES: &[Case] = &[
    Case { name: "sb04mr", make: sb04mr_make, rust: sb04mr_rust, fortran: sb04mr_fortran, tol_k: 64.0, ..Case::DEFAULT },
    Case { name: "sb04mw", make: sb04mw_make, rust: sb04mw_rust, fortran: sb04mw_fortran, tol_k: 64.0, ..Case::DEFAULT },
    Case { name: "sb04mu", sizes: SYL_SIZES, make: sb04mu_make, rust: sb04mu_rust, fortran: sb04mu_fortran, tol_k: 64.0, ..Case::DEFAULT },
    Case { name: "sb04my", make: sb04my_make, rust: sb04my_rust, fortran: sb04my_fortran, tol_k: 64.0, ..Case::DEFAULT },
    Case { name: "sb04nd", sizes: SYL_SIZES, illegal: &[sb04nd_bad_a as fn() -> Problem], make: sb04nd_make, rust: sb04nd_rust, fortran: sb04nd_fortran, tol_k: 64.0, ..Case::DEFAULT },
    Case { name: "sb04nv", make: sb04nv_make, rust: sb04nv_rust, fortran: sb04nv_fortran, ..Case::DEFAULT },
    Case { name: "sb04nw", make: sb04nv_make, rust: sb04nw_rust, fortran: sb04nw_fortran, ..Case::DEFAULT },
    Case { name: "sb04nx", sizes: SYL_SIZES, make: sb04nx_make, rust: sb04nx_rust, fortran: sb04nx_fortran, tol_k: 64.0, ..Case::DEFAULT },
    Case { name: "sb04ny", sizes: SYL_SIZES, make: sb04ny_make, rust: sb04ny_rust, fortran: sb04ny_fortran, tol_k: 64.0, ..Case::DEFAULT },
];

// ---- Mode values. `sb04::AbSchr` and `sb04::Rc` are each defined twice in
// `rlicot::s::sb04` (sb04nv/sb04rv, sb04ny/sb04rx) and glob re-exported, so the
// names are ambiguous outside the crate. The value is built by its index and
// inferred from the parameter type: both enums are fieldless with two
// variants, declared as (A, B) and (Row, Column). ----

fn variant<T>(i: i32) -> T {
    assert_eq!(std::mem::size_of::<T>(), 1);
    let b = i as u8;
    assert!(b < 2);
    // SAFETY: T is a two-variant fieldless enum (see above) with default discriminants 0, 1.
    unsafe { std::mem::transmute_copy(&b) }
}

const ABSCHR: [u8; 2] = [b'A', b'B'];
const RC: [u8; 2] = [b'R', b'C'];

/// Hessenberg matrix (upper, or lower if `!upper`) with diagonal in [2, 3) and
/// off-diagonal entries in [-1/n, 1/n): by Gershgorin its eigenvalues have
/// real part >= 1, so shifted systems with lambda >= 1 stay well conditioned.
fn hess(rng: &mut SmallRng, n: usize, upper: bool) -> Mat<f64> {
    let s = 1.0 / n.max(1) as f64;
    let mut h = Mat::from_fn(n, n, |_, _| rng.random_range(-s..s));
    for j in 0..n {
        h[(j, j)] = rng.random_range(2.0..3.0);
        for i in j + 2..n {
            h[(i, j)] = 0.0;
        }
    }
    if upper { h } else { h.transpose().to_owned() }
}

/// Standardised real Schur matrix (upper, or lower if `!upper`), diagonal in [1, 2), with
/// a 2x2 block of complex eigenvalues wherever `blocks` says.
fn schur(rng: &mut SmallRng, n: usize, upper: bool, blocks: &[bool]) -> Mat<f64> {
    let s = 1.0 / n.max(1) as f64;
    let mut t = Mat::from_fn(n, n, |i, j| if i < j { rng.random_range(-s..s) } else { 0.0 });
    let mut j = 0;
    while j < n {
        let d = rng.random_range(1.0..2.0);
        t[(j, j)] = d;
        if j + 1 < n && blocks[j] {
            t[(j + 1, j + 1)] = d;
            t[(j, j + 1)] = rng.random_range(0.2..1.0);
            t[(j + 1, j)] = -rng.random_range(0.2..1.0);
            j += 2;
        } else {
            j += 1;
        }
    }
    if upper { t } else { t.transpose().to_owned() }
}

// ---- SB04MR / SB04MW: compact banded solve. mats = [D (len x 1), X (m x 1)]; ints = [m, ipr (0-based)...] ----
// Every entry of D is part of the matrix or the right-hand side, so a random D is a random system.
// Compared: the solution X (D[IPR[i]]) and IPR[0..m]; the rest of D is elimination scratch.

/// The Fortran solvers have no M = 0 quick return (they read IPR(0) and write out of
/// bounds), and their callers never pass 0, so the order is at least 1.
fn compact_make(n: usize, rng: &mut SmallRng, extra: usize) -> Problem {
    let n = n.max(1);
    let len = n * (n + 1) / 2 + extra * n;
    Problem { mats: vec![random_mat(rng, len.max(1), 1), Mat::zeros(n, 1)], ints: vec![n as i32], ..Default::default() }
}

fn sb04mr_make(n: usize, rng: &mut SmallRng) -> Problem {
    compact_make(n, rng, 3)
}

fn sb04mw_make(n: usize, rng: &mut SmallRng) -> Problem {
    compact_make(n, rng, 2)
}

fn compact_rust(p: &mut Problem, f: fn(usize, &mut [f64]) -> Result<Vec<usize>, rlicot::Error>) -> Status {
    let m = p.ints[0] as usize;
    let [d, x] = &mut p.mats[..] else { unreachable!() };
    let r = f(m, d.col_as_slice_mut(0));
    if let Ok(ipr) = &r {
        for i in 0..m {
            x[(i, 0)] = d[(ipr[i], 0)];
        }
        p.ints.truncate(1);
        p.ints.extend(ipr[..m].iter().map(|&i| i as i32));
    }
    Status::from_result(&r)
}

type CompactFn = unsafe extern "C" fn(*mut i32, *mut f64, *mut i32, *mut i32);

fn compact_fortran(p: &mut Problem, f: CompactFn) -> Status {
    let mut m = p.ints[0];
    let mu = m as usize;
    let [d, x] = &mut p.mats[..] else { unreachable!() };
    let mut ipr = vec![0i32; 2 * mu + 1];
    let mut info = 0;
    unsafe { f(&mut m, d.as_ptr_mut(), ipr.as_mut_ptr(), &mut info) };
    if info == 0 {
        for i in 0..mu {
            x[(i, 0)] = d[(ipr[i] as usize - 1, 0)];
        }
        p.ints.truncate(1);
        p.ints.extend(ipr[..mu].iter().map(|&i| i - 1));
    }
    Status::from_info(info)
}

fn sb04mr_rust(p: &mut Problem) -> Status {
    compact_rust(p, sb04::sb04mr)
}

fn sb04mr_fortran(p: &mut Problem) -> Status {
    compact_fortran(p, ffi::sb04mr_)
}

fn sb04mw_rust(p: &mut Problem) -> Status {
    compact_rust(p, sb04::sb04mw)
}

fn sb04mw_fortran(p: &mut Problem) -> Status {
    compact_fortran(p, ffi::sb04mw_)
}

// ---- SB04MU / SB04MY: one SB04MD step. mats = [A (m x m Hessenberg), B (k x k), C (m x k)]; ints = [ind (0-based)] ----
// Both: Rust ind (0-based) = Fortran IND - 1; MU updates columns ind-1 and ind.

/// M >= 1: M = 0 would reach SB04MR/SB04MW with order 0 (see `compact_make`); SB04MD never calls with M = 0.
fn step_make(n: usize, rng: &mut SmallRng, two: bool) -> Problem {
    let n = n.max(1);
    let k = 2 + n / 4;
    let ind = if two { rng.random_range(1..k) } else { rng.random_range(0..k) };
    let mut b = Mat::from_fn(k, k, |i, j| if i <= j { rng.random_range(-1.0..1.0) } else { 0.0 });
    if two {
        let d = rng.random_range(1.0..2.0);
        b[(ind - 1, ind - 1)] = d;
        b[(ind, ind)] = d;
        b[(ind - 1, ind)] = rng.random_range(0.2..1.0);
        b[(ind, ind - 1)] = -rng.random_range(0.2..1.0);
    } else {
        b[(ind, ind)] = rng.random_range(1.0..2.0);
    }
    Problem { mats: vec![hess(rng, n, true), b, random_mat(rng, n, k)], ints: vec![ind as i32], ..Default::default() }
}

fn sb04mu_make(n: usize, rng: &mut SmallRng) -> Problem {
    step_make(n, rng, true)
}

fn sb04my_make(n: usize, rng: &mut SmallRng) -> Problem {
    step_make(n, rng, false)
}

fn sb04mu_rust(p: &mut Problem) -> Status {
    let ind = p.ints[0] as usize;
    let [a, b, c] = &mut p.mats[..] else { unreachable!() };
    Status::from_result(&sb04::sb04mu(ind, a.as_ref(), b.as_ref(), c.as_mut()))
}

fn sb04my_rust(p: &mut Problem) -> Status {
    let ind = p.ints[0] as usize;
    let [a, b, c] = &mut p.mats[..] else { unreachable!() };
    Status::from_result(&sb04::sb04my(ind, a.as_ref(), b.as_ref(), c.as_mut()))
}

type StepFn = unsafe extern "C" fn(*mut i32, *mut i32, *mut i32, *mut f64, *mut i32, *mut f64, *mut i32, *mut f64, *mut i32, *mut f64, *mut i32, *mut i32);

fn step_fortran(p: &mut Problem, f: StepFn) -> Status {
    let mut ind = p.ints[0] + 1;
    let [a, b, c] = &mut p.mats[..] else { unreachable!() };
    let (mut n, mut m) = (dim(c.ncols()), dim(c.nrows()));
    let (mut lda, mut ldb, mut ldc, mut info) = (ld(a), ld(b), ld(c), 0);
    let mu = c.nrows() + 1;
    // SB04MU: D(2*M*M+7*M), IPR(4*M); SB04MY needs less.
    let mut d = vec![0.0; 2 * mu * mu + 7 * mu];
    let mut ipr = vec![0i32; 4 * mu];
    unsafe {
        f(&mut n, &mut m, &mut ind, a.as_ptr_mut(), &mut lda, b.as_ptr_mut(), &mut ldb, c.as_ptr_mut(), &mut ldc,
            d.as_mut_ptr(), ipr.as_mut_ptr(), &mut info);
    }
    Status::from_info(info)
}

fn sb04mu_fortran(p: &mut Problem) -> Status {
    step_fortran(p, ffi::sb04mu_)
}

fn sb04my_fortran(p: &mut Problem) -> Status {
    step_fortran(p, ffi::sb04my_)
}

// ---- SB04ND: AX + XB = C. mats = [A (n x n), B (m x m), C (n x m)]; ints = [abschu, ula, ulb] ----
// A and B have eigenvalues with real part >= 1 (see `hess`, `schur`), so the equation is well conditioned.

const ABSCHU: [(sb04::AbSchu, u8); 3] = [(sb04::AbSchu::A, b'A'), (sb04::AbSchu::B, b'B'), (sb04::AbSchu::S, b'S')];

fn sb04nd_make(n: usize, rng: &mut SmallRng) -> Problem {
    let ints = modes(rng, &[3, 2, 2]);
    let m = n / 2 + rng.random_range(0..3);
    let (a_schur, b_schur) = match ints[0] {
        0 => (true, false),
        1 => (false, true),
        _ => (true, true),
    };
    let mut make_mat = |k: usize, is_schur: bool, upper: bool| {
        if is_schur {
            let blocks: Vec<bool> = (0..k).map(|_| rng.random_bool(0.3)).collect();
            schur(rng, k, upper, &blocks)
        } else {
            hess(rng, k, upper)
        }
    };
    let a = make_mat(n, a_schur, ints[1] == 0);
    let b = make_mat(m, b_schur, ints[2] == 0);
    Problem { mats: vec![a, b, random_mat(rng, n, m)], ints, ..Default::default() }
}

fn sb04nd_rust(p: &mut Problem) -> Status {
    let (abschu, ula, ulb) = (pick(&ABSCHU, p.ints[0]).0, pick(&UPLO, p.ints[1]).0, pick(&UPLO, p.ints[2]).0);
    let [a, b, c] = &mut p.mats[..] else { unreachable!() };
    Status::from_result(&sb04::sb04nd(abschu, ula, ulb, a.as_ref(), b.as_ref(), c.as_mut(), 0.0))
}

fn sb04nd_fortran(p: &mut Problem) -> Status {
    let (abschu, ula, ulb) = (pick(&ABSCHU, p.ints[0]).1, pick(&UPLO, p.ints[1]).1, pick(&UPLO, p.ints[2]).1);
    let [a, b, c] = &mut p.mats[..] else { unreachable!() };
    let (mut n, mut m) = (dim(c.nrows()), dim(c.ncols()));
    let (mut lda, mut ldb, mut ldc, mut info) = (ld(a), ld(b), ld(c), 0);
    let mx = c.nrows().max(c.ncols());
    let mut ldwork = dim(2 * mx * (4 + 2 * mx)).max(1);
    let mut dwork = vec![0.0; ldwork as usize];
    let mut iwork = vec![0i32; 2 * mx + 1];
    let mut tol = 0.0;
    unsafe {
        ffi::sb04nd_(&abschu, &ula, &ulb, &mut n, &mut m, a.as_ptr_mut(), &mut lda, b.as_ptr_mut(), &mut ldb,
            c.as_ptr_mut(), &mut ldc, &mut tol, iwork.as_mut_ptr(), dwork.as_mut_ptr(), &mut ldwork, &mut info, 1, 1, 1);
    }
    Status::from_info(info)
}

/// A is 8 x 8 but C has 9 rows: Rust "A", Fortran LDA < N (INFO = -7).
fn sb04nd_bad_a() -> Problem {
    Problem { mats: vec![ones(SHORT, SHORT), ones(BAD_N, BAD_N), ones(BAD_N, BAD_N)], ints: vec![0, 0, 0], ..Default::default() }
}

// ---- SB04NV / SB04NW: right-hand sides for SB04NX / SB04NY.
// mats = [C (n x m), AB (k x k Hessenberg), D (out)]; ints = [abschr, ul, indx (0-based)] ----

fn sb04nv_make(n: usize, rng: &mut SmallRng) -> Problem {
    let ints0 = modes(rng, &[2, 2]);
    let (rows, cols) = (n, n / 2 + 2);
    let k = if ints0[0] == 1 { cols } else { rows.max(2) };
    let rows = if ints0[0] == 1 { rows } else { k };
    let indx = rng.random_range(0..k - 1) as i32;
    let ab = hess(rng, k, ints0[1] == 0);
    let dlen = 2 * if ints0[0] == 1 { rows } else { cols };
    Problem {
        mats: vec![random_mat(rng, rows, cols), ab, Mat::zeros(dlen, 1)],
        ints: vec![ints0[0], ints0[1], indx],
        ..Default::default()
    }
}

fn sb04nv_rust(p: &mut Problem) -> Status {
    let (abschr, ul, indx) = (variant(p.ints[0]), pick(&UPLO, p.ints[1]).0, p.ints[2] as usize);
    let [c, ab, d] = &mut p.mats[..] else { unreachable!() };
    let r = sb04::sb04nv(abschr, ul, c.as_ref(), indx, ab.as_ref());
    if let Ok(v) = &r {
        d.col_as_slice_mut(0).copy_from_slice(v);
    }
    Status::from_result(&r)
}

fn sb04nw_rust(p: &mut Problem) -> Status {
    let (abschr, ul, indx) = (variant(p.ints[0]), pick(&UPLO, p.ints[1]).0, p.ints[2] as usize);
    let [c, ab, d] = &mut p.mats[..] else { unreachable!() };
    let r = sb04::sb04nw(abschr, ul, c.as_ref(), indx, ab.as_ref());
    if let Ok(v) = &r {
        *d = Mat::from_fn(v.nrows(), 1, |i, _| v[i]);
    }
    Status::from_result(&r)
}

type RhsFn = unsafe extern "C" fn(*const u8, *const u8, *mut i32, *mut i32, *mut f64, *mut i32, *mut i32, *mut f64, *mut i32, *mut f64, usize, usize);

fn rhs_fortran(p: &mut Problem, f: RhsFn, two: bool) -> Status {
    let (abschr, ul, mut indx) = (ABSCHR[p.ints[0] as usize], pick(&UPLO, p.ints[1]).1, p.ints[2] + 1);
    let [c, ab, d] = &mut p.mats[..] else { unreachable!() };
    let (mut n, mut m, mut ldc, mut ldab) = (dim(c.nrows()), dim(c.ncols()), ld(c), ld(ab));
    let len = if abschr == b'B' { c.nrows() } else { c.ncols() };
    let mut out = vec![0.0; 2 * len + 1];
    unsafe { f(&abschr, &ul, &mut n, &mut m, c.as_ptr_mut(), &mut ldc, &mut indx, ab.as_ptr_mut(), &mut ldab, out.as_mut_ptr(), 1, 1) };
    let len = if two { 2 * len } else { len };
    *d = Mat::from_fn(len, 1, |i, _| out[i]);
    Status::Ok
}

fn sb04nv_fortran(p: &mut Problem) -> Status {
    rhs_fortran(p, ffi::sb04nv_, true)
}

fn sb04nw_fortran(p: &mut Problem) -> Status {
    rhs_fortran(p, ffi::sb04nw_, false)
}

// ---- SB04NX / SB04NY: shifted Hessenberg solves.
// mats = [A (m x m Hessenberg), D (2m or m x 1)]; scalars = [lambda1..4 (NX) or lambda (NY), tol]; ints = [rc, ul] ----
// One input in eight uses tol = 2 (> any reciprocal condition number), so INFO = 1 is exercised.

fn tol_of(rng: &mut SmallRng) -> f64 {
    if rng.random_bool(0.125) { 2.0 } else { f64::EPSILON }
}

fn sb04nx_make(n: usize, rng: &mut SmallRng) -> Problem {
    let ints = modes(rng, &[2, 2]);
    let l = rng.random_range(1.0..2.0);
    let scalars = vec![l, rng.random_range(0.2..1.0), -rng.random_range(0.2..1.0), l, tol_of(rng)];
    Problem { mats: vec![hess(rng, n, ints[1] == 0), random_mat(rng, 2 * n, 1)], scalars, ints }
}

fn sb04ny_make(n: usize, rng: &mut SmallRng) -> Problem {
    let ints = modes(rng, &[2, 2]);
    let scalars = vec![rng.random_range(1.0..2.0), tol_of(rng)];
    Problem { mats: vec![hess(rng, n, ints[1] == 0), random_mat(rng, n, 1)], scalars, ints }
}

fn sb04nx_rust(p: &mut Problem) -> Status {
    let (rc, ul) = (variant(p.ints[0]), pick(&UPLO, p.ints[1]).0);
    let [l1, l2, l3, l4, tol] = p.scalars[..] else { unreachable!() };
    let [a, d] = &mut p.mats[..] else { unreachable!() };
    Status::from_result(&sb04::sb04nx(rc, ul, a.as_ref(), l1, l2, l3, l4, d.col_mut(0), tol))
}

fn sb04ny_rust(p: &mut Problem) -> Status {
    let (rc, ul) = (variant(p.ints[0]), pick(&UPLO, p.ints[1]).0);
    let [lambda, tol] = p.scalars[..] else { unreachable!() };
    let [a, d] = &mut p.mats[..] else { unreachable!() };
    Status::from_result(&sb04::sb04ny(rc, ul, a.as_ref(), lambda, d.col_mut(0), tol))
}

fn sb04nx_fortran(p: &mut Problem) -> Status {
    let (rc, ul) = (RC[p.ints[0] as usize], pick(&UPLO, p.ints[1]).1);
    let [mut l1, mut l2, mut l3, mut l4, mut tol] = p.scalars[..] else { unreachable!() };
    let [a, d] = &mut p.mats[..] else { unreachable!() };
    let (mut m, mut lda, mut info) = (dim(a.nrows()), ld(a), 0);
    let m2 = (2 * a.nrows()).max(1);
    let mut lddwor = dim(m2);
    let mut dwork = vec![0.0; m2 * (m2 + 3)];
    let mut iwork = vec![0i32; m2];
    unsafe {
        ffi::sb04nx_(&rc, &ul, &mut m, a.as_ptr_mut(), &mut lda, &mut l1, &mut l2, &mut l3, &mut l4, d.as_ptr_mut(),
            &mut tol, iwork.as_mut_ptr(), dwork.as_mut_ptr(), &mut lddwor, &mut info, 1, 1);
    }
    Status::from_info(info)
}

fn sb04ny_fortran(p: &mut Problem) -> Status {
    let (rc, ul) = (RC[p.ints[0] as usize], pick(&UPLO, p.ints[1]).1);
    let [mut lambda, mut tol] = p.scalars[..] else { unreachable!() };
    let [a, d] = &mut p.mats[..] else { unreachable!() };
    let (mut m, mut lda, mut info) = (dim(a.nrows()), ld(a), 0);
    let mm = a.nrows().max(1);
    let mut lddwor = dim(mm);
    let mut dwork = vec![0.0; mm * (mm + 3)];
    let mut iwork = vec![0i32; mm];
    unsafe {
        ffi::sb04ny_(&rc, &ul, &mut m, a.as_ptr_mut(), &mut lda, &mut lambda, d.as_ptr_mut(), &mut tol,
            iwork.as_mut_ptr(), dwork.as_mut_ptr(), &mut lddwor, &mut info, 1, 1);
    }
    Status::from_info(info)
}
