//! Comparison cases for group g20: sb04px sb04py sb04qr sb04qu sb04qy sb04rv sb04rw sb04rx sb04ry.
//! Reference: plans/20261218_225420_fortran-cases-for-all-ported-routines.md

#[allow(unused_imports)]
use super::*;
use crate::keep_band;
use rlicot::s::sb04;

/// Purpose: Registry entries for the SB04P*, SB04Q* and SB04R* building blocks.
/// Reference: Req: SRS-VERIF-001, plans/20261218_225420_fortran-cases-for-all-ported-routines.md
pub const CASES: &[Case] = &[
    Case { name: "sb04px", sizes: SCALAR_SIZES, make: sb04px_make, rust: sb04px_rust, fortran: sb04px_fortran, clean: sb04px_clean, ..Case::DEFAULT },
    Case { name: "sb04py", sizes: SB04_SIZES, tol_k: 64.0, make: sb04py_make, illegal: &[sb04py_bad_isgn], rust: sb04py_rust_any, fortran: sb04py_fortran, clean: sb04py_clean, ..Case::DEFAULT },
    Case { name: "sb04qr", make: sb04qr_make, rust: sb04qr_rust, fortran: sb04qr_fortran, ..Case::DEFAULT },
    Case { name: "sb04qu", sizes: SB04_SIZES, tol_k: 64.0, make: sb04qu_make, rust: sb04qu_rust, fortran: sb04qu_fortran, clean: sb04q_clean, ..Case::DEFAULT },
    Case { name: "sb04qy", sizes: SB04_SIZES, tol_k: 64.0, make: sb04qy_make, rust: sb04qy_rust, fortran: sb04qy_fortran, clean: sb04q_clean, ..Case::DEFAULT },
    Case { name: "sb04rv", make: sb04rv_make, rust: sb04rv_rust, fortran: sb04rv_fortran, clean: sb04r_rhs_clean, ..Case::DEFAULT },
    Case { name: "sb04rw", make: sb04rw_make, rust: sb04rw_rust, fortran: sb04rw_fortran, clean: sb04r_rhs_clean, ..Case::DEFAULT },
    Case { name: "sb04rx", sizes: RX_SIZES, tol_k: 64.0, make: sb04rx_make, rust: sb04rx_rust, fortran: sb04rx_fortran, clean: sb04r_solve_clean, ..Case::DEFAULT },
    Case { name: "sb04ry", tol_k: 64.0, make: sb04ry_make, rust: sb04ry_rust, fortran: sb04ry_fortran, clean: sb04r_solve_clean, ..Case::DEFAULT },
];

/// O(n^3) solvers: keep the largest benchmark well under a second.
const SB04_SIZES: &[usize] = &[8, 64, 256];

/// SB04RX works on a 2n x 2n matrix.
const RX_SIZES: &[usize] = &[8, 64, 256, 512];

const ISGN: [i32; 2] = [1, -1];

/// Status for a routine whose Fortran INFO = 1 is a "perturbed" warning the port returns as a flag.
fn warn_status(perturbed: bool) -> Status {
    if perturbed { Status::Computation(1) } else { Status::Ok }
}

/// Random matrix scaled by `s`.
fn scaled(rng: &mut SmallRng, m: usize, n: usize, s: f64) -> Mat<f64> {
    let mut a = random_mat(rng, m, n);
    for j in 0..n {
        for i in 0..m {
            a[(i, j)] *= s;
        }
    }
    a
}

// ---- SB04PX: 1x1/2x2 op(TL) X op(TR) + isgn X = scale B. mats = [TL, TR, B, X]; ints = [tranl, tranr, isgn]; scalars = [scale, xnorm] ----

fn sb04px_make(_: usize, rng: &mut SmallRng) -> Problem {
    let (n1, n2) = (rng.random_range(1..=2), rng.random_range(1..=2));
    let mats = vec![random_mat(rng, n1, n1), random_mat(rng, n2, n2), random_mat(rng, n1, n2), Mat::zeros(n1, n2)];
    Problem { mats, scalars: vec![0.0, 0.0], ints: modes(rng, &[2, 2, 2]) }
}

fn sb04px_rust(p: &mut Problem) -> Status {
    let (tl, tr, isgn) = (p.ints[0] == 1, p.ints[1] == 1, ISGN[p.ints[2] as usize]);
    let [l, r, b, x] = mats_of(p) else { unreachable!() };
    let res = sb04::sb04px(tl, tr, isgn, l.as_ref(), r.as_ref(), b.as_ref(), x.as_mut());
    let st = Status::from_result(&res);
    if let Ok(o) = res {
        p.scalars = vec![o.scale, o.xnorm];
        return warn_status(o.perturbed);
    }
    st
}

fn sb04px_fortran(p: &mut Problem) -> Status {
    let (mut tl, mut tr, mut isgn) = (p.ints[0], p.ints[1], ISGN[p.ints[2] as usize]);
    let [l, r, b, x] = mats_of(p) else { unreachable!() };
    let (mut n1, mut n2) = (dim(l.nrows()), dim(r.nrows()));
    let (mut ldl, mut ldr, mut ldb, mut ldx) = (ld(l), ld(r), ld(b), ld(x));
    let (mut scale, mut xnorm, mut info) = (0.0, 0.0, 0);
    unsafe {
        ffi::sb04px_(&mut tl, &mut tr, &mut isgn, &mut n1, &mut n2, l.as_ptr_mut(), &mut ldl, r.as_ptr_mut(), &mut ldr,
            b.as_ptr_mut(), &mut ldb, &mut scale, x.as_ptr_mut(), &mut ldx, &mut xnorm, &mut info);
    }
    p.scalars = vec![scale, xnorm];
    Status::from_info(info)
}

/// Only X, SCALE and XNORM are outputs.
fn sb04px_clean(p: &mut Problem) {
    p.mats.drain(0..3);
}

// ---- SB04PY: op(A) X op(B) + isgn X = scale C, A and B in Schur canonical form. mats = [A, B, C]; ints = [trana, tranb, isgn]; scalars = [scale] ----

/// Purpose: An n x n upper quasi-triangular matrix in Schur canonical form with spectral radius below 0.9.
/// Rationale: SB04PY assumes standardised 2x2 blocks (equal diagonal, off-diagonals of opposite sign); keeping
/// all eigenvalues inside |z| < 0.9 keeps A and -isgn*B away from reciprocal eigenvalues, so the solution is well conditioned.
fn schur_form(rng: &mut SmallRng, n: usize) -> Mat<f64> {
    let mut a = scaled(rng, n, n, 0.5 / (n as f64).sqrt());
    keep_triangle(&mut a, true);
    let mut j = 0;
    while j < n {
        if j + 1 < n && rng.random_bool(0.4) {
            let (re, p, q) = (rng.random_range(-0.6..0.6), rng.random_range(0.05..0.5), rng.random_range(0.05..0.5));
            let s = if rng.random_bool(0.5) { 1.0 } else { -1.0 };
            a[(j, j)] = re;
            a[(j + 1, j + 1)] = re;
            a[(j, j + 1)] = s * p;
            a[(j + 1, j)] = -s * q;
            j += 2;
        } else {
            a[(j, j)] = rng.random_range(-0.85..0.85);
            j += 1;
        }
    }
    a
}

fn sb04py_make(n: usize, rng: &mut SmallRng) -> Problem {
    let m = n + rng.random_range(0..3);
    let mats = vec![schur_form(rng, m), schur_form(rng, n), random_mat(rng, m, n)];
    Problem { mats, scalars: vec![0.0], ints: modes(rng, &[2, 2, 2]) }
}

fn sb04py_rust(p: &mut Problem) -> Status {
    let (ta, tb, isgn) = (pick(&TRANS, p.ints[0]).0, pick(&TRANS, p.ints[1]).0, ISGN[p.ints[2] as usize]);
    let [a, b, c] = mats_of(p) else { unreachable!() };
    let res = sb04::sb04py(ta, tb, isgn, a.as_ref(), b.as_ref(), c.as_mut());
    let st = Status::from_result(&res);
    if let Ok(o) = res {
        p.scalars = vec![o.scale];
        return warn_status(o.perturbed);
    }
    st
}

fn sb04py_fortran(p: &mut Problem) -> Status {
    let (ta, tb, mut isgn) = (pick(&TRANS, p.ints[0]).1, pick(&TRANS, p.ints[1]).1, ISGN[p.ints[2] as usize]);
    if p.ints.len() > 3 {
        isgn = p.ints[3];
    }
    let [a, b, c] = mats_of(p) else { unreachable!() };
    let (mut m, mut n) = (dim(a.nrows()), dim(b.nrows()));
    let (mut lda, mut ldb, mut ldc, mut scale, mut info) = (ld(a), ld(b), ld(c), 0.0, 0);
    let mut dwork = vec![0.0; 2 * a.nrows().max(1)];
    unsafe {
        ffi::sb04py_(&ta, &tb, &mut isgn, &mut m, &mut n, a.as_ptr_mut(), &mut lda, b.as_ptr_mut(), &mut ldb,
            c.as_ptr_mut(), &mut ldc, &mut scale, dwork.as_mut_ptr(), &mut info, 1, 1);
    }
    p.scalars = vec![scale];
    Status::from_info(info)
}

/// Rust side of the illegal ISGN case: ints[3] overrides the ISGN table.
fn sb04py_rust_any(p: &mut Problem) -> Status {
    if p.ints.len() > 3 {
        let [a, b, c] = mats_of(p) else { unreachable!() };
        return Status::from_result(&sb04::sb04py(Trans::No, Trans::No, 0, a.as_ref(), b.as_ref(), c.as_mut()));
    }
    sb04py_rust(p)
}

fn sb04py_bad_isgn() -> Problem {
    Problem { mats: vec![Mat::identity(2, 2), Mat::identity(2, 2), Mat::zeros(2, 2)], scalars: vec![0.0], ints: vec![0, 0, 0, 0] }
}

/// Only C (the solution X) and SCALE are outputs.
fn sb04py_clean(p: &mut Problem) {
    p.mats.drain(0..2);
}

// ---- SB04QR: compact order-m system (m even). mats = [D (len x 1)]; ints = [m] then IPR (1-based, first m) ----

/// Purpose: Fill D in the row-wise compact layout SB04QU builds: rows 1-4 hold m entries, each
/// later pair of rows two fewer, right-aligned; the right-hand side starts at m*m/2 + 3*m.
/// Rationale: A unit diagonal plus small off-diagonal entries keeps the system well conditioned.
fn sb04qr_make(n: usize, rng: &mut SmallRng) -> Problem {
    let m = 2 * (n / 2).max(1);
    let mut d = Mat::zeros(m * m / 2 + 4 * m, 1);
    let s = 0.3 / (m as f64).sqrt();
    let (mut start, mut len) = (0, m);
    for i in 1..=m {
        let first_col = m - len + 1;
        for k in 0..len {
            d[(start + k, 0)] = rng.random_range(-s..s);
        }
        d[(start + i - first_col, 0)] += 1.0;
        start += len;
        if i >= 4 && i % 2 == 0 {
            len -= 2;
        }
    }
    let rhs = m * m / 2 + 3 * m;
    for k in 0..m {
        d[(rhs + k, 0)] = rng.random_range(-1.0..1.0);
    }
    Problem { mats: vec![d], ints: vec![m as i32], ..Default::default() }
}

/// Replace D by the solution vector x_i = D(IPR(i)) and record IPR (1-based) in ints.
fn sb04qr_finish(p: &mut Problem, ipr1: &[i32]) {
    let m = p.ints[0] as usize;
    let x = Mat::from_fn(m, 1, |i, _| p.mats[0][(ipr1[i] as usize - 1, 0)]);
    p.mats[0] = x;
    p.ints.extend_from_slice(&ipr1[..m]);
}

fn sb04qr_rust(p: &mut Problem) -> Status {
    let m = p.ints[0] as usize;
    let res = sb04::sb04qr(m, p.mats[0].col_as_slice_mut(0));
    let st = Status::from_result(&res);
    if let Ok(ipr) = res {
        let ipr1: Vec<i32> = ipr.iter().map(|&k| k as i32 + 1).collect();
        sb04qr_finish(p, &ipr1);
    }
    st
}

fn sb04qr_fortran(p: &mut Problem) -> Status {
    let mut m = p.ints[0];
    let mut ipr = vec![0i32; 2 * m.max(1) as usize];
    let mut info = 0;
    unsafe { ffi::sb04qr_(&mut m, p.mats[0].as_ptr_mut(), ipr.as_mut_ptr(), &mut info) };
    if info == 0 {
        sb04qr_finish(p, &ipr);
    }
    Status::from_info(info)
}

// ---- SB04QU / SB04QY: columns of X + A X B' = C. mats = [A (m x m Hessenberg), B (n x n), C]; ints = [ind (1-based)] ----

/// Purpose: Inputs for SB04QU (`pair`) or SB04QY.
/// Rationale: A and B are scaled to norm about 0.5 so I + kron(B block, A) is well conditioned.
/// Only the Hessenberg part of A is referenced; the rest is zeroed.
fn sb04q_make(n: usize, rng: &mut SmallRng, pair: bool) -> Problem {
    // M = 0 makes the Fortran SB04MW/SB04QR solve index outside D, so A is at least 1 x 1.
    let (m, n) = (n.max(1), n.max(2));
    let mut a = scaled(rng, m, m, 0.5 / (m as f64).sqrt());
    keep_band(&mut a, 1, m);
    let b = scaled(rng, n, n, 0.5 / (n as f64).sqrt());
    let lo = if pair { 2 } else { 1 };
    let ind = rng.random_range(lo..=n) as i32;
    Problem { mats: vec![a, b, random_mat(rng, m, n)], ints: vec![ind], ..Default::default() }
}

fn sb04qu_make(n: usize, rng: &mut SmallRng) -> Problem {
    sb04q_make(n, rng, true)
}

fn sb04qy_make(n: usize, rng: &mut SmallRng) -> Problem {
    sb04q_make(n, rng, false)
}

fn sb04qu_rust(p: &mut Problem) -> Status {
    let ind = p.ints[0] as usize;
    let [a, b, c] = mats_of(p) else { unreachable!() };
    Status::from_result(&sb04::sb04qu(ind, a.as_ref(), b.as_ref(), c.as_mut()))
}

fn sb04qy_rust(p: &mut Problem) -> Status {
    let ind = p.ints[0] as usize;
    let [a, b, c] = mats_of(p) else { unreachable!() };
    Status::from_result(&sb04::sb04qy(ind, a.as_ref(), b.as_ref(), c.as_mut()))
}

type Sb04qFn = unsafe extern "C" fn(*mut i32, *mut i32, *mut i32, *mut f64, *mut i32, *mut f64, *mut i32, *mut f64, *mut i32, *mut f64, *mut i32, *mut i32);

fn sb04q_fortran(p: &mut Problem, f: Sb04qFn) -> Status {
    let mut ind = p.ints[0];
    let [a, b, c] = mats_of(p) else { unreachable!() };
    let (mut m, mut n) = (dim(a.nrows()), dim(b.nrows()));
    let (mut lda, mut ldb, mut ldc, mut info) = (ld(a), ld(b), ld(c), 0);
    let mm = a.nrows().max(1);
    // SB04QU needs D of 2*M*M + 7*M and IPR of 4*M; SB04QY less.
    let mut d = vec![0.0; 2 * mm * mm + 8 * mm];
    let mut ipr = vec![0i32; 4 * mm];
    unsafe {
        f(&mut n, &mut m, &mut ind, a.as_ptr_mut(), &mut lda, b.as_ptr_mut(), &mut ldb, c.as_ptr_mut(), &mut ldc,
            d.as_mut_ptr(), ipr.as_mut_ptr(), &mut info);
    }
    Status::from_info(info)
}

fn sb04qu_fortran(p: &mut Problem) -> Status {
    sb04q_fortran(p, ffi::sb04qu_)
}

fn sb04qy_fortran(p: &mut Problem) -> Status {
    sb04q_fortran(p, ffi::sb04qy_)
}

/// Only C is an output.
fn sb04q_clean(p: &mut Problem) {
    p.mats.drain(0..2);
}

// ---- SB04RV / SB04RW: right-hand sides. mats = [C (n x m), AB, BA, D (1 x w*len)]; ints = [abschr, ul, indx (0-based)] ----

/// Fortran ABSCHR characters, indexed like the variants of the port's `AbSchr` (A = 0, B = 1).
const ABSCHR: [u8; 2] = [b'A', b'B'];

fn sb04r_rhs_make(sz: usize, rng: &mut SmallRng, width: usize) -> Problem {
    let ints = modes(rng, &[2, 2]);
    let (n, m) = (sz.max(2), sz.max(2) + rng.random_range(0..3));
    let (kab, kba) = if ints[0] == 1 { (m, n) } else { (n, m) };
    let indx = rng.random_range(0..=kab - width) as i32;
    let mats = vec![random_mat(rng, n, m), random_mat(rng, kab, kab), random_mat(rng, kba, kba), Mat::zeros(1, width * kba)];
    Problem { mats, ints: vec![ints[0], ints[1], indx], ..Default::default() }
}

fn sb04rv_make(n: usize, rng: &mut SmallRng) -> Problem {
    sb04r_rhs_make(n, rng, 2)
}

fn sb04rw_make(n: usize, rng: &mut SmallRng) -> Problem {
    sb04r_rhs_make(n, rng, 1)
}

/// Purpose: Call the port's SB04RV/SB04RW, whose `AbSchr` argument has no public path.
/// Rationale: `rlicot::s::sb04` glob re-exports two different `AbSchr` enums (from sb04nv and sb04rv),
/// so the name is ambiguous outside the crate. The value is built by transmuting the variant index,
/// with the type inferred from the callee; both enums are fieldless with variants A, B in that order.
/// Assumptions: The fieldless enum is laid out as a one-byte discriminant 0 = A, 1 = B (checked by
/// the transmute size check and by every comparison run).
macro_rules! sb04r_rhs_rust {
    ($p:expr, $f:path) => {{
        let p: &mut Problem = $p;
        let (ab_i, ul, indx) = (p.ints[0] as u8, pick(&UPLO, p.ints[1]).0, p.ints[2] as usize);
        let [c, ab, ba, d] = mats_of(p) else { unreachable!() };
        // SAFETY: see the macro documentation; ab_i is 0 or 1.
        let res = $f(unsafe { std::mem::transmute::<u8, _>(ab_i) }, ul, c.as_ref(), indx, ab.as_ref(), ba.as_ref());
        let st = Status::from_result(&res);
        if let Ok(v) = res {
            for (k, x) in v.iter().enumerate() {
                d[(0, k)] = *x;
            }
        }
        st
    }};
}

fn sb04rv_rust(p: &mut Problem) -> Status {
    sb04r_rhs_rust!(p, sb04::sb04rv)
}

fn sb04rw_rust(p: &mut Problem) -> Status {
    sb04r_rhs_rust!(p, sb04::sb04rw)
}

type Sb04rRhsFfi = unsafe extern "C" fn(*const u8, *const u8, *mut i32, *mut i32, *mut f64, *mut i32, *mut i32, *mut f64, *mut i32, *mut f64, *mut i32, *mut f64, *mut f64, usize, usize);

fn sb04r_rhs_fortran(p: &mut Problem, f: Sb04rRhsFfi) -> Status {
    let (abschr, ul, mut indx) = (ABSCHR[p.ints[0] as usize], pick(&UPLO, p.ints[1]).1, p.ints[2] + 1);
    let [c, ab, ba, d] = mats_of(p) else { unreachable!() };
    let (mut n, mut m) = (dim(c.nrows()), dim(c.ncols()));
    let (mut ldc, mut ldab, mut ldba) = (ld(c), ld(ab), ld(ba));
    // D is a 1-row matrix: copy through a contiguous vector.
    let mut dv = vec![0.0; d.ncols()];
    let mut dwork = vec![0.0; 2 * (c.nrows() + c.ncols())];
    unsafe {
        f(&abschr, &ul, &mut n, &mut m, c.as_ptr_mut(), &mut ldc, &mut indx, ab.as_ptr_mut(), &mut ldab,
            ba.as_ptr_mut(), &mut ldba, dv.as_mut_ptr(), dwork.as_mut_ptr(), 1, 1);
    }
    for (k, x) in dv.iter().enumerate() {
        d[(0, k)] = *x;
    }
    Status::Ok
}

fn sb04rv_fortran(p: &mut Problem) -> Status {
    sb04r_rhs_fortran(p, ffi::sb04rv_)
}

fn sb04rw_fortran(p: &mut Problem) -> Status {
    sb04r_rhs_fortran(p, ffi::sb04rw_)
}

/// Only D is an output.
fn sb04r_rhs_clean(p: &mut Problem) {
    p.mats.drain(0..3);
}

// ---- SB04RX / SB04RY: Hessenberg solves. mats = [A, D (column)]; ints = [rc, ul]; scalars = [lambdas.., tol] ----

/// Purpose: A Hessenberg matrix (upper or lower by `ul`) of norm about 0.5, and a tolerance.
/// Rationale: Small A and lambdas keep I + kron(A, L) well conditioned; tol = 2 (> any RCOND)
/// is drawn sometimes to exercise the INFO = 1 path, where D holds the rotated right-hand side.
fn sb04r_hess(n: usize, rng: &mut SmallRng, ul: i32) -> (Mat<f64>, f64) {
    let mut a = scaled(rng, n, n, 0.5 / (n as f64).sqrt());
    if ul == 0 { keep_band(&mut a, 1, n) } else { keep_band(&mut a, n, 1) }
    let tol = if rng.random_bool(0.1) { 2.0 } else { 1e-12 };
    (a, tol)
}

/// Fortran RC characters, indexed like the variants of the port's SB04RX `Rc` (Row = 0, Column = 1).
const RC_X: [u8; 2] = [b'R', b'C'];
const RC_Y: [(sb04::RowCol, u8); 2] = [(sb04::RowCol::Rows, b'R'), (sb04::RowCol::Columns, b'C')];

fn sb04rx_make(n: usize, rng: &mut SmallRng) -> Problem {
    let ints = modes(rng, &[2, 2]);
    let (a, tol) = sb04r_hess(n, rng, ints[1]);
    let mut scalars: Vec<f64> = (0..4).map(|_| rng.random_range(-0.7..0.7)).collect();
    scalars.push(tol);
    Problem { mats: vec![a, random_mat(rng, 2 * n, 1)], scalars, ints }
}

fn sb04rx_rust(p: &mut Problem) -> Status {
    let (rc_i, ul) = (p.ints[0] as u8, pick(&UPLO, p.ints[1]).0);
    let s = p.scalars.clone();
    let [a, d] = mats_of(p) else { unreachable!() };
    /*
     * Purpose: Build the SB04RX `Rc` value, which has no unambiguous public path.
     * Rationale: `rlicot::s::sb04` glob re-exports two `Rc` enums (sb04ny and sb04rx); the type is
     * inferred from the callee and the value transmuted from the variant index, as for `AbSchr` above.
     */
    // SAFETY: fieldless enum with variants Row, Column; rc_i is 0 or 1.
    let rc = unsafe { std::mem::transmute::<u8, _>(rc_i) };
    Status::from_result(&sb04::sb04rx(rc, ul, a.as_ref(), s[0], s[1], s[2], s[3], d.col_as_slice_mut(0), s[4]))
}

fn sb04rx_fortran(p: &mut Problem) -> Status {
    let (rc, ul) = (RC_X[p.ints[0] as usize], pick(&UPLO, p.ints[1]).1);
    let mut s = p.scalars.clone();
    let [a, d] = mats_of(p) else { unreachable!() };
    let (mut m, mut lda, mut info) = (dim(a.nrows()), ld(a), 0);
    let m2 = 2 * a.nrows().max(1);
    let mut lddwor = dim(m2);
    let mut iwork = vec![0i32; m2];
    let mut dwork = vec![0.0; m2 * (m2 + 3)];
    let [l1, l2, l3, l4, tol] = &mut s[..] else { unreachable!() };
    unsafe {
        ffi::sb04rx_(&rc, &ul, &mut m, a.as_ptr_mut(), &mut lda, l1, l2, l3, l4, d.as_ptr_mut(), tol,
            iwork.as_mut_ptr(), dwork.as_mut_ptr(), &mut lddwor, &mut info, 1, 1);
    }
    Status::from_info(info)
}

fn sb04ry_make(n: usize, rng: &mut SmallRng) -> Problem {
    let ints = modes(rng, &[2, 2]);
    let (a, tol) = sb04r_hess(n, rng, ints[1]);
    let scalars = vec![rng.random_range(-1.0..1.0), tol];
    Problem { mats: vec![a, random_mat(rng, n, 1)], scalars, ints }
}

fn sb04ry_rust(p: &mut Problem) -> Status {
    let (rc, ul) = (pick(&RC_Y, p.ints[0]).0, pick(&UPLO, p.ints[1]).0);
    let (lambda, tol) = (p.scalars[0], p.scalars[1]);
    let [a, d] = mats_of(p) else { unreachable!() };
    Status::from_result(&sb04::sb04ry(rc, ul, a.as_ref(), lambda, d.col_mut(0), tol))
}

fn sb04ry_fortran(p: &mut Problem) -> Status {
    let (rc, ul) = (pick(&RC_Y, p.ints[0]).1, pick(&UPLO, p.ints[1]).1);
    let (mut lambda, mut tol) = (p.scalars[0], p.scalars[1]);
    let [a, d] = mats_of(p) else { unreachable!() };
    let (mut m, mut lda, mut info) = (dim(a.nrows()), ld(a), 0);
    let mm = a.nrows().max(1);
    let mut lddwor = dim(mm);
    let mut iwork = vec![0i32; mm];
    let mut dwork = vec![0.0; mm * (mm + 3)];
    unsafe {
        ffi::sb04ry_(&rc, &ul, &mut m, a.as_ptr_mut(), &mut lda, &mut lambda, d.as_ptr_mut(), &mut tol,
            iwork.as_mut_ptr(), dwork.as_mut_ptr(), &mut lddwor, &mut info, 1, 1);
    }
    Status::from_info(info)
}

/// Only D is an output.
fn sb04r_solve_clean(p: &mut Problem) {
    p.mats.drain(0..1);
}
