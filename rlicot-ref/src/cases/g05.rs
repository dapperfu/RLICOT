//! Comparison cases for group g05: dg01md dg01nd dg01ny dg01od fb01qd fb01rd fb01sd fb01td fb01vd.
//! Reference: plans/20261218_225420_fortran-cases-for-all-ported-routines.md

#[allow(unused_imports)]
use super::*;
use rlicot::d::dg01::{self, FourierDir, Scramble, Weights};
use rlicot::f::fb01::{self, MultAb};
use crate::keep_band;

/// Purpose: Register the DG01 and FB01 comparison cases.
/// Reference: Req: SRS-VERIF-001, plans/20261218_225420_fortran-cases-for-all-ported-routines.md
pub const CASES: &[Case] = &[
    Case { name: "dg01md", illegal: &[dg01_bad_n as fn() -> Problem], make: dg01md_make, rust: dg01md_rust, fortran: dg01md_fortran, ..Case::DEFAULT },
    Case { name: "dg01nd", illegal: &[dg01nd_bad_n as fn() -> Problem], make: dg01nd_make, rust: dg01nd_rust, fortran: dg01nd_fortran, ..Case::DEFAULT },
    Case { name: "dg01ny", make: dg01ny_make, rust: dg01ny_rust, fortran: dg01ny_fortran, ..Case::DEFAULT },
    Case { name: "dg01od", illegal: &[dg01od_bad_n as fn() -> Problem], make: dg01od_make, rust: dg01od_rust, fortran: dg01od_fortran, ..Case::DEFAULT },
    Case { name: "fb01qd", sizes: FB_SIZES, tol_k: FB_TOL, illegal: &[fb01q_bad_a as fn() -> Problem], make: fb01qd_make, rust: fb01qd_rust, fortran: fb01qd_fortran, clean: fb01q_clean, ..Case::DEFAULT },
    Case { name: "fb01rd", sizes: FB_SIZES, tol_k: FB_TOL, illegal: &[fb01q_bad_a as fn() -> Problem], make: fb01rd_make, rust: fb01rd_rust, fortran: fb01rd_fortran, clean: fb01q_clean, ..Case::DEFAULT },
    Case { name: "fb01sd", sizes: FB_SIZES, tol_k: FB_TOL, illegal: &[fb01s_bad_ainv as fn() -> Problem], make: fb01sd_make, rust: fb01sd_rust, fortran: fb01sd_fortran, clean: fb01s_clean, ..Case::DEFAULT },
    Case { name: "fb01td", sizes: FB_SIZES, tol_k: FB_TOL, illegal: &[fb01s_bad_ainv as fn() -> Problem], make: fb01td_make, rust: fb01td_rust, fortran: fb01td_fortran, clean: fb01s_clean, ..Case::DEFAULT },
    Case { name: "fb01vd", sizes: FB_SIZES, tol_k: FB_TOL, illegal: &[fb01v_bad_a as fn() -> Problem], make: fb01vd_make, rust: fb01vd_rust, fortran: fb01vd_fortran, clean: fb01v_clean, ..Case::DEFAULT },
];

// ---- DG01 shared ----

const INDI: [(FourierDir, u8); 2] = [(FourierDir::Direct, b'D'), (FourierDir::Inverse, b'I')];

/// Signal length for size n: the next power of two, at least 2.
fn pow2(n: usize) -> usize {
    n.max(2).next_power_of_two()
}

fn signal(rng: &mut SmallRng, len: usize) -> Problem {
    Problem { mats: vec![random_mat(rng, len, 1), random_mat(rng, len, 1)], ints: vec![rng.random_range(0..2)], ..Default::default() }
}

/// Complex FFT driver shared by DG01MD / DG01ND / DG01NY. mats = [XR, XI]; ints = [indi].
fn dg01_rust(p: &mut Problem, f: fn(FourierDir, &mut [f64], &mut [f64]) -> rlicot::error::Result<()>) -> Status {
    let indi = pick(&INDI, p.ints[0]).0;
    let [xr, xi] = &mut p.mats[..] else { unreachable!() };
    Status::from_result(&f(indi, xr.col_as_slice_mut(0), xi.col_as_slice_mut(0)))
}

// ---- DG01MD: complex FFT. N = len, power of 2 >= 2 ----

fn dg01md_make(n: usize, rng: &mut SmallRng) -> Problem {
    signal(rng, pow2(n))
}

fn dg01md_rust(p: &mut Problem) -> Status {
    dg01_rust(p, dg01::dg01md)
}

fn dg01md_fortran(p: &mut Problem) -> Status {
    let indi = pick(&INDI, p.ints[0]).1;
    let [xr, xi] = &mut p.mats[..] else { unreachable!() };
    let (mut n, mut info) = (dim(xr.nrows()), 0);
    unsafe { ffi::dg01md_(&indi, &mut n, xr.as_ptr_mut(), xi.as_ptr_mut(), &mut info, 1) };
    Status::from_info(info)
}

/// N = 6 is not a power of 2: Rust "N", Fortran INFO = -2.
fn dg01_bad_n() -> Problem {
    Problem { mats: vec![ones(6, 1), ones(6, 1)], ints: vec![0], ..Default::default() }
}

// ---- DG01ND: real FFT. len = N + 1, N a power of 2 >= 2 ----

fn dg01nd_make(n: usize, rng: &mut SmallRng) -> Problem {
    signal(rng, pow2(n) + 1)
}

fn dg01nd_rust(p: &mut Problem) -> Status {
    dg01_rust(p, dg01::dg01nd)
}

fn dg01nd_fortran(p: &mut Problem) -> Status {
    let indi = pick(&INDI, p.ints[0]).1;
    let [xr, xi] = &mut p.mats[..] else { unreachable!() };
    let (mut n, mut info) = (dim(xr.nrows() - 1), 0);
    unsafe { ffi::dg01nd_(&indi, &mut n, xr.as_ptr_mut(), xi.as_ptr_mut(), &mut info, 1) };
    Status::from_info(info)
}

/// N = 6 (length 7) is not a power of 2: Rust "N", Fortran INFO = -2.
fn dg01nd_bad_n() -> Problem {
    Problem { mats: vec![ones(7, 1), ones(7, 1)], ints: vec![0], ..Default::default() }
}

// ---- DG01NY: real-FFT split step. len = N + 1, any N >= 1 (no argument checks in Fortran) ----

fn dg01ny_make(n: usize, rng: &mut SmallRng) -> Problem {
    signal(rng, n.max(1) + 1)
}

fn dg01ny_rust(p: &mut Problem) -> Status {
    dg01_rust(p, dg01::dg01ny)
}

fn dg01ny_fortran(p: &mut Problem) -> Status {
    let indi = pick(&INDI, p.ints[0]).1;
    let [xr, xi] = &mut p.mats[..] else { unreachable!() };
    let mut n = dim(xr.nrows() - 1);
    unsafe { ffi::dg01ny_(&indi, &mut n, xr.as_ptr_mut(), xi.as_ptr_mut(), 1) };
    Status::Ok
}

// ---- DG01OD: Hartley transform. mats = [A1, A2, W]; ints = [scr, wght on exit] ----
// One call with WGHT = 'N' on A1 computes W, a second call with WGHT = 'A' reuses it on A2.

const SCR: [(Scramble, u8); 3] = [(Scramble::None, b'N'), (Scramble::Input, b'I'), (Scramble::Output, b'O')];

fn dg01od_make(n: usize, rng: &mut SmallRng) -> Problem {
    // n = 0 and 1 are legal quick returns here, so keep them.
    let len = if n <= 1 { n } else { n.next_power_of_two() };
    let wlen = len.max(1);
    Problem {
        mats: vec![random_mat(rng, len, 1), random_mat(rng, len, 1), Mat::zeros(wlen, 1)],
        ints: vec![rng.random_range(0..3), 0],
        ..Default::default()
    }
}

fn dg01od_rust(p: &mut Problem) -> Status {
    let scr = pick(&SCR, p.ints[0]).0;
    let [a1, a2, w] = &mut p.mats[..] else { unreachable!() };
    let mut wght = Weights::NotAvailable;
    let r = dg01::dg01od(scr, &mut wght, a1.col_as_slice_mut(0), w.col_as_slice_mut(0));
    if r.is_err() {
        return Status::from_result(&r);
    }
    p.ints[1] = (wght == Weights::Available) as i32;
    let mut again = Weights::Available;
    Status::from_result(&dg01::dg01od(scr, &mut again, a2.col_as_slice_mut(0), w.col_as_slice_mut(0)))
}

fn dg01od_fortran(p: &mut Problem) -> Status {
    let scr = pick(&SCR, p.ints[0]).1;
    let [a1, a2, w] = &mut p.mats[..] else { unreachable!() };
    let (mut n, mut info) = (dim(a1.nrows()), 0);
    let mut wght = b'N';
    unsafe { ffi::dg01od_(&scr, &mut wght, &mut n, a1.as_ptr_mut(), w.as_ptr_mut(), &mut info, 1, 1) };
    if info != 0 {
        return Status::from_info(info);
    }
    p.ints[1] = (wght == b'A') as i32;
    let again = b'A';
    unsafe { ffi::dg01od_(&scr, &again, &mut n, a2.as_ptr_mut(), w.as_ptr_mut(), &mut info, 1, 1) };
    Status::from_info(info)
}

/// N = 6 is not a power of 2: Rust "N", Fortran INFO = -3.
fn dg01od_bad_n() -> Problem {
    Problem { mats: vec![ones(6, 1), ones(6, 1), ones(6, 1)], ints: vec![0, 0], ..Default::default() }
}

// ---- FB01 shared ----

/// Benchmark sizes for the O(n^3) filter steps.
const FB_SIZES: &[usize] = &[4, 16, 64, 128];
/// Gains and states come from triangular solves and QR/LQ factorizations; inputs are kept
/// well conditioned, so a modest multiplier covers the different rounding orders.
const FB_TOL: f64 = 64.0;

const YES_NO: [(bool, u8); 2] = [(true, b'K'), (false, b'N')];
const JOBX: [(bool, u8); 2] = [(true, b'X'), (false, b'N')];
/// Index 0 = factors given separately ('N'), 1 = product already formed ('P').
const MULT: [u8; 2] = [b'N', b'P'];

/// Purpose: A well-conditioned triangular factor, with random values in the unreferenced triangle.
/// Rationale: Random triangular matrices are exponentially ill conditioned; a dominant diagonal keeps
/// solves accurate, and garbage in the other triangle checks that it is really not referenced.
fn tri(rng: &mut SmallRng, n: usize, upper: bool) -> Mat<f64> {
    let s = 1.0 / n.max(1) as f64;
    Mat::from_fn(n, n, |i, j| {
        if i == j {
            let d: f64 = rng.random_range(2.0..3.0);
            if rng.random_bool(0.5) { -d } else { d }
        } else if (i < j) == upper {
            s * rng.random_range(-1.0..1.0)
        } else {
            rng.random_range(-9.0..9.0)
        }
    })
}

/// (m, p) for state size n: both at least 1, so every leading dimension stays legal.
fn mp(n: usize, rng: &mut SmallRng) -> (usize, usize) {
    (rng.random_range(1..=n / 2 + 1), rng.random_range(1..=n / 2 + 1))
}

fn work(n: usize, m: usize, p: usize) -> (Vec<i32>, Vec<f64>) {
    let t = n + m + p + 2;
    (vec![0; t], vec![0.0; 4 * t * t + 64])
}

fn col(a: &mut Mat<f64>) -> *mut f64 {
    a.as_ptr_mut()
}

// ---- FB01QD / FB01RD: square root covariance filter.
// mats = [S, A, B, Q, C, R, K]; ints = [jobk, multbq]; scalars = [tol, rcond] ----

fn fb01q_make(n: usize, rng: &mut SmallRng, hessenberg: bool) -> Problem {
    let (m, p) = mp(n, rng);
    let mut a = random_mat(rng, n, n);
    let mut c = random_mat(rng, p, n);
    if hessenberg {
        // Lower observer Hessenberg form, as documented for FB01RD.
        keep_band(&mut a, n, p);
        keep_band(&mut c, p + n, 0);
    }
    let ints = modes(rng, &[2, 2]);
    let tol = if rng.random_bool(0.2) { 1e-10 } else { 0.0 };
    Problem {
        mats: vec![tri(rng, n, false), a, random_mat(rng, n, m), tri(rng, m, false), c, tri(rng, p, false), Mat::zeros(n, p)],
        scalars: vec![tol, 0.0],
        ints,
    }
}

fn fb01qd_make(n: usize, rng: &mut SmallRng) -> Problem {
    fb01q_make(n, rng, false)
}

fn fb01rd_make(n: usize, rng: &mut SmallRng) -> Problem {
    fb01q_make(n, rng, true)
}

type FbqFn = fn(bool, faer::MatMut<'_, f64>, faer::MatRef<'_, f64>, faer::MatRef<'_, f64>, Option<faer::MatRef<'_, f64>>,
    faer::MatRef<'_, f64>, faer::MatMut<'_, f64>, faer::MatMut<'_, f64>, f64) -> rlicot::error::Result<Option<f64>>;

fn fb01q_rust(p: &mut Problem, f: FbqFn) -> Status {
    let jobk = YES_NO[p.ints[0] as usize].0;
    let given_q = p.ints[1] == 0;
    let tol = p.scalars[0];
    let [s, a, b, q, c, r, k] = &mut p.mats[..] else { unreachable!() };
    let res = f(jobk, s.as_mut(), a.as_ref(), b.as_ref(), given_q.then(|| q.as_ref()), c.as_ref(), r.as_mut(), k.as_mut(), tol);
    if let Ok(Some(rc)) = res {
        p.scalars[1] = rc;
    }
    Status::from_result(&res)
}

type FbqFfi = unsafe extern "C" fn(*const u8, *const u8, *mut i32, *mut i32, *mut i32, *mut f64, *mut i32, *mut f64, *mut i32,
    *mut f64, *mut i32, *mut f64, *mut i32, *mut f64, *mut i32, *mut f64, *mut i32, *mut f64, *mut i32, *mut f64,
    *mut i32, *mut f64, *mut i32, *mut i32, usize, usize);

fn fb01q_fortran(p: &mut Problem, f: FbqFfi) -> Status {
    let (jobk, jk) = YES_NO[p.ints[0] as usize];
    let mult = MULT[p.ints[1] as usize];
    let mut tol = p.scalars[0];
    let [s, a, b, q, c, r, k] = &mut p.mats[..] else { unreachable!() };
    let (mut n, mut m, mut pp) = (dim(s.nrows()), dim(b.ncols()), dim(c.nrows()));
    let (mut lds, mut lda, mut ldb, mut ldq, mut ldc, mut ldr, mut ldk) = (ld(s), ld(a), ld(b), ld(q), ld(c), ld(r), ld(k));
    let (mut iwork, mut dwork) = work(s.nrows(), b.ncols(), c.nrows());
    let (mut ldwork, mut info) = (dim(dwork.len()), 0);
    unsafe {
        f(&jk, &mult, &mut n, &mut m, &mut pp, col(s), &mut lds, col(a), &mut lda, col(b), &mut ldb, col(q), &mut ldq,
            col(c), &mut ldc, col(r), &mut ldr, col(k), &mut ldk, &mut tol, iwork.as_mut_ptr(), dwork.as_mut_ptr(),
            &mut ldwork, &mut info, 1, 1);
    }
    if jobk && info == 0 {
        p.scalars[1] = dwork[1];
    }
    Status::from_info(info)
}

fn fb01qd_rust(p: &mut Problem) -> Status {
    fb01q_rust(p, fb01::fb01qd)
}

fn fb01rd_rust(p: &mut Problem) -> Status {
    fb01q_rust(p, fb01::fb01rd)
}

fn fb01qd_fortran(p: &mut Problem) -> Status {
    fb01q_fortran(p, ffi::fb01qd_)
}

fn fb01rd_fortran(p: &mut Problem) -> Status {
    fb01q_fortran(p, ffi::fb01rd_)
}

/// S and RINOV^1/2 are defined in their lower triangles only.
fn fb01q_clean(p: &mut Problem) {
    keep_triangle(&mut p.mats[0], false);
    keep_triangle(&mut p.mats[5], false);
}

/// A has 8 rows for N = 9: Rust "A", Fortran LDA < N (INFO = -9).
fn fb01q_bad_a() -> Problem {
    Problem {
        mats: vec![ones(BAD_N, BAD_N), ones(SHORT, BAD_N), ones(BAD_N, 2), ones(2, 2), ones(2, BAD_N), ones(2, 2), ones(BAD_N, 2)],
        scalars: vec![0.0, 0.0],
        ints: vec![0, 0],
    }
}

// ---- FB01SD / FB01TD: square root information filter.
// mats = [SINV, AINV, B (or AINVB), RINV, C, QINV, X, RINVY, Z, E];
// ints = [jobx, multab (SD only, else 0), multrc]; scalars = [tol, rcond] ----

fn fb01s_make(n: usize, rng: &mut SmallRng, hessenberg: bool) -> Problem {
    let (m, p) = mp(n, rng);
    let mut ainv = random_mat(rng, n, n);
    let mut b = random_mat(rng, n, m);
    if hessenberg {
        // Upper controller Hessenberg form, as documented for FB01TD.
        keep_band(&mut ainv, m, n);
        keep_band(&mut b, 0, m + n);
    }
    let mut ints = modes(rng, &[2, 2, 2]);
    if hessenberg {
        ints[1] = 0;
    }
    let tol = if rng.random_bool(0.2) { 1e-10 } else { 0.0 };
    Problem {
        mats: vec![
            tri(rng, n, true),
            ainv,
            b,
            tri(rng, p, true),
            random_mat(rng, p, n),
            tri(rng, m, true),
            random_mat(rng, n, 1),
            random_mat(rng, p, 1),
            random_mat(rng, m, 1),
            Mat::zeros(p, 1),
        ],
        scalars: vec![tol, 0.0],
        ints,
    }
}

fn fb01sd_make(n: usize, rng: &mut SmallRng) -> Problem {
    fb01s_make(n, rng, false)
}

fn fb01td_make(n: usize, rng: &mut SmallRng) -> Problem {
    fb01s_make(n, rng, true)
}

fn fb01sd_rust(p: &mut Problem) -> Status {
    let jobx = JOBX[p.ints[0] as usize].0;
    let multab = if p.ints[1] == 0 { MultAb::Separate } else { MultAb::Product };
    let given_r = p.ints[2] == 0;
    let tol = p.scalars[0];
    let [sinv, ainv, b, rinv, c, qinv, x, rinvy, z, e] = &mut p.mats[..] else { unreachable!() };
    let res = fb01::fb01sd(jobx, multab, sinv.as_mut(), ainv.as_ref(), b.as_ref(), given_r.then(|| rinv.as_ref()), c.as_ref(),
        qinv.as_mut(), x.col_as_slice_mut(0), rinvy.col_as_slice(0), z.col_as_slice(0), e.col_as_slice_mut(0), tol);
    if let Ok(Some(rc)) = res {
        p.scalars[1] = rc;
    }
    Status::from_result(&res)
}

fn fb01td_rust(p: &mut Problem) -> Status {
    let jobx = JOBX[p.ints[0] as usize].0;
    let given_r = p.ints[2] == 0;
    let tol = p.scalars[0];
    let [sinv, ainv, b, rinv, c, qinv, x, rinvy, z, e] = &mut p.mats[..] else { unreachable!() };
    let res = fb01::fb01td(jobx, sinv.as_mut(), ainv.as_ref(), b.as_ref(), given_r.then(|| rinv.as_ref()), c.as_ref(),
        qinv.as_mut(), x.col_mut(0), rinvy.col(0), z.col(0), e.col_mut(0), tol);
    if let Ok(Some(rc)) = res {
        p.scalars[1] = rc;
    }
    Status::from_result(&res)
}

fn fb01sd_fortran(p: &mut Problem) -> Status {
    let (jobx, jx) = JOBX[p.ints[0] as usize];
    let (multab, multrc) = (MULT[p.ints[1] as usize], MULT[p.ints[2] as usize]);
    let mut tol = p.scalars[0];
    let [sinv, ainv, b, rinv, c, qinv, x, rinvy, z, e] = &mut p.mats[..] else { unreachable!() };
    let (mut n, mut m, mut pp) = (dim(sinv.nrows()), dim(b.ncols()), dim(c.nrows()));
    let (mut lds, mut lda, mut ldb, mut ldr, mut ldc, mut ldq) = (ld(sinv), ld(ainv), ld(b), ld(rinv), ld(c), ld(qinv));
    let (mut iwork, mut dwork) = work(sinv.nrows(), b.ncols(), c.nrows());
    let (mut ldwork, mut info) = (dim(dwork.len()), 0);
    unsafe {
        ffi::fb01sd_(&jx, &multab, &multrc, &mut n, &mut m, &mut pp, col(sinv), &mut lds, col(ainv), &mut lda, col(b), &mut ldb,
            col(rinv), &mut ldr, col(c), &mut ldc, col(qinv), &mut ldq, col(x), col(rinvy), col(z), col(e), &mut tol,
            iwork.as_mut_ptr(), dwork.as_mut_ptr(), &mut ldwork, &mut info, 1, 1, 1);
    }
    if jobx && info == 0 {
        p.scalars[1] = dwork[1];
    }
    Status::from_info(info)
}

fn fb01td_fortran(p: &mut Problem) -> Status {
    let (jobx, jx) = JOBX[p.ints[0] as usize];
    let multrc = MULT[p.ints[2] as usize];
    let mut tol = p.scalars[0];
    let [sinv, ainv, b, rinv, c, qinv, x, rinvy, z, e] = &mut p.mats[..] else { unreachable!() };
    let (mut n, mut m, mut pp) = (dim(sinv.nrows()), dim(b.ncols()), dim(c.nrows()));
    let (mut lds, mut lda, mut ldb, mut ldr, mut ldc, mut ldq) = (ld(sinv), ld(ainv), ld(b), ld(rinv), ld(c), ld(qinv));
    let (mut iwork, mut dwork) = work(sinv.nrows(), b.ncols(), c.nrows());
    let (mut ldwork, mut info) = (dim(dwork.len()), 0);
    unsafe {
        ffi::fb01td_(&jx, &multrc, &mut n, &mut m, &mut pp, col(sinv), &mut lds, col(ainv), &mut lda, col(b), &mut ldb,
            col(rinv), &mut ldr, col(c), &mut ldc, col(qinv), &mut ldq, col(x), col(rinvy), col(z), col(e), &mut tol,
            iwork.as_mut_ptr(), dwork.as_mut_ptr(), &mut ldwork, &mut info, 1, 1);
    }
    if jobx && info == 0 {
        p.scalars[1] = dwork[1];
    }
    Status::from_info(info)
}

/// SINV and QINV are defined in their upper triangles only.
fn fb01s_clean(p: &mut Problem) {
    keep_triangle(&mut p.mats[0], true);
    keep_triangle(&mut p.mats[5], true);
}

/// AINV has 8 rows for N = 9: Rust "AINV", Fortran LDAINV < N (INFO = -10).
fn fb01s_bad_ainv() -> Problem {
    Problem {
        mats: vec![
            ones(BAD_N, BAD_N),
            ones(SHORT, BAD_N),
            ones(BAD_N, 2),
            ones(2, 2),
            ones(2, BAD_N),
            ones(2, 2),
            ones(BAD_N, 1),
            ones(2, 1),
            ones(2, 1),
            ones(2, 1),
        ],
        scalars: vec![0.0, 0.0],
        ints: vec![0, 0, 0],
    }
}

// ---- FB01VD: conventional Kalman filter step.
// mats = [P, A, B, C, Q, R, K]; scalars = [tol, rcond] ----

/// Symmetric positive definite X X' / n + I, with garbage in the strict lower triangle when `lower_unused`.
fn spd(rng: &mut SmallRng, n: usize, lower_unused: bool) -> Mat<f64> {
    let x = random_mat(rng, n, n);
    let mut s: Mat<f64> = &x * x.transpose() * (1.0 / n.max(1) as f64) + Mat::<f64>::identity(n, n);
    if lower_unused {
        for j in 0..n {
            for i in j + 1..n {
                s[(i, j)] = rng.random_range(-9.0..9.0);
            }
        }
    }
    s
}

fn fb01vd_make(n: usize, rng: &mut SmallRng) -> Problem {
    let (m, l) = mp(n, rng);
    let tol = if rng.random_bool(0.2) { 1e-10 } else { 0.0 };
    Problem {
        mats: vec![spd(rng, n, true), random_mat(rng, n, n), random_mat(rng, n, m), random_mat(rng, l, n), spd(rng, m, true), spd(rng, l, false), Mat::zeros(n, l)],
        scalars: vec![tol, 0.0],
        ints: vec![],
    }
}

fn fb01vd_rust(p: &mut Problem) -> Status {
    let tol = p.scalars[0];
    let [pm, a, b, c, q, r, k] = &mut p.mats[..] else { unreachable!() };
    let res = fb01::fb01vd(pm.as_mut(), a.as_ref(), b.as_ref(), c.as_ref(), q.as_ref(), r.as_mut(), k.as_mut(), tol);
    if let Ok(rc) = res {
        p.scalars[1] = rc;
    }
    Status::from_result(&res)
}

fn fb01vd_fortran(p: &mut Problem) -> Status {
    let mut tol = p.scalars[0];
    let [pm, a, b, c, q, r, k] = &mut p.mats[..] else { unreachable!() };
    let (mut n, mut m, mut l) = (dim(pm.nrows()), dim(b.ncols()), dim(c.nrows()));
    let (mut ldp, mut lda, mut ldb, mut ldc, mut ldq, mut ldr, mut ldk) = (ld(pm), ld(a), ld(b), ld(c), ld(q), ld(r), ld(k));
    let (mut iwork, mut dwork) = work(pm.nrows(), b.ncols(), c.nrows());
    let (mut ldwork, mut info) = (dim(dwork.len()), 0);
    unsafe {
        ffi::fb01vd_(&mut n, &mut m, &mut l, col(pm), &mut ldp, col(a), &mut lda, col(b), &mut ldb, col(c), &mut ldc,
            col(q), &mut ldq, col(r), &mut ldr, col(k), &mut ldk, &mut tol, iwork.as_mut_ptr(), dwork.as_mut_ptr(),
            &mut ldwork, &mut info);
    }
    if info == 0 {
        p.scalars[1] = dwork[0];
    }
    Status::from_info(info)
}

/// Purpose: P(i+1|i) and RINOV^1/2 are defined in their upper triangles only; the condition number is dropped.
/// Rationale: The port's `la::dpocon` computes the exact 1-norm reciprocal condition number, while the
/// Fortran DPOCON returns the (larger) Hager/Higham estimate, a documented deviation (fb01vd.rs
/// "Constraints"); the values differ by up to ~3x, so only the matrices are compared.
fn fb01v_clean(p: &mut Problem) {
    p.scalars[1] = 0.0;
    keep_triangle(&mut p.mats[0], true);
    keep_triangle(&mut p.mats[5], true);
}

/// A has 8 rows for N = 9: Rust "A", Fortran LDA < N (INFO = -7).
fn fb01v_bad_a() -> Problem {
    let mut pm = ones(BAD_N, BAD_N) + Mat::<f64>::identity(BAD_N, BAD_N);
    pm[(0, 0)] = 2.0;
    Problem {
        mats: vec![pm, ones(SHORT, BAD_N), ones(BAD_N, 2), ones(2, BAD_N), ones(2, 2), ones(2, 2), ones(BAD_N, 2)],
        scalars: vec![0.0, 0.0],
        ints: vec![],
    }
}
