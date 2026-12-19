//! Comparison cases for group g09: mb03md mb03my mb03nd mb03ny mb03od mb03oy mb03pd mb03py mb03qd mb03qx.
//! Reference: plans/20261218_225420_fortran-cases-for-all-ported-routines.md

#[allow(unused_imports)]
use super::*;
use crate::keep_band;
use faer::ColRef;
use rlicot::a::ab09::Stdom;
use rlicot::m::mb03;

/// O(n^3) or iterative routines: keep the largest benchmark well under a second.
const CUBIC_SIZES: &[usize] = &[8, 32, 128, 256];
/// Complex SVD of an n x n matrix.
const SVD_SIZES: &[usize] = &[4, 16, 64, 128];

/// Purpose: Every g09 case.
/// Reference: plans/20261218_225420_fortran-cases-for-all-ported-routines.md
pub const CASES: &[Case] = &[
    Case { name: "mb03md", illegal: &[mb03md_bad_l as fn() -> Problem], make: mb03md_make, rust: mb03md_rust, fortran: mb03md_fortran, tol_k: 16.0, ..Case::DEFAULT },
    Case { name: "mb03my", make: vec_make, rust: mb03my_rust, fortran: mb03my_fortran, bitwise: true, ..Case::DEFAULT },
    Case { name: "mb03nd", make: mb03nd_make, rust: mb03nd_rust, fortran: mb03nd_fortran, bitwise: true, ..Case::DEFAULT },
    Case { name: "mb03ny", sizes: SVD_SIZES, illegal: &[nonsquare as fn() -> Problem], make: mb03ny_make, rust: mb03ny_rust, fortran: mb03ny_fortran, tol_k: 64.0, ..Case::DEFAULT },
    Case { name: "mb03od", sizes: CUBIC_SIZES, illegal: &[mb03od_bad_rcond as fn() -> Problem], make: rank_make, rust: mb03od_rust, fortran: mb03od_fortran, clean: clean_qr, tol_k: 64.0, ..Case::DEFAULT },
    Case { name: "mb03oy", sizes: CUBIC_SIZES, illegal: &[rank_bad_rcond as fn() -> Problem], make: rank_make, rust: mb03oy_rust, fortran: mb03oy_fortran, clean: clean_qr, tol_k: 64.0, ..Case::DEFAULT },
    Case { name: "mb03pd", sizes: CUBIC_SIZES, illegal: &[mb03od_bad_rcond as fn() -> Problem], make: rank_make, rust: mb03pd_rust, fortran: mb03pd_fortran, clean: clean_rq, tol_k: 64.0, ..Case::DEFAULT },
    Case { name: "mb03py", sizes: CUBIC_SIZES, illegal: &[rank_bad_rcond as fn() -> Problem], make: rank_make, rust: mb03py_rust, fortran: mb03py_fortran, clean: clean_rq, tol_k: 64.0, ..Case::DEFAULT },
    Case { name: "mb03qd", sizes: CUBIC_SIZES, illegal: &[mb03qd_bad_alpha as fn() -> Problem], make: mb03qd_make, rust: mb03qd_rust, fortran: mb03qd_fortran, clean: mb03qd_clean, tol_k: 64.0, known_mismatch: Some("port ignores DTREXC's updated IFST/ILST: Fortran passes L and NUP by reference so a moved 2x2 block resets them, Rust only decrements l/nup by 1 (mb03qd.rs ~line 90), giving wrong NDIM and A/U"), ..Case::DEFAULT },
    Case { name: "mb03qx", illegal: &[mb03qx_bad as fn() -> Problem], make: mb03qx_make, rust: mb03qx_rust, fortran: mb03qx_fortran, tol_k: 4.0, ..Case::DEFAULT },
];

fn col(v: &[f64]) -> Mat<f64> {
    Mat::from_fn(v.len(), 1, |i, _| v[i])
}

fn vecof(m: &Mat<f64>) -> Vec<f64> {
    m.col_as_slice(0).to_vec()
}

/// An 8 x 9 operand: Rust rejects the non-square shape, Fortran sees LD = 8 < N = 9.
fn nonsquare() -> Problem {
    Problem { mats: vec![ones(SHORT, BAD_N)], scalars: vec![0.5, 0.0], ints: vec![0], }
}

// ---- Bidiagonal J. mats = [q, e, q2, e2]; scalars = [theta, pivmin, tol, reltol]; ints = [l, iwarn] ----

fn bidiag(n: usize, rng: &mut SmallRng) -> Vec<Mat<f64>> {
    let q: Vec<f64> = (0..n).map(|_| rng.random_range(-2.0..2.0)).collect();
    let e: Vec<f64> = (0..n.saturating_sub(1)).map(|_| rng.random_range(-1.0..1.0)).collect();
    let sq = |v: &[f64]| v.iter().map(|x| x * x).collect::<Vec<_>>();
    vec![col(&q), col(&e), col(&sq(&q)), col(&sq(&e))]
}

fn pivmin_of(mats: &[Mat<f64>]) -> f64 {
    let big = mats[2].col_as_slice(0).iter().chain(mats[3].col_as_slice(0)).fold(1.0f64, |a, &b| a.max(b));
    big * f64::MIN_POSITIVE
}

fn mb03md_make(n: usize, rng: &mut SmallRng) -> Problem {
    let mats = bidiag(n, rng);
    let pivmin = pivmin_of(&mats);
    let theta = if rng.random_bool(0.5) { -1.0 } else { rng.random_range(0.0..2.0) };
    let tol = [0.0, 1e-10, 1e-3][rng.random_range(0..3)];
    let l = rng.random_range(0..=n as i32);
    Problem { mats, scalars: vec![theta, pivmin, tol, 2.0 * f64::EPSILON], ints: vec![l, 0] }
}

fn mb03md_rust(p: &mut Problem) -> Status {
    let [q, e, q2, e2] = &p.mats[..] else { unreachable!() };
    let s = &p.scalars;
    let r = mb03::mb03md(p.ints[0] as usize, s[0], q.col_as_slice(0), e.col_as_slice(0), q2.col_as_slice(0), e2.col_as_slice(0), s[1], s[2], s[3]);
    if let Ok(o) = &r {
        p.scalars[0] = o.theta;
        p.ints = vec![o.l as i32, o.iwarn];
    }
    Status::from_result(&r)
}

fn mb03md_fortran(p: &mut Problem) -> Status {
    let [mut q, mut e, mut q2, mut e2] = [0, 1, 2, 3].map(|i| vecof(&p.mats[i]));
    let [mut theta, mut pivmin, mut tol, mut reltol] = p.scalars[..] else { unreachable!() };
    let (mut n, mut l, mut iwarn, mut info) = (dim(q.len()), p.ints[0], 0, 0);
    e.push(0.0);
    e2.push(0.0);
    unsafe {
        ffi::mb03md_(&mut n, &mut l, &mut theta, q.as_mut_ptr(), e.as_mut_ptr(), q2.as_mut_ptr(), e2.as_mut_ptr(), &mut pivmin, &mut tol, &mut reltol, &mut iwarn, &mut info);
    }
    if info == 0 {
        p.scalars[0] = theta;
        p.ints = vec![l, iwarn];
    }
    Status::from_info(info)
}

/// L = N + 1: Rust rejects L, Fortran INFO = -2.
fn mb03md_bad_l() -> Problem {
    let mut p = mb03md_make(4, &mut crate::rng(1));
    p.ints[0] = 5;
    p
}

// ---- MB03MY: min |x(i)|. mats = [x]; scalars = [result] ----

fn vec_make(n: usize, rng: &mut SmallRng) -> Problem {
    Problem { mats: vec![random_mat(rng, n, 1)], scalars: vec![0.0], ..Default::default() }
}

fn mb03my_rust(p: &mut Problem) -> Status {
    p.scalars[0] = mb03::mb03my(ColRef::from_slice(p.mats[0].col_as_slice(0)));
    Status::Ok
}

fn mb03my_fortran(p: &mut Problem) -> Status {
    let x = &mut p.mats[0];
    let (mut n, mut inc) = (dim(x.nrows()), 1);
    p.scalars[0] = unsafe { ffi::mb03my_(&mut n, x.as_ptr_mut(), &mut inc) };
    Status::Ok
}

// ---- MB03ND: Sturm count. mats = [q, e, q2, e2]; scalars = [theta, pivmin]; ints = [count] ----

fn mb03nd_make(n: usize, rng: &mut SmallRng) -> Problem {
    let mats = bidiag(n, rng);
    let pivmin = pivmin_of(&mats);
    let theta = if rng.random_bool(0.1) { -0.5 } else { rng.random_range(0.0..2.5) };
    Problem { mats, scalars: vec![theta, pivmin], ints: vec![-1] }
}

fn mb03nd_rust(p: &mut Problem) -> Status {
    let r = mb03::mb03nd(p.scalars[0], p.mats[2].col_as_slice(0), p.mats[3].col_as_slice(0), p.scalars[1]);
    if let Ok(k) = r {
        p.ints[0] = k as i32;
    }
    Status::from_result(&r)
}

fn mb03nd_fortran(p: &mut Problem) -> Status {
    let (mut q2, mut e2) = (vecof(&p.mats[2]), vecof(&p.mats[3]));
    e2.push(0.0);
    let [mut theta, mut pivmin] = p.scalars[..] else { unreachable!() };
    let (mut n, mut info) = (dim(q2.len()), 0);
    let k = unsafe { ffi::mb03nd_(&mut n, &mut theta, q2.as_mut_ptr(), e2.as_mut_ptr(), &mut pivmin, &mut info) };
    p.ints[0] = k;
    Status::from_info(info)
}

// ---- MB03NY: singular values of A - j*omega*I. mats = [A, s]; scalars = [omega, smallest] ----

fn mb03ny_make(n: usize, rng: &mut SmallRng) -> Problem {
    let omega = if rng.random_bool(0.3) { 0.0 } else { rng.random_range(-2.0..2.0) };
    Problem { mats: vec![random_mat(rng, n, n), Mat::zeros(n, 1)], scalars: vec![omega, 0.0], ..Default::default() }
}

fn mb03ny_rust(p: &mut Problem) -> Status {
    let r = mb03::mb03ny(p.scalars[0], p.mats[0].as_ref());
    if let Ok((sm, s)) = &r {
        p.scalars[1] = *sm;
        p.mats[1] = col(s);
    }
    Status::from_result(&r)
}

fn mb03ny_fortran(p: &mut Problem) -> Status {
    // Copy A: the Fortran destroys it when OMEGA = 0, the Rust leaves it intact.
    // Pack it with LDA = N when square: MB03NY passes N, not LDA, as DGESVD's leading dimension.
    let src = &p.mats[0];
    let n = src.ncols();
    let rows = if src.nrows() == n { n } else { src.nrows() };
    let mut a: Vec<f64> = (0..n).flat_map(|j| (0..rows).map(move |i| src[(i, j)])).collect();
    a.push(0.0);
    let (mut nn, mut lda, mut omega, mut info) = (dim(n), dim(rows.max(1)), p.scalars[0], 0);
    let mut s = vec![0.0; n.max(1)];
    let mut ldwork = dim(5 * n + 64 * n + 64);
    let mut dwork = vec![0.0; ldwork as usize];
    let mut lcwork = dim(n * n + 3 * n + 64 * n + 64);
    let mut cwork = vec![[0.0f64; 2]; lcwork as usize];
    let sm = unsafe {
        ffi::mb03ny_(&mut nn, &mut omega, a.as_mut_ptr(), &mut lda, s.as_mut_ptr(), dwork.as_mut_ptr(), &mut ldwork, cwork.as_mut_ptr(), &mut lcwork, &mut info)
    };
    if info == 0 {
        p.scalars[1] = sm;
        p.mats[1] = col(&s[..n]);
    }
    Status::from_info(info)
}

// ---- Rank-revealing QR/RQ (MB03OD/OY/PD/PY).
// mats = [A, tau (min(m,n) x 1), sval (3 x 1)]; scalars = [rcond, svlmax];
// ints = [job, rank, jpvt...] with jpvt holding 0/1 initial flags on entry, a 0-based permutation on exit.

fn rank_make(n: usize, rng: &mut SmallRng) -> Problem {
    let m = if rng.random_bool(0.5) { n + n / 3 } else { (n - n / 4).max(1) };
    let k = m.min(n);
    // Numerical rank r with a clear gap (1e-10 noise), so both sides make the same rank decision.
    let r = rng.random_range(0..=k);
    let b = random_mat(rng, m, r);
    let c = random_mat(rng, r, n);
    let noise = random_mat(rng, m, n);
    let a = &b * &c + noise * 1e-10;
    let job = rng.random_range(0..2);
    let rcond = [1e-8, 1e-3][rng.random_range(0..2)];
    let svlmax = if rng.random_bool(0.5) { 0.0 } else { rng.random_range(0.5..4.0) };
    let len = m.max(n);
    let mut ints = vec![job, -1];
    ints.extend((0..len).map(|_| rng.random_bool(0.1) as i32));
    Problem { mats: vec![a, Mat::zeros(k, 1), Mat::zeros(3, 1)], scalars: vec![rcond, svlmax], ints }
}

/// Zero A outside the triangular factor that the 'N' jobs (no factorization) expect: R upper
/// triangular in the leading columns (QR) or in the trailing rows and columns (RQ).
fn triangular_for(p: &mut Problem, rq: bool) {
    let a = &mut p.mats[0];
    let (m, n) = a.shape();
    for j in 0..n {
        for i in 0..m {
            let keep = if rq { i + n <= j + m || (m > n && i < m - n) } else { i <= j };
            if !keep {
                a[(i, j)] = 0.0;
            }
        }
    }
}

fn put_rank(p: &mut Problem, rank: usize, sval: [f64; 3], tau: &[f64], jpvt: Option<&[usize]>) {
    p.ints[1] = rank as i32;
    p.mats[2] = col(&sval);
    if !tau.is_empty() {
        p.mats[1] = col(tau);
    }
    if let Some(j) = jpvt {
        for (d, &s) in p.ints[2..].iter_mut().zip(j) {
            *d = s as i32;
        }
    }
}

fn fortran_jpvt(p: &Problem, len: usize) -> Vec<i32> {
    p.ints[2..2 + len].to_vec()
}

fn put_fortran(p: &mut Problem, rank: i32, sval: &[f64], tau: &[f64], jpvt: Option<&[i32]>) {
    p.ints[1] = rank;
    p.mats[2] = col(sval);
    p.mats[1] = col(tau);
    if let Some(j) = jpvt {
        for (d, &s) in p.ints[2..].iter_mut().zip(j) {
            *d = s - 1;
        }
    }
}

const JOBQR: [(mb03::JobQr, u8); 2] = [(mb03::JobQr::Factor, b'Q'), (mb03::JobQr::Given, b'N')];

fn mb03od_rust(p: &mut Problem) -> Status {
    let (job, _) = pick(&JOBQR, p.ints[0]);
    if job == mb03::JobQr::Given {
        triangular_for(p, false);
    }
    let n = p.mats[0].ncols();
    let initial: Vec<bool> = p.ints[2..2 + n].iter().map(|&f| f != 0).collect();
    let (rcond, svlmax) = (p.scalars[0], p.scalars[1]);
    let r = mb03::mb03od(job, p.mats[0].as_mut(), &initial, rcond, svlmax);
    if let Ok(o) = &r {
        let jp = (job == mb03::JobQr::Factor).then_some(&o.jpvt[..]);
        put_rank(p, o.rank, o.sval, &o.tau, jp);
    }
    Status::from_result(&r)
}

fn mb03od_fortran(p: &mut Problem) -> Status {
    let (job, c) = pick(&JOBQR, p.ints[0]);
    if job == mb03::JobQr::Given {
        triangular_for(p, false);
    }
    let a = &mut p.mats[0];
    let (m, n) = a.shape();
    let mut jpvt = fortran_jpvt(p, n);
    let a = &mut p.mats[0];
    let (mut mm, mut nn, mut lda, mut rank, mut info) = (dim(m), dim(n), ld(a), 0, 0);
    let [mut rcond, mut svlmax] = p.scalars[..] else { unreachable!() };
    let mut tau = vec![0.0; m.min(n).max(1)];
    let mut sval = [0.0; 3];
    let mut dwork = vec![0.0; 3 * n.max(1)];
    unsafe {
        ffi::mb03od_(&c, &mut mm, &mut nn, a.as_ptr_mut(), &mut lda, jpvt.as_mut_ptr(), &mut rcond, &mut svlmax, tau.as_mut_ptr(), &mut rank, sval.as_mut_ptr(), dwork.as_mut_ptr(), &mut info, 1);
    }
    if info == 0 {
        let factor = job == mb03::JobQr::Factor;
        let tau = if factor { &tau[..m.min(n)] } else { &[][..] };
        let jp = factor.then_some(&jpvt[..]);
        let cur = vecof(&p.mats[1]);
        put_fortran(p, rank, &sval, if factor { tau } else { &cur }, jp);
    }
    Status::from_info(info)
}

/// RCOND < 0: rejected by both sides (OD/PD INFO = -7).
fn mb03od_bad_rcond() -> Problem {
    let mut p = rank_make(4, &mut crate::rng(2));
    p.scalars[0] = -1.0;
    p
}

/// RCOND > 1: rejected by both sides (OY/PY INFO = -5).
fn rank_bad_rcond() -> Problem {
    let mut p = rank_make(4, &mut crate::rng(3));
    p.scalars[0] = 2.0;
    p
}

fn mb03oy_rust(p: &mut Problem) -> Status {
    let (rcond, svlmax) = (p.scalars[0], p.scalars[1]);
    let r = mb03::mb03oy(p.mats[0].as_mut(), rcond, svlmax);
    if let Ok(o) = &r {
        put_rank(p, o.rank, o.sval, &o.tau, Some(&o.jpvt));
    }
    Status::from_result(&r)
}

fn mb03oy_fortran(p: &mut Problem) -> Status {
    let a = &mut p.mats[0];
    let (m, n) = a.shape();
    let (mut mm, mut nn, mut lda, mut rank, mut info) = (dim(m), dim(n), ld(a), 0, 0);
    let [mut rcond, mut svlmax] = p.scalars[..] else { unreachable!() };
    let mut jpvt = vec![0; n.max(1)];
    let mut tau = vec![0.0; m.min(n).max(1)];
    let mut sval = [0.0; 3];
    let mut dwork = vec![0.0; 3 * n.max(1)];
    unsafe {
        ffi::mb03oy_(&mut mm, &mut nn, a.as_ptr_mut(), &mut lda, &mut rcond, &mut svlmax, &mut rank, sval.as_mut_ptr(), jpvt.as_mut_ptr(), tau.as_mut_ptr(), dwork.as_mut_ptr(), &mut info);
    }
    if info == 0 {
        put_fortran(p, rank, &sval, &tau[..m.min(n)], Some(&jpvt[..n]));
    }
    Status::from_info(info)
}

/// Purpose: Compare only the part of a rank-revealing QR that the rank decision determines.
/// Rationale: Beyond the rank, columns are at noise level (1e-10); their pivot order and reflectors
/// follow from rounding in the norm downdating, so rows RANK+1:M of R, the trailing TAU and the trailing
/// pivots are not reproducible between implementations. With min(M,N) = 0 the Fortran leaves JPVT unset.
fn clean_qr(p: &mut Problem) {
    let rank = p.ints[1] as usize;
    let (m, n) = p.mats[0].shape();
    keep_rows(&mut p.mats[0], 0, rank);
    if m.min(n) == 0 {
        p.ints.truncate(2);
    } else {
        p.ints.truncate(2 + rank);
    }
    clean_tau_rank(p);
    clean_sval3(p);
}

/// RQ analogue of [`clean_qr`]: R22 lives in the trailing RANK rows.
fn clean_rq(p: &mut Problem) {
    let rank = p.ints[1] as usize;
    let (m, n) = p.mats[0].shape();
    keep_rows(&mut p.mats[0], m - rank.min(m), m);
    if m.min(n) == 0 {
        p.ints.truncate(2);
    } else {
        // Pivots of the leading M-RANK (noise) rows are not reproducible.
        for v in &mut p.ints[2..2 + m - rank.min(m)] {
            *v = 0;
        }
    }
    clean_tau_rank_rows(p);
    clean_sval3(p);
}

/// SVAL(3) includes the next (noise-level) pivot when RANK < min(M,N), so it shares that pivot's non-reproducibility.
fn clean_sval3(p: &mut Problem) {
    let (m, n) = p.mats[0].shape();
    if (p.ints[1] as usize) < m.min(n) {
        p.mats[2][(2, 0)] = 0.0;
    }
}

fn keep_rows(a: &mut Mat<f64>, lo: usize, hi: usize) {
    for j in 0..a.ncols() {
        for i in (0..a.nrows()).filter(|i| *i < lo || *i >= hi) {
            a[(i, j)] = 0.0;
        }
    }
}

/// Only TAU(1:RANK) is defined by MB03OY (leading reflectors).
fn clean_tau_rank(p: &mut Problem) {
    let rank = p.ints[1] as usize;
    let tau = &mut p.mats[1];
    for i in rank..tau.nrows() {
        tau[(i, 0)] = 0.0;
    }
}

/// Only the trailing RANK entries of TAU are defined by MB03PY (trailing reflectors).
fn clean_tau_rank_rows(p: &mut Problem) {
    let rank = p.ints[1] as usize;
    let tau = &mut p.mats[1];
    let k = tau.nrows();
    for i in 0..k - rank.min(k) {
        tau[(i, 0)] = 0.0;
    }
}

fn mb03pd_rust(p: &mut Problem) -> Status {
    let factor = p.ints[0] == 0;
    if !factor {
        triangular_for(p, true);
    }
    let m = p.mats[0].nrows();
    let mut jpvt: Vec<usize> = p.ints[2..2 + m].iter().map(|&f| f as usize).collect();
    let (rcond, svlmax) = (p.scalars[0], p.scalars[1]);
    let r = mb03::mb03pd(p.mats[0].as_mut(), factor.then_some(&mut jpvt[..]), rcond, svlmax);
    if let Ok(o) = &r {
        put_rank(p, o.rank, o.sval, &o.tau, factor.then_some(&jpvt[..]));
    }
    Status::from_result(&r)
}

fn mb03pd_fortran(p: &mut Problem) -> Status {
    let factor = p.ints[0] == 0;
    if !factor {
        triangular_for(p, true);
    }
    let (m, n) = p.mats[0].shape();
    let mut jpvt = fortran_jpvt(p, m);
    let a = &mut p.mats[0];
    let c = if factor { b'R' } else { b'N' };
    let (mut mm, mut nn, mut lda, mut rank, mut info) = (dim(m), dim(n), ld(a), 0, 0);
    let [mut rcond, mut svlmax] = p.scalars[..] else { unreachable!() };
    let mut tau = vec![0.0; m.min(n).max(1)];
    let mut sval = [0.0; 3];
    let mut dwork = vec![0.0; 3 * m.max(1)];
    unsafe {
        ffi::mb03pd_(&c, &mut mm, &mut nn, a.as_ptr_mut(), &mut lda, jpvt.as_mut_ptr(), &mut rcond, &mut svlmax, tau.as_mut_ptr(), &mut rank, sval.as_mut_ptr(), dwork.as_mut_ptr(), &mut info, 1);
    }
    if info == 0 {
        let cur = vecof(&p.mats[1]);
        let tau = if factor { &tau[..m.min(n)] } else { &cur[..] };
        put_fortran(p, rank, &sval, tau, factor.then_some(&jpvt[..]));
    }
    Status::from_info(info)
}

fn mb03py_rust(p: &mut Problem) -> Status {
    let (rcond, svlmax) = (p.scalars[0], p.scalars[1]);
    let r = mb03::mb03py(p.mats[0].as_mut(), rcond, svlmax);
    if let Ok(o) = &r {
        put_rank(p, o.rank, o.sval, &o.tau, Some(&o.jpvt));
    }
    Status::from_result(&r)
}

fn mb03py_fortran(p: &mut Problem) -> Status {
    let a = &mut p.mats[0];
    let (m, n) = a.shape();
    let (mut mm, mut nn, mut lda, mut rank, mut info) = (dim(m), dim(n), ld(a), 0, 0);
    let [mut rcond, mut svlmax] = p.scalars[..] else { unreachable!() };
    let mut jpvt = vec![0; m.max(1)];
    let mut tau = vec![0.0; m.min(n).max(1)];
    let mut sval = [0.0; 3];
    let mut dwork = vec![0.0; 3 * m.max(1)];
    unsafe {
        ffi::mb03py_(&mut mm, &mut nn, a.as_ptr_mut(), &mut lda, &mut rcond, &mut svlmax, &mut rank, sval.as_mut_ptr(), jpvt.as_mut_ptr(), tau.as_mut_ptr(), dwork.as_mut_ptr(), &mut info);
    }
    if info == 0 {
        put_fortran(p, rank, &sval, &tau[..m.min(n)], Some(&jpvt[..m]));
    }
    Status::from_info(info)
}

// ---- Real Schur matrices (MB03QD, MB03QX) ----

/// Upper quasi-triangular in standard Schur form: a 2x2 block (equal diagonal,
/// off-diagonals of opposite sign) starts at roughly every third position.
fn schur(n: usize, rng: &mut SmallRng) -> Mat<f64> {
    let mut a = random_mat(rng, n, n);
    keep_triangle(&mut a, true);
    let mut j = 0;
    while j < n {
        if j + 1 < n && rng.random_bool(0.35) {
            let d = rng.random_range(-1.5..1.5);
            a[(j, j)] = d;
            a[(j + 1, j + 1)] = d;
            let (x, y): (f64, f64) = (rng.random_range(0.2..1.0), rng.random_range(0.2..1.0));
            a[(j, j + 1)] = x;
            a[(j + 1, j)] = -y;
            j += 2;
        } else {
            j += 1;
        }
    }
    a
}

/// Block starts of a quasi-triangular `a`, plus `n`.
fn block_bounds(a: &Mat<f64>) -> Vec<usize> {
    let n = a.nrows();
    let mut b = vec![0];
    let mut j = 0;
    while j < n {
        j += if j + 1 < n && a[(j + 1, j)] != 0.0 { 2 } else { 1 };
        b.push(j);
    }
    b
}

fn mb03qx_make(n: usize, rng: &mut SmallRng) -> Problem {
    let mut t = schur(n, rng);
    // Garbage below the subdiagonal: documented as not referenced.
    for j in 0..n {
        for i in j + 2..n {
            t[(i, j)] = 7.0;
        }
    }
    Problem { mats: vec![t, Mat::zeros(n, 1), Mat::zeros(n, 1)], ..Default::default() }
}

/// 8 x 9 T: Rust rejects the shape, Fortran sees LDT = 8 < N = 9 (INFO = -3).
fn mb03qx_bad() -> Problem {
    Problem { mats: vec![ones(SHORT, BAD_N), Mat::zeros(BAD_N, 1), Mat::zeros(BAD_N, 1)], ..Default::default() }
}

fn mb03qx_rust(p: &mut Problem) -> Status {
    let r = mb03::mb03qx(p.mats[0].as_ref());
    if let Ok((wr, wi)) = &r {
        p.mats[1] = col(wr);
        p.mats[2] = col(wi);
    }
    Status::from_result(&r)
}

fn mb03qx_fortran(p: &mut Problem) -> Status {
    let [t, wr, wi] = &mut p.mats[..] else { unreachable!() };
    let (mut n, mut ldt, mut info) = (dim(t.ncols()), ld(t), 0);
    unsafe { ffi::mb03qx_(&mut n, t.as_ptr_mut(), &mut ldt, wr.as_ptr_mut(), wi.as_ptr_mut(), &mut info) };
    Status::from_info(info)
}

// ---- MB03QD: reorder Schur blocks. mats = [A, U]; scalars = [alpha]; ints = [dico, stdom, jobu, nlow, nsup, ndim] ----

const STDOM: [(Stdom, u8); 2] = [(Stdom::Stable, b'S'), (Stdom::Unstable, b'U')];
const JOBU: [(mb03::JobU, u8); 2] = [(mb03::JobU::Identity, b'I'), (mb03::JobU::Update, b'U')];

fn mb03qd_make(n: usize, rng: &mut SmallRng) -> Problem {
    let n = n.max(1);
    let a = schur(n, rng);
    let b = block_bounds(&a);
    // nlow/nsup on block boundaries, except ~1 in 10 cases that may split a block (INFO = 1).
    let i = rng.random_range(0..b.len() - 1);
    let k = rng.random_range(i + 1..b.len());
    let (mut nlow, mut nsup) = (b[i], b[k] - 1);
    if rng.random_bool(0.1) {
        nlow = rng.random_range(0..n);
        nsup = rng.random_range(nlow..n);
    }
    let mut ints = modes(rng, &[2, 2, 2]);
    let alpha = if ints[0] == 0 { rng.random_range(-1.0..1.0) } else { rng.random_range(0.3..1.8) };
    ints.extend([nlow as i32, nsup as i32, -1]);
    Problem { mats: vec![a, random_mat(rng, n, n)], scalars: vec![alpha], ints }
}

fn mb03qd_rust(p: &mut Problem) -> Status {
    let i = p.ints.clone();
    let [a, u] = &mut p.mats[..] else { unreachable!() };
    let r = mb03::mb03qd(pick(&DICO, i[0]).0, pick(&STDOM, i[1]).0, pick(&JOBU, i[2]).0, i[3] as usize, i[4] as usize, p.scalars[0], a.as_mut(), u.as_mut());
    if let Ok(nd) = r {
        p.ints[5] = nd as i32;
    }
    Status::from_result(&r)
}

fn mb03qd_fortran(p: &mut Problem) -> Status {
    let i = p.ints.clone();
    let (dico, stdom, jobu) = (pick(&DICO, i[0]).1, pick(&STDOM, i[1]).1, pick(&JOBU, i[2]).1);
    let [a, u] = &mut p.mats[..] else { unreachable!() };
    let n = a.ncols();
    let (mut nn, mut nlow, mut nsup, mut lda, mut ldu, mut ndim, mut info) = (dim(n), i[3] + 1, i[4] + 1, ld(a), ld(u), 0, 0);
    let mut alpha = p.scalars[0];
    let mut dwork = vec![0.0; n.max(1)];
    unsafe {
        ffi::mb03qd_(&dico, &stdom, &jobu, &mut nn, &mut nlow, &mut nsup, &mut alpha, a.as_ptr_mut(), &mut lda, u.as_ptr_mut(), &mut ldu, &mut ndim, dwork.as_mut_ptr(), &mut info, 1, 1, 1);
    }
    if info == 0 {
        p.ints[5] = ndim;
    }
    Status::from_info(info)
}

/// Fortran zeroes A below the first subdiagonal; compare only the Hessenberg part.
fn mb03qd_clean(p: &mut Problem) {
    keep_band(&mut p.mats[0], 1, usize::MAX / 2);
}

/// Discrete-time ALPHA < 0: rejected by both sides (INFO = -7).
fn mb03qd_bad_alpha() -> Problem {
    let mut p = mb03qd_make(4, &mut crate::rng(4));
    p.ints[0] = 1;
    p.scalars[0] = -1.0;
    p
}
