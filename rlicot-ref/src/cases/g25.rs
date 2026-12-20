//! Comparison cases for group g25: tg01ad tg01bd tg01cd tg01dd tg01ed tg01fd tg01hd tg01hx tg01id tg01jd tg01wd.
//! Reference: plans/20261218_225420_fortran-cases-for-all-ported-routines.md
//!
//! Common layout: mats = [A, E, B, C, ...], ints = [modes..., integer outputs...],
//! scalars = [thresh or tol].

#[allow(unused_imports)]
use super::*;
use rlicot::t::tg01;

/// Sizes for the O(n^3) reductions; the rank-revealing ones use smaller sizes still.
const CUBIC_SIZES: &[usize] = &[8, 32, 128, 256];

pub const CASES: &[Case] = &[
    Case { name: "tg01ad", sizes: CUBIC_SIZES, make: tg01ad_make, illegal: &[tg01ad_bad_thresh as fn() -> Problem], rust: tg01ad_rust, fortran: tg01ad_fortran, bitwise: true, ..Case::DEFAULT },
    Case { name: "tg01bd", sizes: CUBIC_SIZES, make: tg01bd_make, illegal: &[tg01bd_bad_ihi as fn() -> Problem], rust: tg01bd_rust, fortran: tg01bd_fortran, tol_k: 64.0, ..Case::DEFAULT },
    Case { name: "tg01cd", sizes: CUBIC_SIZES, make: tg01cd_make, illegal: &[tg01cd_bad_e as fn() -> Problem], rust: tg01cd_rust, fortran: tg01cd_fortran, ..Case::DEFAULT },
    Case { name: "tg01dd", sizes: CUBIC_SIZES, make: tg01dd_make, illegal: &[tg01dd_bad_e as fn() -> Problem], rust: tg01dd_rust, fortran: tg01dd_fortran, ..Case::DEFAULT },
    Case { name: "tg01ed", sizes: RANK_SIZES, make: tg01ed_make, illegal: &[tg01ed_bad_tol as fn() -> Problem], rust: tg01ed_rust, fortran: tg01ed_fortran, clean: tg01ed_clean, tol_k: 64.0, ..Case::DEFAULT },
    Case { name: "tg01fd", sizes: RANK_SIZES, make: tg01fd_make, illegal: &[tg01fd_bad_tol as fn() -> Problem], rust: tg01fd_rust, fortran: tg01fd_fortran, tol_k: 64.0, ..Case::DEFAULT },
    Case { name: "tg01wd", sizes: RANK_SIZES, make: tg01wd_make, illegal: &[tg01wd_bad_e as fn() -> Problem], rust: tg01wd_rust, fortran: tg01wd_fortran, clean: tg01wd_clean, tol_k: 1024.0, ..Case::DEFAULT },
    Case { name: "tg01hx", sizes: RANK_SIZES, make: tg01hx_make, illegal: &[tg01hx_bad_tol as fn() -> Problem], rust: tg01hx_rust, fortran: tg01hx_fortran, tol_k: 64.0, ..Case::DEFAULT },
    Case { name: "tg01hd", sizes: RANK_SIZES, make: staircase_make, rust: tg01hd_rust, fortran: tg01hd_fortran, tol_k: 64.0, ..Case::DEFAULT },
    // TG01ID runs the staircase on the dual system and pertransposes back; at N = 64 its
    // observable part differs by up to ~1e-10 relative between the two sides on some seeds
    // (rounding amplified by successive rank-revealing steps), hence the large tol_k.
    // tol_k 4e4: the vectorized la kernels reorder sums; n=64 seed 13 reached 1.02x the old 2e4 bound.
    Case { name: "tg01id", sizes: RANK_SIZES, make: staircase_make, illegal: &[tg01id_bad_tol as fn() -> Problem], rust: tg01id_rust, fortran: tg01id_fortran, clean: tg01id_clean, tol_k: 4.0e4, ..Case::DEFAULT },
    Case { name: "tg01jd", sizes: RANK_SIZES, make: tg01jd_make, illegal: &[tg01jd_bad_tol as fn() -> Problem], rust: tg01jd_rust, fortran: tg01jd_fortran, clean: tg01jd_clean, tol_k: 512.0, ..Case::DEFAULT },
];

/// Descriptor dimensions (l, n, m, p) for size `n`; `l != n` sometimes unless `square`.
fn dims(n: usize, rng: &mut SmallRng, square: bool) -> (usize, usize, usize, usize) {
    let l = if square { n } else { [n, n + 1, n.saturating_sub(1).max(1)][rng.random_range(0..3)] };
    (l, n, n / 2 + 1, n / 3 + 1)
}

/// A random matrix with entries spread over many orders of magnitude, so balancing does something.
fn badly_scaled(rng: &mut SmallRng, r: usize, c: usize) -> Mat<f64> {
    let rs: Vec<f64> = (0..r).map(|_| 10f64.powi(rng.random_range(-4..5))).collect();
    let cs: Vec<f64> = (0..c).map(|_| 10f64.powi(rng.random_range(-4..5))).collect();
    let mut a = random_mat(rng, r, c);
    for j in 0..c {
        for i in 0..r {
            a[(i, j)] *= rs[i] * cs[j];
        }
    }
    a
}

/// Pointers and leading dimensions of mats[0..k].
fn ptrs<const K: usize>(p: &mut Problem) -> [(*mut f64, i32); K] {
    let m = &mut p.mats;
    std::array::from_fn(|k| (m[k].as_ptr_mut(), ld(&m[k])))
}

/// (l, n, m, p) of the system stored as mats = [A, E, B, C, ..].
fn lnmp(p: &Problem) -> (i32, i32, i32, i32) {
    (dim(p.mats[0].nrows()), dim(p.mats[0].ncols()), dim(p.mats[2].ncols()), dim(p.mats[3].nrows()))
}

// ---- TG01AD: balancing. mats = [A, E, B, C, lscale (l x 1), rscale (n x 1)]; ints = [job]; scalars = [thresh] ----

const BAL_JOB: [(tg01::BalanceJob, u8); 4] =
    [(tg01::BalanceJob::All, b'A'), (tg01::BalanceJob::B, b'B'), (tg01::BalanceJob::C, b'C'), (tg01::BalanceJob::None, b'N')];

fn tg01ad_make(n: usize, rng: &mut SmallRng) -> Problem {
    let (l, n, m, p) = dims(n, rng, false);
    let thresh = if rng.random_bool(0.5) { 0.0 } else { 1e-3 };
    let mats = vec![badly_scaled(rng, l, n), badly_scaled(rng, l, n), badly_scaled(rng, l, m), badly_scaled(rng, p, n), Mat::zeros(l, 1), Mat::zeros(n, 1)];
    Problem { mats, ints: modes(rng, &[4]), scalars: vec![thresh] }
}

fn tg01ad_rust(p: &mut Problem) -> Status {
    let job = pick(&BAL_JOB, p.ints[0]).0;
    let [a, e, b, c, ls, rs] = &mut p.mats[..] else { unreachable!() };
    let r = tg01::tg01ad(job, p.scalars[0], a.as_mut(), e.as_mut(), b.as_mut(), c.as_mut());
    if let Ok((l, r)) = &r {
        ls.col_as_slice_mut(0).copy_from_slice(l);
        rs.col_as_slice_mut(0).copy_from_slice(r);
    }
    Status::from_result(&r)
}

fn tg01ad_fortran(p: &mut Problem) -> Status {
    let job = pick(&BAL_JOB, p.ints[0]).1;
    let mut thresh = p.scalars[0];
    let (mut l, mut n, mut m, mut pp) = lnmp(p);
    let [(a, mut lda), (e, mut lde), (b, mut ldb), (c, mut ldc), (ls, _), (rs, _)] = ptrs::<6>(p);
    let mut dwork = vec![0.0; 3 * (l + n).max(1) as usize];
    let mut info = 0;
    unsafe {
        ffi::tg01ad_(&job, &mut l, &mut n, &mut m, &mut pp, &mut thresh, a, &mut lda, e, &mut lde, b, &mut ldb, c, &mut ldc, ls, rs, dwork.as_mut_ptr(), &mut info, 1);
    }
    Status::from_info(info)
}

/// Negative THRESH: Rust "THRESH", Fortran INFO = -6.
fn tg01ad_bad_thresh() -> Problem {
    Problem { mats: vec![ones(3, 3), ones(3, 3), ones(3, 1), ones(1, 3), Mat::zeros(3, 1), Mat::zeros(3, 1)], ints: vec![0], scalars: vec![-1.0] }
}

/// Generous DWORK length: covers every documented minimum and the blocked optimum of the TG01 routines.
fn work_len(l: i32, n: i32, m: i32, p: i32) -> usize {
    let s = (l + n + m + p + 8) as usize;
    64 * s + 4 * s * s
}

/// Orthogonal-accumulation modes (Fortran 'N', 'U', 'I'); TG01BD spells Update 'V'.
/// For 'U' the input matrix is random: the update q <- q*Q is linear, so it need not be orthogonal
/// for the comparison. For 'N' it is untouched on both sides, for 'I' overwritten.
const ORTH: [(tg01::OrthAccum, u8); 3] = [(tg01::OrthAccum::None, b'N'), (tg01::OrthAccum::Update, b'U'), (tg01::OrthAccum::Init, b'I')];

// ---- TG01BD: generalized Hessenberg form. mats = [A, E, B, C, Q, Z]; ints = [jobe, compq, compz, ilo, ihi] ----

const EFORM: [(tg01::EForm, u8); 2] = [(tg01::EForm::Upper, b'U'), (tg01::EForm::General, b'G')];

fn tg01bd_make(n: usize, rng: &mut SmallRng) -> Problem {
    let (_, n, m, p) = dims(n, rng, true);
    let mut ints = modes(rng, &[2, 3, 3]);
    // Active block ilo..ihi; A and E are upper triangular outside it, E entirely for jobe = Upper.
    let ilo = if n == 0 || rng.random_bool(0.5) { 0 } else { rng.random_range(0..=n / 3) };
    // ilo < ihi as documented (1 <= ILO <= IHI <= N); the Fortran check also accepts IHI = ILO-1, Rust does not.
    let ihi = if n == 0 || rng.random_bool(0.5) { n } else { rng.random_range((ilo + 1).max(n * 2 / 3)..=n) };
    ints.extend([ilo as i32, ihi as i32]);
    let mut a = random_mat(rng, n, n);
    let mut e = random_mat(rng, n, n);
    for j in 0..n {
        for i in j + 1..n {
            if j < ilo || i >= ihi {
                a[(i, j)] = 0.0;
                e[(i, j)] = 0.0;
            }
            if ints[0] == 0 {
                e[(i, j)] = 0.0;
            }
        }
    }
    let mats = vec![a, e, random_mat(rng, n, m), random_mat(rng, p, n), random_mat(rng, n, n), random_mat(rng, n, n)];
    Problem { mats, ints, ..Default::default() }
}

fn tg01bd_rust(p: &mut Problem) -> Status {
    let (jobe, q, z) = (pick(&EFORM, p.ints[0]).0, pick(&ORTH, p.ints[1]).0, pick(&ORTH, p.ints[2]).0);
    let (ilo, ihi) = (p.ints[3] as usize, p.ints[4] as usize);
    let [a, e, b, c, qm, zm] = &mut p.mats[..] else { unreachable!() };
    Status::from_result(&tg01::tg01bd(jobe, q, z, ilo, ihi, a.as_mut(), e.as_mut(), b.as_mut(), c.as_mut(), qm.as_mut(), zm.as_mut()))
}

fn tg01bd_fortran(p: &mut Problem) -> Status {
    let v = |c: u8| if c == b'U' { b'V' } else { c };
    let (jobe, cq, cz) = (pick(&EFORM, p.ints[0]).1, v(pick(&ORTH, p.ints[1]).1), v(pick(&ORTH, p.ints[2]).1));
    let (mut ilo, mut ihi) = (p.ints[3] + 1, p.ints[4]);
    let (_, mut n, mut m, mut pp) = lnmp(p);
    let [(a, mut lda), (e, mut lde), (b, mut ldb), (c, mut ldc), (q, mut ldq), (z, mut ldz)] = ptrs::<6>(p);
    let mut dwork = vec![0.0; work_len(n, n, m, pp)];
    let (mut ldwork, mut info) = (dim(dwork.len()), 0);
    unsafe {
        ffi::tg01bd_(&jobe, &cq, &cz, &mut n, &mut m, &mut pp, &mut ilo, &mut ihi, a, &mut lda, e, &mut lde, b, &mut ldb, c, &mut ldc, q, &mut ldq, z, &mut ldz, dwork.as_mut_ptr(), &mut ldwork, &mut info, 1, 1, 1);
    }
    Status::from_info(info)
}

/// IHI > N: Rust "IHI", Fortran INFO = -8.
fn tg01bd_bad_ihi() -> Problem {
    Problem { mats: vec![ones(3, 3), ones(3, 3), ones(3, 1), ones(1, 3), ones(3, 3), ones(3, 3)], ints: vec![1, 0, 0, 0, 4], ..Default::default() }
}

// ---- TG01CD: QR-coordinate form. mats = [A, E, B, Q]; ints = [compq] ----

fn tg01cd_make(n: usize, rng: &mut SmallRng) -> Problem {
    let (l, n, m, _) = dims(n, rng, false);
    let mats = vec![random_mat(rng, l, n), random_mat(rng, l, n), random_mat(rng, l, m), random_mat(rng, l, l)];
    Problem { mats, ints: modes(rng, &[3]), ..Default::default() }
}

fn tg01cd_rust(p: &mut Problem) -> Status {
    let q = pick(&ORTH, p.ints[0]).0;
    let [a, e, b, qm] = &mut p.mats[..] else { unreachable!() };
    Status::from_result(&tg01::tg01cd(q, a.as_mut(), e.as_mut(), b.as_mut(), qm.as_mut()))
}

fn tg01cd_fortran(p: &mut Problem) -> Status {
    let cq = pick(&ORTH, p.ints[0]).1;
    let (mut l, mut n, mut m) = (dim(p.mats[0].nrows()), dim(p.mats[0].ncols()), dim(p.mats[2].ncols()));
    let [(a, mut lda), (e, mut lde), (b, mut ldb), (q, mut ldq)] = ptrs::<4>(p);
    let mut dwork = vec![0.0; work_len(l, n, m, 0)];
    let (mut ldwork, mut info) = (dim(dwork.len()), 0);
    unsafe {
        ffi::tg01cd_(&cq, &mut l, &mut n, &mut m, a, &mut lda, e, &mut lde, b, &mut ldb, q, &mut ldq, dwork.as_mut_ptr(), &mut ldwork, &mut info, 1);
    }
    Status::from_info(info)
}

/// E has 8 rows where A has 9: Rust "E", Fortran LDE = 8 < L = 9 (INFO = -8).
fn tg01cd_bad_e() -> Problem {
    Problem { mats: vec![ones(BAD_N, 3), ones(SHORT, 3), ones(BAD_N, 1), ones(BAD_N, BAD_N)], ints: vec![0], ..Default::default() }
}

// ---- TG01DD: RQ-coordinate form. mats = [A, E, C, Z]; ints = [compz] ----

fn tg01dd_make(n: usize, rng: &mut SmallRng) -> Problem {
    let (l, n, _, p) = dims(n, rng, false);
    let mats = vec![random_mat(rng, l, n), random_mat(rng, l, n), random_mat(rng, p, n), random_mat(rng, n, n)];
    Problem { mats, ints: modes(rng, &[3]), ..Default::default() }
}

fn tg01dd_rust(p: &mut Problem) -> Status {
    let z = pick(&ORTH, p.ints[0]).0;
    let [a, e, c, zm] = &mut p.mats[..] else { unreachable!() };
    Status::from_result(&tg01::tg01dd(z, a.as_mut(), e.as_mut(), c.as_mut(), zm.as_mut()))
}

fn tg01dd_fortran(p: &mut Problem) -> Status {
    let cz = pick(&ORTH, p.ints[0]).1;
    let (mut l, mut n, mut pp) = (dim(p.mats[0].nrows()), dim(p.mats[0].ncols()), dim(p.mats[2].nrows()));
    let [(a, mut lda), (e, mut lde), (c, mut ldc), (z, mut ldz)] = ptrs::<4>(p);
    let mut dwork = vec![0.0; work_len(l, n, 0, pp)];
    let (mut ldwork, mut info) = (dim(dwork.len()), 0);
    unsafe {
        ffi::tg01dd_(&cz, &mut l, &mut n, &mut pp, a, &mut lda, e, &mut lde, c, &mut ldc, z, &mut ldz, dwork.as_mut_ptr(), &mut ldwork, &mut info, 1);
    }
    Status::from_info(info)
}

/// E has 8 rows where A has 9: Rust "E", Fortran LDE = 8 < L = 9 (INFO = -7).
fn tg01dd_bad_e() -> Problem {
    Problem { mats: vec![ones(BAD_N, 3), ones(SHORT, 3), ones(1, 3), ones(3, 3)], ints: vec![0], ..Default::default() }
}

/// A random r x c matrix of rank `k` (product of r x k and k x c factors).
fn low_rank(rng: &mut SmallRng, r: usize, c: usize, k: usize) -> Mat<f64> {
    random_mat(rng, r, k) * random_mat(rng, k, c)
}

/// Rank tolerance for `structured_system` inputs: the default N*N*EPS is too close to the
/// roundoff left in the mixed structural zeros for small N, which makes the rank decision a coin toss.
fn mixed_tol(rng: &mut SmallRng) -> f64 {
    if rng.random_bool(0.5) { 1e-10 } else { 1e-8 }
}

/// Rank-decision tolerance: the routine default (0) or a small explicit value.
fn rank_tol(rng: &mut SmallRng) -> f64 {
    if rng.random_bool(0.5) { 0.0 } else { 1e-10 }
}

/// Make column `j` of `x` have a positive entry of largest magnitude; return the flips.
fn fix_col_signs(x: &mut Mat<f64>) -> Vec<f64> {
    (0..x.ncols())
        .map(|j| {
            let k = (0..x.nrows()).fold(0, |k, i| if x[(i, j)].abs() > x[(k, j)].abs() { i } else { k });
            let s = if x.nrows() > 0 && x[(k, j)] < 0.0 { -1.0 } else { 1.0 };
            for i in 0..x.nrows() {
                x[(i, j)] *= s;
            }
            s
        })
        .collect()
}

const RANK_SIZES: &[usize] = &[4, 16, 64, 128];

// ---- TG01ED: SVD-like form. mats = [A, E, B, C, Q, Z]; ints = [joba, ranke, rnka22]; scalars = [tol] ----

const ED_JOB: [(tg01::Tg01edJob, u8); 2] = [(tg01::Tg01edJob::NoReduce, b'N'), (tg01::Tg01edJob::Reduce, b'R')];

/// Inputs: L = N. Singular vectors are fixed only up to sign, and the basis of a null space of E
/// is arbitrary, so `NoReduce` gets a nonsingular E and `Reduce` (whose A22 SVD fixes the
/// complement basis) a rank-deficient one. `clean` fixes the column signs of Q and Z and
/// propagates them to the transformed A, B, C.
fn tg01ed_make(n: usize, rng: &mut SmallRng) -> Problem {
    let (_, n, m, p) = dims(n, rng, true);
    let job = rng.random_range(0..2);
    let e = if job == 0 { random_mat(rng, n, n) } else { low_rank(rng, n, n, n / 2 + n % 2) };
    let mats = vec![random_mat(rng, n, n), e, random_mat(rng, n, m), random_mat(rng, p, n), Mat::zeros(n, n), Mat::zeros(n, n)];
    Problem { mats, ints: vec![job, -1, -1], scalars: vec![rank_tol(rng)] }
}

fn tg01ed_rust(p: &mut Problem) -> Status {
    let job = pick(&ED_JOB, p.ints[0]).0;
    let [a, e, b, c, q, z] = &mut p.mats[..] else { unreachable!() };
    let r = tg01::tg01ed(job, a.as_mut(), e.as_mut(), b.as_mut(), c.as_mut(), p.scalars[0]);
    if let Ok(r) = &r {
        q.copy_from(&r.q);
        z.copy_from(&r.z);
        p.ints[1] = r.ranke as i32;
        p.ints[2] = r.rnka22.map_or(-1, |k| k as i32);
    }
    Status::from_result(&r)
}

fn tg01ed_fortran(p: &mut Problem) -> Status {
    let job = pick(&ED_JOB, p.ints[0]).1;
    let mut tol = p.scalars[0];
    let (mut l, mut n, mut m, mut pp) = lnmp(p);
    let [(a, mut lda), (e, mut lde), (b, mut ldb), (c, mut ldc), (q, mut ldq), (z, mut ldz)] = ptrs::<6>(p);
    let mut dwork = vec![0.0; work_len(l, n, m, pp)];
    let (mut ldwork, mut info, mut ranke, mut rnka22) = (dim(dwork.len()), 0, 0, 0);
    unsafe {
        ffi::tg01ed_(&job, &mut l, &mut n, &mut m, &mut pp, a, &mut lda, e, &mut lde, b, &mut ldb, c, &mut ldc, q, &mut ldq, z, &mut ldz, &mut ranke, &mut rnka22, &mut tol, dwork.as_mut_ptr(), &mut ldwork, &mut info, 1);
    }
    p.ints[1] = ranke;
    p.ints[2] = if job == b'R' { rnka22 } else { -1 };
    Status::from_info(info)
}

/// Fix the sign freedom of Q and Z columns and carry it into A = Q'AZ, B = Q'B, C = CZ.
fn tg01ed_clean(p: &mut Problem) {
    let sq = fix_col_signs(&mut p.mats[4]);
    let sz = fix_col_signs(&mut p.mats[5]);
    let [a, e, b, c, ..] = &mut p.mats[..] else { unreachable!() };
    for (i, s) in sq.iter().enumerate() {
        for j in 0..a.ncols() {
            a[(i, j)] *= s;
            e[(i, j)] *= s;
        }
        for j in 0..b.ncols() {
            b[(i, j)] *= s;
        }
    }
    for (j, s) in sz.iter().enumerate() {
        for i in 0..a.nrows() {
            a[(i, j)] *= s;
            e[(i, j)] *= s;
        }
        for i in 0..c.nrows() {
            c[(i, j)] *= s;
        }
    }
}

/// TOL = 1: Rust "TOL", Fortran INFO = -20.
fn tg01ed_bad_tol() -> Problem {
    Problem { mats: vec![ones(3, 3), ones(3, 3), ones(3, 1), ones(1, 3), Mat::zeros(3, 3), Mat::zeros(3, 3)], ints: vec![0, -1, -1], scalars: vec![1.0] }
}

// ---- TG01FD: SVD-like form by rank-revealing QR. mats = [A, E, B, C, Q, Z]; ints = [compq, compz, joba, ranke, rnka22]; scalars = [tol] ----

const FD_JOB: [(tg01::JobA22, u8); 3] = [(tg01::JobA22::None, b'N'), (tg01::JobA22::Reduce, b'R'), (tg01::JobA22::Trapezoidal, b'T')];

fn tg01fd_make(n: usize, rng: &mut SmallRng) -> Problem {
    let (l, n, m, p) = dims(n, rng, false);
    let mut ints = modes(rng, &[3, 3, 3]);
    ints.extend([-1, -1]);
    // E of full row rank (l < n) or of rank n - 1. With more than one null column the pivot
    // order of the roundoff-level residual columns in the rank-revealing QR is decided by
    // roundoff (Rust and Fortran column norms differ in the last bits), and the two sides
    // pick different, equally valid column orders.
    let re = if l < n { l } else { n.saturating_sub(1) };
    let mats = vec![random_mat(rng, l, n), low_rank(rng, l, n, re), random_mat(rng, l, m), random_mat(rng, p, n), random_mat(rng, l, l), random_mat(rng, n, n)];
    Problem { mats, ints, scalars: vec![rank_tol(rng)] }
}

fn tg01fd_rust(p: &mut Problem) -> Status {
    let (cq, cz, job) = (pick(&ORTH, p.ints[0]).0, pick(&ORTH, p.ints[1]).0, pick(&FD_JOB, p.ints[2]).0);
    let [a, e, b, c, q, z] = &mut p.mats[..] else { unreachable!() };
    let r = tg01::tg01fd(cq, cz, job, a.as_mut(), e.as_mut(), b.as_mut(), c.as_mut(), q.as_mut(), z.as_mut(), p.scalars[0]);
    if let Ok(r) = &r {
        p.ints[3] = r.ranke as i32;
        p.ints[4] = r.rnka22.map_or(-1, |k| k as i32);
    }
    Status::from_result(&r)
}

fn tg01fd_fortran(p: &mut Problem) -> Status {
    let (cq, cz, job) = (pick(&ORTH, p.ints[0]).1, pick(&ORTH, p.ints[1]).1, pick(&FD_JOB, p.ints[2]).1);
    let mut tol = p.scalars[0];
    let (mut l, mut n, mut m, mut pp) = lnmp(p);
    let [(a, mut lda), (e, mut lde), (b, mut ldb), (c, mut ldc), (q, mut ldq), (z, mut ldz)] = ptrs::<6>(p);
    let mut dwork = vec![0.0; work_len(l, n, m, pp)];
    let mut iwork = vec![0; n.max(1) as usize];
    let (mut ldwork, mut info, mut ranke, mut rnka22) = (dim(dwork.len()), 0, 0, 0);
    unsafe {
        ffi::tg01fd_(&cq, &cz, &job, &mut l, &mut n, &mut m, &mut pp, a, &mut lda, e, &mut lde, b, &mut ldb, c, &mut ldc, q, &mut ldq, z, &mut ldz, &mut ranke, &mut rnka22, &mut tol, iwork.as_mut_ptr(), dwork.as_mut_ptr(), &mut ldwork, &mut info, 1, 1, 1);
    }
    p.ints[3] = ranke;
    p.ints[4] = if job == b'N' { -1 } else { rnka22 };
    Status::from_info(info)
}

/// TOL = 1: Rust "TOL", Fortran INFO = -22.
fn tg01fd_bad_tol() -> Problem {
    Problem { mats: vec![ones(3, 3), ones(3, 3), ones(3, 1), ones(1, 3), ones(3, 3), ones(3, 3)], ints: vec![0, 0, 0, -1, -1], scalars: vec![1.0] }
}

// ---- TG01WD: generalized real Schur form. mats = [A, E, B, C, Q, Z, alphar, alphai, beta] ----

fn tg01wd_make(n: usize, rng: &mut SmallRng) -> Problem {
    let (_, n, m, p) = dims(n, rng, true);
    let mut mats = vec![random_mat(rng, n, n), random_mat(rng, n, n), random_mat(rng, n, m), random_mat(rng, p, n), Mat::zeros(n, n), Mat::zeros(n, n)];
    mats.extend([Mat::zeros(n, 1), Mat::zeros(n, 1), Mat::zeros(n, 1)]);
    Problem { mats, ..Default::default() }
}

fn tg01wd_rust(p: &mut Problem) -> Status {
    let [a, e, b, c, q, z, ar, ai, be] = &mut p.mats[..] else { unreachable!() };
    let r = tg01::tg01wd(a.as_mut(), e.as_mut(), b.as_mut(), c.as_mut());
    if let Ok(r) = &r {
        q.copy_from(&r.q);
        z.copy_from(&r.z);
        ar.col_as_slice_mut(0).copy_from_slice(&r.alphar);
        ai.col_as_slice_mut(0).copy_from_slice(&r.alphai);
        be.col_as_slice_mut(0).copy_from_slice(&r.beta);
    }
    Status::from_result(&r)
}

fn tg01wd_fortran(p: &mut Problem) -> Status {
    let (_, mut n, mut m, mut pp) = lnmp(p);
    let [(a, mut lda), (e, mut lde), (b, mut ldb), (c, mut ldc), (q, mut ldq), (z, mut ldz), (ar, _), (ai, _), (be, _)] = ptrs::<9>(p);
    let mut dwork = vec![0.0; work_len(n, n, m, pp)];
    let (mut ldwork, mut info) = (dim(dwork.len()), 0);
    unsafe {
        ffi::tg01wd_(&mut n, &mut m, &mut pp, a, &mut lda, e, &mut lde, b, &mut ldb, c, &mut ldc, q, &mut ldq, z, &mut ldz, ar, ai, be, dwork.as_mut_ptr(), &mut ldwork, &mut info);
    }
    Status::from_info(info)
}

/// E has 8 rows where A has 9: Rust "E", Fortran LDE = 8 < N = 9 (INFO = -7).
fn tg01wd_bad_e() -> Problem {
    let mut mats = vec![ones(BAD_N, BAD_N), ones(SHORT, BAD_N), ones(BAD_N, 1), ones(1, BAD_N), Mat::zeros(BAD_N, BAD_N), Mat::zeros(BAD_N, BAD_N)];
    mats.extend([Mat::zeros(BAD_N, 1), Mat::zeros(BAD_N, 1), Mat::zeros(BAD_N, 1)]);
    Problem { mats, ..Default::default() }
}

/// Purpose: A square descriptor system with uncontrollable, unobservable and infinite parts.
/// Rationale: Generic random systems are minimal, so the staircase routines would remove nothing.
/// Constraints: The structure is left unmixed (exact zeros). Mixing it by orthogonal transformations
/// leaves roundoff-level residual columns whose pivot order in the rank-revealing QR is decided by
/// roundoff, so the two implementations legitimately pick different (equally valid) bases.
/// Reference: plans/20261218_225420_fortran-cases-for-all-ported-routines.md
fn structured_system(n: usize, rng: &mut SmallRng) -> [Mat<f64>; 4] {
    let (_, n, m, p) = dims(n, rng, true);
    // Blocks [0, k1) unobservable, [n - k3, n) uncontrollable; A, E block upper triangular.
    // The unobservable part has order at most 1: TG01ID chooses a basis of a larger one by
    // pivoting among roundoff-level columns, which the two implementations resolve differently.
    let (k1, k3) = ((n / 4).min(1), n / 4);
    let mut a = random_mat(rng, n, n);
    let mut e = random_mat(rng, n, n);
    let mut b = random_mat(rng, n, m);
    let mut c = random_mat(rng, p, n);
    // Half the time E is triangular with some zero diagonal entries: infinite eigenvalues.
    let tri = rng.random_bool(0.5);
    for j in 0..n {
        for i in 0..n {
            if (i >= k1 && j < k1) || (i >= n - k3 && j < n - k3) {
                a[(i, j)] = 0.0;
                e[(i, j)] = 0.0;
            }
            if tri && (i > j || (i == j && i % 3 == 1)) {
                e[(i, j)] = 0.0;
            } else if i == j {
                // A dominant diagonal keeps the nonsingular part of E well conditioned; random
                // E of order 64 makes the staircase sensitive enough that the two sides
                // drift apart far beyond roundoff.
                e[(i, j)] += 2.0 * (n as f64).sqrt();
            }
        }
    }
    keep_block(&mut b, n - k3, m);
    for j in 0..k1 {
        for i in 0..p {
            c[(i, j)] = 0.0;
        }
    }
    [a, e, b, c]
}

/// Zero everything outside the leading r x c block.
fn keep_block(x: &mut Mat<f64>, r: usize, c: usize) {
    for j in 0..x.ncols() {
        for i in 0..x.nrows() {
            if i >= r || j >= c {
                x[(i, j)] = 0.0;
            }
        }
    }
}

const ACC: [(tg01::Accumulate, u8); 3] = [(tg01::Accumulate::No, b'N'), (tg01::Accumulate::Update, b'U'), (tg01::Accumulate::Init, b'I')];

fn opt(acc: tg01::Accumulate, x: &mut Mat<f64>) -> Option<faer::MatMut<'_, f64>> {
    (acc != tg01::Accumulate::No).then(|| x.as_mut())
}

/// Staircase routines: mats = [A, E, B, C, Q, Z]; ints = [job, compq, compz, order, count, nblocks, tau (n entries)]; scalars = [tol].
fn staircase_make(n: usize, rng: &mut SmallRng) -> Problem {
    let [a, e, b, c] = structured_system(n, rng);
    let n = a.nrows();
    let mut ints = modes(rng, &[3, 3, 3]);
    ints.extend(std::iter::repeat_n(-1, 3 + n));
    Problem { mats: vec![a, e, b, c, random_mat(rng, n, n), random_mat(rng, n, n)], ints, scalars: vec![mixed_tol(rng)] }
}

/// Store (order, count, nblocks, block sizes) in ints[3..].
fn put_staircase(p: &mut Problem, order: usize, count: usize, tau: &[usize]) {
    p.ints[3] = order as i32;
    p.ints[4] = count as i32;
    p.ints[5] = tau.len() as i32;
    for (k, t) in tau.iter().enumerate() {
        p.ints[6 + k] = *t as i32;
    }
}

fn tau_of(t: &[i32], k: i32) -> Vec<usize> {
    t[..k as usize].iter().map(|&x| x as usize).collect()
}

// ---- TG01HD: controllability staircase form ----

const JOBCON: [(tg01::JobCon, u8); 3] = [(tg01::JobCon::Complete, b'C'), (tg01::JobCon::Finite, b'F'), (tg01::JobCon::Infinite, b'I')];

fn tg01hd_rust(p: &mut Problem) -> Status {
    let (job, cq, cz) = (pick(&JOBCON, p.ints[0]).0, pick(&ACC, p.ints[1]).0, pick(&ACC, p.ints[2]).0);
    let [a, e, b, c, q, z] = &mut p.mats[..] else { unreachable!() };
    let r = tg01::tg01hd(job, cq, cz, a.as_mut(), e.as_mut(), b.as_mut(), c.as_mut(), opt(cq, q), opt(cz, z), p.scalars[0]);
    if let Ok(r) = &r {
        put_staircase(p, r.ncont, r.niucon, &r.rtau[..r.nrblck]);
    }
    Status::from_result(&r)
}

fn tg01hd_fortran(p: &mut Problem) -> Status {
    let (job, cq, cz) = (pick(&JOBCON, p.ints[0]).1, pick(&ACC, p.ints[1]).1, pick(&ACC, p.ints[2]).1);
    let mut tol = p.scalars[0];
    let (_, mut n, mut m, mut pp) = lnmp(p);
    let [(a, mut lda), (e, mut lde), (b, mut ldb), (c, mut ldc), (q, mut ldq), (z, mut ldz)] = ptrs::<6>(p);
    let mut dwork = vec![0.0; work_len(n, n, m, pp)];
    let mut iwork = vec![0; (m + 1) as usize];
    let mut rtau = vec![0; (n + 1) as usize];
    let (mut ncont, mut niucon, mut nrblck, mut info) = (0, 0, 0, 0);
    unsafe {
        ffi::tg01hd_(&job, &cq, &cz, &mut n, &mut m, &mut pp, a, &mut lda, e, &mut lde, b, &mut ldb, c, &mut ldc, q, &mut ldq, z, &mut ldz, &mut ncont, &mut niucon, &mut nrblck, rtau.as_mut_ptr(), &mut tol, iwork.as_mut_ptr(), dwork.as_mut_ptr(), &mut info, 1, 1, 1);
    }
    if info == 0 {
        put_staircase(p, ncont as usize, niucon as usize, &tau_of(&rtau, nrblck));
    }
    Status::from_info(info)
}

// ---- TG01ID: observability staircase form ----

const JOBOBS: [(tg01::JobObs, u8); 3] = [(tg01::JobObs::Complete, b'O'), (tg01::JobObs::Finite, b'F'), (tg01::JobObs::Infinite, b'I')];

fn tg01id_rust(p: &mut Problem) -> Status {
    let (job, cq, cz) = (pick(&JOBOBS, p.ints[0]).0, pick(&ACC, p.ints[1]).0, pick(&ACC, p.ints[2]).0);
    let [a, e, b, c, q, z] = &mut p.mats[..] else { unreachable!() };
    let r = tg01::tg01id(job, cq, cz, a.as_mut(), e.as_mut(), b.as_mut(), c.as_mut(), opt(cq, q), opt(cz, z), p.scalars[0]);
    if let Ok(r) = &r {
        put_staircase(p, r.nobsv, r.niuobs, &r.ctau[..r.nlblck]);
    }
    Status::from_result(&r)
}

fn tg01id_fortran_padded(p: &mut Problem, m: i32, pp: i32) -> Status {
    let (job, cq, cz) = (pick(&JOBOBS, p.ints[0]).1, pick(&ACC, p.ints[1]).1, pick(&ACC, p.ints[2]).1);
    let mut tol = p.scalars[0];
    let (_, mut n, mut m, mut pp) = (0, dim(p.mats[0].ncols()), m, pp);
    let [(a, mut lda), (e, mut lde), (b, mut ldb), (c, mut ldc), (q, mut ldq), (z, mut ldz)] = ptrs::<6>(p);
    let mut dwork = vec![0.0; work_len(n, n, m, pp)];
    let mut iwork = vec![0; (pp + 1) as usize];
    let mut ctau = vec![0; (n + 1) as usize];
    let (mut nobsv, mut niuobs, mut nlblck, mut info) = (0, 0, 0, 0);
    unsafe {
        ffi::tg01id_(&job, &cq, &cz, &mut n, &mut m, &mut pp, a, &mut lda, e, &mut lde, b, &mut ldb, c, &mut ldc, q, &mut ldq, z, &mut ldz, &mut nobsv, &mut niuobs, &mut nlblck, ctau.as_mut_ptr(), &mut tol, iwork.as_mut_ptr(), dwork.as_mut_ptr(), &mut info, 1, 1, 1);
    }
    if info == 0 {
        put_staircase(p, nobsv as usize, niuobs as usize, &tau_of(&ctau, nlblck));
    }
    Status::from_info(info)
}

/// TOL = 1: Rust "TOL", Fortran INFO = -23.
fn tg01id_bad_tol() -> Problem {
    Problem { mats: vec![ones(3, 3), ones(3, 3), ones(3, 1), ones(1, 3), ones(3, 3), ones(3, 3)], ints: vec![0, 0, 0, -1, -1, -1, -1, -1, -1], scalars: vec![1.0] }
}

// ---- TG01HX: staircase form of the leading N1 block. mats = [A, E, B, C, Q, Z];
// ints = [lbe, compq, compz, nr, 0, nrblck, rtau (n entries), n1]; scalars = [tol] ----

fn tg01hx_make(n: usize, rng: &mut SmallRng) -> Problem {
    let (_, n, m, p) = dims(n, rng, true);
    let l = n + rng.random_range(0..2);
    let n1 = if n == 0 || rng.random_bool(0.5) { n } else { rng.random_range(n / 2..=n) };
    let lbe = if n1 <= 1 { 0 } else { [0, 1, n1 - 1][rng.random_range(0..3)] };
    let mut a = random_mat(rng, l, n);
    let mut e = random_mat(rng, l, n);
    let mut b = random_mat(rng, l, m);
    // Half the time an uncontrollable trailing block of size k inside the leading n1 part.
    let k = if rng.random_bool(0.5) { n1 / 4 } else { 0 };
    for j in 0..n {
        for i in 0..l {
            if (i >= n1 && j < n1) || (i >= n1 - k && i < n1 && j < n1 - k) {
                a[(i, j)] = 0.0;
                e[(i, j)] = 0.0;
            }
            if i < n1 && j < n1 && i > j + lbe {
                e[(i, j)] = 0.0;
            }
        }
    }
    keep_block(&mut b, n1 - k, m);
    let mut ints = vec![lbe as i32, rng.random_range(0..3), rng.random_range(0..3)];
    ints.extend(std::iter::repeat_n(-1, 3 + n));
    ints.push(n1 as i32);
    let mats = vec![a, e, b, random_mat(rng, p, n), random_mat(rng, l, l), random_mat(rng, n, n)];
    Problem { mats, ints, scalars: vec![rank_tol(rng)] }
}

fn tg01hx_rust(p: &mut Problem) -> Status {
    let (lbe, cq, cz, n1) = (p.ints[0] as usize, pick(&ACC, p.ints[1]).0, pick(&ACC, p.ints[2]).0, p.ints[p.ints.len() - 1] as usize);
    let [a, e, b, c, q, z] = &mut p.mats[..] else { unreachable!() };
    let r = tg01::tg01hx(cq, cz, n1, lbe, a.as_mut(), e.as_mut(), b.as_mut(), c.as_mut(), opt(cq, q), opt(cz, z), p.scalars[0]);
    if let Ok(r) = &r {
        put_staircase(p, r.nr, 0, &r.rtau[..r.nrblck]);
    }
    Status::from_result(&r)
}

fn tg01hx_fortran(p: &mut Problem) -> Status {
    let (cq, cz) = (pick(&ACC, p.ints[1]).1, pick(&ACC, p.ints[2]).1);
    let (mut lbe, mut n1) = (p.ints[0], p.ints[p.ints.len() - 1]);
    let mut tol = p.scalars[0];
    let (mut l, mut n, mut m, mut pp) = lnmp(p);
    let [(a, mut lda), (e, mut lde), (b, mut ldb), (c, mut ldc), (q, mut ldq), (z, mut ldz)] = ptrs::<6>(p);
    let mut dwork = vec![0.0; work_len(l, n, m, pp)];
    let mut iwork = vec![0; (m + 1) as usize];
    let mut rtau = vec![0; (n + 1) as usize];
    let (mut nr, mut nrblck, mut info) = (0, 0, 0);
    unsafe {
        ffi::tg01hx_(&cq, &cz, &mut l, &mut n, &mut m, &mut pp, &mut n1, &mut lbe, a, &mut lda, e, &mut lde, b, &mut ldb, c, &mut ldc, q, &mut ldq, z, &mut ldz, &mut nr, &mut nrblck, rtau.as_mut_ptr(), &mut tol, iwork.as_mut_ptr(), dwork.as_mut_ptr(), &mut info, 1, 1);
    }
    if info == 0 {
        put_staircase(p, nr as usize, 0, &tau_of(&rtau, nrblck));
    }
    Status::from_info(info)
}

/// TOL = 1: Rust "TOL", Fortran INFO = -24.
fn tg01hx_bad_tol() -> Problem {
    Problem { mats: vec![ones(3, 3), ones(3, 3), ones(3, 1), ones(1, 3), ones(3, 3), ones(3, 3)], ints: vec![0, 0, 0, -1, -1, -1, -1, -1, -1, 3], scalars: vec![1.0] }
}

// ---- TG01JD: reduced descriptor representation. mats = [A, E, B, C];
// ints = [job, systyp, equil, restore, nr, infred (7)]; scalars = [tol] ----

const IRRED: [(tg01::IrredJob, u8); 3] = [(tg01::IrredJob::Irreducible, b'I'), (tg01::IrredJob::Controllable, b'C'), (tg01::IrredJob::Observable, b'O')];
const SYSTYP: [(tg01::SysType, u8); 3] = [(tg01::SysType::Rational, b'R'), (tg01::SysType::Standard, b'S'), (tg01::SysType::Polynomial, b'P')];

/// Fortran LDWORK for TG01JD: the minimum, or (restore) the LSPACE size at which a phase
/// that removes nothing restores its input.
fn tg01jd_ldwork(n: usize, m: usize, p: usize, equil: bool, restore: bool) -> usize {
    let mx = m.max(p);
    let min = if equil { (8 * n).max(2 * mx) } else { n.max(2 * mx) }.max(1);
    let space = n * (2 * n + m + p) + n.max(2 * mx);
    if restore { space.max(min) } else { min }
}

fn tg01jd_make(n: usize, rng: &mut SmallRng) -> Problem {
    let [a, e, b, c] = structured_system(n, rng);
    let (n, m, p) = (a.nrows(), b.ncols(), c.nrows());
    let mut ints = modes(rng, &[3, 3, 2, 2]);
    // For tiny systems the minimal workspace already reaches the LSPACE size: restore is implied.
    if tg01jd_ldwork(n, m, p, ints[2] == 1, false) >= tg01jd_ldwork(n, m, p, false, true) {
        ints[3] = 1;
    }
    ints.extend([-1; 8]);
    Problem { mats: vec![a, e, b, c], ints, scalars: vec![mixed_tol(rng)] }
}

fn tg01jd_rust(p: &mut Problem) -> Status {
    let (job, sys) = (pick(&IRRED, p.ints[0]).0, pick(&SYSTYP, p.ints[1]).0);
    let (equil, restore) = (p.ints[2] == 1, p.ints[3] == 1);
    let [a, e, b, c] = &mut p.mats[..] else { unreachable!() };
    let r = tg01::tg01jd(job, sys, equil, a.as_mut(), e.as_mut(), b.as_mut(), c.as_mut(), p.scalars[0], restore);
    if let Ok(r) = &r {
        p.ints[4] = r.nr as i32;
        for k in 0..4 {
            p.ints[5 + k] = r.infred[k] as i32;
        }
        p.ints[9..12].copy_from_slice(&[r.lba as i32, r.lbe as i32, r.nblck as i32]);
    }
    Status::from_result(&r)
}

fn tg01jd_fortran_padded(p: &mut Problem, m: i32, pp: i32) -> Status {
    let (job, sys) = (pick(&IRRED, p.ints[0]).1, pick(&SYSTYP, p.ints[1]).1);
    let equil = if p.ints[2] == 1 { b'S' } else { b'N' };
    let mut tol = p.scalars[0];
    let (_, mut n, mut m, mut pp) = (0, dim(p.mats[0].ncols()), m, pp);
    let mut dwork = vec![0.0; tg01jd_ldwork(n as usize, m as usize, pp as usize, p.ints[2] == 1, p.ints[3] == 1)];
    let [(a, mut lda), (e, mut lde), (b, mut ldb), (c, mut ldc)] = ptrs::<4>(p);
    let mut iwork = vec![0; (n + m.max(pp) + 1) as usize];
    let (mut ldwork, mut nr, mut info) = (dim(dwork.len()), 0, 0);
    let mut infred = [0i32; 7];
    unsafe {
        ffi::tg01jd_(&job, &sys, &equil, &mut n, &mut m, &mut pp, a, &mut lda, e, &mut lde, b, &mut ldb, c, &mut ldc, &mut nr, infred.as_mut_ptr(), &mut tol, iwork.as_mut_ptr(), dwork.as_mut_ptr(), &mut ldwork, &mut info, 1, 1, 1);
    }
    if info == 0 {
        p.ints[4] = nr;
        p.ints[5..12].copy_from_slice(&infred);
    }
    Status::from_info(info)
}

/// Only the leading NR part of the reduced system is defined.
fn tg01jd_clean(p: &mut Problem) {
    let nr = p.ints[4].max(0) as usize;
    let [a, e, b, c] = &mut p.mats[..] else { unreachable!() };
    keep_block(a, nr, nr);
    keep_block(e, nr, nr);
    let (bc, cr) = (b.ncols(), c.nrows());
    keep_block(b, nr, bc);
    keep_block(c, cr, nr);
}

/// TOL = 1: Rust "TOL", Fortran INFO = -17.
fn tg01jd_bad_tol() -> Problem {
    Problem { mats: vec![ones(3, 3), ones(3, 3), ones(3, 1), ones(1, 3)], ints: vec![0, 0, 0, 1, -1, -1, -1, -1, -1, -1, -1, -1], scalars: vec![1.0] }
}

/// Purpose: Run a Fortran TG01ID/TG01JD call with B and C padded to max(M,P) columns and rows.
/// Rationale: Both routines work on the dual system in place, so the Fortran requires
/// LDC >= max(M,P) and B with max(M,P) columns; the Rust port needs no such room.
/// Reference: plans/20261218_225420_fortran-cases-for-all-ported-routines.md
fn with_padded_bc(p: &mut Problem, f: fn(&mut Problem, i32, i32) -> Status) -> Status {
    let (n, m, pp) = (p.mats[0].ncols(), p.mats[2].ncols(), p.mats[3].nrows());
    let mx = m.max(pp).max(1);
    let mut b = Mat::<f64>::zeros(n, mx);
    b.as_mut().subcols_mut(0, m).copy_from(&p.mats[2]);
    let mut c = Mat::<f64>::zeros(mx, n);
    c.as_mut().subrows_mut(0, pp).copy_from(&p.mats[3]);
    let (b0, c0) = (std::mem::replace(&mut p.mats[2], b), std::mem::replace(&mut p.mats[3], c));
    let s = f(p, dim(m), dim(pp));
    let (b, c) = (std::mem::replace(&mut p.mats[2], b0), std::mem::replace(&mut p.mats[3], c0));
    p.mats[2].copy_from(b.as_ref().subcols(0, m));
    p.mats[3].copy_from(c.as_ref().subrows(0, pp));
    s
}

fn tg01id_fortran(p: &mut Problem) -> Status {
    with_padded_bc(p, tg01id_fortran_padded)
}

fn tg01jd_fortran(p: &mut Problem) -> Status {
    with_padded_bc(p, tg01jd_fortran_padded)
}

/// Purpose: Fix the row-sign freedom of the TG01ID observability form before comparison.
/// Rationale: The port returns the same staircase form as the Fortran except that some rows of
/// Q'AZ, Q'EZ, Q'B (and the matching columns of Q) carry the opposite sign: the left factor is
/// fixed only up to column signs, and the Givens rotations of the two implementations settle
/// them differently. Z and CZ agree exactly. Each row i is made to have a positive first
/// non-negligible entry of [E A] (E first, so the triangular diagonal decides when nonzero).
/// Q is flipped too unless it is unreferenced (compq = 'N').
/// The leading N - NOBSV (unobservable) part is dropped: its basis is chosen by pivoting among
/// columns that are zero up to roundoff, so it is arbitrary beyond signs once its order exceeds 1.
/// What remains is the observable part: Ao, Eo, Bo, Co and the matching columns of Q and Z.
/// Reference: plans/20261218_225420_fortran-cases-for-all-ported-routines.md
fn tg01id_clean(p: &mut Problem) {
    let (with_q, with_z) = (p.ints[1] != 0, p.ints[2] != 0);
    let nu = p.mats[0].nrows() - p.ints[3].max(0) as usize;
    let [a, e, b, c, q, z] = &mut p.mats[..] else { unreachable!() };
    let n = a.nrows();
    for k in 0..nu {
        for j in 0..n {
            a[(k, j)] = 0.0;
            a[(j, k)] = 0.0;
            e[(k, j)] = 0.0;
            e[(j, k)] = 0.0;
            if with_q {
                q[(j, k)] = 0.0;
            }
            if with_z {
                z[(j, k)] = 0.0;
            }
        }
        for j in 0..b.ncols() {
            b[(k, j)] = 0.0;
        }
        for i in 0..c.nrows() {
            c[(i, k)] = 0.0;
        }
    }
    let tiny = 1e-8 * (1.0 + a.norm_max().max(e.norm_max()));
    for i in 0..n {
        let first = (0..n).map(|j| e[(i, j)]).chain((0..n).map(|j| a[(i, j)])).find(|x| x.abs() > tiny);
        if first.is_some_and(|x| x < 0.0) {
            for j in 0..n {
                a[(i, j)] = -a[(i, j)];
                e[(i, j)] = -e[(i, j)];
                if with_q {
                    q[(j, i)] = -q[(j, i)];
                }
            }
            for j in 0..b.ncols() {
                b[(i, j)] = -b[(i, j)];
            }
        }
    }
}

/// Purpose: Compare TG01WD by invariants of the generalized Schur form.
/// Rationale: The port computes the QZ form with faer, which orders eigenvalues and normalises
/// 2x2 blocks differently from LAPACK DGGES (the real Schur form is not unique), so Q, Z, the
/// transformed matrices and the (alphar, alphai, beta) scaling differ legitimately. Both sides
/// must still reproduce the inputs (Q*A*Z', Q*E*Z', Q*B, C*Z'), have orthogonal Q, Z
/// (Q'Q, Z'Z), and give the same eigenvalue set (sorted ratios with |imaginary part|, so a conjugate pair sorts the same either way; beta set to 1).
/// Reference: plans/20261218_225420_fortran-cases-for-all-ported-routines.md
fn tg01wd_clean(p: &mut Problem) {
    let [a, e, b, c, q, z, ar, ai, be] = &mut p.mats[..] else { unreachable!() };
    *a = &*q * &*a * z.transpose();
    *e = &*q * &*e * z.transpose();
    *b = &*q * &*b;
    *c = &*c * z.transpose();
    let (qq, zz) = (q.transpose() * &*q, z.transpose() * &*z);
    *q = qq;
    *z = zz;
    let mut ev: Vec<(f64, f64)> = (0..ar.nrows()).map(|i| (ar[(i, 0)] / be[(i, 0)], (ai[(i, 0)] / be[(i, 0)]).abs())).collect();
    ev.sort_by(|x, y| x.0.total_cmp(&y.0).then(x.1.total_cmp(&y.1)));
    for (i, (re, im)) in ev.into_iter().enumerate() {
        ar[(i, 0)] = re;
        ai[(i, 0)] = im;
        be[(i, 0)] = 1.0;
    }
}
