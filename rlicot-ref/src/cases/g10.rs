//! Comparison cases for group g10: mb03qy mb03rd mb03rx mb03ry mb03sd mb03ud mb03vd mb03vy mb03wd mb03wx.
//! Reference: plans/20261218_225420_fortran-cases-for-all-ported-routines.md

#[allow(unused_imports)]
use super::*;
use faer::MatMut;
use crate::keep_band;
use rlicot::m::mb03;

/// Sizes for the O(n^3) iterative routines (Schur reordering, QR sweeps, eigenvalues).
const SMALL_SIZES: &[usize] = &[4, 16, 64, 128];
/// Sizes for direct O(n^3) routines.
const MID_SIZES: &[usize] = &[8, 64, 256];

/// Purpose: List every comparison case of group g10.
/// Reference: Req: SRS-VERIF-001, plans/20261218_225420_fortran-cases-for-all-ported-routines.md
pub const CASES: &[Case] = &[
    Case { name: "mb03qy", illegal: &[mb03qy_bad_l as fn() -> Problem], make: mb03qy_make, rust: mb03qy_rust, fortran: mb03qy_fortran, ..Case::DEFAULT },
    Case { name: "mb03rd", sizes: SMALL_SIZES, tol_k: 64.0, illegal: &[mb03rd_bad_pmax as fn() -> Problem], make: mb03rd_make, rust: mb03rd_rust, fortran: mb03rd_fortran, ..Case::DEFAULT },
    Case { name: "mb03rx", sizes: SMALL_SIZES, tol_k: 64.0, make: mb03rx_make, rust: mb03rx_rust, fortran: mb03rx_fortran, ..Case::DEFAULT },
    Case { name: "mb03ry", sizes: MID_SIZES, tol_k: 64.0, make: mb03ry_make, rust: mb03ry_rust, fortran: mb03ry_fortran, ..Case::DEFAULT },
    Case { name: "mb03sd", sizes: SMALL_SIZES, tol_k: 64.0, make: mb03sd_make, rust: mb03sd_rust, fortran: mb03sd_fortran, ..Case::DEFAULT },
    Case { name: "mb03ud", sizes: MID_SIZES, tol_k: 256.0, make: mb03ud_make, rust: mb03ud_rust, fortran: mb03ud_fortran, clean: mb03ud_clean, ..Case::DEFAULT },
    // tol_k 128: the vectorized la kernels reorder sums; n=17 seed 9 reached 1.06x the old 64 bound.
    Case { name: "mb03vd", sizes: MID_SIZES, tol_k: 128.0, make: mb03vd_make, rust: mb03vd_rust, fortran: mb03vd_fortran, ..Case::DEFAULT },
    Case { name: "mb03vy", sizes: MID_SIZES, tol_k: 16.0, make: mb03vy_make, rust: mb03vy_rust, fortran: mb03vy_fortran, ..Case::DEFAULT },
    Case { name: "mb03wd", sizes: SMALL_SIZES, tol_k: 256.0, make: mb03wd_make, rust: mb03wd_rust, fortran: mb03wd_fortran, clean: mb03wd_clean, ..Case::DEFAULT },
    Case { name: "mb03wx", tol_k: 16.0, make: mb03wx_make, rust: mb03wx_rust, fortran: mb03wx_fortran, ..Case::DEFAULT },
];

// ---- shared helpers ----

/// Purpose: A random real Schur matrix with standardized 2x2 blocks (equal diagonal, off-diagonals of opposite sign).
/// Returns the matrix and the 0-based starting row of every diagonal block.
fn schur(rng: &mut SmallRng, n: usize) -> (Mat<f64>, Vec<usize>) {
    let mut a = random_mat(rng, n, n);
    keep_triangle(&mut a, true);
    let mut starts = Vec::new();
    let mut k = 0;
    while k < n {
        starts.push(k);
        if k + 1 < n && rng.random_bool(0.4) {
            let (x, b, c): (f64, f64, f64) = (rng.random_range(-2.0..2.0), rng.random_range(0.2..1.5), rng.random_range(0.2..1.5));
            a[(k, k)] = x;
            a[(k + 1, k + 1)] = x;
            a[(k, k + 1)] = b;
            a[(k + 1, k)] = -c;
            k += 2;
        } else {
            a[(k, k)] = rng.random_range(-2.0..2.0);
            k += 1;
        }
    }
    (a, starts)
}

/// Eigenvalues of a standardized Schur matrix from its diagonal blocks.
fn schur_eigs(a: &Mat<f64>) -> (Mat<f64>, Mat<f64>) {
    let n = a.nrows();
    let (mut wr, mut wi) = (Mat::zeros(n, 1), Mat::zeros(n, 1));
    let mut k = 0;
    while k < n {
        wr[(k, 0)] = a[(k, k)];
        if k + 1 < n && a[(k + 1, k)] != 0.0 {
            let w = a[(k, k + 1)].abs().sqrt() * a[(k + 1, k)].abs().sqrt();
            wr[(k + 1, 0)] = a[(k, k)];
            wi[(k, 0)] = w;
            wi[(k + 1, 0)] = -w;
            k += 2;
        } else {
            k += 1;
        }
    }
    (wr, wi)
}

fn col(v: &[f64]) -> Mat<f64> {
    Mat::from_fn(v.len(), 1, |i, _| v[i])
}

/// Pack `mats` (each n x n) into a Fortran array of dimension (n, n, p).
fn pack3(mats: &[Mat<f64>], n: usize) -> Vec<f64> {
    let mut v = vec![0.0; (n * n * mats.len()).max(1)];
    for (k, m) in mats.iter().enumerate() {
        for j in 0..n {
            for i in 0..n {
                v[k * n * n + j * n + i] = m[(i, j)];
            }
        }
    }
    v
}

fn unpack3(v: &[f64], mats: &mut [Mat<f64>], n: usize) {
    for (k, m) in mats.iter_mut().enumerate() {
        for j in 0..n {
            for i in 0..n {
                m[(i, j)] = v[k * n * n + j * n + i];
            }
        }
    }
}

fn views(mats: &mut [Mat<f64>]) -> Vec<MatMut<'_, f64>> {
    mats.iter_mut().map(|m| m.as_mut()).collect()
}

/// A random 1-based (ilo, ihi) with 1 <= ilo <= max(1,n), min(ilo,n) <= ihi <= n.
fn ilo_ihi(rng: &mut SmallRng, n: usize) -> (usize, usize) {
    if n == 0 || rng.random_bool(0.5) {
        return (1, n);
    }
    let ilo = rng.random_range(1..=n);
    (ilo, rng.random_range(ilo..=n))
}

// ---- MB03QY: standardize a 2x2 block. mats = [A, U]; scalars = [e1, e2]; ints = [l (0-based)] ----

fn mb03qy_make(n: usize, rng: &mut SmallRng) -> Problem {
    let n = n.max(2);
    let mut a = random_mat(rng, n, n);
    keep_triangle(&mut a, true);
    let l = rng.random_range(0..n - 1);
    a[(l + 1, l)] = rng.random_range(-1.0..1.0);
    Problem { mats: vec![a, random_mat(rng, n, n)], scalars: vec![0.0, 0.0], ints: vec![l as i32] }
}

fn mb03qy_rust(p: &mut Problem) -> Status {
    let [a, u] = &mut p.mats[..] else { unreachable!() };
    let r = mb03::mb03qy(p.ints[0] as usize, a.as_mut(), u.as_mut());
    if let Ok((e1, e2)) = r {
        p.scalars = vec![e1, e2];
    }
    Status::from_result(&r)
}

fn mb03qy_fortran(p: &mut Problem) -> Status {
    let [a, u] = &mut p.mats[..] else { unreachable!() };
    let (mut n, mut l, mut lda, mut ldu, mut info) = (dim(a.nrows()), p.ints[0] + 1, ld(a), ld(u), 0);
    let (mut e1, mut e2) = (0.0, 0.0);
    unsafe { ffi::mb03qy_(&mut n, &mut l, a.as_ptr_mut(), &mut lda, u.as_ptr_mut(), &mut ldu, &mut e1, &mut e2, &mut info) };
    if info == 0 {
        p.scalars = vec![e1, e2];
    }
    Status::from_info(info)
}

/// Purpose: MB03QY with L = N (1-based), outside 1 <= L < N (Fortran INFO = -2).
fn mb03qy_bad_l() -> Problem {
    Problem { mats: vec![ones(4, 4), ones(4, 4)], scalars: vec![0.0, 0.0], ints: vec![3] }
}

// ---- MB03RD: block diagonalization. mats = [A, X, WR, WI]; scalars = [pmax, tol]; ints = [jobx, sort, nblcks, blsize (n)...] ----

const SORT: [(mb03::Sort, u8); 4] = [(mb03::Sort::None, b'N'), (mb03::Sort::Sort, b'S'), (mb03::Sort::Closest, b'C'), (mb03::Sort::Both, b'B')];

fn mb03rd_make(n: usize, rng: &mut SmallRng) -> Problem {
    let (a, _) = schur(rng, n);
    let pmax = [1.0, 10.0, 100.0, 1e4][rng.random_range(0..4)];
    let tol = [0.0, 0.1, -0.05][rng.random_range(0..3)];
    let mut ints = modes(rng, &[2, 4]);
    ints.push(0);
    ints.extend(std::iter::repeat_n(0, n));
    Problem { mats: vec![a, random_mat(rng, n, n), Mat::zeros(n, 1), Mat::zeros(n, 1)], scalars: vec![pmax, tol], ints }
}

fn mb03rd_rust(p: &mut Problem) -> Status {
    let sort = pick(&SORT, p.ints[1]).0;
    let jobx = p.ints[0] == 1;
    let [a, x, wr, wi] = &mut p.mats[..] else { unreachable!() };
    let r = mb03::mb03rd(sort, p.scalars[0], p.scalars[1], a.as_mut(), if jobx { Some(x.as_mut()) } else { None });
    if let Ok(out) = &r {
        p.ints[2] = out.blsize.len() as i32;
        for (k, &b) in out.blsize.iter().enumerate() {
            p.ints[3 + k] = b as i32;
        }
        wr.col_as_slice_mut(0).copy_from_slice(&out.wr);
        wi.col_as_slice_mut(0).copy_from_slice(&out.wi);
    }
    Status::from_result(&r)
}

fn mb03rd_fortran(p: &mut Problem) -> Status {
    let sort = pick(&SORT, p.ints[1]).1;
    let jobx = if p.ints[0] == 1 { b'U' } else { b'N' };
    let [a, x, wr, wi] = &mut p.mats[..] else { unreachable!() };
    let n = a.nrows();
    let (mut nn, mut lda, mut ldx, mut info, mut nblcks) = (dim(n), ld(a), ld(x), 0, 0);
    let (mut pmax, mut tol) = (p.scalars[0], p.scalars[1]);
    let mut blsize = vec![0i32; n.max(1)];
    let mut dwork = vec![0.0; n.max(1)];
    unsafe {
        ffi::mb03rd_(
            &jobx, &sort, &mut nn, &mut pmax, a.as_ptr_mut(), &mut lda, x.as_ptr_mut(), &mut ldx, &mut nblcks,
            blsize.as_mut_ptr(), wr.as_ptr_mut(), wi.as_ptr_mut(), &mut tol, dwork.as_mut_ptr(), &mut info, 1, 1,
        )
    };
    if info == 0 {
        p.ints[2] = nblcks;
        p.ints[3..3 + nblcks as usize].copy_from_slice(&blsize[..nblcks as usize]);
    }
    Status::from_info(info)
}

/// Purpose: MB03RD with PMAX < 1 (Fortran INFO = -4).
fn mb03rd_bad_pmax() -> Problem {
    let mut a = ones(4, 4);
    keep_triangle(&mut a, true);
    let mut ints = vec![0, 0, 0];
    ints.extend([0; 4]);
    Problem { mats: vec![a, ones(4, 4), Mat::zeros(4, 1), Mat::zeros(4, 1)], scalars: vec![0.5, 0.0], ints }
}

// ---- MB03RX: move a diagonal block. mats = [A, X, WR, WI]; ints = [jobv, kl, ku] (0-based) ----

fn mb03rx_make(n: usize, rng: &mut SmallRng) -> Problem {
    let n = n.max(1); // KU must index a block, so N >= 1.
    let (a, starts) = schur(rng, n);
    let (wr, wi) = schur_eigs(&a);
    let i = rng.random_range(0..starts.len());
    let j = rng.random_range(i..starts.len());
    let ints = vec![rng.random_range(0..2), starts[i] as i32, starts[j] as i32];
    Problem { mats: vec![a, random_mat(rng, n, n), wr, wi], ints, ..Default::default() }
}

fn mb03rx_rust(p: &mut Problem) -> Status {
    let jobv = p.ints[0] == 1;
    let [a, x, wr, wi] = &mut p.mats[..] else { unreachable!() };
    let x = if jobv { Some(x.as_mut()) } else { None };
    let r = mb03::mb03rx(p.ints[1] as usize, p.ints[2] as usize, a.as_mut(), x, wr.col_as_slice_mut(0), wi.col_as_slice_mut(0));
    if let Ok(ku) = r {
        p.ints[2] = ku as i32;
    }
    Status::from_result(&r)
}

fn mb03rx_fortran(p: &mut Problem) -> Status {
    let jobv = if p.ints[0] == 1 { b'V' } else { b'N' };
    let [a, x, wr, wi] = &mut p.mats[..] else { unreachable!() };
    let n = a.nrows();
    let (mut nn, mut kl, mut ku, mut lda, mut ldx) = (dim(n), p.ints[1] + 1, p.ints[2] + 1, ld(a), ld(x));
    let mut dwork = vec![0.0; n.max(1)];
    unsafe {
        ffi::mb03rx_(&jobv, &mut nn, &mut kl, &mut ku, a.as_ptr_mut(), &mut lda, x.as_ptr_mut(), &mut ldx, wr.as_ptr_mut(), wi.as_ptr_mut(), dwork.as_mut_ptr(), 1)
    };
    p.ints[2] = ku - 1;
    Status::Ok
}

// MB03RY does no argument checking (no INFO < 0), so it has no illegal inputs.
// ---- MB03RY: -A X + X B = C. mats = [A (m x m), B (n x n), C (m x n)]; scalars = [pmax] ----

fn mb03ry_make(n: usize, rng: &mut SmallRng) -> Problem {
    let m = n + n / 2;
    // Separate spectra (A shifted right, B left) so the solution is well conditioned.
    let (mut a, _) = schur(rng, m);
    let (mut b, _) = schur(rng, n);
    for i in 0..m {
        a[(i, i)] += 4.0;
    }
    for i in 0..n {
        b[(i, i)] -= 4.0;
    }
    let pmax = if rng.random_bool(0.2) { 1.0 } else { 1e6 };
    Problem { mats: vec![a, b, random_mat(rng, m, n)], scalars: vec![pmax], ..Default::default() }
}

fn mb03ry_rust(p: &mut Problem) -> Status {
    let [a, b, c] = &mut p.mats[..] else { unreachable!() };
    Status::from_result(&mb03::mb03ry(p.scalars[0], a.as_ref(), b.as_ref(), c.as_mut()))
}

fn mb03ry_fortran(p: &mut Problem) -> Status {
    let [a, b, c] = &mut p.mats[..] else { unreachable!() };
    let (mut m, mut n, mut lda, mut ldb, mut ldc, mut info) = (dim(a.nrows()), dim(b.nrows()), ld(a), ld(b), ld(c), 0);
    let mut pmax = p.scalars[0];
    unsafe { ffi::mb03ry_(&mut m, &mut n, &mut pmax, a.as_ptr_mut(), &mut lda, b.as_ptr_mut(), &mut ldb, c.as_ptr_mut(), &mut ldc, &mut info) };
    Status::from_info(info)
}

// ---- MB03SD: eigenvalues of a square-reduced Hamiltonian. mats = [A, QG, WR, WI]; ints = [jobscl] ----

const JOBSCL: [(mb03::Jobscl, u8); 2] = [(mb03::Jobscl::None, b'N'), (mb03::Jobscl::Scale, b'S')];

/// Purpose: A square-reduced input, so that A'' = A'^2 + G'Q' is upper Hessenberg.
/// Rationale: The Fortran passes A'' to DHSEQR, which ignores entries below the
/// subdiagonal, so for general input it computes eigenvalues of a different matrix.
/// A' is quasi-triangular (A'^2 is then Hessenberg) and Q' = q e_n e_n^T, so G'Q'
/// is nonzero only in its last column.
fn mb03sd_make(n: usize, rng: &mut SmallRng) -> Problem {
    let a = schur(rng, n).0;
    let mut qg = random_mat(rng, n, n + 1);
    for j in 0..n {
        for i in j..n {
            qg[(i, j)] = 0.0;
        }
    }
    if n > 0 {
        qg[(n - 1, n - 1)] = rng.random_range(-1.0..1.0);
    }
    Problem { mats: vec![a, qg, Mat::zeros(n, 1), Mat::zeros(n, 1)], ints: vec![rng.random_range(0..2)], ..Default::default() }
}

fn mb03sd_rust(p: &mut Problem) -> Status {
    let job = pick(&JOBSCL, p.ints[0]).0;
    let r = mb03::mb03sd(job, p.mats[0].as_ref(), p.mats[1].as_ref());
    if let Ok((wr, wi)) = &r {
        p.mats[2] = col(wr);
        p.mats[3] = col(wi);
    }
    Status::from_result(&r)
}

fn mb03sd_fortran(p: &mut Problem) -> Status {
    let job = pick(&JOBSCL, p.ints[0]).1;
    let [a, qg, wr, wi] = &mut p.mats[..] else { unreachable!() };
    let n = a.nrows();
    let (mut nn, mut lda, mut ldqg, mut info) = (dim(n), ld(a), ld(qg), 0);
    let mut ldwork = dim((n * (n + 1)).max(1) + 64 * n);
    let mut dwork = vec![0.0; ldwork as usize];
    unsafe {
        ffi::mb03sd_(&job, &mut nn, a.as_ptr_mut(), &mut lda, qg.as_ptr_mut(), &mut ldqg, wr.as_ptr_mut(), wi.as_ptr_mut(), dwork.as_mut_ptr(), &mut ldwork, &mut info, 1)
    };
    Status::from_info(info)
}

// ---- MB03UD: SVD of an upper triangular matrix. mats = [A, Q, SV]; ints = [jobq, jobp] ----

fn mb03ud_make(n: usize, rng: &mut SmallRng) -> Problem {
    Problem { mats: vec![random_mat(rng, n, n), Mat::zeros(n, n), Mat::zeros(n, 1)], ints: modes(rng, &[2, 2]), ..Default::default() }
}

fn mb03ud_rust(p: &mut Problem) -> Status {
    let (wantq, wantp) = (p.ints[0] == 1, p.ints[1] == 1);
    let r = mb03::mb03ud(wantq, wantp, p.mats[0].as_mut());
    if let Ok((sv, q)) = r.as_ref() {
        p.mats[2] = col(sv);
        if let Some(q) = q {
            p.mats[1] = q.clone();
        }
    }
    Status::from_result(&r)
}

fn mb03ud_fortran(p: &mut Problem) -> Status {
    let jobq = if p.ints[0] == 1 { b'V' } else { b'N' };
    let jobp = if p.ints[1] == 1 { b'V' } else { b'N' };
    let [a, q, sv] = &mut p.mats[..] else { unreachable!() };
    let n = a.nrows();
    let (mut nn, mut lda, mut ldq, mut info) = (dim(n), ld(a), ld(q), 0);
    let mut ldwork = dim((5 * n).max(1) + 64 * n);
    let mut dwork = vec![0.0; ldwork as usize];
    unsafe {
        ffi::mb03ud_(&jobq, &jobp, &mut nn, a.as_ptr_mut(), &mut lda, q.as_ptr_mut(), &mut ldq, sv.as_ptr_mut(), dwork.as_mut_ptr(), &mut ldwork, &mut info, 1, 1)
    };
    Status::from_info(info)
}

/// Singular vectors are unique only up to sign, and only up to a basis for
/// (nearly) repeated singular values; Rust uses faer's SVD, Fortran DBDSQR, so
/// the vectors themselves are not comparable. They are replaced by invariants:
/// Q diag(sv)^2 Q' (= A A') and P diag(sv)^2 P' (= A' A). A is workspace unless JOBP = 'V'.
fn mb03ud_clean(p: &mut Problem) {
    let (wantq, wantp) = (p.ints[0] == 1, p.ints[1] == 1);
    let n = p.mats[0].nrows();
    let s2 = Mat::from_fn(n, n, |i, j| if i == j { p.mats[2][(i, 0)].powi(2) } else { 0.0 });
    p.mats[0] = if wantp { p.mats[0].transpose() * &s2 * &p.mats[0] } else { Mat::zeros(n, n) };
    p.mats[1] = if wantq { &p.mats[1] * &s2 * p.mats[1].transpose() } else { Mat::zeros(n, n) };
}

// ---- MB03VD: periodic Hessenberg reduction. mats = [A_1..A_p, TAU]; ints = [p, ilo, ihi] (1-based ilo/ihi) ----

/// P matrices, upper triangular in rows/columns outside ILO..IHI as documented.
fn periodic_input(n: usize, rng: &mut SmallRng) -> (Vec<Mat<f64>>, Vec<i32>) {
    let np = rng.random_range(1..=3);
    let (ilo, ihi) = ilo_ihi(rng, n);
    let mats = (0..np)
        .map(|_| {
            let mut a = random_mat(rng, n, n);
            for j in 0..n {
                for i in j + 1..n {
                    if j + 1 < ilo || i >= ihi {
                        a[(i, j)] = 0.0;
                    }
                }
            }
            a
        })
        .collect();
    (mats, vec![np as i32, ilo as i32, ihi as i32])
}

fn mb03vd_make(n: usize, rng: &mut SmallRng) -> Problem {
    let (mut mats, ints) = periodic_input(n, rng);
    mats.push(Mat::zeros(n.saturating_sub(1).max(1), ints[0] as usize));
    Problem { mats, ints, ..Default::default() }
}

fn mb03vd_rust(p: &mut Problem) -> Status {
    let np = p.ints[0] as usize;
    let (ilo, ihi) = (p.ints[1] as usize, p.ints[2] as usize);
    let r = mb03::mb03vd(ilo, ihi, &mut views(&mut p.mats[..np]));
    if let Ok(tau) = &r {
        p.mats[np] = tau.clone();
    }
    Status::from_result(&r)
}

fn mb03vd_fortran(p: &mut Problem) -> Status {
    let np = p.ints[0] as usize;
    let n = p.mats[0].nrows();
    let mut buf = pack3(&p.mats[..np], n);
    let (mut nn, mut pp, mut ilo, mut ihi, mut ld1, mut ld2, mut info) = (dim(n), dim(np), p.ints[1], p.ints[2], dim(n.max(1)), dim(n.max(1)), 0);
    let tau = &mut p.mats[np];
    let mut ldtau = ld(tau);
    let mut dwork = vec![0.0; n.max(1)];
    unsafe {
        ffi::mb03vd_(&mut nn, &mut pp, &mut ilo, &mut ihi, buf.as_mut_ptr(), &mut ld1, &mut ld2, tau.as_ptr_mut(), &mut ldtau, dwork.as_mut_ptr(), &mut info)
    };
    unpack3(&buf, &mut p.mats[..np], n);
    Status::from_info(info)
}

// ---- MB03VY: form Q_j from MB03VD's reflectors. Same layout as MB03VD; the input is MB03VD's output ----

fn mb03vy_make(n: usize, rng: &mut SmallRng) -> Problem {
    let mut p = mb03vd_make(n, rng);
    assert_eq!(mb03vd_rust(&mut p), Status::Ok);
    p
}

fn mb03vy_rust(p: &mut Problem) -> Status {
    let np = p.ints[0] as usize;
    let (ilo, ihi) = (p.ints[1] as usize, p.ints[2] as usize);
    let (mats, tau) = p.mats.split_at_mut(np);
    Status::from_result(&mb03::mb03vy(ilo, ihi, &mut views(mats), tau[0].as_ref()))
}

fn mb03vy_fortran(p: &mut Problem) -> Status {
    let np = p.ints[0] as usize;
    let n = p.mats[0].nrows();
    let mut buf = pack3(&p.mats[..np], n);
    let (mut nn, mut pp, mut ilo, mut ihi, mut ld1, mut ld2, mut info) = (dim(n), dim(np), p.ints[1], p.ints[2], dim(n.max(1)), dim(n.max(1)), 0);
    let tau = &mut p.mats[np];
    let mut ldtau = ld(tau);
    let mut ldwork = dim(64 * n.max(1));
    let mut dwork = vec![0.0; ldwork as usize];
    unsafe {
        ffi::mb03vy_(&mut nn, &mut pp, &mut ilo, &mut ihi, buf.as_mut_ptr(), &mut ld1, &mut ld2, tau.as_ptr_mut(), &mut ldtau, dwork.as_mut_ptr(), &mut ldwork, &mut info)
    };
    unpack3(&buf, &mut p.mats[..np], n);
    Status::from_info(info)
}

// ---- MB03WD: periodic Schur form. mats = [H_1..H_p, Z_1..Z_p, WR, WI]; ints = [job, compz, p, ilo, ihi] ----

const WD_JOB: [(mb03::Job, u8); 2] = [(mb03::Job::Eigenvalues, b'E'), (mb03::Job::Schur, b'S')];
const COMPZ: [(mb03::CompZ, u8); 3] = [(mb03::CompZ::None, b'N'), (mb03::CompZ::Init, b'I'), (mb03::CompZ::Update, b'V')];

fn mb03wd_make(n: usize, rng: &mut SmallRng) -> Problem {
    let np = rng.random_range(1..=3);
    let (ilo, ihi) = ilo_ihi(rng, n);
    let mut mats = Vec::new();
    for k in 0..np {
        let mut h = random_mat(rng, n, n);
        keep_band(&mut h, if k == 0 { 1 } else { 0 }, n);
        if k == 0 {
            // H_1 must be split at ILO and IHI.
            for j in 0..n.saturating_sub(1) {
                if j + 1 < ilo || j + 1 >= ihi {
                    h[(j + 1, j)] = 0.0;
                }
            }
        }
        mats.push(h);
    }
    for _ in 0..np {
        mats.push(random_mat(rng, n, n));
    }
    mats.push(Mat::zeros(n, 1));
    mats.push(Mat::zeros(n, 1));
    let mut ints = modes(rng, &[2, 3]);
    ints.extend([np as i32, ilo as i32, ihi as i32]);
    Problem { mats, ints, ..Default::default() }
}

fn mb03wd_rust(p: &mut Problem) -> Status {
    let (job, compz) = (pick(&WD_JOB, p.ints[0]).0, pick(&COMPZ, p.ints[1]).0);
    let np = p.ints[2] as usize;
    let (ilo, ihi) = (p.ints[3] as usize, p.ints[4] as usize);
    let n = p.mats[0].nrows();
    let (h, rest) = p.mats.split_at_mut(np);
    let (z, w) = rest.split_at_mut(np);
    let r = mb03::mb03wd(job, compz, ilo, ihi, 1, n, &mut views(h), &mut views(z));
    if let Ok((wr, wi)) = &r {
        w[0] = col(wr);
        w[1] = col(wi);
    }
    Status::from_result(&r)
}

fn mb03wd_fortran(p: &mut Problem) -> Status {
    let (job, compz) = (pick(&WD_JOB, p.ints[0]).1, pick(&COMPZ, p.ints[1]).1);
    let np = p.ints[2] as usize;
    let n = p.mats[0].nrows();
    let mut hb = pack3(&p.mats[..np], n);
    let mut zb = pack3(&p.mats[np..2 * np], n);
    let (mut nn, mut pp, mut ilo, mut ihi, mut iloz, mut ihiz, mut info) = (dim(n), dim(np), p.ints[3], p.ints[4], 1, dim(n), 0);
    let (mut l1, mut l2, mut z1, mut z2) = (dim(n.max(1)), dim(n.max(1)), dim(n.max(1)), dim(n.max(1)));
    let mut ldwork = dim(n + np + 8);
    let mut dwork = vec![0.0; ldwork as usize];
    let (mut wr, mut wi) = (vec![0.0; n.max(1)], vec![0.0; n.max(1)]);
    unsafe {
        ffi::mb03wd_(
            &job, &compz, &mut nn, &mut pp, &mut ilo, &mut ihi, &mut iloz, &mut ihiz, hb.as_mut_ptr(), &mut l1, &mut l2, zb.as_mut_ptr(),
            &mut z1, &mut z2, wr.as_mut_ptr(), wi.as_mut_ptr(), dwork.as_mut_ptr(), &mut ldwork, &mut info, 1, 1,
        )
    };
    unpack3(&hb, &mut p.mats[..np], n);
    unpack3(&zb, &mut p.mats[np..2 * np], n);
    p.mats[2 * np] = col(&wr[..n]);
    p.mats[2 * np + 1] = col(&wi[..n]);
    Status::from_info(info)
}

/// Purpose: Replace the parts of a periodic Schur form that depend on the basis chosen inside each 2x2 block by invariants.
/// Rationale: MB03WD does not standardize 2x2 blocks, so any rotation G_j of rows/columns r, r+1 that keeps H_2..H_P triangular is
/// an equally valid result; gdb on n = 17 seed = 16 showed equal eigenvalues and block positions, with differences confined to the
/// rows and columns of the block at r = 8. Row and column pairs become 2-norms, the block its Frobenius norm and |det|, and the
/// Z_j column pair its projector applied to two fixed vectors.
/// Assumptions: Block positions come from each side's own H_1 subdiagonal, so differing positions still fail the comparison.
/// Reference: plans/20261219_221701_debug-ab08nx-mb03wd-sg02ad-ab13cd-ab13dd.md
fn wd_canon_blocks(p: &mut Problem, np: usize, n: usize) {
    let blocks: Vec<usize> = (0..n.saturating_sub(1)).filter(|&r| p.mats[0][(r + 1, r)] != 0.0).collect();
    for &r in &blocks {
        for j in 0..np {
            let h = &mut p.mats[j];
            for c in r + 2..n {
                h[(r, c)] = h[(r, c)].hypot(h[(r + 1, c)]);
                h[(r + 1, c)] = 0.0;
            }
            for i in 0..r {
                h[(i, r)] = h[(i, r)].hypot(h[(i, r + 1)]);
                h[(i, r + 1)] = 0.0;
            }
            let (a, b, c, d) = (h[(r, r)], h[(r, r + 1)], h[(r + 1, r)], h[(r + 1, r + 1)]);
            h[(r, r)] = (a * a + b * b + c * c + d * d).sqrt();
            h[(r, r + 1)] = (a * d - b * c).abs();
            h[(r + 1, r)] = 0.0;
            h[(r + 1, r + 1)] = 0.0;
            let z = &mut p.mats[np + j];
            if z.nrows() == n && z.ncols() == n {
                let (u, v) = (Mat::<f64>::from_fn(n, 1, |_, _| 1.0), Mat::<f64>::from_fn(n, 1, |i, _| (i + 1) as f64));
                let zb = z.as_ref().subcols(r, 2).to_owned();
                let (pu, pv) = (&zb * (zb.transpose() * &u), &zb * (zb.transpose() * &v));
                z.as_mut().subcols_mut(r, 1).copy_from(&pu);
                z.as_mut().subcols_mut(r + 1, 1).copy_from(&pv);
            }
        }
    }
}

/// H is unspecified for JOB = 'E'; Z is not referenced for COMPZ = 'N';
/// WR/WI are documented only in ILO..IHI.
fn mb03wd_clean(p: &mut Problem) {
    let np = p.ints[2] as usize;
    let n = p.mats[0].nrows();
    let (ilo, ihi) = (p.ints[3] as usize, p.ints[4] as usize);
    if p.ints[0] != 0 {
        // Clear the unreferenced lower parts first: they are workspace, not part of the blocks.
        for k in 0..np {
            keep_band(&mut p.mats[k], if k == 0 { 1 } else { 0 }, n);
        }
        wd_canon_blocks(p, np, n);
    }
    for k in 0..np {
        if p.ints[0] == 0 {
            p.mats[k] = Mat::zeros(n, n);
            /* Purpose: With JOB = 'E' also drop Z.
             * Rationale: MB03WD.f documents H as unspecified for JOB = 'E' and Z as the transformations
             * that produced the Schur form, which JOB = 'E' does not finish; gdb on n = 3 seed = 13 showed
             * equal eigenvalues (2e-16) with Z differing by 3e-2 along a different deflation path.
             * Reference: plans/20261219_221701_debug-ab08nx-mb03wd-sg02ad-ab13cd-ab13dd.md */
            p.mats[np + k] = Mat::zeros(n, n);
        } else {
            keep_band(&mut p.mats[k], if k == 0 { 1 } else { 0 }, n);
            /* Purpose: With JOB = 'S' compare H_j and Z_j entrywise in magnitude.
             * Rationale: gdb on n = 17 seed = 9 (P = 2) showed equal eigenvalues and |H_j| equal to 1e-14 with
             * signs differing: a diagonal +-1 change of each Z_j, an equally valid periodic Schur basis.
             * Reference: plans/20261219_221701_debug-ab08nx-mb03wd-sg02ad-ab13cd-ab13dd.md */
            for m in [k, np + k] {
                let a = &mut p.mats[m];
                *a = Mat::from_fn(a.nrows(), a.ncols(), |i, j| a[(i, j)].abs());
            }
        }
    }
    for w in [2 * np, 2 * np + 1] {
        for i in 0..n {
            if i + 1 < ilo || i + 1 > ihi {
                p.mats[w][(i, 0)] = 0.0;
            }
        }
    }
}

// ---- MB03WX: eigenvalues of a periodic Schur product. mats = [T_1..T_p, WR, WI]; ints = [p] ----

fn mb03wx_make(n: usize, rng: &mut SmallRng) -> Problem {
    let np = rng.random_range(1..=3);
    let mut mats = vec![schur(rng, n).0];
    for _ in 1..np {
        let mut t = random_mat(rng, n, n);
        keep_triangle(&mut t, true);
        mats.push(t);
    }
    mats.push(Mat::zeros(n, 1));
    mats.push(Mat::zeros(n, 1));
    Problem { mats, ints: vec![np as i32], ..Default::default() }
}

fn mb03wx_rust(p: &mut Problem) -> Status {
    let np = p.ints[0] as usize;
    let t: Vec<_> = p.mats[..np].iter().map(|m| m.as_ref()).collect();
    let r = mb03::mb03wx(&t);
    if let Ok((wr, wi)) = &r {
        p.mats[np] = col(wr);
        p.mats[np + 1] = col(wi);
    }
    Status::from_result(&r)
}

fn mb03wx_fortran(p: &mut Problem) -> Status {
    let np = p.ints[0] as usize;
    let n = p.mats[0].nrows();
    let mut buf = pack3(&p.mats[..np], n);
    let (mut nn, mut pp, mut l1, mut l2, mut info) = (dim(n), dim(np), dim(n.max(1)), dim(n.max(1)), 0);
    let [wr, wi] = &mut p.mats[np..] else { unreachable!() };
    unsafe { ffi::mb03wx_(&mut nn, &mut pp, buf.as_mut_ptr(), &mut l1, &mut l2, wr.as_ptr_mut(), wi.as_ptr_mut(), &mut info) };
    Status::from_info(info)
}
