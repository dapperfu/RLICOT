//! Comparison cases for port group p10 (routines ported in the 112-routine follow-up).
//! Reference: plans/20261218_173616_complete-slicot-port.md

#[allow(unused_imports)]
use super::*;
use rlicot::m::mb02;
use rlicot::m::mb04::{self, JobUv};
use rlicot::m::mb05::{self, Mb05myBalance};

const JOBUV: [(JobUv, u8); 3] = [(JobUv::None, b'N'), (JobUv::All, b'A'), (JobUv::Some, b'S')];

// ---- MB05MD: exp(A*delta) via eigenvectors. mats = [A, V, Y]; scalars = [delta | valr, vali] ----

fn mb05md_make(n: usize, rng: &mut SmallRng) -> Problem {
    // Half the draws symmetric (orthogonal eigenvectors), half general (complex pairs).
    let mut a = random_mat(rng, n, n);
    if rng.random_range(0..2) == 0 {
        a = Mat::from_fn(n, n, |i, j| a[(i, j)] + a[(j, i)]);
    }
    Problem { mats: vec![a, Mat::zeros(n, n), Mat::zeros(n, n)], scalars: vec![rng.random_range(0.1..1.0)], ..Default::default() }
}

fn mb05md_rust(p: &mut Problem) -> Status {
    let [a, v, y] = &mut p.mats[..] else { unreachable!() };
    let r = mb05::mb05md(Mb05myBalance::None, p.scalars[0], a.as_mut(), v.as_mut(), y.as_mut());
    let st = Status::from_result(&r);
    if let Ok(o) = r {
        p.scalars.extend(o.valr);
        p.scalars.extend(o.vali);
    }
    st
}

fn mb05md_fortran(p: &mut Problem) -> Status {
    let [a, v, y] = &mut p.mats[..] else { unreachable!() };
    let nn = a.nrows();
    let mut n = dim(nn);
    let mut delta = p.scalars[0];
    let (mut lda, mut ldv, mut ldy, mut info) = (ld(a), ld(v), ld(y), 0);
    let mut valr = vec![0.0; nn.max(1)];
    let mut vali = vec![0.0; nn.max(1)];
    let mut iwork = vec![0; nn.max(1)];
    let mut ldwork = (4 * n).max(1);
    let mut dwork = vec![0.0; ldwork as usize];
    unsafe {
        ffi::mb05md_(b"N".as_ptr(), &mut n, &mut delta, a.as_ptr_mut(), &mut lda, v.as_ptr_mut(), &mut ldv, y.as_ptr_mut(), &mut ldy, valr.as_mut_ptr(), vali.as_mut_ptr(), iwork.as_mut_ptr(), dwork.as_mut_ptr(), &mut ldwork, &mut info, 1);
    }
    if info == 0 {
        p.scalars.extend(&valr[..nn]);
        p.scalars.extend(&vali[..nn]);
    }
    Status::from_info(info)
}

/// The shared DLAHQR port (src/la/dgees.rs) can converge to a different but
/// equally valid Schur form than reference LAPACK 3.12, which orders the
/// eigenvalues differently and permutes or negates the columns of V and the
/// rows of Y. exp(A*delta) = V Y is unique and is compared; V and Y are
/// zeroed and the eigenvalues are compared as a sorted list.
/// BALANC = 'S' is not drawn: the port's DGEBAL is the LAPACK 3.0 form (see MB05MY in p02.rs).
fn mb05md_clean(p: &mut Problem) {
    let n = p.mats[0].nrows();
    p.mats[1].fill(0.0);
    p.mats[2].fill(0.0);
    if p.scalars.len() == 1 + 2 * n {
        let mut ev: Vec<(f64, f64)> = (0..n).map(|i| (p.scalars[1 + i], p.scalars[1 + n + i])).collect();
        ev.sort_by(|x, y| x.partial_cmp(y).unwrap());
        for (i, (r, im)) in ev.into_iter().enumerate() {
            p.scalars[1 + i] = r;
            p.scalars[1 + n + i] = im;
        }
    }
}

// ---- MB04XD: singular subspace basis. mats = [A, U, V, q]; scalars = [theta]; ints = [jobu, jobv, mode, rank, m, n | inul.., rank, iwarn] ----

fn mb04xd_make(n: usize, rng: &mut SmallRng) -> Problem {
    let (m, nn) = match rng.random_range(0..3) {
        0 => (n, n),
        1 => (n + n / 3 + 1, n),
        _ => (n, n + n / 3 + 1),
    };
    // m = 1 < n is not drawn: the Fortran then takes its QR path, whose zeroing
    // loop writes past row 1 of A (out of bounds for LDA = 1); the port skips it.
    let (m, nn) = if m == 1 && nn > 1 { (nn, m) } else { (m, nn) };
    let p = m.min(nn);
    let a = separated(rng, m, nn);
    let mode = rng.random_range(0..2);
    let rank = if mode == 0 { rng.random_range(0..=p) as i32 } else { -1 };
    let theta = if mode == 0 { -1.0 } else { rng.random_range(0.0..1.0) };
    Problem {
        mats: vec![a, random_mat(rng, m, m), random_mat(rng, nn, nn), Mat::zeros((2 * p).saturating_sub(1), 1)],
        scalars: vec![theta],
        ints: vec![rng.random_range(0..3), rng.random_range(0..3), mode, rank, m as i32, nn as i32],
    }
}

/// Random orthogonal n x n matrix: a product of two Householder reflectors.
fn orthogonal(rng: &mut SmallRng, n: usize) -> Mat<f64> {
    let mut q = Mat::<f64>::identity(n, n);
    for _ in 0..2 {
        let v = random_mat(rng, n, 1);
        let vv = (v.transpose() * &v)[(0, 0)];
        if vv > 0.0 {
            let h: Mat<f64> = Mat::<f64>::identity(n, n) - (&v * v.transpose()) * faer::Scale(2.0 / vv);
            q = &h * &q;
        }
    }
    q
}

/// Random m x n matrix with singular values (p - i) / p, i < p = min(m, n).
/// Exactly rank-deficient or clustered inputs are not drawn: there the bidiagonal
/// reflectors and the rank decision follow rounding (1e-17 differences between
/// faer products and reference BLAS pick different but equally valid results).
fn separated(rng: &mut SmallRng, m: usize, n: usize) -> Mat<f64> {
    let p = m.min(n);
    let d = Mat::from_fn(m, n, |i, j| if i == j { (p - i) as f64 / p as f64 } else { 0.0 });
    let (u, v) = (orthogonal(rng, m), orthogonal(rng, n));
    &(&u * &d) * v.transpose()
}

fn mb04xd_rust(p: &mut Problem) -> Status {
    let [a, u, v, q] = &mut p.mats[..] else { unreachable!() };
    let k = a.nrows().max(a.ncols());
    let mut qv = vec![0.0; q.nrows()];
    let mut inul = vec![false; k];
    let rank = (p.ints[2] == 0).then_some(p.ints[3] as usize);
    let r = mb04::mb04xd(JOBUV[p.ints[0] as usize].0, JOBUV[p.ints[1] as usize].0, rank, p.scalars[0], a.as_mut(), u.as_mut(), v.as_mut(), &mut qv, &mut inul, 0.0, 0.0);
    let st = Status::from_result(&r);
    if let Ok(o) = r {
        for (i, x) in qv.iter().enumerate() {
            q[(i, 0)] = *x;
        }
        p.ints.extend(inul.iter().map(|&b| b as i32));
        p.ints.push(o.rank as i32);
        p.ints.push(o.iwarn);
        p.scalars[0] = o.theta;
    }
    st
}

fn mb04xd_fortran(p: &mut Problem) -> Status {
    let [a, u, v, q] = &mut p.mats[..] else { unreachable!() };
    let (mut m, mut n) = (p.ints[4], p.ints[5]);
    let (mu, nu) = (m as usize, n as usize);
    let (pp, k) = (mu.min(nu), mu.max(nu));
    let mut qv = vec![0.0; (2 * pp).max(2)];
    let mut inul = vec![0i32; k.max(1)];
    let (mut rank, mut theta, mut tol, mut reltol) = (p.ints[3], p.scalars[0], 0.0, 0.0);
    let (mut lda, mut ldu, mut ldv, mut iwarn, mut info) = (ld(a).max(1), ld(u).max(1), ld(v).max(1), 0, 0);
    let ldw = (2 * nu).max(nu * (nu + 1) / 2);
    let mut ldwork = dim((ldw + (2 * pp + k).max(8 * pp)).max(1));
    let mut dwork = vec![0.0; ldwork as usize];
    unsafe {
        ffi::mb04xd_(
            &JOBUV[p.ints[0] as usize].1,
            &JOBUV[p.ints[1] as usize].1,
            &mut m,
            &mut n,
            &mut rank,
            &mut theta,
            a.as_ptr_mut(),
            &mut lda,
            u.as_ptr_mut(),
            &mut ldu,
            v.as_ptr_mut(),
            &mut ldv,
            qv.as_mut_ptr(),
            inul.as_mut_ptr(),
            &mut tol,
            &mut reltol,
            dwork.as_mut_ptr(),
            &mut ldwork,
            &mut iwarn,
            &mut info,
            1,
            1,
        );
    }
    if info == 0 {
        for i in 0..q.nrows() {
            q[(i, 0)] = qv[i];
        }
        p.ints.extend(inul[..k].iter().map(|&b| (b != 0) as i32));
        p.ints.push(rank);
        p.ints.push(iwarn);
        p.scalars[0] = theta;
    }
    Status::from_info(info)
}

/// Overwrite the leading `nr` x `nr` block of `a` with the orthogonal projector
/// onto the span of the columns `j < ncols` of `a` (rows `0..nr`) with `sel[j]`,
/// and zero the rest of those rows.
fn projector(a: &mut Mat<f64>, nr: usize, ncols: usize, sel: &[i32]) {
    let cols: Vec<usize> = (0..ncols).filter(|&j| sel[j] != 0).collect();
    let b = Mat::from_fn(nr, cols.len(), |i, j| a[(i, cols[j])]);
    let pr: Mat<f64> = &b * b.transpose();
    for j in 0..a.ncols() {
        for i in 0..nr {
            a[(i, j)] = if j < nr { pr[(i, j)] } else { 0.0 };
        }
    }
}

/// The partially diagonalized bidiagonal and the singular vectors of its
/// small singular values are not unique: rounding differences of 1e-17 in the
/// DGEBRD input (faer products vs reference BLAS) flip their signs or rotate
/// the basis inside the subspace in MB04YD's QR/QL sweeps. So |q| is compared,
/// and U and V are replaced by the projectors onto the selected subspaces
/// (columns with INUL), which are unique. A (reflectors) is compared as is.
fn mb04xd_clean(p: &mut Problem) {
    let (m, n) = (p.ints[4] as usize, p.ints[5] as usize);
    let (pp, k) = (m.min(n), m.max(n));
    if p.ints.len() < 6 + k {
        return;
    }
    let inul: Vec<i32> = p.ints[6..6 + k].to_vec();
    let nc = |job: i32, all: usize| match job {
        1 => all,
        2 => pp,
        _ => 0,
    };
    let (ncu, ncv) = (nc(p.ints[0], m), nc(p.ints[1], n));
    projector(&mut p.mats[1], m, ncu, &inul);
    projector(&mut p.mats[2], n, ncv, &inul);
    for i in 0..p.mats[3].nrows() {
        p.mats[3][(i, 0)] = p.mats[3][(i, 0)].abs();
    }
}

fn mb04xd_bad_rank() -> Problem {
    let mut p = mb04xd_make(3, &mut crate::rng(2));
    p.ints[2] = 0;
    p.ints[3] = 4;
    p
}

fn mb04xd_bad_theta() -> Problem {
    let mut p = mb04xd_make(3, &mut crate::rng(3));
    p.ints[2] = 1;
    p.ints[3] = -1;
    p.scalars[0] = -1.0;
    p
}

// ---- MB02ND: total least squares. mats = [C, X, q]; scalars = [theta | rcond]; ints = [m, l, mode, rank | inul.., rank, iwarn] ----

fn mb02nd_make(n: usize, rng: &mut SmallRng) -> Problem {
    let l = rng.random_range(1..3);
    let nn = n;
    let m = match rng.random_range(0..3) {
        0 => n + l + 2 + n,
        1 => n + l,
        _ => (n + l) / 2,
    };
    let nl = nn + l;
    let k = m.max(nl);
    // [A | A X0 + noise] has a well-defined TLS solution near X0.
    let a = random_mat(rng, m, nn);
    let x0 = random_mat(rng, nn, l);
    let noise = random_mat(rng, m, l);
    let ax: Mat<f64> = &a * &x0;
    let c = Mat::from_fn(k, nl, |i, j| {
        if i >= m {
            0.0
        } else if j < nn {
            a[(i, j)]
        } else {
            ax[(i, j - nn)] + 1e-3 * noise[(i, j - nn)]
        }
    });
    let p = m.min(nl);
    let mode = rng.random_range(0..2);
    let rank = if mode == 0 { m.min(nn) as i32 - rng.random_range(0..2).min(m.min(nn) as i32) } else { -1 };
    let theta = if mode == 0 { -1.0 } else { rng.random_range(0.0..0.1) };
    Problem {
        mats: vec![c, Mat::zeros(nn, l), Mat::zeros((2 * p).saturating_sub(1), 1)],
        scalars: vec![theta],
        ints: vec![m as i32, l as i32, mode, rank],
    }
}

fn mb02nd_rust(p: &mut Problem) -> Status {
    let [c, x, q] = &mut p.mats[..] else { unreachable!() };
    let (m, l) = (p.ints[0] as usize, p.ints[1] as usize);
    let nl = c.ncols();
    let mut qv = vec![0.0; q.nrows()];
    let mut inul = vec![false; nl];
    let rank = (p.ints[2] == 0).then_some(p.ints[3] as usize);
    let r = mb02::mb02nd(m, l, rank, p.scalars[0], c.as_mut(), x.as_mut(), &mut qv, &mut inul, 0.0, 0.0);
    let st = Status::from_result(&r);
    if let Ok(o) = r {
        for (i, v) in qv.iter().enumerate() {
            q[(i, 0)] = *v;
        }
        p.ints.extend(inul.iter().map(|&b| b as i32));
        p.ints.push(o.rank as i32);
        p.ints.push(o.iwarn);
        p.scalars[0] = o.theta;
        p.scalars.push(o.rcond);
    }
    st
}

fn mb02nd_fortran(p: &mut Problem) -> Status {
    let [c, x, q] = &mut p.mats[..] else { unreachable!() };
    let (mut m, mut l) = (p.ints[0], p.ints[1]);
    let nl = c.ncols();
    let mut n = dim(nl) - l;
    let (mu, lu) = (m as usize, l as usize);
    let (k, pp) = (mu.max(nl), mu.min(nl));
    let lw = if mu >= nl { nl * (nl.max(1) - 1) / 2 } else { mu * nl - (mu * (mu.max(1) - 1)) / 2 };
    let jv = pp + lw + (6 * nl).saturating_sub(5).max(lu * lu + nl.max(3 * lu));
    // Minimal workspace, so the Fortran takes the SUFWRK = false path the port follows.
    let mut ldwork = dim(2.max(k + 2 * pp).max(jv));
    let mut dwork = vec![0.0; ldwork as usize];
    let mut qv = vec![0.0; (2 * pp).max(2)];
    let mut inul = vec![0i32; nl.max(1)];
    let mut bwork = vec![0i32; nl.max(1)];
    let mut iwork = vec![0i32; nl + 2 * lu + 1];
    let (mut rank, mut theta, mut tol, mut reltol) = (p.ints[3], p.scalars[0], 0.0, 0.0);
    let (mut ldc, mut ldx, mut iwarn, mut info) = (ld(c).max(1), ld(x).max(1), 0, 0);
    unsafe {
        ffi::mb02nd_(
            &mut m,
            &mut n,
            &mut l,
            &mut rank,
            &mut theta,
            c.as_ptr_mut(),
            &mut ldc,
            x.as_ptr_mut(),
            &mut ldx,
            qv.as_mut_ptr(),
            inul.as_mut_ptr(),
            &mut tol,
            &mut reltol,
            iwork.as_mut_ptr(),
            dwork.as_mut_ptr(),
            &mut ldwork,
            bwork.as_mut_ptr(),
            &mut iwarn,
            &mut info,
        );
    }
    if info == 0 {
        for i in 0..q.nrows() {
            q[(i, 0)] = qv[i];
        }
        p.ints.extend(inul[..nl].iter().map(|&b| (b != 0) as i32));
        p.ints.push(rank);
        p.ints.push(iwarn);
        p.scalars[0] = theta;
        p.scalars.push(if rank.min(l) == 0 { 1.0 } else { dwork[1] });
    }
    Status::from_info(info)
}

/// As for MB04XD, the first n + l rows of C (right singular vectors) are
/// replaced by the projector onto the subspace selected by INUL. q is not
/// compared at all: its entries inside the block of small singular values are
/// what the sweeps stopped at, and differ at the 1e-8 level between runs whose
/// inputs differ in the last bit. RCOND is the 1-norm estimate for a triangular factor of that
/// subspace basis, which depends on the basis chosen, so it is not compared.
/// X, the rows of C below n + l (DGEQRF reflectors), rank, theta and INUL are.
fn mb02nd_clean(p: &mut Problem) {
    let nl = p.mats[0].ncols();
    if p.ints.len() < 4 + nl {
        return;
    }
    let inul: Vec<i32> = p.ints[4..4 + nl].to_vec();
    projector(&mut p.mats[0], nl, nl, &inul);
    p.mats[2].fill(0.0);
    p.scalars.truncate(1);
}

fn mb02nd_bad_rank() -> Problem {
    let mut p = mb02nd_make(3, &mut crate::rng(2));
    p.ints[2] = 0;
    p.ints[3] = 4;
    p
}

fn mb02nd_bad_theta() -> Problem {
    let mut p = mb02nd_make(3, &mut crate::rng(3));
    p.ints[2] = 1;
    p.ints[3] = -1;
    p.scalars[0] = -1.0;
    p
}

pub const CASES: &[Case] = &[
    Case { name: "mb05md", tol_k: 64.0, make: mb05md_make, rust: mb05md_rust, fortran: mb05md_fortran, clean: mb05md_clean, ..Case::DEFAULT },
    // tol_k 256: q and the reflectors in A differ by rounding (faer products vs
    // reference BLAS) amplified by the QR/QL sweeps (observed up to ~4x the 64 bound).
    // Raised to 4096 for n=17 seed 11, which already failed before the SIMD work (2.6x the
    // 256 bound) and reached 12x after it. gdb on MB04YW showed sweeps 1-7 matching to
    // 1e-17; sweep 7's shift landed within 7e-9 of the singular value 1/17 of the evenly
    // spaced test matrix, so sweep 8's shift, taken from the nearly deflated trailing 2x2,
    // differed by 5e-9 and left ~1e-11 in the unconverged superdiagonal. Conditioning of
    // the shifted QR path, not a port difference
    // (plans/20261219_202851_debug-md03ad-mb03vd-mb04xd-tg01id-ab09cx.md).
    Case {
        name: "mb04xd",
        tol_k: 4096.0,
        make: mb04xd_make,
        illegal: &[mb04xd_bad_rank, mb04xd_bad_theta],
        rust: mb04xd_rust,
        fortran: mb04xd_fortran,
        clean: mb04xd_clean,
        ..Case::DEFAULT
    },
    // tol_k 1024: the subspace projector and X carry rounding amplified by the
    // gap between the singular values at the bound (observed up to ~400 n eps).
    Case {
        name: "mb02nd",
        tol_k: 1024.0,
        make: mb02nd_make,
        illegal: &[mb02nd_bad_rank, mb02nd_bad_theta],
        rust: mb02nd_rust,
        fortran: mb02nd_fortran,
        clean: mb02nd_clean,
        ..Case::DEFAULT
    },
];
