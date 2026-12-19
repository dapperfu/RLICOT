//! Comparison cases for port group p01 (routines ported in the 112-routine follow-up).
//! Reference: plans/20261218_173616_complete-slicot-port.md

#[allow(unused_imports)]
use super::*;
use rlicot::i::ib01::{self, Ib01mdAlg, Ib01mdState, Ib01myBatch, Ib01myConct, Ib01rdJob, Meth};

pub const CASES: &[Case] = &[Case {
    name: "ib01md",
    sizes: &[8, 64, 256],
    tol_k: 64.0,
    make: ib01md_make,
    illegal: &[ib01md_bad_nobr],
    rust: ib01md_rust,
    fortran: ib01md_fortran,
    clean: ib01md_clean,
    ..Case::DEFAULT
}, Case {
    name: "ib01rd",
    sizes: &[8, 64, 256],
    tol_k: 1e4,
    make: ib01rd_make,
    illegal: &[ib01rd_bad_tol],
    rust: ib01rd_rust,
    fortran: ib01rd_fortran,
    ..Case::DEFAULT
}];

// ---- IB01MD: mats = [U, Y, R]; ints = [meth, alg, mode, nobr, iwarn] ----
// mode 0: one batch; 1: two connected batches; 2: two independent batches.

const METH: [(Meth, u8); 2] = [(Meth::Moesp, b'M'), (Meth::N4sid, b'N')];
const ALG: [(Ib01mdAlg, u8); 3] = [(Ib01mdAlg::Cholesky, b'C'), (Ib01mdAlg::FastQr, b'F'), (Ib01mdAlg::Qr, b'Q')];

fn ib01md_make(n: usize, rng: &mut SmallRng) -> Problem {
    let nobr = 2 + rng.random_range(0..3);
    let m = rng.random_range(0..3);
    let l = 1 + rng.random_range(0..2);
    let nr = 2 * (m + l) * nobr;
    let nsmp = 2 * (nr + 2 * nobr) + n;
    Problem {
        mats: vec![random_mat(rng, nsmp, m), random_mat(rng, nsmp, l), Mat::zeros(nr, nr)],
        ints: vec![rng.random_range(0..2), rng.random_range(0..3), rng.random_range(0..3), nobr as i32, 0],
        ..Default::default()
    }
}

fn ib01md_bad_nobr() -> Problem {
    Problem { mats: vec![Mat::zeros(20, 1), Mat::zeros(20, 1), Mat::zeros(1, 1)], ints: vec![0, 0, 0, 0, 0], ..Default::default() }
}

/// Batches as (row start, row count, Fortran BATCH).
fn batches(mode: i32, nsmp: usize) -> Vec<(usize, usize, Ib01myBatch, u8)> {
    if mode == 0 {
        vec![(0, nsmp, Ib01myBatch::One, b'O')]
    } else {
        let h = nsmp / 2;
        vec![(0, h, Ib01myBatch::First, b'F'), (h, nsmp - h, Ib01myBatch::Last, b'L')]
    }
}

fn ib01md_rust(p: &mut Problem) -> Status {
    let (meth, _) = pick(&METH, p.ints[0]);
    let (alg, _) = pick(&ALG, p.ints[1]);
    let conct = if p.ints[2] == 1 { Ib01myConct::Connected } else { Ib01myConct::NotConnected };
    let nobr = p.ints[3] as usize;
    let [u, y, r] = &mut p.mats[..] else { unreachable!() };
    let mut st = Ib01mdState::default();
    for (s, k, b, _) in batches(p.ints[2], y.nrows()) {
        match ib01::ib01md(meth, alg, b, conct, nobr, u.as_ref().subrows(s, k), y.as_ref().subrows(s, k), r.as_mut(), &mut st) {
            Ok(w) => p.ints[4] = w,
            Err(e) => return Status::from_result::<()>(&Err(e)),
        }
    }
    Status::Ok
}

fn ib01md_fortran(p: &mut Problem) -> Status {
    let (_, meth) = pick(&METH, p.ints[0]);
    let (_, alg) = pick(&ALG, p.ints[1]);
    let conct = if p.ints[2] == 1 { b'C' } else { b'N' };
    let mut nobr = p.ints[3];
    let [u, y, r] = &mut p.mats[..] else { unreachable!() };
    let (m, l) = (u.ncols(), y.ncols());
    let nr = r.nrows().max(1);
    let (mut mm, mut ll, mut ldr) = (dim(m), dim(l), ld(r));
    let mut ldwork = dim((y.nrows() + 4) * nr + 2 * nr * (m + l + 3) + 64 * nr);
    let mut dwork = vec![0.0; ldwork as usize];
    let mut iwork = vec![0i32; 3 * (m + l) + nr];
    let (mut iwarn, mut info) = (0, 0);
    for (s, k, _, b) in batches(p.ints[2], y.nrows()) {
        let mut uu = Mat::<f64>::zeros(k, m.max(1));
        uu.as_mut().subcols_mut(0, m).copy_from(u.as_ref().subrows(s, k));
        let mut yy = y.as_ref().subrows(s, k).to_owned();
        let (mut nsmp, mut ldu, mut ldy) = (dim(k), ld(&uu), ld(&yy));
        unsafe {
            ffi::ib01md_(&meth, &alg, &b, &conct, &mut nobr, &mut mm, &mut ll, &mut nsmp, uu.as_ptr_mut(), &mut ldu, yy.as_ptr_mut(), &mut ldy,
                r.as_ptr_mut(), &mut ldr, iwork.as_mut_ptr(), dwork.as_mut_ptr(), &mut ldwork, &mut iwarn, &mut info, 1, 1, 1, 1);
        }
        if info != 0 {
            return Status::from_info(info);
        }
    }
    p.ints[4] = iwarn;
    Status::Ok
}

fn ib01md_clean(p: &mut Problem) {
    keep_triangle(&mut p.mats[2], true);
}

// ---- shared: stable A in real Schur form (1x1 and 2x2 diagonal blocks) ----

fn schur_stable(rng: &mut SmallRng, n: usize) -> Mat<f64> {
    let mut a = random_mat(rng, n, n);
    for j in 0..n {
        for i in 0..n {
            a[(i, j)] = if i < j { 0.3 * a[(i, j)] } else { 0.0 };
        }
    }
    let mut i = 0;
    while i < n {
        if i + 1 < n && rng.random_range(0..2) == 1 {
            let (re, im) = (rng.random_range(-0.6..0.6), rng.random_range(0.1..0.6));
            a[(i, i)] = re;
            a[(i + 1, i + 1)] = re;
            a[(i, i + 1)] = im;
            a[(i + 1, i)] = -im;
            i += 2;
        } else {
            a[(i, i)] = rng.random_range(-0.9..0.9);
            i += 1;
        }
    }
    a
}

// ---- IB01RD: mats = [A, B, C, D, U, Y, X0]; scalars = [tol, rcond]; ints = [job, iwarn] ----

fn ib01rd_make(n: usize, rng: &mut SmallRng) -> Problem {
    let ns = 1 + n % 5;
    let m = rng.random_range(0..3);
    let l = 1 + rng.random_range(0..2);
    let nsmp = ns + 2 * n;
    Problem {
        mats: vec![
            schur_stable(rng, ns),
            random_mat(rng, ns, m),
            random_mat(rng, l, ns),
            random_mat(rng, l, m),
            random_mat(rng, nsmp, m),
            random_mat(rng, nsmp, l),
            Mat::zeros(ns, 1),
        ],
        scalars: vec![if rng.random_range(0..2) == 0 { 0.0 } else { 1e-8 }, 0.0],
        ints: vec![rng.random_range(0..2), 0],
    }
}

fn ib01rd_bad_tol() -> Problem {
    let mut p = ib01rd_make(8, &mut crate::rng(1));
    p.scalars[0] = 2.0;
    p
}

fn ib01rd_rust(p: &mut Problem) -> Status {
    let job = if p.ints[0] == 0 { Ib01rdJob::ZeroD } else { Ib01rdJob::NonzeroD };
    let [a, b, c, d, u, y, x0] = &mut p.mats[..] else { unreachable!() };
    match ib01::ib01rd(job, a.as_ref(), b.as_ref(), c.as_ref(), d.as_ref(), u.as_ref(), y.as_ref(), p.scalars[0]) {
        Ok(o) => {
            for i in 0..x0.nrows() {
                x0[(i, 0)] = o.x0[i];
            }
            p.scalars[1] = o.rcond;
            p.ints[1] = o.iwarn;
            Status::Ok
        }
        Err(e) => Status::from_result::<()>(&Err(e)),
    }
}

/// Copy of `a` with at least one row and column, for Fortran leading dimensions.
fn padded(a: &Mat<f64>) -> Mat<f64> {
    let mut b = Mat::zeros(a.nrows().max(1), a.ncols().max(1));
    b.as_mut().submatrix_mut(0, 0, a.nrows(), a.ncols()).copy_from(a);
    b
}

fn ib01rd_fortran(p: &mut Problem) -> Status {
    let job = if p.ints[0] == 0 { b'Z' } else { b'N' };
    let [a, b, c, d, u, y, x0] = &mut p.mats[..] else { unreachable!() };
    let (n, m, l, nsmp) = (a.nrows(), u.ncols(), y.ncols(), y.nrows());
    let (mut a, mut b, mut c, mut d, mut u, mut y) = (padded(a), padded(b), padded(c), padded(d), padded(u), padded(y));
    let mut x = vec![0.0; n.max(1)];
    let mut tol = p.scalars[0];
    let mut ldwork = dim(nsmp * l * (n + 1) + 2 * n + 4 * n * n + 4 * n + l * n + 64 * (n + 1) + 10);
    let mut dwork = vec![0.0; ldwork as usize];
    let mut iwork = vec![0i32; n + 1];
    let (mut iwarn, mut info) = (0, 0);
    let (mut nn, mut mm, mut ll, mut ns) = (dim(n), dim(m), dim(l), dim(nsmp));
    let (mut lda, mut ldb, mut ldc, mut ldd, mut ldu, mut ldy) = (ld(&a), ld(&b), ld(&c), ld(&d), ld(&u), ld(&y));
    unsafe {
        ffi::ib01rd_(&job, &mut nn, &mut mm, &mut ll, &mut ns, a.as_ptr_mut(), &mut lda, b.as_ptr_mut(), &mut ldb, c.as_ptr_mut(), &mut ldc,
            d.as_ptr_mut(), &mut ldd, u.as_ptr_mut(), &mut ldu, y.as_ptr_mut(), &mut ldy, x.as_mut_ptr(), &mut tol, iwork.as_mut_ptr(),
            dwork.as_mut_ptr(), &mut ldwork, &mut iwarn, &mut info, 1);
    }
    if info == 0 {
        for i in 0..n {
            x0[(i, 0)] = x[i];
        }
        p.scalars[1] = dwork[1];
        p.ints[1] = iwarn;
    }
    Status::from_info(info)
}
