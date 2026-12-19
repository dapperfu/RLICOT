//! Comparison cases for port group p01 (routines ported in the 112-routine follow-up).
//! Reference: plans/20261218_173616_complete-slicot-port.md

#[allow(unused_imports)]
use super::*;
use rlicot::i::ib01::{self, Ib01mdAlg, Ib01mdState, Ib01myBatch, Ib01myConct, Ib01pdJob, Ib01qdJob, Ib01qdJobx0, Ib01rdJob, Meth};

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
}, Case {
    name: "ib01qd",
    sizes: &[8, 64, 256],
    tol_k: 1e4,
    make: ib01qd_make,
    illegal: &[ib01qd_bad_nsmp],
    rust: ib01qd_rust,
    fortran: ib01qd_fortran,
    ..Case::DEFAULT
}, Case {
    name: "ib01pd",
    sizes: &[8, 64, 256],
    tol_k: 1e5,
    make: ib01pd_make,
    illegal: &[ib01pd_bad_n],
    rust: ib01pd_rust,
    fortran: ib01pd_fortran,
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
        scalars: vec![[0.0, 1e-8, 0.5][rng.random_range(0..3)], 0.0],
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

// ---- IB01QD: mats = [A, C, U, Y, X0, B, D]; scalars = [tol, rcond, rcondu]; ints = [jobx0, job, iwarn] ----

fn ib01qd_make(n: usize, rng: &mut SmallRng) -> Problem {
    let ns = n % 4;
    let m = rng.random_range(0..3);
    let l = 1 + rng.random_range(0..2);
    let nsmp = (ns + 1) * (m + 1) + 2 + 2 * n;
    Problem {
        mats: vec![
            schur_stable(rng, ns),
            random_mat(rng, l, ns),
            random_mat(rng, nsmp, m),
            random_mat(rng, nsmp, l),
            Mat::zeros(ns, 1),
            Mat::zeros(ns, m),
            Mat::zeros(l, m),
        ],
        scalars: vec![[0.0, 1e-8, 0.5][rng.random_range(0..3)], 0.0, 0.0],
        ints: vec![rng.random_range(0..2), rng.random_range(0..2), 0],
    }
}

fn ib01qd_bad_nsmp() -> Problem {
    let mut p = ib01qd_make(9, &mut crate::rng(3));
    p.mats[2] = Mat::zeros(1, 1);
    p.mats[3] = Mat::zeros(1, 1);
    p.mats[6] = Mat::zeros(1, 1);
    p.mats[5] = Mat::zeros(p.mats[0].nrows(), 1);
    p
}

fn ib01qd_rust(p: &mut Problem) -> Status {
    let jobx0 = if p.ints[0] == 0 { Ib01qdJobx0::Compute } else { Ib01qdJobx0::Zero };
    let job = if p.ints[1] == 0 { Ib01qdJob::B } else { Ib01qdJob::D };
    let [a, c, u, y, x0, b, d] = &mut p.mats[..] else { unreachable!() };
    match ib01::ib01qd(jobx0, job, a.as_ref(), c.as_ref(), u.as_ref(), y.as_ref(), p.scalars[0]) {
        Ok(o) => {
            for i in 0..x0.nrows() {
                x0[(i, 0)] = o.x0[i];
            }
            b.copy_from(&o.b);
            if let Some(dd) = o.d {
                d.copy_from(&dd);
            }
            p.scalars[1] = o.rcond;
            p.scalars[2] = o.rcondu.unwrap_or(0.0);
            p.ints[2] = o.iwarn;
            Status::Ok
        }
        Err(e) => Status::from_result::<()>(&Err(e)),
    }
}

fn ib01qd_fortran(p: &mut Problem) -> Status {
    let jobx0 = if p.ints[0] == 0 { b'X' } else { b'N' };
    let job = if p.ints[1] == 0 { b'B' } else { b'D' };
    let withd = p.ints[1] == 1;
    let [a, c, u, y, x0, b, d] = &mut p.mats[..] else { unreachable!() };
    let (n, m, l, nsmp) = (a.nrows(), u.ncols(), y.ncols(), y.nrows());
    let (mut aa, mut cc, mut uu, mut yy, mut bb, mut dd) = (padded(a), padded(c), padded(u), padded(y), padded(b), padded(d));
    let mut x = vec![0.0; n.max(1)];
    let mut tol = p.scalars[0];
    let ncol = n * m + n + 1;
    let mut ldwork = dim(nsmp * l * (ncol + 1) + 4 * ncol * ncol + 2 * n * n * m + 8 * (n + m + ncol) + l * n + 2 * m * m + 64 * (ncol + m) + 10);
    let mut dwork = vec![0.0; ldwork as usize];
    let mut iwork = vec![0i32; ncol + m + 1];
    let (mut iwarn, mut info) = (0, 0);
    let (mut nn, mut mm, mut ll, mut ns) = (dim(n), dim(m), dim(l), dim(nsmp));
    let (mut lda, mut ldc, mut ldu, mut ldy, mut ldb, mut ldd) = (ld(&aa), ld(&cc), ld(&uu), ld(&yy), ld(&bb), ld(&dd));
    unsafe {
        ffi::ib01qd_(&jobx0, &job, &mut nn, &mut mm, &mut ll, &mut ns, aa.as_ptr_mut(), &mut lda, cc.as_ptr_mut(), &mut ldc, uu.as_ptr_mut(),
            &mut ldu, yy.as_ptr_mut(), &mut ldy, x.as_mut_ptr(), bb.as_ptr_mut(), &mut ldb, dd.as_ptr_mut(), &mut ldd, &mut tol,
            iwork.as_mut_ptr(), dwork.as_mut_ptr(), &mut ldwork, &mut iwarn, &mut info, 1, 1);
    }
    if info == 0 {
        for i in 0..n {
            x0[(i, 0)] = x[i];
        }
        b.copy_from(bb.as_ref().submatrix(0, 0, n, m));
        if withd {
            d.copy_from(dd.as_ref().submatrix(0, 0, l, m));
        }
        p.scalars[1] = dwork[1];
        p.scalars[2] = if withd && m > 0 { dwork[2] } else { 0.0 };
        p.ints[2] = iwarn;
    }
    Status::from_info(info)
}

// ---- IB01PD: mats = [R, A, C, B, D, Q, RY, S, O]; scalars = [tol, rcond1..4];
// ints = [meth, job, jobcv, nobr, n, m, l, nsmpl, iwarn]. R is input only (not compared).

const PDJOB: [(Ib01pdJob, u8); 4] = [(Ib01pdJob::All, b'A'), (Ib01pdJob::C, b'C'), (Ib01pdJob::B, b'B'), (Ib01pdJob::D, b'D')];

fn ib01pd_make(n: usize, rng: &mut SmallRng) -> Problem {
    let nobr = 3 + rng.random_range(0..3);
    let ns = 1 + rng.random_range(0..nobr - 1);
    let m = rng.random_range(0..3);
    let l = 1 + rng.random_range(0..2);
    let meth = rng.random_range(0..2);
    let nr = 2 * (m + l) * nobr;
    let nsmp = nr + 2 * nobr + 40 + 4 * n;
    // Simulated data of a random stable system with output noise.
    let a = schur_stable(rng, ns);
    let (b, c, d) = (random_mat(rng, ns, m), random_mat(rng, l, ns), random_mat(rng, l, m));
    let u = random_mat(rng, nsmp, m);
    let mut y = Mat::<f64>::zeros(nsmp, l);
    let mut x = vec![0.0; ns];
    for t in 0..nsmp {
        for k in 0..l {
            let mut v = 0.01 * rng.random_range(-1.0..1.0);
            for i in 0..ns {
                v += c[(k, i)] * x[i];
            }
            for j in 0..m {
                v += d[(k, j)] * u[(t, j)];
            }
            y[(t, k)] = v;
        }
        let mut xn = vec![0.0; ns];
        for i in 0..ns {
            for q in 0..ns {
                xn[i] += a[(i, q)] * x[q];
            }
            for j in 0..m {
                xn[i] += b[(i, j)] * u[(t, j)];
            }
        }
        x = xn;
    }
    let mut r = Mat::<f64>::zeros(nr, nr);
    let mt = if meth == 0 { Meth::Moesp } else { Meth::N4sid };
    ib01::ib01md(mt, Ib01mdAlg::Qr, Ib01myBatch::One, Ib01myConct::NotConnected, nobr, u.as_ref(), y.as_ref(), r.as_mut(), &mut Ib01mdState::default())
        .expect("ib01md");
    ib01::ib01nd(mt, meth == 0, nobr, m, l, r.as_mut(), 0.0).expect("ib01nd");
    Problem {
        mats: vec![
            r,
            schur_stable(rng, ns),
            random_mat(rng, l, ns),
            Mat::zeros(ns, m),
            Mat::zeros(l, m),
            Mat::zeros(ns, ns),
            Mat::zeros(l, l),
            Mat::zeros(ns, l),
            Mat::zeros(l * nobr, ns),
        ],
        // TOL = 0.9 forces the rank-deficient branches; MOESP only, because the N4SID
        // one passes MNOBR+N pivots to MB02QY for an N-column problem and its Fortran
        // result then depends on stale workspace (the Rust port returns INFO = 1 there).
        scalars: vec![[0.0, 1e-10, 0.9][rng.random_range(0..if meth == 0 { 3 } else { 2 })], 0.0, 0.0, 0.0, 0.0],
        ints: vec![meth, rng.random_range(0..4), rng.random_range(0..2), nobr as i32, ns as i32, m as i32, l as i32, nsmp as i32, 0],
    }
}

fn ib01pd_bad_n() -> Problem {
    let mut p = ib01pd_make(8, &mut crate::rng(5));
    p.ints[4] = p.ints[3];
    let ns = p.ints[4] as usize;
    let l = p.ints[6] as usize;
    p.mats[1] = Mat::zeros(ns, ns);
    p.mats[2] = Mat::zeros(l, ns);
    p
}

fn ib01pd_rust(p: &mut Problem) -> Status {
    let meth = if p.ints[0] == 0 { Meth::Moesp } else { Meth::N4sid };
    let (job, _) = pick(&PDJOB, p.ints[1]);
    let co = p.ints[2] == 1;
    let (nobr, n, m, l, nsmpl) = (p.ints[3] as usize, p.ints[4] as usize, p.ints[5] as usize, p.ints[6] as usize, p.ints[7] as usize);
    let mut r = p.mats[0].clone();
    let [_, a, c, b, d, q, ry, s, o] = &mut p.mats[..] else { unreachable!() };
    match ib01::ib01pd(meth, job, co, nobr, n, m, l, nsmpl, r.as_mut(), a.as_mut(), c.as_mut(), p.scalars[0]) {
        Ok(out) => {
            for (dst, src) in [(b, out.b), (d, out.d), (q, out.q), (ry, out.ry), (s, out.s), (o, out.o)] {
                if let Some(x) = src {
                    dst.copy_from(&x);
                }
            }
            p.scalars[1..5].copy_from_slice(&out.rcond);
            p.ints[8] = out.iwarn;
            Status::Ok
        }
        Err(e) => Status::from_result::<()>(&Err(e)),
    }
}

fn ib01pd_fortran(p: &mut Problem) -> Status {
    let (_, meth) = pick(&METH, p.ints[0]);
    let (_, job) = pick(&PDJOB, p.ints[1]);
    let jobcv = if p.ints[2] == 1 { b'C' } else { b'N' };
    let (nobr, n, m, l) = (p.ints[3] as usize, p.ints[4] as usize, p.ints[5] as usize, p.ints[6] as usize);
    let nr = p.mats[0].nrows();
    let npl = n + l;
    let mut ms: Vec<Mat<f64>> = p.mats.iter().map(padded).collect();
    let mut ldwork = dim(4 * nr * nr + m * nobr * npl * (m * npl + 1) + 4 * m * npl * npl + npl * npl + 64 * (nr + 10) + 1000);
    let mut dwork = vec![0.0; ldwork as usize];
    let mut iwork = vec![0i32; 4 * nr + m * npl + 10];
    let (mut iwarn, mut info) = (0, 0);
    let mut tol = p.scalars[0];
    let (mut nobr_, mut n_, mut m_, mut l_, mut nsmpl) = (dim(nobr), dim(n), dim(m), dim(l), p.ints[7]);
    let lds: Vec<i32> = ms.iter().map(ld).collect();
    let mut lds = lds;
    let ptrs: Vec<*mut f64> = ms.iter_mut().map(|x| x.as_ptr_mut()).collect();
    unsafe {
        let [ldr, lda, ldc, ldb, ldd, ldq, ldry, lds_, ldo] = &mut lds[..] else { unreachable!() };
        ffi::ib01pd_(&meth, &job, &jobcv, &mut nobr_, &mut n_, &mut m_, &mut l_, &mut nsmpl, ptrs[0], ldr, ptrs[1], lda, ptrs[2], ldc, ptrs[3], ldb,
            ptrs[4], ldd, ptrs[5], ldq, ptrs[6], ldry, ptrs[7], lds_, ptrs[8], ldo, &mut tol, iwork.as_mut_ptr(), dwork.as_mut_ptr(), &mut ldwork,
            &mut iwarn, &mut info, 1, 1, 1);
    }
    if info == 0 {
        for k in 1..9 {
            let (rr, cc) = p.mats[k].shape();
            p.mats[k].copy_from(ms[k].as_ref().submatrix(0, 0, rr, cc));
        }
        p.scalars[1..5].copy_from_slice(&dwork[1..5]);
        p.ints[8] = iwarn;
    }
    Status::from_info(info)
}
