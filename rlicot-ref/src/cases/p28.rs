//! Comparison cases for port group p28 (routines ported in the 112-routine follow-up).
//! Reference: plans/20261218_173616_complete-slicot-port.md

#[allow(unused_imports)]
use super::*;
use rlicot::i::ib01::{self, Ib01bdJobck, Ib01bdMeth, Ib01mdAlg, Ib01mdState, Ib01myBatch, Ib01myConct, Ib01pdJob, Meth};
use faer::linalg::solvers::DenseSolveCore;
use rlicot::t::tb01::{self, Apply};

pub const CASES: &[Case] = &[
    Case {
        name: "tb01vd",
        sizes: &[8, 32, 64],
        // THETA uses tan(pi/2 * |theta_i|), which amplifies rounding when |theta_i| is near 1.
        tol_k: 1e5,
        make: tb01vd_make,
        illegal: &[tb01vd_bad_d],
        rust: tb01vd_rust,
        fortran: tb01vd_fortran,
        ..Case::DEFAULT
    },
    Case {
        name: "ib01bd",
        sizes: &[8, 64, 256],
        tol_k: 1e5,
        make: ib01bd_make,
        illegal: &[ib01bd_bad_n],
        rust: ib01bd_rust,
        fortran: ib01bd_fortran,
        clean: ib01bd_clean,
        ..Case::DEFAULT
    },
];

/// Copy of `a` with at least one row and column, for Fortran leading dimensions.
fn padded(a: &Mat<f64>) -> Mat<f64> {
    let mut b = Mat::zeros(a.nrows().max(1), a.ncols().max(1));
    b.as_mut().submatrix_mut(0, 0, a.nrows(), a.ncols()).copy_from(a);
    b
}

/// Stable A in real Schur form (1x1 and 2x2 diagonal blocks).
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

// ---- TB01VD: mats = [A, B, C, D, x0, theta]; ints = [apply] ----

fn tb01vd_make(n: usize, rng: &mut SmallRng) -> Problem {
    let ns = rng.random_range(0..=n.min(12));
    let m = rng.random_range(0..3);
    let l = rng.random_range(0..3);
    // A similarity-transformed stable Schur form, so A is full.
    let s = schur_stable(rng, ns);
    let mut t = random_mat(rng, ns, ns);
    for i in 0..ns {
        t[(i, i)] += 3.0;
    }
    let ti = t.as_ref().partial_piv_lu().inverse();
    let a = &t * &s * &ti;
    let len = ns * (l + m + 1) + l * m;
    Problem {
        mats: vec![a, random_mat(rng, ns, m), random_mat(rng, l, ns), random_mat(rng, l, m), random_mat(rng, ns, 1), Mat::zeros(len, 1)],
        ints: vec![rng.random_range(0..2)],
        ..Problem::default()
    }
}

fn tb01vd_bad_d() -> Problem {
    let mut p = tb01vd_make(8, &mut crate::rng(3));
    p.ints[0] = 7;
    p
}

fn tb01vd_rust(p: &mut Problem) -> Status {
    let apply = match p.ints[0] {
        0 => Apply::Bijective,
        1 => Apply::None,
        _ => return Status::IllegalArgument,
    };
    let [a, b, c, d, x0, th] = &mut p.mats[..] else { unreachable!() };
    let mut x: Vec<f64> = (0..x0.nrows()).map(|i| x0[(i, 0)]).collect();
    let r = tb01::tb01vd(apply, a.as_mut(), b.as_mut(), c.as_mut(), d.as_ref(), &mut x);
    if let Ok(t) = &r {
        for i in 0..x.len() {
            x0[(i, 0)] = x[i];
        }
        for i in 0..t.len() {
            th[(i, 0)] = t[i];
        }
    }
    Status::from_result(&r)
}

fn tb01vd_fortran(p: &mut Problem) -> Status {
    let apply = [b'A', b'N', b'X'][p.ints[0].min(2) as usize];
    let (n, m, l) = (p.mats[0].nrows(), p.mats[1].ncols(), p.mats[2].nrows());
    let mut ms: Vec<Mat<f64>> = p.mats.iter().map(padded).collect();
    let mut ldwork = dim(n * n * l + n * l + n + n * n + n * (n + n.max(l) + 6) + n * m + 64 * (n * l + n + 8) + 100);
    let mut dwork = vec![0.0; ldwork as usize];
    let (mut n_, mut m_, mut l_) = (dim(n), dim(m), dim(l));
    let mut lds: Vec<i32> = ms.iter().map(ld).collect();
    let mut lth = dim(ms[5].nrows());
    let mut info = 0;
    let ptrs: Vec<*mut f64> = ms.iter_mut().map(|x| x.as_ptr_mut()).collect();
    unsafe {
        let [lda, ldb, ldc, ldd, _, _] = &mut lds[..] else { unreachable!() };
        ffi::tb01vd_(&apply, &mut n_, &mut m_, &mut l_, ptrs[0], lda, ptrs[1], ldb, ptrs[2], ldc, ptrs[3], ldd, ptrs[4], ptrs[5], &mut lth,
            dwork.as_mut_ptr(), &mut ldwork, &mut info, 1);
    }
    if info == 0 {
        for k in [0, 1, 2, 4, 5] {
            let (rr, cc) = p.mats[k].shape();
            p.mats[k].copy_from(ms[k].as_ref().submatrix(0, 0, rr, cc));
        }
    }
    Status::from_info(info)
}

// ---- IB01BD: mats = [R, A, C, B, D, Q, RY, S, K]; scalars = [tol, rcond 1..4, kalman 1..8];
// ints = [meth, job, jobck, nobr, n, m, l, nsmpl, iwarn]. R is input only (not compared).

const BDMETH: [(Ib01bdMeth, u8); 3] = [(Ib01bdMeth::Moesp, b'M'), (Ib01bdMeth::N4sid, b'N'), (Ib01bdMeth::Combined, b'C')];
const BDJOB: [(Ib01pdJob, u8); 4] = [(Ib01pdJob::All, b'A'), (Ib01pdJob::C, b'C'), (Ib01pdJob::B, b'B'), (Ib01pdJob::D, b'D')];
const BDJOBCK: [(Ib01bdJobck, u8); 3] = [(Ib01bdJobck::None, b'N'), (Ib01bdJobck::Covariances, b'C'), (Ib01bdJobck::Kalman, b'K')];

fn ib01bd_make(n: usize, rng: &mut SmallRng) -> Problem {
    let nobr = 3 + rng.random_range(0..3);
    let ns = 1 + rng.random_range(0..nobr - 1);
    let m = rng.random_range(0..3);
    let l = 1 + rng.random_range(0..2);
    let meth = rng.random_range(0..3);
    let nr = 2 * (m + l) * nobr;
    let nsmp = nr + 2 * nobr + 40 + 4 * n;
    // Simulated data of a random stable system with process and output noise.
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
            xn[i] = 0.01 * rng.random_range(-1.0..1.0);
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
    // The combined method expects the MOESP factor without the JOBD = 'M' extras.
    let mt = if meth == 1 { Meth::N4sid } else { Meth::Moesp };
    ib01::ib01md(mt, Ib01mdAlg::Qr, Ib01myBatch::One, Ib01myConct::NotConnected, nobr, u.as_ref(), y.as_ref(), r.as_mut(), &mut Ib01mdState::default())
        .expect("ib01md");
    ib01::ib01nd(mt, meth == 0, nobr, m, l, r.as_mut(), 0.0).expect("ib01nd");
    // Given A and C (used by N4SID / combined with JOB B or D, and by the Kalman gain then):
    // a perturbed copy of the true pair, so the Riccati equation stays solvable.
    let a0 = Mat::from_fn(ns, ns, |i, j| a[(i, j)] + 0.01 * rng.random_range(-1.0..1.0));
    let c0 = Mat::from_fn(l, ns, |i, j| c[(i, j)] + 0.01 * rng.random_range(-1.0..1.0));
    Problem {
        mats: vec![r, a0, c0, Mat::zeros(ns, m), Mat::zeros(l, m), Mat::zeros(ns, ns), Mat::zeros(l, l), Mat::zeros(ns, l), Mat::zeros(ns, l)],
        scalars: vec![[0.0, 1e-10][rng.random_range(0..2)], 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
        ints: vec![meth, rng.random_range(0..4), rng.random_range(0..3), nobr as i32, ns as i32, m as i32, l as i32, nsmp as i32, 0],
    }
}

fn ib01bd_bad_n() -> Problem {
    let mut p = ib01bd_make(8, &mut crate::rng(5));
    p.ints[4] = p.ints[3];
    let ns = p.ints[4] as usize;
    let l = p.ints[6] as usize;
    p.mats[1] = Mat::zeros(ns, ns);
    p.mats[2] = Mat::zeros(l, ns);
    p
}

fn ib01bd_rust(p: &mut Problem) -> Status {
    let meth = pick(&BDMETH, p.ints[0]).0;
    let job = pick(&BDJOB, p.ints[1]).0;
    let jobck = pick(&BDJOBCK, p.ints[2]).0;
    let (nobr, n, m, l, nsmpl) = (p.ints[3] as usize, p.ints[4] as usize, p.ints[5] as usize, p.ints[6] as usize, p.ints[7] as usize);
    let mut r = p.mats[0].clone();
    let [_, a, c, b, d, q, ry, s, k] = &mut p.mats[..] else { unreachable!() };
    match ib01::ib01bd(meth, job, jobck, nobr, n, m, l, nsmpl, r.as_mut(), a.as_mut(), c.as_mut(), p.scalars[0]) {
        Ok(out) => {
            for (dst, src) in [(b, out.b), (d, out.d), (q, out.q), (ry, out.ry), (s, out.s), (k, out.k)] {
                if let Some(x) = src {
                    dst.copy_from(&x);
                }
            }
            p.scalars[1..5].copy_from_slice(&out.rcond);
            if let Some(kr) = out.kalman_rcond {
                p.scalars[5..13].copy_from_slice(&kr);
            }
            p.ints[8] = out.iwarn;
            Status::Ok
        }
        Err(e) => Status::from_result::<()>(&Err(e)),
    }
}

fn ib01bd_fortran(p: &mut Problem) -> Status {
    let meth = pick(&BDMETH, p.ints[0]).1;
    let job = pick(&BDJOB, p.ints[1]).1;
    let jobck = pick(&BDJOBCK, p.ints[2]).1;
    let (nobr, n, m, l) = (p.ints[3] as usize, p.ints[4] as usize, p.ints[5] as usize, p.ints[6] as usize);
    let nr = p.mats[0].nrows();
    let npl = n + l;
    let mut ms: Vec<Mat<f64>> = p.mats.iter().map(padded).collect();
    let mut ldwork = dim(
        l * nobr * n + 4 * nr * nr + m * nobr * npl * (m * npl + 1) + 4 * m * npl * npl + npl * npl + 64 * (nr + 10) + 14 * n * n + 12 * n + 2 * n * l + l * l + 1000,
    );
    let mut dwork = vec![0.0; ldwork as usize];
    let mut iwork = vec![0i32; 4 * nr + m * npl + n * n + 4 * n + 10];
    let mut bwork = vec![0i32; 2 * n + 2];
    let (mut iwarn, mut info) = (0, 0);
    let mut tol = p.scalars[0];
    let (mut nobr_, mut n_, mut m_, mut l_, mut nsmpl) = (dim(nobr), dim(n), dim(m), dim(l), p.ints[7]);
    let mut lds: Vec<i32> = ms.iter().map(ld).collect();
    let ptrs: Vec<*mut f64> = ms.iter_mut().map(|x| x.as_ptr_mut()).collect();
    unsafe {
        let [ldr, lda, ldc, ldb, ldd, ldq, ldry, lds_, ldk] = &mut lds[..] else { unreachable!() };
        ffi::ib01bd_(&meth, &job, &jobck, &mut nobr_, &mut n_, &mut m_, &mut l_, &mut nsmpl, ptrs[0], ldr, ptrs[1], lda, ptrs[2], ldc, ptrs[3], ldb,
            ptrs[4], ldd, ptrs[5], ldq, ptrs[6], ldry, ptrs[7], lds_, ptrs[8], ldk, &mut tol, iwork.as_mut_ptr(), dwork.as_mut_ptr(), &mut ldwork,
            bwork.as_mut_ptr(), &mut iwarn, &mut info, 1, 1, 1);
    }
    if info == 0 {
        for k in 1..9 {
            let (rr, cc) = p.mats[k].shape();
            p.mats[k].copy_from(ms[k].as_ref().submatrix(0, 0, rr, cc));
        }
        p.scalars[1..5].copy_from_slice(&dwork[1..5]);
        if jobck == b'K' {
            p.scalars[5..13].copy_from_slice(&dwork[5..13]);
        }
        p.ints[8] = iwarn;
    }
    Status::from_info(info)
}

/// RCONDU and its pivot growth (DWORK(6:7)) come from U11, whose basis of the stable
/// invariant subspace depends on the Schur reordering details, so they are estimates
/// that differ between equally valid factorizations. The Riccati RCOND and FERR
/// (DWORK(12:13)) are norm estimates (DLACN2 iterations) over the same Schur factors and
/// differ for the same reason. K, Q, Ry, S and the other numbers are compared.
fn ib01bd_clean(p: &mut Problem) {
    for k in [5, 6, 11, 12] {
        p.scalars[k] = 0.0;
    }
}
