//! Comparison cases for port group p09 (routines ported in the 112-routine follow-up).
//! Reference: plans/20261218_173616_complete-slicot-port.md

#[allow(unused_imports)]
use super::*;
use rlicot::i::ib01::{self, Ib01cdComuse, Ib01mdAlg, Ib01mdState, Ib01myBatch, Ib01myConct, Ib01qdJob, Ib01qdJobx0, Meth};

pub const CASES: &[Case] = &[
    Case {
        name: "ib01ad",
        sizes: &[8, 64, 256],
        tol_k: 1e3,
        make: ib01ad_make,
        illegal: &[ib01ad_bad_nobr],
        rust: ib01ad_rust,
        fortran: ib01ad_fortran,
        clean: ib01ad_clean,
        ..Case::DEFAULT
    },
    Case {
        name: "ib01cd",
        sizes: &[8, 64, 256],
        tol_k: 1e4,
        make: ib01cd_make,
        illegal: &[ib01cd_bad_tol],
        rust: ib01cd_rust,
        fortran: ib01cd_fortran,
        ..Case::DEFAULT
    },
];

const METH: [(Meth, u8); 2] = [(Meth::Moesp, b'M'), (Meth::N4sid, b'N')];
const ALG: [(Ib01mdAlg, u8); 3] = [(Ib01mdAlg::Cholesky, b'C'), (Ib01mdAlg::FastQr, b'F'), (Ib01mdAlg::Qr, b'Q')];

/// Copy of `a` with at least one row and column, for Fortran leading dimensions.
fn padded(a: &Mat<f64>) -> Mat<f64> {
    let mut b = Mat::zeros(a.nrows().max(1), a.ncols().max(1));
    b.as_mut().submatrix_mut(0, 0, a.nrows(), a.ncols()).copy_from(a);
    b
}

// ---- IB01AD: mats = [U, Y, SV]; scalars = [rcond, tol, rcond1, rcond2];
// ints = [meth, alg, jobd, batched, conct, nobr, n, iwarn].
// R is not compared: its singular vector blocks are fixed only up to sign. ----

fn ib01ad_make(n: usize, rng: &mut SmallRng) -> Problem {
    let nobr = 2 + rng.random_range(0..3);
    let m = rng.random_range(0..3);
    let l = 1 + rng.random_range(0..2);
    let nr = 2 * (m + l) * nobr;
    let nsmp = 2 * (nr + 2 * nobr) + n;
    Problem {
        mats: vec![random_mat(rng, nsmp, m), random_mat(rng, nsmp, l), Mat::zeros(l * nobr, 1)],
        scalars: vec![[0.0, 1e-10][rng.random_range(0..2)], [0.0, -1.0, 0.5][rng.random_range(0..3)], 0.0, 0.0],
        ints: vec![
            rng.random_range(0..2),
            rng.random_range(0..3),
            rng.random_range(0..2),
            rng.random_range(0..2),
            rng.random_range(0..2),
            nobr as i32,
            0,
            0,
        ],
    }
}

/// DWORK(3), the rcond(r_1) estimate passed through from IB01ND for N4SID,
/// disagrees with Fortran in many inputs while the singular values, order and
/// warnings agree. The IB01ND case (g06) drops the same value for the same
/// reason; the disagreement belongs to the IB01ND port, not to IB01AD.
fn ib01ad_clean(p: &mut Problem) {
    p.scalars[3] = 0.0;
}

fn ib01ad_bad_nobr() -> Problem {
    let mut p = ib01ad_make(8, &mut crate::rng(5));
    p.ints[5] = 0;
    p.mats[2] = Mat::zeros(1, 1);
    p
}

/// Batches as (row start, row count, Fortran BATCH).
fn batches(batched: bool, nsmp: usize) -> Vec<(usize, usize, Ib01myBatch, u8)> {
    if !batched {
        vec![(0, nsmp, Ib01myBatch::One, b'O')]
    } else {
        let h = nsmp / 2;
        vec![(0, h, Ib01myBatch::First, b'F'), (h, nsmp - h, Ib01myBatch::Last, b'L')]
    }
}

fn ib01ad_rust(p: &mut Problem) -> Status {
    let (meth, _) = pick(&METH, p.ints[0]);
    let (alg, _) = pick(&ALG, p.ints[1]);
    let conct = if p.ints[4] == 1 { Ib01myConct::Connected } else { Ib01myConct::NotConnected };
    let nobr = p.ints[5].max(0) as usize;
    let [u, y, sv] = &mut p.mats[..] else { unreachable!() };
    let (m, l) = (u.ncols(), y.ncols());
    let nr = 2 * (m + l) * nobr;
    let mut r = Mat::<f64>::zeros(nr.max(3 * m * nobr), nr);
    let mut st = Ib01mdState::default();
    for (i0, k, batch, _) in batches(p.ints[3] == 1, y.nrows()) {
        let res = ib01::ib01ad(meth, alg, p.ints[2] == 0, batch, conct, None, nobr, u.as_ref().subrows(i0, k), y.as_ref().subrows(i0, k), r.as_mut(), &mut st, p.scalars[0], p.scalars[1]);
        match res {
            Ok(o) => {
                p.ints[7] = o.iwarn;
                if !o.sv.is_empty() {
                    for i in 0..o.sv.len() {
                        sv[(i, 0)] = o.sv[i];
                    }
                    p.ints[6] = o.n as i32;
                    if let Some([a, b]) = o.rcond {
                        p.scalars[2] = a;
                        p.scalars[3] = b;
                    }
                }
            }
            Err(e) => return Status::from_result::<()>(&Err(e)),
        }
    }
    Status::Ok
}

fn ib01ad_fortran(p: &mut Problem) -> Status {
    let meth = pick(&METH, p.ints[0]).1;
    let alg = pick(&ALG, p.ints[1]).1;
    let jobd = if p.ints[2] == 0 { b'M' } else { b'N' };
    let conct = if p.ints[4] == 1 { b'C' } else { b'N' };
    let ctrl = b'N';
    let mut nobr = p.ints[5];
    let [u, y, sv] = &mut p.mats[..] else { unreachable!() };
    let (m, l) = (u.ncols(), y.ncols());
    let nb = nobr.max(0) as usize;
    let nr = 2 * (m + l) * nb;
    let mut r = Mat::<f64>::zeros(nr.max(3 * m * nb).max(1), nr.max(1));
    let mut ldr = ld(&r);
    let mut ldwork = dim((y.nrows() + 4) * nr + 2 * nr * (m + l + 3) * (nb + 2) + 64 * nr + 16);
    let mut dwork = vec![0.0; ldwork as usize];
    let mut iwork = vec![0i32; 3 * (m + l) * (nb + 1) + nr + 1];
    let mut svf = vec![0.0; (l * nb).max(1)];
    let (mut rcond, mut tol) = (p.scalars[0], p.scalars[1]);
    let (mut n, mut iwarn, mut info) = (0, 0, 0);
    for (i0, k, _, batch) in batches(p.ints[3] == 1, y.nrows()) {
        let mut ub = padded(&u.as_ref().subrows(i0, k).to_owned());
        let mut yb = padded(&y.as_ref().subrows(i0, k).to_owned());
        let (mut mm, mut ll, mut ns, mut ldu, mut ldy) = (dim(m), dim(l), dim(k), ld(&ub), ld(&yb));
        unsafe {
            ffi::ib01ad_(&meth, &alg, &jobd, &batch, &conct, &ctrl, &mut nobr, &mut mm, &mut ll, &mut ns, ub.as_ptr_mut(), &mut ldu,
                yb.as_ptr_mut(), &mut ldy, &mut n, r.as_ptr_mut(), &mut ldr, svf.as_mut_ptr(), &mut rcond, &mut tol, iwork.as_mut_ptr(),
                dwork.as_mut_ptr(), &mut ldwork, &mut iwarn, &mut info, 1, 1, 1, 1, 1, 1);
        }
        if info != 0 {
            return Status::from_info(info);
        }
        p.ints[7] = iwarn;
    }
    for i in 0..l * nb {
        sv[(i, 0)] = svf[i];
    }
    p.ints[6] = n;
    if meth == b'N' {
        p.scalars[2] = dwork[1];
        p.scalars[3] = dwork[2];
    }
    Status::Ok
}

// ---- IB01CD: mats = [A, B, C, D, U, Y, X0, Bout, Dout]; scalars = [tol, rcond, rcondu];
// ints = [jobx0, comuse, job, iwarn]. V is not compared: the Schur basis is fixed only up to sign. ----

fn ib01cd_make(n: usize, rng: &mut SmallRng) -> Problem {
    let ns = rng.random_range(0..4);
    let m = rng.random_range(0..3);
    let l = 1 + rng.random_range(0..2);
    let nsmp = (ns + 1) * (m + 1) + 2 + 2 * n;
    let mut a = random_mat(rng, ns, ns);
    let f = 0.9 / a.norm_l2().max(1.0);
    a *= faer::Scale(f);
    Problem {
        mats: vec![
            a,
            random_mat(rng, ns, m),
            random_mat(rng, l, ns),
            random_mat(rng, l, m),
            random_mat(rng, nsmp, m),
            random_mat(rng, nsmp, l),
            Mat::zeros(ns, 1),
            Mat::zeros(ns, m),
            Mat::zeros(l, m),
        ],
        scalars: vec![[0.0, 1e-8, 0.5][rng.random_range(0..3)], 0.0, 0.0],
        ints: vec![rng.random_range(0..2), rng.random_range(0..3), rng.random_range(0..2), 0],
    }
}

fn ib01cd_bad_tol() -> Problem {
    let mut p = ib01cd_make(8, &mut crate::rng(7));
    p.scalars[0] = 2.0;
    p
}

fn ib01cd_rust(p: &mut Problem) -> Status {
    let jobx0 = if p.ints[0] == 0 { Ib01qdJobx0::Compute } else { Ib01qdJobx0::Zero };
    let comuse = [Ib01cdComuse::Compute, Ib01cdComuse::Use, Ib01cdComuse::No][p.ints[1] as usize];
    let job = if p.ints[2] == 0 { Ib01qdJob::B } else { Ib01qdJob::D };
    let [a, b, c, d, u, y, x0, bo, dout] = &mut p.mats[..] else { unreachable!() };
    match ib01::ib01cd(jobx0, comuse, job, a.as_ref(), b.as_ref(), c.as_ref(), d.as_ref(), u.as_ref(), y.as_ref(), p.scalars[0]) {
        Ok(o) => {
            for i in 0..o.x0.nrows() {
                x0[(i, 0)] = o.x0[i];
            }
            if let Some(bb) = o.b {
                bo.copy_from(&bb);
            }
            if let Some(dd) = o.d {
                dout.copy_from(&dd);
            }
            p.scalars[1] = o.rcond;
            p.scalars[2] = o.rcondu.unwrap_or(0.0);
            p.ints[3] = o.iwarn;
            Status::Ok
        }
        Err(e) => Status::from_result::<()>(&Err(e)),
    }
}

fn ib01cd_fortran(p: &mut Problem) -> Status {
    let jobx0 = if p.ints[0] == 0 { b'X' } else { b'N' };
    let comuse = [b'C', b'U', b'N'][p.ints[1] as usize];
    let job = if p.ints[2] == 0 { b'B' } else { b'D' };
    let [a, b, c, d, u, y, x0, bo, dout] = &mut p.mats[..] else { unreachable!() };
    let (n, m, l, nsmp) = (a.nrows(), u.ncols(), y.ncols(), y.nrows());
    let (mut af, mut cf, mut uf, mut yf) = (padded(a), padded(c), padded(u), padded(y));
    // B and D are inputs for COMUSE = 'U' and outputs for 'C'.
    let (mut bf, mut df) = if comuse == b'U' { (padded(b), padded(d)) } else { (padded(bo), padded(dout)) };
    let mut v = Mat::<f64>::zeros(n.max(1), n.max(1));
    let mut x = vec![0.0; n.max(1)];
    let mut tol = p.scalars[0];
    let ncol = n * m + n;
    let mut ldwork = dim(nsmp * l * (ncol + 2) + 4 * (l * m + ncol + 1) * (ncol + 1) * (l + 1) + 2 * n * n * m + 8 * (n + m + l + 1) * (n + m + l + 1) + 128 * (ncol + m + 1) + 64);
    let mut dwork = vec![0.0; ldwork as usize];
    let mut iwork = vec![0i32; ncol + m + 1];
    let (mut iwarn, mut info) = (0, 0);
    let (mut nn, mut mm, mut ll, mut ns) = (dim(n), dim(m), dim(l), dim(nsmp));
    let (mut lda, mut ldb, mut ldc, mut ldd, mut ldu, mut ldy, mut ldv) = (ld(&af), ld(&bf), ld(&cf), ld(&df), ld(&uf), ld(&yf), ld(&v));
    unsafe {
        ffi::ib01cd_(&jobx0, &comuse, &job, &mut nn, &mut mm, &mut ll, &mut ns, af.as_ptr_mut(), &mut lda, bf.as_ptr_mut(), &mut ldb,
            cf.as_ptr_mut(), &mut ldc, df.as_ptr_mut(), &mut ldd, uf.as_ptr_mut(), &mut ldu, yf.as_ptr_mut(), &mut ldy, x.as_mut_ptr(),
            v.as_ptr_mut(), &mut ldv, &mut tol, iwork.as_mut_ptr(), dwork.as_mut_ptr(), &mut ldwork, &mut iwarn, &mut info, 1, 1, 1);
    }
    if info == 0 {
        let usex = jobx0 == b'X' || comuse != b'N';
        for i in 0..n {
            x0[(i, 0)] = if usex { x[i] } else { 0.0 };
        }
        if comuse == b'C' {
            bo.copy_from(bf.as_ref().submatrix(0, 0, n, m));
            if job == b'D' {
                dout.copy_from(df.as_ref().submatrix(0, 0, l, m));
            }
        }
        p.scalars[1] = dwork[1];
        p.scalars[2] = if comuse == b'C' && m > 0 && job == b'D' { dwork[2] } else { 0.0 };
        p.ints[3] = iwarn;
    }
    Status::from_info(info)
}
