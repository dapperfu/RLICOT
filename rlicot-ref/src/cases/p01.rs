//! Comparison cases for port group p01 (routines ported in the 112-routine follow-up).
//! Reference: plans/20261218_173616_complete-slicot-port.md

#[allow(unused_imports)]
use super::*;
use rlicot::i::ib01::{self, Ib01mdAlg, Ib01mdState, Ib01myBatch, Ib01myConct, Meth};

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
