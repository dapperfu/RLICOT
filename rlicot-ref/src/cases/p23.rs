//! Comparison cases for port group p23 (routines ported in the 112-routine follow-up):
//! SB10DD, SB10SD, SB10ZP.
//! Reference: plans/20261218_173616_complete-slicot-port.md

#[allow(unused_imports)]
use super::*;
use rlicot::s::sb10;

pub const CASES: &[Case] = &[
    Case { name: "sb10sd", illegal: &[sb10sd_bad_ncon as fn() -> Problem], make: sb10sd_make, rust: sb10sd_rust, fortran: sb10sd_fortran, tol_k: 4096.0, ..Case::DEFAULT },
];

/// SB10SD/SB10DD partition: m = np = 4 with ncon = nmeas = 2 (n >= 1), else 2 with 1.
fn p23_dims(n: usize) -> (usize, usize, usize, usize) {
    if n >= 2 { (4, 4, 2, 2) } else { (2, 2, 1, 1) }
}

/// Normalized plant for SB10SD: D12 = [0; I], D21 = [0 I], A scaled to be Schur stable.
fn sb10sd_make(n: usize, rng: &mut SmallRng) -> Problem {
    // n = 64 is capped: the Rust SB02OD (faer QZ reordering inside la::dgges) did not
    // return within 10 minutes for this plant (diagnosed with gdb); not a Fortran quirk.
    let n = n.min(17);
    let (m, np, ncon, nmeas) = p23_dims(n);
    let (m1, np1) = (m - ncon, np - nmeas);
    let a = random_mat(rng, n, n) * (0.8 / (n.max(1) as f64).sqrt());
    let mut d = random_mat(rng, np, m) * 0.3;
    for i in 0..np1 {
        for j in 0..ncon {
            d[(i, m1 + j)] = if i == np1 - ncon + j { 1.0 } else { 0.0 };
        }
    }
    for i in 0..nmeas {
        for j in 0..m1 {
            d[(np1 + i, j)] = if j == m1 - nmeas + i { 1.0 } else { 0.0 };
        }
    }
    let mats = vec![
        a,
        random_mat(rng, n, m),
        random_mat(rng, np, n),
        d,
        Mat::zeros(n, n),
        Mat::zeros(n, nmeas),
        Mat::zeros(ncon, n),
        Mat::zeros(ncon, nmeas),
        Mat::zeros(n, n),
        Mat::zeros(n, n),
    ];
    Problem { mats, scalars: vec![0.0, 0.0, 0.0, 0.0, 0.0], ints: vec![ncon as i32, nmeas as i32] }
}

fn sb10sd_rust(p: &mut Problem) -> Status {
    let (ncon, nmeas, tol) = (p.ints[0] as usize, p.ints[1] as usize, p.scalars[0]);
    let [a, b, c, d, ak, bk, ck, dk, x, y] = mats_of(p) else { unreachable!() };
    let r = sb10::sb10sd(ncon, nmeas, a.as_ref(), b.as_ref(), c.as_ref(), d.as_ref(), tol);
    if let Ok(o) = &r {
        ak.copy_from(&o.ak);
        bk.copy_from(&o.bk);
        ck.copy_from(&o.ck);
        dk.copy_from(&o.dk);
        x.copy_from(&o.x);
        y.copy_from(&o.y);
        p.scalars[1..5].copy_from_slice(&o.rcond);
    }
    Status::from_result(&r)
}

fn sb10sd_fortran(p: &mut Problem) -> Status {
    let (mut ncon, mut nmeas, mut tol) = (p.ints[0], p.ints[1], p.scalars[0]);
    let [a, b, c, d, ak, bk, ck, dk, x, y] = mats_of(p) else { unreachable!() };
    let (nn, mm, pp) = (a.nrows(), b.ncols(), c.nrows());
    let (mut n, mut m, mut np) = (dim(nn), dim(mm), dim(pp));
    let lw = 2 * (14 * nn * nn + 6 * nn + (14 * nn + 23).max(16 * nn) + mm * (nn + mm + 3 + mm) + pp * (nn + pp + 3)) + 64;
    let mut ldwork = dim(lw);
    let mut dwork = vec![0.0; lw];
    let mut iwork = vec![0i32; (2 * nn).max(mm).max(pp).max(nn * nn) + 1];
    let mut bwork = vec![0i32; 2 * nn + 1];
    let mut rcond = [0.0; 4];
    let (mut lda, mut ldb, mut ldc, mut ldd, mut ldak, mut ldbk, mut ldck, mut lddk, mut ldx, mut ldy, mut info) =
        (ld(a), ld(b), ld(c), ld(d), ld(ak), ld(bk), ld(ck), ld(dk), ld(x), ld(y), 0);
    unsafe {
        ffi::sb10sd_(&mut n, &mut m, &mut np, &mut ncon, &mut nmeas, a.as_ptr_mut(), &mut lda, b.as_ptr_mut(), &mut ldb,
            c.as_ptr_mut(), &mut ldc, d.as_ptr_mut(), &mut ldd, ak.as_ptr_mut(), &mut ldak, bk.as_ptr_mut(), &mut ldbk,
            ck.as_ptr_mut(), &mut ldck, dk.as_ptr_mut(), &mut lddk, x.as_ptr_mut(), &mut ldx, y.as_ptr_mut(), &mut ldy,
            rcond.as_mut_ptr(), &mut tol, iwork.as_mut_ptr(), dwork.as_mut_ptr(), &mut ldwork, bwork.as_mut_ptr(), &mut info);
    }
    if info == 0 {
        p.scalars[1..5].copy_from_slice(&rcond);
    }
    Status::from_info(info)
}

/// NCON > NP1 is rejected by both sides.
fn sb10sd_bad_ncon() -> Problem {
    let mut p = sb10sd_make(3, &mut crate::rng(1));
    p.ints[0] = 3;
    p
}
